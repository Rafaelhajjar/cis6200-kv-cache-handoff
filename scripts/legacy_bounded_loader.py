"""Resource-only native-CPU to FP32-device loading for frozen inference.

The final device tensor is allocated once per registered tensor object. CPU
casting and copies visit at most 8 MiB at a time, synchronizing every MPS copy.
Only registered parameters/buffers move, matching ordinary Module.to's boundary.
Import is stdlib-only; callers supply their already imported torch module.
"""
from __future__ import annotations

import json

CHUNK_BYTES = 8 * 1024 ** 2
MAX_CHUNK_BYTES = 16 * 1024 ** 2
MAX_SEQUENCE_LENGTH = 4096 + 128 + 64


def require(value, message):
    if not value:
        raise ValueError(message)


def registration_alias_groups(model):
    """Retain module/key locations and IDs, never a list of source tensors.

    A single tensor registered at several parameter/buffer locations is one
    group. Traversal and assignment leave module registration order intact.
    Distinct tensor objects sharing storage follow ordinary cast semantics;
    object aliases, including tied embeddings, remain the same object.
    """
    groups = {}
    for module in model.modules():
        for kind in ("_parameters", "_buffers"):
            for key, tensor in getattr(module, kind).items():
                if tensor is not None:
                    groups.setdefault(id(tensor), []).append((module, kind, key))
    return tuple(groups.values())


def registration_inventory(model, torch):
    """Small metadata-only alias inventory; values never leave their tensors."""
    module_names = {id(module): name for name, module in model.named_modules()}
    groups = registration_alias_groups(model)
    registered_ids = set()
    parameter_aliases, buffer_aliases, storages = [], [], {}
    for locations in groups:
        module, kind, key = locations[0]
        value = getattr(module, kind)[key]
        registered_ids.add(id(value))
        names = [(module_names[id(owner)] + "." + name).lstrip(".") for owner, _, name in locations]
        if len(locations) > 1:
            if any(kind == "_parameters" for _, kind, _ in locations):
                parameter_aliases.append(names)
            if any(kind == "_buffers" for _, kind, _ in locations):
                buffer_aliases.append(names)
        if value.layout == torch.strided and not value.is_quantized and value.numel():
            storage = value.untyped_storage()
            storage_id = (str(value.device), storage.data_ptr(), storage.nbytes())
            storages.setdefault(storage_id, []).append(dict(names=names, shape=list(value.shape),
                                                          stride=list(value.stride()), offset=value.storage_offset()))
    unregistered = []
    for module in model.modules():
        for name, value in vars(module).items():
            if isinstance(value, torch.Tensor):
                unregistered.append(dict(name=(module_names[id(module)] + "." + name).lstrip("."),
                                         shape=list(value.shape), dtype=str(value.dtype), device=str(value.device),
                                         aliases_registered_object=id(value) in registered_ids))
    return dict(registered_tensor_objects=len(groups), registered_locations=sum(map(len, groups)),
                parameter_object_aliases=parameter_aliases, buffer_object_aliases=buffer_aliases,
                distinct_object_storage_aliases=[items for items in storages.values() if len(items) > 1],
                unregistered_tensor_attributes=unregistered)


def validate_qwen_rope(model):
    """This resource amendment preserves ordinary default-RoPE .to behavior."""
    require(model.config.model_type == "qwen3" and getattr(model.config, "rope_scaling", None) is None and
            getattr(model.model.rotary_emb, "rope_type", None) == "default" and
            model.config.max_position_embeddings >= MAX_SEQUENCE_LENGTH,
            "Only pinned default-RoPE Qwen with sufficient original context is supported")


def chunk_pairs(source, destination, elements):
    """Yield corresponding views without flattening a large strided source."""
    require(type(elements) is int and elements > 0, "Positive chunk element limit required")
    require(source.shape == destination.shape, "Chunk source/destination shapes differ")
    if source.is_contiguous() or source.ndim <= 1:
        left = source.reshape(-1)
        right = destination.reshape(-1)
        for start in range(0, left.numel(), elements):
            yield left[start:start + elements], right[start:start + elements]
    else:
        for index in range(source.shape[0]):
            yield from chunk_pairs(source[index], destination[index], elements)


def copy_tensor_bounded(source, torch, device, chunk_bytes=CHUNK_BYTES, on_chunk=None):
    """Allocate one final tensor and one bounded CPU conversion staging chunk.

    The source remains in native CPU dtype. A fresh contiguous CPU staging
    tensor performs the conversion before a same-dtype device copy; no complete
    FP32 CPU clone or complete BF16 device intermediate is created. The callback
    receives byte counts only and cannot retain tensors between chunks.
    """
    require(type(chunk_bytes) is int and 0 < chunk_bytes <= MAX_CHUNK_BYTES,
            "Copy staging must be bounded by 16 MiB")
    require(source.device.type == "cpu" and source.layout == torch.strided and not source.is_quantized,
            "Only native dense CPU tensors are supported")
    device = torch.device(device)
    dtype = torch.float32 if source.is_floating_point() else source.dtype
    target_element_bytes = torch.empty((), dtype=dtype, device="cpu").element_size()
    elements = max(1, chunk_bytes // max(source.element_size(), target_element_bytes))
    require(max(source.element_size(), target_element_bytes) <= chunk_bytes,
            "Staging bound must fit one source/target element")
    destination = torch.empty(source.shape, dtype=dtype, device=device)
    with torch.no_grad():
        for source_part, destination_part in chunk_pairs(source.detach(), destination, elements):
            staging = torch.empty(source_part.shape, dtype=dtype, device="cpu")
            staging.copy_(source_part)
            destination_part.copy_(staging, non_blocking=False)
            if device.type == "mps":
                # Bound in-flight work and staging lifetime to one chunk.
                torch.mps.synchronize()
            if on_chunk is not None:
                on_chunk(dict(source_bytes=source_part.numel() * source_part.element_size(),
                              converted_bytes=staging.numel() * staging.element_size(),
                              destination_bytes=destination_part.numel() * destination_part.element_size()))
            del source_part, destination_part, staging
    return destination


def move_registered_tensors(model, torch, device="mps", chunk_bytes=CHUNK_BYTES, on_chunk=None):
    """Replace each alias group after its bounded copy; preserve ties and flags."""
    groups = registration_alias_groups(model)
    require(not registration_inventory(model, torch)["distinct_object_storage_aliases"],
            "Distinct registered tensor objects share storage; explicit review required")
    for locations in groups:
        first_module, first_kind, first_key = locations[0]
        source = getattr(first_module, first_kind)[first_key]
        require(all(getattr(module, kind)[key] is source for module, kind, key in locations),
                "Registered alias group changed during loading")
        require(isinstance(source, torch.Tensor), "Registered value is not a tensor")
        has_parameter = any(kind == "_parameters" for _, kind, _ in locations)
        require(not has_parameter or isinstance(source, torch.nn.Parameter), "Parameter registration has wrong type")
        requires_grad = source.requires_grad
        converted = copy_tensor_bounded(source, torch, device, chunk_bytes, on_chunk)
        if has_parameter:
            converted = torch.nn.Parameter(converted, requires_grad=requires_grad)
            if source.grad is not None:
                converted.grad = copy_tensor_bounded(source.grad, torch, device, chunk_bytes, on_chunk)
                converted.grad.requires_grad_(source.grad.requires_grad)
        else:
            converted.requires_grad_(requires_grad)
        for module, kind, key in locations:
            getattr(module, kind)[key] = converted
        # Locations retain only modules/keys, allowing each replaced CPU source
        # tensor to be reclaimed before the next group is visited.
        del source, converted
    return model


def load_frozen_model(path, helpers, torch, device="mps", chunk_bytes=CHUNK_BYTES, on_chunk=None):
    """Use the original native-dtype CPU loader, then bounded FP32 placement."""
    model = helpers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype="auto", attn_implementation="sdpa")
    validate_qwen_rope(model)
    print(json.dumps(dict(stage="bounded_loader_inventory", model_path=str(path), chunk_bytes=chunk_bytes,
                          max_sequence_length=MAX_SEQUENCE_LENGTH, rope_type="default", rope_scaling=None,
                          inventory=registration_inventory(model, torch)), allow_nan=False), flush=True)
    move_registered_tensors(model, torch, device, chunk_bytes, on_chunk)
    return helpers.freeze(model)
