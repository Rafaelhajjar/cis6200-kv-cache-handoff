"""Explicit Qwen3 cache boundaries. No model monkey-patching or hidden-state hooks."""
import hashlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .common import synchronize

Cache = tuple[tuple[torch.Tensor, torch.Tensor], ...]


def freeze(model):
    return model.eval().requires_grad_(False)


def load_pair(cfg):
    models = []
    tokenizers = []
    for role in ("source", "target"):
        spec = cfg[role]
        if len(spec["revision"]) != 40:
            raise ValueError("Run fetch first to pin exact model/tokenizer revisions.")
        kwargs = dict(revision=spec["revision"], cache_dir=str(cfg["cache_dir"]),
                      local_files_only=True, token=False, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(spec["id"], **kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            spec["id"], dtype=getattr(torch, cfg["dtype"]),
            attn_implementation=cfg["attention"], **kwargs).to(cfg["device"])
        if model.config.model_type != "qwen3" or model.config.use_sliding_window:
            raise ValueError("This adapter supports dense Qwen3 only.")
        models.append(freeze(model))
        tokenizers.append(tokenizer)
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("Tokenizer vocabularies differ; token alignment is not implemented.")
    if tokenizers[0].chat_template != tokenizers[1].chat_template:
        raise ValueError("Chat templates differ; explicit alignment is required.")
    return *models, tokenizers[1]


def tensor_ids(ids, model):
    return torch.tensor([ids], dtype=torch.long, device=model.device)


def unpack(cache) -> Cache:
    return tuple((layer.keys, layer.values) for layer in cache.layers)


def mount(cache: Cache):
    # Clone to isolate mutable cache objects while preserving autograd.
    return DynamicCache(tuple((k.clone(), v.clone()) for k, v in cache))


def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for pair in cache for t in pair)


def prefill(model, ids) -> Cache:
    out = model.model(tensor_ids(ids, model), use_cache=True)
    return unpack(out.past_key_values)


def continue_logits(model, ids, cache=None, last_only=False):
    """Fresh cache for every call; student forwards remain differentiable."""
    n = 0 if cache is None else cache[0][0].shape[-2]
    kwargs = dict(input_ids=tensor_ids(ids, model), use_cache=True,
                  position_ids=torch.arange(n, n + len(ids), device=model.device)[None],
                  cache_position=torch.arange(n, n + len(ids), device=model.device),
                  attention_mask=torch.ones(1, n + len(ids), device=model.device, dtype=torch.long),
                  logits_to_keep=1 if last_only else 0)
    if cache is not None:
        kwargs["past_key_values"] = mount(cache)
    return model(**kwargs)


def generate(model, tokenizer, suffix, cache, max_new_tokens):
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    synchronize(model.device)
    started = time.perf_counter()
    out = continue_logits(model, suffix, cache, last_only=True)
    first_token = int(out.logits[0, -1].argmax())
    synchronize(model.device)
    first_seconds = time.perf_counter() - started
    first_logits = out.logits[:, -1].detach()  # Diagnostic copy happens after the timed generation.
    tokens = []
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    for step in range(max_new_tokens):
        token = first_token if step == 0 else int(out.logits[0, -1].argmax())
        tokens.append(token)
        if token in eos or step + 1 == max_new_tokens:
            break
        n = out.past_key_values.get_seq_length()
        out = model(input_ids=tensor_ids([token], model), past_key_values=out.past_key_values,
                    use_cache=True, cache_position=torch.tensor([n], device=model.device),
                    attention_mask=torch.ones(1, n + 1, device=model.device, dtype=torch.long),
                    logits_to_keep=1)
    synchronize(model.device)
    generation_seconds = time.perf_counter() - started
    return tokenizer.decode(tokens, skip_special_tokens=True).strip(), tokens, first_logits.float().cpu(), dict(
        query_first_token_seconds=first_seconds, generation_seconds=generation_seconds)


def rope_phases(model, length):
    # Match the actual model's phase precision, then do inversion in float32.
    x = torch.empty(1, length, model.config.head_dim, device=model.device, dtype=model.dtype)
    return tuple(t.unsqueeze(1).float() for t in model.model.rotary_emb(
        x, torch.arange(length, device=model.device)[None]))


def rotate(x, phases, inverse=False):
    cos, sin = phases
    x = x.float()
    a, b = x.chunk(2, dim=-1)
    half = torch.cat((-b, a), dim=-1)
    if inverse:
        # Quantized sin/cos are not exactly unit length.
        return (x * cos - half * sin) / (cos.square() + sin.square())
    return x * cos + half * sin


def kl(teacher, student, precise=False):
    teacher = teacher.cpu().double() if precise else teacher.float()
    student = student.cpu().double() if precise else student.float()
    p = teacher.log_softmax(-1)
    q = student.log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1).mean()


def parameter_hash(model):
    result = hashlib.sha256()
    for p in model.parameters():
        result.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()
