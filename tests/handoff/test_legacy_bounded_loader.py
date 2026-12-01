"""CPU-only fixtures for the resource amendment; no pretrained model/GPU use."""
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import legacy_bounded_loader as loader
import run_lazy_accuracy_v2 as common


class Aliased(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Module()
        self.second = torch.nn.Module()
        tied = torch.nn.Parameter(torch.arange(35, dtype=torch.bfloat16).reshape(5, 7) / 8, requires_grad=True)
        tied.grad = torch.arange(35, dtype=torch.bfloat16).reshape(5, 7) / 16
        self.first.register_parameter("weight", tied)
        self.second.register_parameter("weight", tied)
        self.register_parameter("frozen", torch.nn.Parameter(torch.tensor([1.5], dtype=torch.bfloat16), requires_grad=False))
        self.register_parameter("empty", torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False))
        self.register_parameter("nothing", None)
        shared = torch.arange(48, dtype=torch.bfloat16).reshape(6, 8).transpose(0, 1)
        self.first.register_buffer("floating", shared)
        self.second.register_buffer("floating", shared, persistent=False)
        self.register_buffer("counter", torch.tensor([3, 7], dtype=torch.int64))
        self.register_buffer("mask", torch.tensor([True, False]))
        self.register_buffer("nothing_buffer", None)
        self.unregistered_tensor = torch.tensor([4.0], dtype=torch.bfloat16)


def layout(model):
    return [(name, list(module._parameters), list(module._buffers), set(module._non_persistent_buffers_set))
            for name, module in model.named_modules()]


def test_alias_groups_store_locations_not_tensor_references():
    model = Aliased()
    groups = loader.registration_alias_groups(model)
    assert any(len(locations) == 2 and locations[0][1] == "_parameters" for locations in groups)
    assert any(len(locations) == 2 and locations[0][1] == "_buffers" for locations in groups)
    assert all(isinstance(module, torch.nn.Module) and isinstance(kind, str) and isinstance(key, str)
               for locations in groups for module, kind, key in locations)


def test_values_parameter_ties_flags_gradient_and_order_match_ordinary_cast():
    source = Aliased()
    expected = copy.deepcopy(source).to(dtype=torch.float32)
    model = copy.deepcopy(source)
    expected.first.weight.grad = source.first.weight.grad.float().clone()
    model.first.weight.grad = source.first.weight.grad.clone()
    original_layout = layout(model)
    untouched = model.unregistered_tensor
    stats = []
    loader.move_registered_tensors(model, torch, device="cpu", chunk_bytes=32, on_chunk=stats.append)
    assert layout(model) == original_layout == layout(expected)
    assert model.first.weight is model.second.weight
    assert model.first.floating is model.second.floating
    assert model.first.weight.requires_grad and not model.frozen.requires_grad
    assert isinstance(model.first.weight, torch.nn.Parameter)
    assert torch.equal(model.first.weight.grad, expected.first.weight.grad)
    assert model.first.weight.grad.dtype == torch.float32
    assert model.counter.dtype == torch.int64 and model.mask.dtype == torch.bool
    assert model.unregistered_tensor is untouched and untouched.dtype == torch.bfloat16
    assert all(torch.equal(value, expected.state_dict()[key]) for key, value in model.state_dict().items())
    # Ordinary .to may split buffer object aliases; both names still carry the
    # same bytes. The amendment additionally preserves their object identity.
    assert torch.equal(model.first.floating, expected.first.floating)
    assert torch.equal(model.second.floating, expected.second.floating)
    parameters_only = lambda value: SimpleNamespace(named_parameters=value.named_parameters, named_buffers=lambda: ())
    assert common.state_hash(parameters_only(model), torch) == common.state_hash(parameters_only(expected), torch)
    assert stats and max(s["converted_bytes"] for s in stats) <= 32
    assert max(s["source_bytes"] for s in stats) <= 32


@pytest.mark.parametrize("view", [lambda x: x, lambda x: x.T, lambda x: x[:, ::2],
                                  lambda x: x[::2, ::3], lambda x: x.T[::2, 1:]])
def test_strided_copy_uses_bounded_chunks_and_preserves_logical_values(view):
    source = view(torch.arange(117, dtype=torch.bfloat16).reshape(9, 13))
    stats = []
    target = loader.copy_tensor_bounded(source, torch, "cpu", chunk_bytes=20, on_chunk=stats.append)
    assert target.dtype == torch.float32 and torch.equal(target, source.float())
    assert sum(s["destination_bytes"] for s in stats) == source.numel() * 4
    assert all(max(s.values()) <= 20 for s in stats)


def test_tensor_element_types_scalar_empty_and_nonfloat_buffers():
    for source in (torch.tensor(0.125, dtype=torch.float64), torch.empty(0, 3, dtype=torch.bfloat16),
                   torch.tensor([1, 3], dtype=torch.int64), torch.tensor([False, True]),
                   torch.tensor([1 + 2j], dtype=torch.complex64)):
        result = loader.copy_tensor_bounded(source, torch, "cpu", chunk_bytes=16)
        expected_dtype = torch.float32 if source.is_floating_point() else source.dtype
        assert result.shape == source.shape and result.dtype == expected_dtype
        assert torch.equal(result, source.to(dtype=expected_dtype))


@pytest.mark.parametrize("bound", [0, -1, True, 1.5, loader.MAX_CHUNK_BYTES + 1])
def test_invalid_staging_bound_rejected(bound):
    with pytest.raises(ValueError, match="bounded"):
        loader.copy_tensor_bounded(torch.ones(3), torch, "cpu", chunk_bytes=bound)


def test_no_module_to_or_cpu_full_cast_and_original_loader_arguments(monkeypatch):
    model = Aliased()
    calls = []
    def from_pretrained(path, **kwargs):
        calls.append((path, kwargs))
        return model
    def never(*a, **k):
        raise AssertionError("Whole-module conversion was attempted")
    monkeypatch.setattr(torch.nn.Module, "to", never)
    helpers = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=from_pretrained),
                              freeze=lambda m: m.eval().requires_grad_(False))
    monkeypatch.setattr(loader, "validate_qwen_rope", lambda model: None)
    result = loader.load_frozen_model("local-pinned-model", helpers, torch, device="cpu", chunk_bytes=32)
    assert result is model and not model.training and not any(p.requires_grad for p in model.parameters())
    assert calls == [("local-pinned-model", dict(local_files_only=True, dtype="auto", attn_implementation="sdpa"))]
    assert model.first.weight is model.second.weight


def test_cross_parameter_buffer_object_alias_is_preserved():
    model = torch.nn.Module()
    value = torch.nn.Parameter(torch.tensor([2.5], dtype=torch.bfloat16), requires_grad=False)
    model.register_parameter("weight", value)
    model.register_buffer("reference", value)
    loader.move_registered_tensors(model, torch, device="cpu", chunk_bytes=8)
    assert model.weight is model.reference
    assert isinstance(model.reference, torch.nn.Parameter)
    assert model.weight.dtype == torch.float32 and model.weight.item() == 2.5


def test_distinct_view_storage_aliases_are_inventoried_then_rejected():
    model = torch.nn.Module()
    base = torch.arange(16, dtype=torch.bfloat16)
    model.register_buffer("left", base[:8])
    model.register_buffer("right", base[8:])
    inventory = loader.registration_inventory(model, torch)
    assert len(inventory["distinct_object_storage_aliases"]) == 1
    assert {tuple(value["names"]) for value in inventory["distinct_object_storage_aliases"][0]} == {("left",), ("right",)}
    with pytest.raises(ValueError, match="share storage"):
        loader.move_registered_tensors(model, torch, device="cpu")


@pytest.mark.parametrize("change", ["scaling", "type", "length"])
def test_rope_scope_guard_rejects_other_rope_or_short_context(change):
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3", rope_scaling=None, max_position_embeddings=40960),
                            model=SimpleNamespace(rotary_emb=SimpleNamespace(rope_type="default")))
    loader.validate_qwen_rope(model)
    if change == "scaling":
        model.config.rope_scaling = {"rope_type": "dynamic"}
    elif change == "type":
        model.model.rotary_emb.rope_type = "dynamic"
    else:
        model.config.max_position_embeddings = 4096
    with pytest.raises(ValueError, match="default-RoPE"):
        loader.validate_qwen_rope(model)


def test_tiny_random_cpu_qwen_hash_and_greedy_generation_match_ordinary_to():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=41, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                      max_position_embeddings=64, use_sliding_window=False, eos_token_id=40,
                      tie_word_embeddings=True, attention_dropout=0.0)
    torch.manual_seed(83)
    native = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    normal = copy.deepcopy(native).to(dtype=torch.float32)
    bounded = copy.deepcopy(native)
    untouched = bounded.model.rotary_emb.original_inv_freq
    loader.move_registered_tensors(bounded, torch, device="cpu", chunk_bytes=128)
    assert bounded.model.embed_tokens.weight is bounded.lm_head.weight
    assert bounded.model.rotary_emb.original_inv_freq is untouched
    assert common.state_hash(normal, torch) == common.state_hash(bounded, torch)
    assert list(normal.state_dict()) == list(bounded.state_dict())
    with torch.inference_mode():
        left = normal.generate(torch.tensor([[1, 2, 3, 4]]), max_new_tokens=8, do_sample=False,
                               pad_token_id=40, attention_mask=torch.ones(1, 4, dtype=torch.long))
        right = bounded.generate(torch.tensor([[1, 2, 3, 4]]), max_new_tokens=8, do_sample=False,
                                 pad_token_id=40, attention_mask=torch.ones(1, 4, dtype=torch.long))
    assert torch.equal(left, right)


def test_loader_import_does_not_import_torch_or_transformers():
    code = "import runpy,sys;runpy.run_path(sys.argv[1]);assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"
    subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts/legacy_bounded_loader.py")], check=True)


def test_v2_changes_only_resource_loader_and_provenance_paths():
    old = (ROOT / "scripts/run_legacy_same135.py").read_text()
    expected = old.replace("import run_lazy_accuracy_v2 as common", "import run_lazy_accuracy_v2 as common\nimport legacy_bounded_loader")
    expected = expected.replace('"scripts/run_legacy_same135.py", "scripts/run_lazy_accuracy_v2.py",',
                                '"scripts/run_legacy_same135_v2.py", "scripts/legacy_bounded_loader.py", "scripts/run_lazy_accuracy_v2.py",')
    expected = expected.replace('common.load_frozen_model(safe_path(config["model_directories"][role], root), legacy_models, torch)',
                                'legacy_bounded_loader.load_frozen_model(safe_path(config["model_directories"][role], root), legacy_models, torch)')
    expected = expected.replace('common.project_path("scripts/run_legacy_same135.py", root)',
                                'common.project_path("scripts/run_legacy_same135_v2.py", root)')
    assert (ROOT / "scripts/run_legacy_same135_v2.py").read_text() == expected
