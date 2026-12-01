"""Versioned resource-only changes, using stdlib and tiny CPU tensors only."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[2]


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, PROJECT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = load_script("original_resource_hash", "run_lazy_accuracy.py")
lazy = load_script("resource_lazy_v2", "run_lazy_accuracy_v2.py")
materialized = load_script("resource_materialized_v2", "run_materialized_accuracy_v2.py")


def config_for(runner):
    name = "lazy-config.json" if runner is lazy else "materialized-config.json"
    config = json.loads((PROJECT / lazy.CAMPAIGN / "control" / name).read_text())
    config["limits"]["min_free_bytes"] = 4 * lazy.GIB
    config["frozen_model_state_hashes"] = list(lazy.FROZEN_MODEL_STATE_HASHES)
    for filename in runner.REQUIRED_CODE:
        config["code_pins"][filename] = "0" * 64
    return config


def test_mocked_native_cpu_loader_casts_exactly_once_without_forward():
    calls = []
    native = torch.tensor([1.125, -3.75, 0.0], dtype=torch.bfloat16)

    class Model:
        weights = native.clone()
        device = "cpu"
        def to(self, device, *, dtype):
            calls.append(("to", device, dtype, self.device, self.weights.dtype))
            self.device = device
            self.weights = self.weights.to(dtype=dtype)
            return self
        def forward(self, *args, **kwargs):
            raise AssertionError("Loading must not run a forward")

    class AutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls.append(("load", path, kwargs))
            assert kwargs == dict(local_files_only=True, dtype="auto", attn_implementation="sdpa")
            return Model()

    def freeze(model):
        calls.append(("freeze", model.device, model.weights.dtype))
        return model

    helpers = SimpleNamespace(AutoModelForCausalLM=AutoModel, freeze=freeze)
    result = lazy.load_frozen_model(Path("local-model"), helpers, torch)
    assert calls == [
        ("load", Path("local-model"), dict(local_files_only=True, dtype="auto", attn_implementation="sdpa")),
        ("to", "mps", torch.float32, "cpu", torch.bfloat16),
        ("freeze", "mps", torch.float32),
    ]
    assert torch.equal(result.weights, native.float())
    assert native.dtype == torch.bfloat16
    assert materialized.common.load_frozen_model.__code__.co_code == lazy.load_frozen_model.__code__.co_code


def fixture_model():
    model = torch.nn.Module()
    model.register_parameter("contiguous", torch.nn.Parameter(torch.arange(30, dtype=torch.float32).reshape(5, 6)))
    model.register_parameter("strided", torch.nn.Parameter(torch.arange(60, dtype=torch.float32).reshape(3, 4, 5).transpose(0, 2)))
    model.register_parameter("empty", torch.nn.Parameter(torch.empty(0, 7)))
    model.register_buffer("bf16", torch.tensor([1.25, -2.5, 0], dtype=torch.bfloat16))
    model.register_buffer("integer", torch.arange(48, dtype=torch.int64).reshape(6, 8)[1::2, ::2])
    model.register_buffer("bools", torch.tensor([True, False, True]))
    model.register_buffer("empty_buffer", torch.empty(4, 0, dtype=torch.float64))
    return model


def test_streaming_hash_preserves_original_exact_parameter_and_buffer_bytes(monkeypatch):
    assert lazy.HASH_CHUNK_BYTES == 16 * 1024 ** 2
    monkeypatch.setattr(lazy, "HASH_CHUNK_BYTES", 16)
    model = fixture_model()
    assert lazy.state_hash(model, torch) == old.state_hash(model, torch)
    for value in list(model.parameters()) + list(model.buffers()):
        chunks = list(lazy.tensor_hash_chunks(value, torch))
        assert all(0 < len(chunk) <= 16 for chunk in chunks)
        expected = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        assert b"".join(chunks) == expected
    before = lazy.state_hash(model, torch)
    model.bf16[0] += 1
    assert lazy.state_hash(model, torch) != before


def test_streaming_hash_bounds_cpu_transfer_for_strided_and_contiguous(monkeypatch):
    monkeypatch.setattr(lazy, "HASH_CHUNK_BYTES", 32)
    transferred = []
    original_cpu = torch.Tensor.cpu
    def bounded_cpu(value, *args, **kwargs):
        transferred.append(value.numel() * value.element_size())
        assert transferred[-1] <= 32
        return original_cpu(value, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "cpu", bounded_cpu)
    assert len(lazy.state_hash(fixture_model(), torch)) == 64
    assert transferred and max(transferred) == 32


def test_pinned_initial_hashes_are_checked_before_model_use(monkeypatch):
    config = config_for(lazy)
    models = [object(), object()]
    monkeypatch.setattr(lazy, "state_hash", lambda value, _: config["frozen_model_state_hashes"][models.index(value)])
    assert lazy.verify_initial_model_hashes(config, models, torch) == list(lazy.FROZEN_MODEL_STATE_HASHES)
    monkeypatch.setattr(lazy, "state_hash", lambda value, _: "0" * 64)
    with pytest.raises(ValueError, match="pinned original FP32"):
        lazy.verify_initial_model_hashes(config, models, torch)


@pytest.mark.parametrize("runner", [lazy, materialized])
def test_configs_require_exact_four_gib_reserve_and_original_frozen_hashes(runner):
    config = config_for(runner)
    runner.validate_config(config, verify_files=False)
    for floor in (0, 4 * lazy.GIB - 1, 4 * lazy.GIB + 1, 8 * lazy.GIB):
        changed = copy.deepcopy(config)
        changed["limits"]["min_free_bytes"] = floor
        with pytest.raises(ValueError):
            runner.validate_config(changed, verify_files=False)
    for hashes in (None, ["0" * 64, "1" * 64], list(reversed(lazy.FROZEN_MODEL_STATE_HASHES))):
        changed = copy.deepcopy(config)
        changed["frozen_model_state_hashes"] = hashes
        with pytest.raises(ValueError, match="frozen model"):
            runner.validate_config(changed, verify_files=False)


def test_runtime_floor_preserves_campaign_and_pt_caps(tmp_path, monkeypatch):
    limits = config_for(lazy)["limits"]
    free = SimpleNamespace(total=20 * lazy.GIB, used=0, free=4 * lazy.GIB)
    monkeypatch.setattr(lazy.shutil, "disk_usage", lambda _: free)
    guard = lazy.JobLimits(tmp_path, limits)
    guard.check()
    with pytest.raises(ValueError, match="4 GiB"):
        guard.check(extra=1)
    free.free = 20 * lazy.GIB
    with pytest.raises(ValueError, match="campaign"):
        guard.check(extra=limits["campaign_bytes"] + 1)
    with pytest.raises(ValueError, match="PT"):
        guard.check(pt_extra=limits["pt_bytes"] + 1)


@pytest.mark.parametrize("folder", ["jobs-v2", "materialized-jobs-v2"])
def test_versioned_linked_snapshot_uses_project_root_and_rejects_old_output(tmp_path, folder):
    trial = tmp_path / lazy.CAMPAIGN / folder / "tiny"
    weights = trial / "checkpoints" / "step-000360.pt"
    weights.parent.mkdir(parents=True)
    state = {"weight": torch.tensor([[1., 2.]])}
    identity = {"trial": "tiny", "version": 2}
    torch.save(dict(identity=identity, step=360, state=state), weights)
    saved = dict(identity=identity, step=360, resumable=True,
                 state_checkpoint=lazy.file_ref(weights, root=tmp_path))
    resolved = lazy.load_snapshot_state(saved, trial, torch, root=tmp_path)
    assert torch.equal(resolved["weight"], state["weight"])
    assert saved["state_checkpoint"]["path"].startswith(str(lazy.CAMPAIGN / folder))
    old_trial = tmp_path / lazy.CAMPAIGN / folder.removesuffix("-v2") / "tiny"
    with pytest.raises(ValueError, match="leave trial"):
        lazy.load_snapshot_state(saved, old_trial, torch, root=tmp_path)


def test_materialized_linked_restore_accepts_explicit_project_root(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    restored = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.001)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    identity = {"version": 2}
    trial = tmp_path / lazy.CAMPAIGN / "materialized-jobs-v2" / "tiny"
    weights = trial / "checkpoints" / "step-000360.pt"
    weights.parent.mkdir(parents=True)
    torch.save(dict(identity=identity, step=360, state=model.state_dict()), weights)
    saved = materialized.snapshot(model, optimizer, identity, 360, torch, weights, root=tmp_path)
    assert materialized.restore(restored, restored_optimizer, saved, identity, torch, trial, root=tmp_path) == 360
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))


def functions(filename):
    tree = ast.parse((PROJECT / "scripts" / filename).read_text())
    return {node.name: ast.dump(node, include_attributes=False) for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


@pytest.mark.parametrize("stem,allowed", [
    ("lazy", {"validate_config", "JobLimits", "state_hash", "execute"}),
    ("materialized", {"validate_config", "restore", "generation_manifest", "execute"}),
])
def test_scientific_functions_match_original_ast_exactly(stem, allowed):
    previous = functions(f"run_{stem}_accuracy.py")
    versioned = functions(f"run_{stem}_accuracy_v2.py")
    assert {name for name in previous if previous[name] != versioned[name]} == allowed
    for name, definition in previous.items():
        if name not in allowed:
            assert versioned[name] == definition


def test_versioned_sources_pin_only_new_runners_and_use_separate_outputs():
    assert "scripts/run_lazy_accuracy_v2.py" in lazy.REQUIRED_CODE
    assert "scripts/run_lazy_accuracy.py" not in lazy.REQUIRED_CODE
    assert "scripts/run_materialized_accuracy_v2.py" in materialized.REQUIRED_CODE
    assert "scripts/run_materialized_accuracy.py" not in materialized.REQUIRED_CODE
    assert "scripts/run_lazy_accuracy_v2.py" in materialized.REQUIRED_CODE
    assert lazy.CAMPAIGN == old.CAMPAIGN == materialized.CAMPAIGN
    lazy_source = (PROJECT / "scripts/run_lazy_accuracy_v2.py").read_text()
    materialized_source = (PROJECT / "scripts/run_materialized_accuracy_v2.py").read_text()
    assert 'jobs = campaign / "jobs-v2"' in lazy_source
    assert 'trial = campaign / "materialized-jobs-v2"' in materialized_source
    assert 'project_path("scripts/run_materialized_accuracy_v2.py", root)' in materialized_source
    for source in (lazy_source, materialized_source):
        assert "verify_initial_model_hashes(config, models, torch)" in source
