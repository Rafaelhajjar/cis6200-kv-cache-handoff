"""Tiny synthetic CPU tests only: no cached/pretrained model or real QA run."""
import copy
import importlib.util
import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_materialized_accuracy.py"
SPEC = importlib.util.spec_from_file_location("materialized_accuracy", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def geometry(layers=2):
    return SimpleNamespace(model_type="qwen3", use_sliding_window=False,
                           layer_types=["full_attention"] * layers, num_hidden_layers=layers,
                           num_key_value_heads=2, num_attention_heads=4, head_dim=4)


def dense_state(config=None):
    config = config or geometry()
    generator = torch.Generator().manual_seed(17)
    d = config.num_key_value_heads * config.head_dim
    state = {}
    for i in range(2 * config.num_hidden_layers):
        state[f"weights.{i}"] = torch.randn(1, d, d, generator=generator) * 0.1
        state[f"biases.{i}"] = torch.randn(1, 1, d, generator=generator) * 0.1
    return state


def source_cache(config=None, requires_grad=False):
    config = config or geometry()
    generator = torch.Generator().manual_seed(9)
    return tuple(tuple(torch.randn(1, config.num_key_value_heads, 5, config.head_dim,
                                   generator=generator, requires_grad=requires_grad) for _ in range(2))
                 for _ in range(config.num_hidden_layers))


def mapper(activation="silu", state=None):
    config = geometry()
    return runner.make_mapper(torch, config, config, state or dense_state(), activation, rank=3)


def test_zero_up_initialization_exactly_reproduces_dense_and_shared_seed():
    state, cache = dense_state(), source_cache()
    linear, nonlinear = mapper("identity", state), mapper("silu", state)
    assert sum(p.numel() for p in linear.parameters()) == sum(p.numel() for p in nonlinear.parameters())
    assert all(p.requires_grad for p in linear.parameters())
    for name, value in linear.state_dict().items():
        assert torch.equal(value, nonlinear.state_dict()[name])
    for model in [linear, nonlinear]:
        result = model(cache)
        for layer in range(2):
            for kind in range(2):
                index = 2 * layer + kind
                x = cache[layer][kind].transpose(1, 2).reshape(1, 5, 8)
                expected = (torch.bmm(x, state[f"weights.{index}"]) + state[f"biases.{index}"]).reshape(1, 5, 2, 4).transpose(1, 2)
                assert torch.equal(result[layer][kind], expected)
        assert all(torch.count_nonzero(p) == 0 for p in list(model.up) + list(model.up_bias))


def test_only_activation_differs_after_identical_nonzero_residual_weights():
    linear, nonlinear = mapper("identity"), mapper("silu")
    with torch.no_grad():
        for a, b in zip(linear.up, nonlinear.up):
            a.fill_(0.2)
            b.copy_(a)
    a, b = linear(source_cache()), nonlinear(source_cache())
    assert any(not torch.allclose(x, y) for p, q in zip(a, b) for x, y in zip(p, q))
    assert set(linear.state_dict()) == set(nonlinear.state_dict())


def test_direct_and_dense_bridge_prefixed_warmstarts_match_and_invalid_geometry_fails():
    state = dense_state()
    prefixed = {"mapper." + k: v for k, v in state.items()}
    a, b = mapper("silu", state), mapper("silu", prefixed)
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    broken = copy.deepcopy(state)
    broken["weights.0"] = torch.zeros(1, 7, 8)
    with pytest.raises(ValueError, match="geometry"):
        mapper(state=broken)


def test_actual_native_qwen_backward_reaches_all_maps_and_keeps_models_frozen():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import run_no_distillation_comparison as helpers
    config = Qwen3Config(vocab_size=37, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                        max_position_embeddings=64, use_sliding_window=False)
    torch.manual_seed(21)
    a = helpers.freeze(Qwen3ForCausalLM(config))
    b = helpers.freeze(Qwen3ForCausalLM(copy.deepcopy(config)))
    model = runner.make_mapper(torch, config, config, dense_state(config), "silu", rank=3)
    row = dict(prefix_ids=[1, 3, 5, 6, 8], suffix_ids=[9, 4], gold_ids=[7, 2])
    with torch.no_grad():
        cache = helpers.prefill(a, row["prefix_ids"])
    before = [runner.common.state_hash(m, torch) for m in [a, b]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    loss, logits = runner.gold_objective(model, a, b, row, cache, helpers, torch)
    assert logits.shape == (1, 2, 37)  # Answer and EOS are both supervised.
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(torch.count_nonzero(p.grad) == 0 for p in list(model.down) + list(model.down_bias))
    assert all(torch.count_nonzero(p.grad) > 0 for p in model.up)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    runner.gold_objective(model, a, b, row, cache, helpers, torch)[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad) > 0 for p in model.parameters())
    assert before == [runner.common.state_hash(m, torch) for m in [a, b]]
    assert all(p.grad is None and not p.requires_grad for m in [a, b] for p in m.parameters())


def test_mapper_detaches_source_and_rejects_unfrozen_models():
    model, cache = mapper(), source_cache(requires_grad=True)
    sum(t.square().sum() for pair in model(cache) for t in pair).backward()
    assert all(t.grad is None for pair in cache for t in pair)
    unfrozen = torch.nn.Linear(2, 2).eval()
    with pytest.raises(ValueError, match="frozen"):
        model(cache, source_model=unfrozen)
    unfrozen.requires_grad_(False).train()
    with pytest.raises(ValueError, match="eval"):
        model(cache, target_model=unfrozen)


def test_snapshot_resume_reproduces_next_update_and_rng_exactly():
    cache = source_cache()
    original = mapper()
    optimizer = torch.optim.AdamW(original.parameters(), lr=1e-3, weight_decay=0)
    def update(model, opt):
        opt.zero_grad(set_to_none=True)
        sum(t.square().mean() for pair in model(cache) for t in pair).backward()
        opt.step()
    update(original, optimizer)
    random.seed(1)
    torch.manual_seed(2)
    saved = runner.snapshot(original, optimizer, {"trial": "frozen-identity"}, 1, torch)
    expected_rng = (random.random(), torch.rand(3))
    update(original, optimizer)
    resumed = mapper()
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=99)
    assert runner.restore(resumed, resumed_optimizer, saved, {"trial": "frozen-identity"}, torch) == 1
    assert random.random() == expected_rng[0]
    assert torch.equal(torch.rand(3), expected_rng[1])
    update(resumed, resumed_optimizer)
    assert all(torch.equal(value, resumed.state_dict()[key]) for key, value in original.state_dict().items())
    with pytest.raises(ValueError, match="identity"):
        runner.restore(resumed, resumed_optimizer, saved, {"trial": "different"}, torch)


def put(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def config_fixture(root):
    campaign = root / runner.CAMPAIGN
    rows = {}
    for split in ["train", "dev"]:
        row = dict(example_id=split + "-q", document_id=split + "-doc", family_id=split + "-family",
                   context_sha256=split + "-context", split="train" if split == "train" else "validation",
                   context_text="Source " + split, question="Question " + split, answerable=True,
                   prefix_ids=[11 if split == "train" else 12], suffix_ids=[3], gold_ids=[4, 2], answers=["gold"])
        rows[split] = row
        path = campaign / "data" / (split + ".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row) + "\n")
    secret = campaign / "sealed" / "secret.jsonl"
    secret.parent.mkdir(parents=True)
    secret.write_text("SEALED TEST MUST NEVER BE OPENED")
    ref = lambda p: dict(path=str(p.relative_to(root)), sha256=runner.sha(p))
    guard = dict(allowed={k: ref(campaign / "data" / (k + ".jsonl")) for k in rows},
                 denied=dict(paths=[str(secret.relative_to(root))], example_ids=["test-q"], document_ids=["test-doc"],
                             family_ids=["test-family"], context_sha256=["test-context"]))
    guard_path = put(root, str(runner.CAMPAIGN / "data/guard.json"), guard)
    source_path = put(root, str(runner.CAMPAIGN / "data/source.json"), dict(schema_version=1, split="dev", cases=[
        dict(case_id=rows["dev"]["example_id"], document_id=rows["dev"]["document_id"], source=rows["dev"]["context_text"], question=rows["dev"]["question"])]))
    requirements_path = put(root, str(runner.CAMPAIGN / "data/requirements.json"), dict(schema_version=1,
        source_sha256=runner.sha(source_path), frozen_before_candidates=True, frozen_at="2026-01-01T00:00:00Z",
        audit=dict(reviewer_id="source-only-auditor", accepted=True), cases=[dict(case_id="dev-q", requirements=[
            dict(requirement_id="fact", text="Minimal asked fact", evidence_quotes=["Source dev"])])]))
    pins = {}
    for name in runner.REQUIRED_CODE:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic pin fixture")
        pins[name] = runner.sha(path)
    warm = root / "warmstart.bin"
    warm.write_bytes(b"fixture is not a model")
    config = dict(campaign_root=str(runner.CAMPAIGN), device="mps", dtype="float32", guard=ref(guard_path),
                  warmstart=ref(warm) | {"step": 120}, source_cases=ref(source_path), requirements_gate=ref(requirements_path),
                  prompt_sha256="a" * 64, code_pins=pins, model_directories=dict(source="models/A", target="models/B"),
                  model_files={"models/A/fixture.bin": "a" * 64, "models/B/fixture.bin": "b" * 64},
                  training=dict(steps=720, gradient_clip=1.0, weight_decay=0, cpu_cache_bytes=512 * 1024 ** 2),
                  evaluation=dict(max_new_tokens=64), checkpoint_selection="external_grounded_accuracy",
                  limits=dict(max_wall_seconds=7200, min_free_bytes=8 * runner.common.GIB,
                              campaign_bytes=int(4.5 * runner.common.GIB), pt_bytes=int(4.25 * runner.common.GIB)),
                  trials={name: dict(activation=activation, rank=32, seed=runner.SEED, learning_rate=1e-4, objective="gold_ce") for name, activation in runner.TRIALS.items()})
    return config, rows, guard, secret


def test_validation_never_opens_sealed_test_and_requires_rubric_before_generation(tmp_path, monkeypatch):
    config, rows, guard, secret = config_fixture(tmp_path)
    original = Path.open
    def watched(path, *args, **kwargs):
        assert path.resolve() != secret.resolve(), "sealed test opened"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", watched)
    inputs, _ = runner.validate_config(config, tmp_path, mode="generate")
    assert [r["example_id"] for r in inputs["dev"]] == ["dev-q"]
    del config["requirements_gate"]
    assert runner.validate_config(config, tmp_path, mode="train")
    with pytest.raises(ValueError, match="frozen source_cases"):
        runner.validate_config(config, tmp_path, mode="generate")


@pytest.mark.parametrize("mutation,match", [
    (lambda c: c["trials"]["materialized_silu"].update(seed=3), "Matched activation"),
    (lambda c: c["trials"]["materialized_silu"].update(objective="teacher_kl"), "gold CE only"),
    (lambda c: c["trials"]["materialized_linear"].update(activation="silu"), "Matched activation"),
    (lambda c: c["training"].update(steps=721), "training recipe"),
    (lambda c: c["training"].update(cpu_cache_bytes=512 * 1024 ** 2 + 1), "512 MiB"),
    (lambda c: c["evaluation"].update(max_new_tokens=256), "64-token"),
    (lambda c: c["limits"].update(min_free_bytes=8 * 1024 ** 3 - 1), "budget"),
    (lambda c: c["limits"].update(pt_bytes=5 * 1024 ** 3), "budget"),
])
def test_changed_matched_recipe_caps_or_frozen_controls_rejected(tmp_path, mutation, match):
    config, _, _, _ = config_fixture(tmp_path)
    mutation(config)
    with pytest.raises(ValueError, match=match):
        runner.validate_config(config, tmp_path, verify_files=False)


def test_generation_source_or_future_rubric_mismatch_rejected(tmp_path):
    config, rows, guard, _ = config_fixture(tmp_path)
    bad_row = copy.deepcopy(rows["dev"])
    bad_row["context_text"] = "changed"
    with pytest.raises(ValueError, match="context differs"):
        runner.generation_gate(config, [bad_row], guard, tmp_path)
    path = runner.pinned(config["requirements_gate"], tmp_path)
    rubric = json.loads(path.read_text())
    rubric["frozen_at"] = "2999-01-01T00:00:00Z"
    put(tmp_path, str(path.relative_to(tmp_path)), rubric)
    config["requirements_gate"]["sha256"] = runner.sha(path)
    with pytest.raises(ValueError, match="future rubric"):
        runner.generation_gate(config, [rows["dev"]], guard, tmp_path)


def test_generation_manifest_is_scorer_compatible(tmp_path):
    config, rows, guard, _ = config_fixture(tmp_path)
    config_path = put(tmp_path, "config.json", config)
    checkpoint = runner.pinned(config["warmstart"], tmp_path)
    record = dict(case_id="dev-q", answer="synthetic output", token_ids=[1, 2])
    output = put(tmp_path, "raw-generation.json", dict(records=[record]))
    config["guarded_dev_identity"] = guard["allowed"]["dev"] | {"bytes": 2, "examples": 1}
    manifest = runner.generation_manifest(config, config_path, "materialized_silu", 0, checkpoint, [record], output, tmp_path)
    assert manifest["records"] == json.loads(output.read_text())["records"]
    assert manifest["method"] == "materialized_silu" and manifest["max_new_tokens"] == 64
    assert set(manifest["input_identity"]) == {"path", "sha256"}
    assert manifest["checkpoint"]["sha256"] == runner.sha(checkpoint)
    assert all("gold" not in r and "answers" not in r for r in manifest["records"])
    import lazy_accuracy_selection as scorer
    manifest_path = put(tmp_path, "manifest.json", manifest)
    registration = put(tmp_path, "registration.json", dict(schema_version=1, development_case_ids=["dev-q"],
        protected_case_ids=["test-q"], methods=["materialized_silu"], steps=[0, 360, 720], prompt_sha256="a" * 64,
        max_new_tokens=64, eligible_checkpoints=[dict(trial_id="materialized_silu", method="materialized_silu", step=0, selectable=True)],
        baseline_checkpoint=dict(trial_id="materialized_silu", step=0)))
    result = scorer.build_candidate_pack(registration, config["source_cases"]["path"], config["requirements_gate"]["path"],
                                         [manifest_path], tmp_path / "scoring", tmp_path)
    assert result["unique_candidates"] == 1 and result["complete_registered_batch"] is True


def test_generation_materializes_once_and_only_supplies_question_and_64_token_cap():
    calls = []
    a = torch.nn.Linear(2, 2).eval().requires_grad_(False)
    b = torch.nn.Linear(2, 2).eval().requires_grad_(False)
    b.device = torch.device("cpu")
    actual = mapper().eval().requires_grad_(False)
    def mapping(source, source_model, target_model):
        calls.append("materialize")
        return actual(source, source_model, target_model)
    row = dict(suffix_ids=[3, 9], answers=["SECRET gold"], gold_ids=[15, 2], prefix_ids=[1, 4])
    def generate(model, tokenizer, suffix, prefix, cap):
        assert model is b and suffix == [3, 9] and cap == 64
        assert all(t.shape == (1, 2, 5, 4) for pair in prefix for t in pair)
        calls.append("native")
        return "fixture answer", [4, 2], None, {"generation_seconds": 0.1}
    helpers = SimpleNamespace(synchronize=lambda device: None, native_generate=generate)
    result = runner.generate_answer(mapping, a, b, row, source_cache(), object(), helpers)
    assert calls == ["materialize", "native"]
    assert result[0:2] == ("fixture answer", [4, 2])


def test_guard_denies_test_identity_before_training(tmp_path):
    config, _, guard, _ = config_fixture(tmp_path)
    dev_path = tmp_path / guard["allowed"]["dev"]["path"]
    row = json.loads(dev_path.read_text())
    row["example_id"] = "test-q"
    dev_path.write_text(json.dumps(row) + "\n")
    guard["allowed"]["dev"]["sha256"] = runner.sha(dev_path)
    guard_path = tmp_path / config["guard"]["path"]
    put(tmp_path, str(guard_path.relative_to(tmp_path)), guard)
    config["guard"]["sha256"] = runner.sha(guard_path)
    with pytest.raises(ValueError, match="Sealed test identity"):
        runner.validate_config(config, tmp_path)
