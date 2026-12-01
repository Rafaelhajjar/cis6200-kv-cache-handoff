"""Small CPU-only inference and guard checks; no real data/checkpoint payloads."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("legacy_same135_v2", ROOT / "scripts/run_legacy_same135_v2.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture(scope="module")
def archived():
    return runner.load_archived_modules()


def fake_model(angle):
    def rotary(x, positions):
        phase = (positions.float() * angle)[..., None].expand(-1, -1, 4)
        return phase.cos(), phase.sin()
    return SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32,
                           config=SimpleNamespace(head_dim=4), model=SimpleNamespace(rotary_emb=rotary))


def affine(baselines, layout="dense"):
    result = baselines.AffineMap(heads=2, dim=4, supports=[[0]], layout=layout)
    with torch.no_grad():
        for weight in result.weights:
            weight.copy_(torch.eye(weight.shape[-1]).expand_as(weight))
        for bias in result.biases:
            bias.zero_()
    return result.eval().requires_grad_(False)


def test_archived_coordinate_boundary_maps_content_then_applies_target_rope(archived):
    models, baselines = archived
    a, b = fake_model(0.17), fake_model(0.41)
    raw_k = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4) / 10
    raw_v = raw_k.flip(-1)
    source = ((models.rotate(raw_k, models.rope_phases(a, 3)), raw_v),)
    target_key = models.rotate(raw_k, models.rope_phases(b, 3))
    for layout in ("dense", "headwise"):
        mapper = affine(baselines, layout)
        mapped = mapper(source, a, b)
        assert torch.allclose(mapped[0][0], target_key, atol=1e-6)
        assert torch.equal(mapped[0][1], raw_v)
        assert not torch.allclose(mapped[0][0], source[0][0])
    link = baselines.CacheLink(affine(baselines), stem_width=3, fusion_width=5)
    link.eval().requires_grad_(False)
    mapped = link(source, a, b)
    assert torch.allclose(mapped[0][0], target_key, atol=1e-6)
    assert torch.equal(mapped[0][1], raw_v)


def make_checkpoints(tmp_path, baselines):
    context = {"config": {"frozen": "synthetic"}}
    config = {"methods": {}}
    modules = {name: affine(baselines, "headwise" if name == "cachebridge" else "dense")
               for name in ("kv_lingo", "cachebridge", "cfm")}
    modules["cachelink"] = baselines.CacheLink(modules["cfm"], stem_width=3, fusion_width=5)
    for name in runner.METHODS:
        module = modules[name]
        kind = "cachelink" if name == "cachelink" else "affine"
        payload = dict(schema=1, name=name, kind=kind, spec=module.spec, config=context["config"],
                       step=runner.STEPS[name], state={k: v for k, v in module.state_dict().items()
                       if name != "cachelink" or not k.startswith("base.")},
                       base_checkpoint="checkpoints/cfm/step-000000.pt" if name == "cachelink" else None,
                       optimizer={"ignored_auxiliary_tensor": torch.tensor([9.0])})
        path = tmp_path / (name + ".pt")
        torch.save(payload, path)
        config["methods"][name] = dict(checkpoint=runner.file_ref(path, tmp_path), step=runner.STEPS[name],
                                      kind=kind, spec=module.spec)
    return config, context, modules


def test_loads_selected_synthetic_states_and_exact_cachelink_base_without_updates(tmp_path, archived, monkeypatch):
    _, baselines = archived
    config, context, original = make_checkpoints(tmp_path, baselines)
    def forbidden(*args, **kwargs):
        raise AssertionError("An update object must never be constructed")
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    for name in runner.METHODS:
        loaded = runner.load_selected_method(name, config, context, baselines, torch, tmp_path)
        assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
        assert loaded.spec == original[name].spec
        assert set(loaded.state_dict()) == set(original[name].state_dict())
        assert all(torch.equal(value, original[name].state_dict()[key]) for key, value in loaded.state_dict().items())


@pytest.mark.parametrize("corruption", ["step", "missing_nonbase", "extra_base", "base_path"])
def test_checkpoint_mismatch_or_incomplete_cachelink_is_rejected(tmp_path, archived, corruption):
    _, baselines = archived
    config, context, _ = make_checkpoints(tmp_path, baselines)
    spec = config["methods"]["cachelink"]
    path = tmp_path / "cachelink.pt"
    payload = torch.load(path, weights_only=True)
    if corruption == "step":
        payload["step"] = 51
    elif corruption == "missing_nonbase":
        payload["state"].pop("stems_k.0.weight")
    elif corruption == "extra_base":
        payload["state"]["base.weights.0"] = torch.zeros(1)
    else:
        payload["base_checkpoint"] = "checkpoints/cfm/latest.pt"
    torch.save(payload, path)
    spec["checkpoint"] = runner.file_ref(path, tmp_path)
    with pytest.raises((ValueError, RuntimeError)):
        runner.load_selected_method("cachelink", config, context, baselines, torch, tmp_path)


class Limits:
    def __init__(self):
        self.checks = 0
    def check(self):
        self.checks += 1


def inference_model():
    result = torch.nn.Linear(1, 1).eval().requires_grad_(False)
    result.generation_config = SimpleNamespace(eos_token_id=list(runner.EOS))
    return result


def test_generation_passes_only_A_document_and_B_question_then_exact_native_gate():
    a, b = inference_model(), inference_model()
    calls = []
    class Mapper(torch.nn.Module):
        def forward(self, cache, source, target):
            assert source is a and target is b and cache == "source-cache"
            calls.append(("map",))
            return "mapped-cache"
    mapper = Mapper().eval().requires_grad_(False)
    def prefill(model, ids):
        calls.append(("prefill", "A" if model is a else "B", list(ids)))
        return "source-cache" if model is a else "native-cache"
    def generate(model, tokenizer, suffix, cache, cap):
        assert model is b and suffix == [31, 32] and cap == 64
        calls.append(("generate", cache, list(suffix)))
        return "answer", [77, 151645], None, {"synthetic": True}
    helpers = SimpleNamespace(prefill=prefill, generate=generate)
    rows = [dict(example_id="one", document_id="doc", prefix_ids=[11, 12], suffix_ids=[31, 32],
                 gold_ids=[9999], answers=["never pass this"])]
    limits = Limits()
    observed = []
    result = runner.generate_records(rows, mapper, a, b, None, helpers, limits,
                                     lambda record, timing: observed.append(record))
    assert result == observed == [dict(case_id="one", answer="answer", token_ids=[77, 151645])]
    assert calls == [("prefill", "A", [11, 12]), ("map",), ("generate", "mapped-cache", [31, 32])]
    calls.clear()
    config = dict(native_gate_case_ids=["one", "two"], native_b_generation={"path": "ref", "sha256": "x" * 64})
    rows.append(dict(rows[0], example_id="two"))
    reference = {"records": [dict(case_id=name, token_ids=[77, 151645]) for name in ("one", "two")]}
    assert runner.native_gate(config, rows, reference, b, None, helpers, limits)["accepted"]
    assert all(call[1] == "B" for call in calls if call[0] == "prefill")
    reference["records"][0]["token_ids"] = [78, 151645]
    with pytest.raises(ValueError, match="parity failed"):
        runner.native_gate(config, rows, reference, b, None, helpers, limits)


def test_real_tiny_cpu_qwen_archived_generation_and_identity_map_share_boundary(archived):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    models, baselines = archived
    cfg = Qwen3Config(vocab_size=41, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                      max_position_embeddings=128, use_sliding_window=False,
                      eos_token_id=40, attention_dropout=0.0)
    torch.manual_seed(8)
    model = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
    # Use the same runner stop-set contract; these out-of-vocab sentinels mean
    # the small synthetic generation reaches the cap deterministically.
    model.generation_config.eos_token_id = list(runner.EOS)
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: " ".join(map(str, ids)))
    with torch.inference_mode():
        prefix = models.prefill(model, [1, 4, 7])
        mapped = affine(baselines)(prefix, model, model)
        direct = runner.decode(models, model, tokenizer, [3, 2], prefix)
        transfer = runner.decode(models, model, tokenizer, [3, 2], mapped)
    assert direct[:2] == transfer[:2]
    assert len(direct[1]) == 64


@pytest.mark.parametrize("path", ["../outside", "/outside", "data/processed/handoff/repliqa.jsonl",
                                  "results/x/sealed/test.jsonl", "results/x/protected/payload.json"])
def test_forbidden_paths_rejected_before_hash(tmp_path, monkeypatch, path):
    monkeypatch.setattr(runner, "sha", lambda value: pytest.fail("Forbidden path was hashed"))
    with pytest.raises(ValueError):
        runner.checked_ref(dict(path=path, sha256="0" * 64), tmp_path)


def test_guard_denied_descendant_rejected_before_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "sha", lambda value: pytest.fail("Denied path was hashed"))
    with pytest.raises(ValueError, match="Sealed"):
        runner.checked_ref(dict(path="private/test.jsonl", sha256="0" * 64), tmp_path, ["private"])


@pytest.mark.parametrize("tokens", [[151645, 8], [4], [], [4] * 65, [False, 151645]])
def test_invalid_stop_or_cap_rejected(tokens):
    with pytest.raises(ValueError):
        runner.checked_records([dict(case_id="one", answer="x", token_ids=tokens)], ["one"])


def test_order_and_completion_manifest_are_strict(tmp_path):
    records = [dict(case_id="case%03d" % i, answer="x", token_ids=[7, 151645]) for i in range(135)]
    with pytest.raises(ValueError, match="ordered"):
        runner.checked_records(list(reversed(records)), [r["case_id"] for r in records])
    script = tmp_path / "scripts/run_legacy_same135_v2.py"
    script.parent.mkdir()
    script.write_text("synthetic")
    output = tmp_path / "raw.json"
    runner.write_json(output, dict(records=records))
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    config = dict(methods={"cfm": dict(step=0, checkpoint={"path": "cfm.pt", "sha256": "x" * 64})},
                  dev={"path": "dev.jsonl", "sha256": "a" * 64}, source_cases={"sha256": "b" * 64},
                  prompt_sha256="c" * 64, requirements_gate={"path": "req.json", "sha256": "d" * 64})
    proof = dict(models_and_buffers_unchanged=True, physical_files_and_code_unchanged=True)
    result = runner.generation_manifest(config, config_path, "cfm", records, output, proof, tmp_path)
    assert result["records"] == json.loads(output.read_text())["records"]
    assert result["input_identity"] == config["dev"] and result["ce_diagnostic"] is None
    assert result["checkpoint"] == config["methods"]["cfm"]["checkpoint"]
    assert result["frozen_verification"] == proof
    with pytest.raises(ValueError, match="Incomplete"):
        runner.generation_manifest(config, config_path, "cfm", records[:-1], output, proof, tmp_path)


def test_import_is_stdlib_only_without_model_dependencies():
    code = "import runpy,sys;runpy.run_path(sys.argv[1]);assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"
    subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts/run_legacy_same135_v2.py")], check=True)


def test_existing_attempt_is_never_touched(tmp_path):
    campaign = tmp_path / runner.CAMPAIGN
    attempt = campaign / "jobs/cfm/attempts/once"
    attempt.mkdir(parents=True)
    old = attempt / "generation-manifest.json"
    old.write_text("original evidence")
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    config = dict(campaign_root=str(runner.CAMPAIGN), limits=dict(max_wall_seconds=7200,
                  min_free_bytes=0, campaign_bytes=2 * runner.common.GIB))
    args = SimpleNamespace(method="cfm", attempt="once")
    with pytest.raises(FileExistsError):
        runner.execute(args, config, ([], {}, {}, {}), config_path, tmp_path)
    assert old.read_text() == "original evidence"
    assert not (attempt / "FAILED.json").exists()
    assert not (attempt / "UNACCEPTED-generation-manifest.json").exists()


def synthetic_inputs(tmp_path):
    rows = [dict(example_id="case%03d" % i, document_id="doc%02d" % (i % 32), family_id="doc%02d" % (i % 32),
                 context_sha256="context%02d" % (i % 32), context_text="source text %02d" % (i % 32),
                 question="question %d" % i, prefix_ids=[3, i % 32 + 10], suffix_ids=[4, i + 100],
                 gold_ids=[9999, 151645], answers=["GOLD MUST NOT ENTER GENERATION"],
                 split="validation", answerable=True) for i in range(135)]
    def put(relative, value):
        path = tmp_path / relative
        runner.write_json(path, value)
        return runner.file_ref(path, tmp_path)
    dev_path = tmp_path / runner.DEV / "data/dev.jsonl"
    dev_path.parent.mkdir(parents=True)
    dev_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dev = runner.file_ref(dev_path, tmp_path)
    guard = dict(allowed=dict(dev=dict(dev, examples=135, documents=32, bytes=dev_path.stat().st_size),
                             train={"path": "MUST-NOT-READ-TRAIN.jsonl", "sha256": "0" * 64}),
                 denied=dict(paths=[str(runner.DEV / "data/sealed")]))
    source = dict(schema_version=1, split="dev", cases=[dict(case_id=r["example_id"], document_id=r["document_id"],
                  source=r["context_text"], question=r["question"]) for r in rows])
    config = dict(dev=dev, guard=put(runner.DEV / "data/TRAINER-GUARD.json", guard),
                  source_cases=put(runner.DEV / "data/dev-source-only.json", source))
    requirements = dict(schema_version=1, source_sha256=config["source_cases"]["sha256"],
                        frozen_before_candidates=True, frozen_at="2026-11-29T00:00:00Z",
                        audit=dict(accepted=True, reviewer_id="synthetic"),
                        cases=[dict(case_id=r["example_id"], requirements=[dict(evidence_quotes=[r["context_text"]])]) for r in rows])
    config["requirements_gate"] = put("req.json", requirements)
    config["prompt"] = put(runner.DEV / "control/PROMPT.json", dict(generation_eos=list(runner.EOS), answer_token_cap=64,
                            enable_thinking=False, gold_eos=151643))
    config["prompt_sha256"] = config["prompt"]["sha256"]
    records = [dict(case_id=r["example_id"], answer="reference", token_ids=[7, 151645]) for r in rows]
    native = dict(schema_version=1, method="native_B", trial_id="native_B", max_new_tokens=64,
                  source_sha256=config["source_cases"]["sha256"], prompt_sha256=config["prompt_sha256"], records=records,
                  **{key: put(key + ".json", {}) for key in ("checkpoint", "generation_code", "input_identity")})
    native["output"] = put("output.json", dict(records=records))
    native["frozen_verification"] = put("frozen.json", dict(models_unchanged=True, model_files_unchanged=True,
                                           source_pins_unchanged=True, hooks_restored=True,
                                           physical_parameter_buffer_hashes=list(runner.common.FROZEN_MODEL_STATE_HASHES)))
    config["native_b_generation"] = put("native.json", native)
    config["native_gate_case_ids"] = ["case000", "case001"]
    return config, rows


def test_full_synthetic_dev_guard_reads_no_train_and_drops_all_gold(tmp_path):
    config, original = synthetic_inputs(tmp_path)
    rows, guard, reference = runner.read_inputs(config, tmp_path)
    assert len(rows) == len(reference["records"]) == 135
    assert [r["example_id"] for r in rows] == [r["example_id"] for r in original]
    assert all(set(r) == {"example_id", "document_id", "context_text", "question", "prefix_ids", "suffix_ids"} for r in rows)
    assert rows[0]["prefix_ids"] == original[0]["prefix_ids"] and rows[0]["suffix_ids"] == original[0]["suffix_ids"]
    assert not (tmp_path / guard["allowed"]["train"]["path"]).exists()
    config["dev"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="guard-authorized"):
        runner.read_inputs(config, tmp_path)


@pytest.mark.parametrize("failure_stage", ["success", "native_parity", "frozen_state"])
def test_publication_requires_gate_and_final_frozen_proof(tmp_path, monkeypatch, failure_stage):
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    source_code = tmp_path / "scripts/run_legacy_same135_v2.py"
    source_code.parent.mkdir()
    source_code.write_text("synthetic only")
    models = [inference_model(), inference_model()]
    class CPUMapper(torch.nn.Linear):
        def to(self, *args, **kwargs):
            return self
    mapper = CPUMapper(1, 1).eval().requires_grad_(False)
    model_iterator = iter(models)
    tokenizer = SimpleNamespace(get_vocab=lambda: {"x": 1}, chat_template="synthetic")
    helpers = SimpleNamespace(torch=torch, AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))
    config = dict(campaign_root=str(runner.CAMPAIGN), code_pins={"scripts/run_legacy_same135_v2.py": runner.sha(source_code)},
                  methods={"cfm": dict(step=0, kind="affine", spec={}, checkpoint={"path": "unused.pt", "sha256": "0" * 64})},
                  dev={"path": "unused-dev.jsonl", "sha256": "0" * 64}, source_cases={"sha256": "0" * 64},
                  prompt_sha256="0" * 64, requirements_gate={"path": "unused-req.json", "sha256": "0" * 64},
                  model_files={}, model_directories={"source": "source", "target": "target"},
                  limits=dict(max_wall_seconds=7200, min_free_bytes=0, campaign_bytes=2 * runner.common.GIB))
    rows = [dict(example_id="case%03d" % i, document_id="doc%02d" % (i % 32)) for i in range(135)]
    validated = rows, {}, {}, {}
    monkeypatch.setattr(runner, "validate_config", lambda *a, **k: validated)
    monkeypatch.setattr(runner, "load_archived_modules", lambda *a: (helpers, None))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(runner.legacy_bounded_loader, "load_frozen_model", lambda *a: next(model_iterator))
    monkeypatch.setattr(runner.common, "verify_initial_model_hashes", lambda c, m, t: [runner.common.state_hash(v, t) for v in m])
    monkeypatch.setattr(runner, "load_selected_method", lambda *a: mapper)
    generation_calls = []
    def gate(*args):
        if failure_stage == "native_parity":
            raise ValueError("Synthetic native parity mismatch")
        return dict(accepted=True, cases=[{}, {}])
    monkeypatch.setattr(runner, "native_gate", gate)
    def generate(rows, mapper, a, b, tok, models, limits, on_record):
        generation_calls.append(True)
        records = [dict(case_id=row["example_id"], answer="synthetic", token_ids=[7, 151645]) for row in rows]
        for record in records:
            on_record(record, {})
        if failure_stage == "frozen_state":
            with torch.no_grad():
                mapper.weight.add_(1)
        return records
    monkeypatch.setattr(runner, "generate_records", generate)
    args = SimpleNamespace(method="cfm", attempt="fresh")
    attempt = tmp_path / runner.CAMPAIGN / "jobs/cfm/attempts/fresh"
    if failure_stage == "success":
        result = runner.execute(args, config, validated, config_path, tmp_path)
        assert result["status"] == "generation_complete"
        manifest = json.loads((attempt / "generation-manifest.json").read_text())
        assert manifest["frozen_verification"]["models_and_buffers_unchanged"]
        assert len(manifest["records"]) == len((attempt / "answers.jsonl").read_text().splitlines()) == 135
    else:
        with pytest.raises(ValueError, match="parity|tensors changed"):
            runner.execute(args, config, validated, config_path, tmp_path)
        assert (attempt / "FAILED.json").exists()
        assert not any((attempt / name).exists() for name in ("generation-manifest.json", "raw-generation.json", "answers.jsonl"))
        assert bool(generation_calls) == (failure_stage == "frozen_state")
