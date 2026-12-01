"""Shared campaign checks use temporary files and tiny CPU models only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.common import digest
from cis6200_llm_research.handoff.models import freeze, continue_logits, unpack
from cis6200_llm_research.handoff import architecture_experiment as runner


def settings():
    return dict(seed=7, device="cpu", dtype="float32", attention="eager", fidelity="tiny CPU harness fixture",
                source=dict(id="tiny-a", revision="a" * 40), target=dict(id="tiny-b", revision="b" * 40),
                architecture=dict(name="error_transport", settings={}), calibration=dict(max_examples=1),
                data=dict(training_manifest="training.json", evaluation_manifest="evaluation.jsonl"),
                training=dict(steps=2, checkpoint_every=1, learning_rate=0.001),
                generation=dict(max_new_tokens=2),
                evaluation=dict(timing_repetitions=2, bootstrap_samples=20, min_context_benefit=0.05))


def training_rows():
    def row(split, ids):
        return dict(example_id=split, document_id=split, prefix_ids=ids,
                    query_ids=[7, 8], continuation_ids=[9, 10])
    return dict(fit=[row("fit", [1, 2, 3])], validation=[row("validation", [3, 4, 5])],
                fit_documents=["fit"], validation_documents=["validation"])


def evaluation_row():
    return dict(example_id="evaluation", document_id="evaluation", context_text="tiny fixture",
                context_sha256=digest("tiny fixture"), split="dev", answerable=True,
                tokenizer_revision="b" * 40, question="tiny question", prefix_ids=[1, 2, 3],
                suffix_ids=[4, 5], answers=["6"], source_name="tiny", length_variant=3)


class FixtureBridge(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.tensor(0.01))
        self.register_buffer("calibrated", torch.tensor(False))

    def calibrate(self, a, b, fit, settings):
        self.calibrated.fill_(True)
        return dict(fit_documents=len(fit))

    def compile(self, source, a, b, ids):
        return tuple((k + self.shift, v + self.shift) for k, v in source)

    def continue_logits(self, model, ids, state, last_only=False):
        output = continue_logits(model, ids, state, last_only=last_only)
        return output.logits, unpack(output.past_key_values)

    def diagnostics(self, state):
        return dict(prefix_tokens=state[0][0].shape[-2], fixture=True)


def tiny_pair():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    def tiny(width):
        cfg = Qwen3Config(hidden_size=width, intermediate_size=24, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                          vocab_size=32, max_position_embeddings=64, eos_token_id=31)
        cfg._attn_implementation = "eager"
        return freeze(Qwen3ForCausalLM(cfg))
    return tiny(16), tiny(24)


def fixture_implementation(monkeypatch):
    monkeypatch.setattr(runner, "implementation", lambda cfg: SimpleNamespace(
        build_bridge=lambda a, b, settings: FixtureBridge()))


def test_validation_is_read_only_and_rejects_leakage(tmp_path, monkeypatch, capsys):
    cfg = settings()
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "training.json").write_text(json.dumps(training_rows()))
    (tmp_path / "evaluation.jsonl").write_text(json.dumps(evaluation_row()) + "\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["architecture", "--config", "config.yaml", "--campaign",
                                    "results/comparisons/fixture", "--validate-only"])
    def forbidden(*args, **kwargs):
        raise AssertionError("Validation must not load models")
    monkeypatch.setattr(runner, "load_pair", forbidden)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    runner.main()
    result = json.loads(capsys.readouterr().out)
    assert result["models_loaded"] is False and result["experiment_started"] is False
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    row = evaluation_row()
    row["document_id"] = "fit"
    (tmp_path / "evaluation.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="leakage"):
        runner.validate_inputs(cfg)


def test_complete_campaign_resumes_without_extra_updates_and_preserves_models(tmp_path, monkeypatch):
    fixture_implementation(monkeypatch)
    a, b = tiny_pair()
    before = [p.clone() for model in (a, b) for p in model.parameters()]
    cfg, identity = settings(), dict(tiny_fixture=True)
    runner.train(tmp_path, cfg, identity, training_rows(), a, b)
    folder = tmp_path / "checkpoints/error_transport"
    checkpoint = torch.load(folder / "latest.pt", weights_only=True)
    assert checkpoint["step"] == 2 and bool(checkpoint["state"]["calibrated"])
    assert len(checkpoint["history"]) == 2 and checkpoint["optimizer"]
    runner.train(tmp_path, cfg, identity, training_rows(), a, b)
    restored = torch.load(folder / "latest.pt", weights_only=True)
    for key, value in checkpoint["state"].items():
        torch.testing.assert_close(value, restored["state"][key], atol=0, rtol=0)
    from cis6200_llm_research.handoff import data
    monkeypatch.setattr(data, "prompt", lambda tokenizer, context, question: (
        [1, 2, 3] if context is not None else [], [4, 5]))
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return " ".join(map(str, ids))
    runner.evaluate(tmp_path, cfg, identity, [evaluation_row()], a, b, Tokenizer())
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "complete" and summary["examples"] == 1
    assert summary["quality"]["tiny/3"]["costs"]["error_transport"]["complete_matmul_estimate_available"] is False
    files = sorted((tmp_path / "predictions").glob("*.json"))
    assert len(files) == 4
    contents = {p.name: p.read_bytes() for p in files}
    runner.evaluate(tmp_path, cfg, identity, [evaluation_row()], a, b, Tokenizer())
    assert contents == {p.name: p.read_bytes() for p in files}
    for old, parameter in zip(before, [p for model in (a, b) for p in model.parameters()]):
        assert parameter.grad is None and torch.equal(old, parameter)


def test_checkpoint_identity_mismatch_is_rejected(tmp_path, monkeypatch):
    fixture_implementation(monkeypatch)
    a, b = tiny_pair()
    runner.train(tmp_path, settings(), dict(version=1), training_rows(), a, b)
    with pytest.raises(ValueError, match="another"):
        runner.read_checkpoint(tmp_path / "checkpoints/error_transport/latest.pt", settings(), dict(version=2), a, b)


def test_storage_accounting_counts_aliases_once():
    x = torch.zeros(8)
    assert runner.retained_tensor_bytes(dict(first=x, view=x[:2], duplicate=x)) == x.untyped_storage().nbytes()
    assert runner.retained_tensor_bytes(None) == 0


def test_registering_frozen_model_as_adapter_is_rejected(monkeypatch):
    a, b = tiny_pair()
    class BadBridge(FixtureBridge):
        def __init__(self):
            super().__init__()
            self.model = b
    monkeypatch.setattr(runner, "implementation", lambda cfg: SimpleNamespace(
        build_bridge=lambda a, b, settings: BadBridge()))
    with pytest.raises(ValueError, match="registered"):
        runner.build(settings(), a, b)


@pytest.mark.parametrize("name", runner.ARCHITECTURES)
def test_actual_architecture_uses_shared_training_reload_and_evaluation(name, tmp_path, monkeypatch):
    """Exercise every real module through the shared campaign interface."""
    torch.set_num_threads(1)
    torch.manual_seed(17)
    def tiny(width):
        cfg = Qwen3Config(hidden_size=width, intermediate_size=32, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                          vocab_size=32, max_position_embeddings=64, eos_token_id=31)
        cfg._attn_implementation = "eager"
        return freeze(Qwen3ForCausalLM(cfg))
    a, b = tiny(16), tiny(24)
    cfg = settings()
    variants = dict(
        error_transport=dict(width=8, rank=4, spatial_rank=2, checkpoint_layers=True),
        boundary_reentry=dict(boundary_rank=4, regions=[
            dict(start_layer=1, stop_layer=2, start_token=1, stop_token=3),
            dict(start_layer=3, stop_layer=4, start_token=1, stop_token=3)]),
        routed_lazy=dict(experts_per_head=2),
        distribution_memory=dict(components=2, exceptions=1, rank=2, width=8))
    cfg["architecture"] = dict(name=name, settings=variants[name])
    cfg["calibration"] = dict(max_rows=1, max_prefix_tokens=3, max_samples=6,
                              probes_per_layer=2, steps=1, queries=2)
    identity = dict(tiny_fixture=name)
    runner.train(tmp_path, cfg, identity, training_rows(), a, b)
    runner.train(tmp_path, cfg, identity, training_rows(), a, b)
    checkpoint = torch.load(tmp_path / "checkpoints" / name / "latest.pt", weights_only=True)
    assert checkpoint["step"] == 2 and len(checkpoint["history"]) == 2
    from cis6200_llm_research.handoff import data
    monkeypatch.setattr(data, "prompt", lambda tokenizer, context, question: (
        [1, 2, 3] if context is not None else [], [4, 5]))
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return " ".join(map(str, ids))
    runner.evaluate(tmp_path, cfg, identity, [evaluation_row()], a, b, Tokenizer())
    assert json.loads((tmp_path / "summary.json").read_text())["status"] == "complete"
    assert len(list((tmp_path / "predictions").glob("*.json"))) == 4
    assert all(p.grad is None and not p.requires_grad for model in (a, b) for p in model.parameters())
