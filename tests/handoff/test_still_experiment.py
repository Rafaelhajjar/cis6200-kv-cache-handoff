"""Runner checks in temporary directories, using tiny random CPU models only."""
import json
import signal
import sys

import pytest
import torch
import yaml
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.common import digest
from cis6200_llm_research.handoff.models import freeze
from cis6200_llm_research.handoff import still_experiment as runner


def settings():
    return dict(seed=7, device="cpu", dtype="float32", attention="eager", fidelity="tiny CPU fixture",
                source=dict(id="tiny-a", revision="a" * 40), target=dict(id="tiny-b", revision="b" * 40),
                still=dict(width=16, blocks=2, slots=2, heads=4, ff_multiplier=2,
                           output_hidden=16, token_chunk=2, checkpoint_chunks=True),
                data=dict(training_manifest="training.json", evaluation_manifest="evaluation.jsonl"),
                training=dict(steps=2, cache_warmup_steps=1, checkpoint_every=1, learning_rate=0.001),
                generation=dict(max_new_tokens=2),
                evaluation=dict(timing_repetitions=1, bootstrap_samples=20, min_context_benefit=0.05))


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


def test_validate_only_loads_no_models_and_writes_no_campaign(tmp_path, monkeypatch, capsys):
    cfg = settings()
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "training.json").write_text(json.dumps(training_rows()))
    (tmp_path / "evaluation.jsonl").write_text(json.dumps(evaluation_row()) + "\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["still", "--config", "config.yaml", "--validate-only"])
    def forbidden(*args, **kwargs):
        raise AssertionError("Read-only validation must never load models")
    monkeypatch.setattr(runner, "load_pair", forbidden)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    runner.main()
    result = json.loads(capsys.readouterr().out)
    assert result["models_loaded"] is False and result["experiment_started"] is False
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_preflight_rejects_holdout_and_document_leakage(tmp_path, monkeypatch):
    cfg, training, row = settings(), training_rows(), evaluation_row()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "training.json").write_text(json.dumps(training))
    row["split"] = "test"
    (tmp_path / "evaluation.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="development"):
        runner.validate_inputs(cfg)
    row.update(split="dev", document_id="fit")
    (tmp_path / "evaluation.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="leakage"):
        runner.validate_inputs(cfg)


def test_tiny_runner_warmup_kl_checkpoint_resume_and_evaluation(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    def tiny(width):
        config = Qwen3Config(hidden_size=width, intermediate_size=24, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                            vocab_size=32, max_position_embeddings=64, eos_token_id=31)
        config._attn_implementation = "eager"
        return freeze(Qwen3ForCausalLM(config))
    a, b = tiny(16), tiny(24)
    before = [p.clone() for model in (a, b) for p in model.parameters()]
    cfg, identity = settings(), dict(tiny_fixture=True)
    runner.train(tmp_path, cfg, identity, training_rows(), a, b)
    folder = tmp_path / "checkpoints/still_memory"
    checkpoint = torch.load(folder / "latest.pt", weights_only=True)
    assert checkpoint["step"] == 2
    assert [row["phase"] for row in checkpoint["history"]] == ["cache_nmse", "continuation_kl"]
    assert checkpoint["optimizer"]
    # Re-entering a completed budget restores it without another update.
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
    # A normal stop preserves the completed condition, and resumption skips it.
    stop = runner.StopRequest()
    original_event = runner.event
    def stop_after_prediction(campaign, message, **values):
        original_event(campaign, message, **values)
        if message == "Prediction saved":
            stop.request(signal.SIGTERM)
    monkeypatch.setattr(runner, "event", stop_after_prediction)
    with pytest.raises(runner.RunStopped):
        runner.evaluate(tmp_path, cfg, identity, [evaluation_row()], a, b, Tokenizer(), stop)
    partial = {p.name: p.read_bytes() for p in (tmp_path / "predictions").glob("*.json")}
    assert len(partial) == 1
    monkeypatch.setattr(runner, "event", original_event)
    runner.evaluate(tmp_path, cfg, identity, [evaluation_row()], a, b, Tokenizer())
    assert all((tmp_path / "predictions" / name).read_bytes() == content for name, content in partial.items())
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "complete" and summary["examples"] == 1
    predictions = sorted((tmp_path / "predictions").glob("*.json"))
    assert len(predictions) == 4
    contents = {path.name: path.read_bytes() for path in predictions}
    runner.evaluate(tmp_path, cfg, identity, [evaluation_row()], a, b, Tokenizer())
    assert contents == {path.name: path.read_bytes() for path in predictions}
    for old, parameter in zip(before, [p for model in (a, b) for p in model.parameters()]):
        assert parameter.grad is None and torch.equal(old, parameter)


@pytest.mark.parametrize("when", ["between_checkpoints", "during_validation"])
def test_graceful_stop_saves_fresh_state_and_resumes_exactly(tmp_path, monkeypatch, when):
    torch.set_num_threads(1)
    torch.manual_seed(41)
    def tiny():
        config = Qwen3Config(hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                            vocab_size=32, max_position_embeddings=64)
        config._attn_implementation = "eager"
        return freeze(Qwen3ForCausalLM(config))
    a, b = tiny(), tiny()
    cfg, identity = settings(), {"test": "safe stop"}
    cfg["training"].update(steps=4, checkpoint_every=50 if when == "between_checkpoints" else 1)
    uninterrupted, interrupted = tmp_path / "whole", tmp_path / "resumed"
    uninterrupted.mkdir()
    interrupted.mkdir()
    torch.manual_seed(99)
    runner.train(uninterrupted, cfg, identity, training_rows(), a, b)
    expected = torch.load(uninterrupted / "checkpoints/still_memory/latest.pt", weights_only=True)
    stop = runner.StopRequest()
    original_event, original_objective = runner.event, runner.objective
    completed_steps = []
    def request_stop(campaign, message, **values):
        original_event(campaign, message, **values)
        if message == "Training update":
            completed_steps.append(values["step"])
            if when == "between_checkpoints" and values["step"] == 3:
                stop.request(signal.SIGTERM)
    def stop_in_validation(bridge, row, source, target, **kwargs):
        result = original_objective(bridge, row, source, target, **kwargs)
        if when == "during_validation" and row["example_id"] == "validation" and completed_steps:
            stop.request(signal.SIGINT)
        return result
    monkeypatch.setattr(runner, "event", request_stop)
    monkeypatch.setattr(runner, "objective", stop_in_validation)
    torch.manual_seed(99)
    with pytest.raises(runner.RunStopped):
        runner.train(interrupted, cfg, identity, training_rows(), a, b, stop)
    path = interrupted / "checkpoints/still_memory/latest.pt"
    stopped = torch.load(path, weights_only=True)
    assert stopped["step"] == (3 if when == "between_checkpoints" else 1)
    assert stopped["optimizer"] and stopped["rng_cpu"] is not None
    assert len(stopped["history"]) == stopped["step"]
    assert json.loads((interrupted / "stopped.json").read_text())["resume_ready"] is True
    assert not (interrupted / "checkpoints/still_memory/complete.json").exists()
    monkeypatch.setattr(runner, "event", original_event)
    monkeypatch.setattr(runner, "objective", original_objective)
    runner.train(interrupted, cfg, identity, training_rows(), a, b)
    actual = torch.load(path, weights_only=True)
    assert actual["step"] == expected["step"] == 4
    for key in expected["state"]:
        torch.testing.assert_close(actual["state"][key], expected["state"][key], atol=0, rtol=0)
    for key, reference in expected["optimizer"]["state"].items():
        for field, value in reference.items():
            torch.testing.assert_close(actual["optimizer"]["state"][key][field], value, atol=0, rtol=0)
    assert [r["loss"] for r in actual["history"]] == [r["loss"] for r in expected["history"]]
    torch.testing.assert_close(actual["rng_cpu"], expected["rng_cpu"], atol=0, rtol=0)


def test_stop_handlers_defer_interrupt_and_restore_prior_handlers():
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    stop = runner.StopRequest()
    with stop.handlers():
        # Call the installed handler directly: no signals are sent to a process.
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        assert stop.requested
        with pytest.raises(runner.RunStopped, match="SIGINT"):
            stop.check()
    assert {s: signal.getsignal(s) for s in previous} == previous
