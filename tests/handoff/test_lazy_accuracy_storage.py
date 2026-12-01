"""Lossless optimizer/weight separation and tamper boundaries, tiny CPU only."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

spec = importlib.util.spec_from_file_location("accuracy_storage", Path(__file__).resolve().parents[2] / "scripts/run_lazy_accuracy.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def saved_pair(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    x = torch.tensor([[1., 2.]])
    optimizer.zero_grad()
    model(x).square().sum().backward()
    optimizer.step()
    identity = {"trial": "tiny"}
    trial = tmp_path / "trial"
    weights = trial / "checkpoints" / "step-000360.pt"
    weights.parent.mkdir(parents=True)
    torch.save(dict(identity=identity, step=360, state=model.state_dict()), weights)
    saved = dict(identity=identity, step=360, optimizer=optimizer.state_dict(), rng_cpu=torch.get_rng_state(),
                 state_checkpoint=dict(path=str(weights.relative_to(tmp_path)), sha256=runner.sha(weights)))
    return model, optimizer, x, trial, weights, saved


def test_compact_resume_preserves_exact_next_adam_update(tmp_path):
    model, optimizer, x, trial, weights, saved = saved_pair(tmp_path)
    snapshot = trial / "latest.pt"
    torch.save(saved, snapshot)
    loaded = torch.load(snapshot, weights_only=True)
    assert "state" not in loaded
    resumed = torch.nn.Linear(2, 1)
    resumed.load_state_dict(runner.load_snapshot_state(loaded, trial, torch, tmp_path))
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=.001)
    resumed_optimizer.load_state_dict(loaded["optimizer"])
    torch.set_rng_state(loaded["rng_cpu"])
    for m, opt in [(model, optimizer), (resumed, resumed_optimizer)]:
        opt.zero_grad()
        m(x).square().sum().backward()
        opt.step()
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), resumed.parameters()))


@pytest.mark.parametrize("mutation", ["bytes", "outside", "step", "identity", "both"])
def test_referenced_state_rejects_tampering(tmp_path, mutation):
    _, _, _, trial, weights, saved = saved_pair(tmp_path)
    if mutation == "bytes":
        weights.write_bytes(weights.read_bytes() + b"changed")
    elif mutation == "outside":
        saved["state_checkpoint"]["path"] = "elsewhere/step-000360.pt"
    elif mutation == "step":
        saved["step"] = 720
    elif mutation == "identity":
        saved["identity"] = {"trial": "other"}
    else:
        saved["state"] = {}
    with pytest.raises(ValueError):
        runner.load_snapshot_state(saved, trial, torch, tmp_path)


def test_interruption_snapshot_remains_self_contained():
    state = {"weight": torch.tensor([1., 2.])}
    assert runner.load_snapshot_state({"state": state}, None, torch) is state
    with pytest.raises(ValueError, match="Forensic"):
        runner.load_snapshot_state({"state": state, "resumable": False}, None, torch)


def test_materialized_snapshot_produces_resolvable_shared_reference(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import run_materialized_accuracy as materialized
    model, optimizer, _, trial, weights, saved = saved_pair(tmp_path)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    compact = materialized.snapshot(model, optimizer, saved["identity"], 360, torch,
                                    weight_checkpoint=weights, root=tmp_path)
    assert "state" not in compact and compact["state_checkpoint"] == saved["state_checkpoint"]
    resolved = runner.load_snapshot_state(compact, trial, torch, tmp_path)
    assert all(torch.equal(resolved[k], v) for k, v in model.state_dict().items())
