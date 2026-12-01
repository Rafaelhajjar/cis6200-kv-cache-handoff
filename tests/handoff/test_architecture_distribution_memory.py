"""Mechanism tests using analytic controls and random tiny CPU Qwen3 only."""
from dataclasses import fields, replace
import io

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.architecture_distribution_memory import (
    DistributionState, GaussianMemory, build_bridge, gaussian_attention,
)
from cis6200_llm_research.handoff.models import continue_logits, freeze, kl, prefill


@pytest.fixture
def setup():
    torch.set_num_threads(1)
    torch.manual_seed(624004)
    def tiny(width, layers, heads, kv, dim):
        c = Qwen3Config(hidden_size=width, intermediate_size=32, num_hidden_layers=layers,
                        num_attention_heads=heads, num_key_value_heads=kv, head_dim=dim,
                        vocab_size=41, max_position_embeddings=128, attention_dropout=0.0)
        c._attn_implementation = "sdpa"
        return freeze(Qwen3ForCausalLM(c))
    a, b = tiny(16, 2, 4, 2, 4), tiny(24, 3, 6, 2, 4)
    settings = dict(components=3, exceptions=2, rank=2, width=16)
    bridge = build_bridge(a, b, settings)
    ids = [1, 3, 5, 7, 9, 11, 13]
    source = prefill(a, ids)
    return a, b, bridge, source, ids, settings


def dirac_memory(k, v):
    """Degenerate known-moment control; learned compiler itself is nondegenerate."""
    b, h, n, d = k.shape
    z = k.new_zeros(b, h, n, d)
    factor = k.new_zeros(b, h, n, d, 1)
    empty = k.new_empty(b, h, 0, d)
    return GaussianMemory(k.new_ones(b, h, n), k, v, z, factor, factor,
                          factor.transpose(-1, -2), empty, empty)


def test_mgf_matches_joint_gaussian_quadrature_with_native_and_exceptions():
    torch.set_num_threads(1)
    dtype = torch.float64
    # Full non-diagonal covariance, rank-one conditional V response, two components.
    mass = torch.tensor([[[6.0, 2.0]]], dtype=dtype)
    mk = torch.tensor([[[[-.4, .3], [.8, -.2]]]], dtype=dtype)
    mv = torch.tensor([[[[1., -1.], [-2., .4]]]], dtype=dtype)
    diag = torch.tensor([[[[.20, .35], [.40, .15]]]], dtype=dtype)
    u = torch.tensor([[[[[.3], [-.2]], [[.4], [.1]]]]], dtype=dtype)
    left = torch.tensor([[[[[.5], [-.3]], [[-.2], [.6]]]]], dtype=dtype)
    right = torch.tensor([[[[[.7, -.4]], [[.3, .8]]]]], dtype=dtype)
    ek = torch.tensor([[[[.2, .5]]]], dtype=dtype)
    ev = torch.tensor([[[[2., -.7]]]], dtype=dtype)
    mem = GaussianMemory(mass, mk, mv, diag, u, left, right, ek, ev)
    nk = torch.tensor([[[[-.3, .1], [.4, .6]]]], dtype=dtype)
    nv = torch.tensor([[[[.2, -.6], [-.5, .7]]]], dtype=dtype)
    q = torch.linspace(-.8, .8, 9, dtype=dtype).view(1, 1, -1, 1).expand(-1, -1, -1, 2)
    actual = gaussian_attention(q, mem, nk, nv)
    x, w = np.polynomial.hermite.hermgauss(24)
    grid = torch.tensor(np.stack(np.meshgrid(x, x), -1).reshape(-1, 2), dtype=dtype) * 2**.5
    weights = torch.tensor(np.outer(w, w).reshape(-1) / np.pi, dtype=dtype)
    numerator = torch.zeros(9, 2, dtype=dtype)
    denominator = torch.zeros(9, dtype=dtype)
    for j in range(2):
        sigma = torch.diag(diag[0, 0, j]) + u[0, 0, j] @ u[0, 0, j].T
        slope = left[0, 0, j] @ right[0, 0, j]
        keys = mk[0, 0, j] + grid @ torch.linalg.cholesky(sigma).T
        values = mv[0, 0, j] + (keys-mk[0, 0, j]) @ slope.T
        z = (q[0, 0] @ keys.T).exp() * weights * mass[0, 0, j]
        numerator += z @ values
        denominator += z.sum(-1)
        # The implied joint covariance [Sigma, Sigma A'; A Sigma, A Sigma A'+I] is PSD.
        joint = torch.cat((torch.cat((sigma, sigma @ slope.T), -1),
                           torch.cat((slope @ sigma, slope @ sigma @ slope.T + torch.eye(2)), -1)), 0)
        assert torch.linalg.eigvalsh(joint).min() > 0
    keys = torch.cat((ek, nk), -2)[0, 0]
    values = torch.cat((ev, nv), -2)[0, 0]
    z = (q[0, 0] @ keys.T).exp()
    expected = (numerator + z @ values) / (denominator + z.sum(-1))[:, None]
    torch.testing.assert_close(actual[0, 0], expected, atol=2e-13, rtol=2e-13)


def test_zero_query_preserves_count_mass_and_joint_native_competition():
    k = torch.zeros(1, 1, 2, 1, dtype=torch.float64)
    mem = dirac_memory(k, torch.tensor([[[[2.], [4.]]]], dtype=torch.float64))
    mem = replace(mem, mass=torch.tensor([[[7., 3.]]], dtype=torch.float64),
                  exception_key=k[:, :, :1], exception_value=torch.ones_like(k[:, :, :1])*10)
    q = torch.zeros(1, 2, 1, 1, dtype=torch.float64)  # GQA
    out = gaussian_attention(q, mem, k[:, :, :1], torch.ones_like(k[:, :, :1])*24)
    torch.testing.assert_close(out, torch.full_like(out, (7*2+3*4+10+24)/12))
    # Log scores far beyond exp overflow still jointly normalize.
    mem = replace(mem, key_mean=k+10000)
    out = gaussian_attention(q+1, mem, k[:, :, :1], torch.ones_like(k[:, :, :1])*24)
    torch.testing.assert_close(out, torch.full_like(out, 2.6), atol=1e-10, rtol=1e-10)


def test_dirac_materialized_native_decoder_control_and_incremental_gqa(setup):
    _, b, bridge, _, ids, _ = setup
    native = prefill(b, ids)
    layers = tuple(dirac_memory(k, v) for k, v in native)
    empty = native[0][0][:, :, :0]
    state = DistributionState(layers, len(ids), tuple((empty, empty) for _ in layers))
    suffix = [4, 6, 8, 10]
    expected = continue_logits(b, suffix, native).logits
    actual, final = bridge.continue_logits(b, suffix, state)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
    pieces = []
    incremental = state
    for token in suffix:
        logits, incremental = bridge.continue_logits(b, [token], incremental)
        pieces.append(logits)
    torch.testing.assert_close(torch.cat(pieces, 1), actual, atol=2e-7, rtol=2e-6)
    for (k, v), (ik, iv) in zip(final.native_tail, incremental.native_tail):
        torch.testing.assert_close(k, ik, atol=2e-7, rtol=2e-6)
        torch.testing.assert_close(v, iv, atol=2e-7, rtol=2e-6)
    assert state.native_length == 0 and native[0][0].shape[-2] == len(ids)
    assert not hasattr(b, "_distribution_memory_active")
    assert all("forward" not in layer.self_attn.__dict__ for layer in b.model.layers)


def test_compiled_distribution_is_bounded_positive_causal_and_immutable(setup):
    a, b, bridge, source, ids, _ = setup
    state = bridge.compile(source, a, b, ids)
    for m in state.layers:
        assert m.mass.shape == (1, 2, 3)
        assert (m.mass > 0).all() and (m.key_diag > 0).all()
        torch.testing.assert_close(m.mass.sum(-1)+m.exception_key.shape[-2], torch.full((1, 2), float(len(ids))))
        assert m.exception_key.shape[-2] == 2
        assert all(len(ids) not in getattr(m, f.name).shape for f in fields(m))
    before = [[getattr(m, f.name).clone() for f in fields(m)] for m in state.layers]
    full, final = bridge.continue_logits(b, [15, 16, 17, 18], state)
    changed, _ = bridge.continue_logits(b, [15, 16, 20, 21], state)
    torch.testing.assert_close(full[:, :2], changed[:, :2], atol=0, rtol=0)
    first_chunk, halfway = bridge.continue_logits(b, [15, 16], state)
    second_chunk, _ = bridge.continue_logits(b, [17, 18], halfway)
    torch.testing.assert_close(full, torch.cat((first_chunk, second_chunk), 1), atol=2e-7, rtol=2e-6)
    current, logits = state, []
    for token in [15, 16, 17, 18]:
        out, current = bridge.continue_logits(b, [token], current)
        logits.append(out)
    torch.testing.assert_close(full, torch.cat(logits, 1), atol=2e-7, rtol=2e-6)
    last, _ = bridge.continue_logits(b, [15, 16, 17, 18], state, last_only=True)
    torch.testing.assert_close(last, full[:, -1:], atol=2e-7, rtol=2e-6)
    assert final.native_length == 4 and state.native_length == 0
    for m, saved in zip(state.layers, before):
        for f, value in zip(fields(m), saved):
            torch.testing.assert_close(getattr(m, f.name), value, atol=0, rtol=0)
    diag = bridge.diagnostics(final)
    assert diag["logical_length"] == len(ids)+4
    assert diag["retained_source_cache_bytes"] == 0
    actual_bytes = sum(getattr(m, f.name).numel()*getattr(m, f.name).element_size() for m in state.layers for f in fields(m))
    actual_bytes += sum(t.numel()*t.element_size() for pair in final.native_tail for t in pair)
    assert diag["retained_state_bytes"] == actual_bytes
    assert diag["compiler_matmul_flops_estimate"] > 0


def test_gradients_optimizer_save_reload_and_frozen_models(setup):
    a, b, bridge, source, ids, settings = setup
    frozen = [p.detach().clone() for model in (a, b) for p in model.parameters()]
    assert not ({id(p) for p in bridge.parameters()} & {id(p) for model in (a, b) for p in model.parameters()})
    with torch.no_grad():
        teacher = continue_logits(b, [15, 16, 17], prefill(b, ids)).logits
    state = bridge.compile(source, a, b, ids)
    logits, _ = bridge.continue_logits(b, [15, 16, 17], state)
    loss = kl(teacher, logits)
    loss.backward()
    for name, p in bridge.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=1e-3)
    old = bridge.bulk_decoder[-1].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(old, bridge.bulk_decoder[-1].weight)
    payload = io.BytesIO()
    torch.save(dict(adapter=bridge.state_dict(), optimizer=optimizer.state_dict()), payload)
    payload.seek(0)
    loaded = torch.load(payload, weights_only=True)
    restored = build_bridge(a, b, settings)
    restored.load_state_dict(loaded["adapter"])
    opt = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    opt.load_state_dict(loaded["optimizer"])
    with torch.no_grad():
        actual, _ = restored.continue_logits(b, [15, 16], restored.compile(source, a, b, ids))
        expected, _ = bridge.continue_logits(b, [15, 16], bridge.compile(source, a, b, ids))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for p, old in zip([p for model in (a, b) for p in model.parameters()], frozen):
        assert p.grad is None and torch.equal(p, old)


def test_scoped_reader_restores_on_failure(setup, monkeypatch):
    a, b, bridge, source, ids, _ = setup
    state = bridge.compile(source, a, b, ids)
    def broken(*args, **kwargs):
        raise RuntimeError("deliberate failure")
    monkeypatch.setattr(b.model.layers[0].self_attn, "forward", broken)
    monkeypatch.setattr(b.model.layers[1].mlp, "forward", broken)
    with pytest.raises(RuntimeError, match="deliberate failure"):
        bridge.continue_logits(b, [15, 16], state)
    assert b.model.layers[0].self_attn.forward is broken
    assert all("forward" not in layer.self_attn.__dict__ for layer in b.model.layers[1:])
    assert not hasattr(b, "_distribution_memory_active")
    assert state.native_length == 0


def test_calibration_bounded_and_persisted_training_only(setup):
    a, b, bridge, source, ids, settings = setup
    frozen = [p.clone() for model in (a, b) for p in model.parameters()]
    info = bridge.calibrate(a, b, [dict(prefix_ids=ids, query_ids=[15], continuation_ids=[16])],
                            dict(steps=2, max_rows=1, max_prefix_tokens=5, queries=3))
    assert info["source_prefill_tokens"] == info["target_prefill_tokens"] == 10
    assert len(info["loss_history"]) == 2 and all(np.isfinite(info["loss_history"]))
    restored = build_bridge(a, b, settings)
    restored.load_state_dict(bridge.state_dict())
    assert int(restored.calibration_steps) == 2 and int(restored.calibration_prefix_tokens) == 10
    for p, old in zip([p for model in (a, b) for p in model.parameters()], frozen):
        assert p.grad is None and torch.equal(p, old)
    with pytest.raises(ValueError, match="bounded"):
        bridge.calibrate(a, b, [], dict(steps=1000))


def test_single_token_and_invalid_configuration(setup):
    a, b, bridge, _, _, settings = setup
    source = prefill(a, [1])
    state = bridge.compile(source, a, b, [1])
    assert state.layers[0].exception_key.shape[-2] == 0
    torch.testing.assert_close(state.layers[0].mass.sum(-1), torch.ones(1, 2))
    with pytest.raises(ValueError, match="rank"):
        build_bridge(a, b, {**settings, "rank": 9})
    with pytest.raises(ValueError, match="matching IDs"):
        bridge.compile(source, a, b, [1, 2])
    b.requires_grad_(True)
    with pytest.raises(ValueError, match="Freeze"):
        bridge.continue_logits(b, [2], state)


def test_compiler_matmul_accounting_matches_cpu_profiler(setup):
    a, b, bridge, source, ids, _ = setup
    with torch.no_grad(), torch.profiler.profile(with_flops=True) as prof:
        state = bridge.compile(source, a, b, ids)
    measured = sum(e.flops for e in prof.key_averages() if e.key in ("aten::mm", "aten::bmm", "aten::addmm"))
    assert measured == state.compiler_matmul_flops


def test_retained_bulk_independent_of_prefix_length_and_batch(setup):
    a, b, bridge, source, ids, _ = setup
    with torch.no_grad():
        small = bridge.compile(source, a, b, ids)
        longer_ids = ids * 3
        long_source = prefill(a, longer_ids)
        long = bridge.compile(long_source, a, b, longer_ids)
        batch_source = tuple((k.expand(2, -1, -1, -1), v.expand(2, -1, -1, -1)) for k, v in source)
        batch = bridge.compile(batch_source, a, b, ids)
        expected, _ = bridge.continue_logits(b, [15, 16], small)
        actual, _ = bridge.continue_logits(b, [15, 16], batch)
    assert bridge.diagnostics(small)["retained_state_bytes"] == bridge.diagnostics(long)["retained_state_bytes"]
    for m in long.layers:
        torch.testing.assert_close(m.mass.sum(-1)+m.exception_key.shape[-2], torch.full((1, 2), float(len(longer_ids))))
    torch.testing.assert_close(actual, expected.expand(2, -1, -1), atol=2e-7, rtol=2e-6)
