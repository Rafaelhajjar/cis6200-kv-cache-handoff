"""Tiny CPU-only proofs for the new dense gold-QA training representation."""
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from autoresearch_dense_reader import (
    DenseQABridge, dense_affine_attention, materialize_dense_layer, gold_qa_objective,
)
from run_no_distillation_comparison import PostRopeMap
from cis6200_llm_research.handoff.models import freeze, prefill, continue_logits


def materialized_attention(args, qp, pp, np, scale):
    q, sk, sv, kw, kb, vw, vb, nk, nv = args
    k, v = materialize_dense_layer(sk, sv, kw, kb, vw, vb, nk.shape[1], q.shape[-1])
    k, v = torch.cat((k, nk), -2), torch.cat((v, nv), -2)
    groups = q.shape[1] // k.shape[1]
    k, v = (x.repeat_interleave(groups, 1) for x in (k, v))
    positions = torch.cat((pp, np))
    if qp.ndim == 1:
        qp = qp[None].expand(q.shape[0], -1)
    allowed = positions[None, None, :] <= qp[:, :, None]
    logits = torch.einsum('bhtd,bhnd->bhtn', q * scale, k)
    weights = logits.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
    return weights @ v


@pytest.mark.parametrize('batch', [1, 2])
@pytest.mark.parametrize('native_length', [0, 3])
def test_factorization_matches_materialized_outputs_and_every_input_gradient(batch, native_length):
    torch.manual_seed(620028)
    hs, h, g, ds, dt, n, t = 3, 2, 2, 4, 5, 7, 3
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    q = rand(batch, h*g, t, dt)
    sk, sv = rand(batch, hs, n, ds), rand(batch, hs, n, ds)
    kw, vw = rand(1, hs*ds, h*dt), rand(1, hs*ds, h*dt)
    kb, vb = rand(1, 1, h*dt), rand(1, 1, h*dt)
    nk, nv = rand(batch, h, native_length, dt), rand(batch, h, native_length, dt)
    args = (q, sk, sv, kw, kb, vw, vb, nk, nv)
    qp = torch.tensor([[2, 9, 14]]).expand(batch, -1)
    pp, np = torch.arange(n)*2, torch.arange(native_length)+12
    actual = dense_affine_attention(*args, query_positions=qp, prefix_positions=pp,
                                    native_positions=np, scaling=.37)
    expected = materialized_attention(args, qp, pp, np, .37)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    probe = torch.randn_like(actual)
    # Empty native tensors still participate in the expression with zero grads.
    ga = torch.autograd.grad((actual * probe).sum(), args, retain_graph=True)
    ge = torch.autograd.grad((expected * probe).sum(), args)
    for a, e in zip(ga, ge):
        torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-10)


def tiny_pair_and_bridge(checkpoint_reader=True):
    torch.manual_seed(28)
    cfg = Qwen3Config(vocab_size=43, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    cfg._attn_implementation = 'sdpa'
    a, b = [freeze(Qwen3ForCausalLM(cfg)) for _ in range(2)]
    mapper = PostRopeMap(2, 8, [[0], [1]], 'dense')
    with torch.no_grad():
        for w, bias in zip(mapper.weights, mapper.biases):
            w.copy_(torch.eye(16)[None] + torch.randn_like(w)*.015)
            bias.normal_(std=.01)
    bridge = DenseQABridge(mapper, cfg, cfg, checkpoint_reader=checkpoint_reader)
    with torch.no_grad():
        source = prefill(a, [1, 2, 3, 4, 5])
    return a, b, bridge, source


@pytest.mark.parametrize('checkpoint_reader', [False, True])
def test_tiny_qwen_gold_eos_loss_and_all_map_gradients_match_materialized(checkpoint_reader):
    a, b, bridge, source = tiny_pair_and_bridge(checkpoint_reader)
    bridge.train()
    row = dict(prefix_ids=[1, 2, 3, 4, 5], suffix_ids=[6, 7, 8], gold_ids=[9, 10, 2])
    state = bridge.compile(source, a, b, row['prefix_ids'])
    for actual, original in zip(state.source_cache, source):
        for x, y in zip(actual, original):
            assert x.data_ptr() == y.data_ptr() and not x.requires_grad
    materialized = bridge.mapper(source)
    for actual, expected in zip(bridge.materialize(state), materialized):
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-6)
    loss, logits = gold_qa_objective(bridge, a, b, row, source)
    expected = continue_logits(b, row['suffix_ids'] + row['gold_ids'][:-1], materialized).logits
    selected = expected[:, len(row['suffix_ids'])-1:]
    expected_loss = F.cross_entropy(selected.reshape(-1, 43), torch.tensor(row['gold_ids']))
    torch.testing.assert_close(logits, selected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(loss, expected_loss, rtol=2e-6, atol=2e-6)
    actual_grad = torch.autograd.grad(loss, tuple(bridge.parameters()))
    expected_grad = torch.autograd.grad(expected_loss, tuple(bridge.parameters()))
    for x, y in zip(actual_grad, expected_grad):
        assert torch.isfinite(x).all() and x.abs().sum() > 0
        torch.testing.assert_close(x, y, rtol=3e-4, atol=3e-6)
    assert all(p.grad is None for model in (a, b) for p in model.parameters())
    # The scoped forward and its checkpoint closure must remain safe after return.
    assert all('forward' not in layer.self_attn.__dict__ for layer in b.model.layers)


def test_incremental_native_tail_matches_full_suffix_and_materialized_b():
    a, b, bridge, source = tiny_pair_and_bridge()
    bridge.eval()
    with torch.no_grad():
        state = bridge.compile(source, a, b, [1, 2, 3, 4, 5])
        full, _ = bridge.continue_logits(b, [6, 7, 8, 9], state)
        first, carried = bridge.continue_logits(b, [6, 7], state)
        rest, carried = bridge.continue_logits(b, [8, 9], carried)
        expected = continue_logits(b, [6, 7, 8, 9], bridge.materialize(state)).logits
        torch.testing.assert_close(torch.cat((first, rest), 1), full, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(full, expected, rtol=2e-5, atol=2e-6)
        assert carried.tail_length == 4
        assert all(k.shape[-2] == 4 for k, _ in carried.native_tail)
        appended = continue_logits(b, [10], bridge.materialize(carried)).logits
        actual, _ = bridge.continue_logits(b, [10], carried, last_only=True)
        torch.testing.assert_close(actual, appended, rtol=2e-5, atol=2e-6)
        diag = bridge.diagnostics(carried)
        assert diag['translated_prefix_bytes_retained'] == 0
        assert diag['native_tail_bytes'] > 0
        assert diag['hypothetical_materialized_prefix_bytes'] == 2*2*2*5*8*4


def test_rejects_unfrozen_models_and_invisible_queries():
    a, b, bridge, source = tiny_pair_and_bridge()
    b.train()
    with pytest.raises(ValueError, match='Freeze'):
        bridge.compile(source, a, b, [1, 2, 3, 4, 5])
    b.eval()
    state = bridge.compile(source, a, b, [1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match='Prefix IDs'):
        bridge.compile(source, a, b, [1, 2])
    args = (torch.ones(1, 2, 1, 8), *source[0], bridge.mapper.weights[0],
            bridge.mapper.biases[0], bridge.mapper.weights[1], bridge.mapper.biases[1],
            *state.native_tail[0])
    with pytest.raises(ValueError, match='visible'):
        dense_affine_attention(*args, query_positions=torch.tensor([-1]))
