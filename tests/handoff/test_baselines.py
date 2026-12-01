import copy

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.baselines import (
    AffineMap, CacheLink, advance_query, affine_fit, constrained_readout_fit,
    content_cache, fit_map, query_readouts, select_layers,
)
from cis6200_llm_research.handoff.models import continue_logits, freeze, prefill, rope_phases


def tiny():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = Qwen3Config(hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                         vocab_size=48, max_position_embeddings=128)
    config._attn_implementation = 'eager'
    return freeze(Qwen3ForCausalLM(config))


@pytest.mark.parametrize('n,d', [(7, 12), (30, 5)])
def test_ridge_primal_and_dual_agree_with_augmented_least_squares(n, d):
    torch.manual_seed(12)
    x, y = torch.randn(2, n, d).double(), torch.randn(2, n, 4).double()
    penalty = 0.03
    w, b = affine_fit(x, y, penalty)
    augmented = torch.cat([x, torch.ones(2, n, 1)], -1)
    gram = augmented.transpose(1, 2) @ augmented
    regularizer = torch.eye(d + 1).double() * penalty
    regularizer[-1, -1] = 0
    expected = torch.linalg.solve(gram + regularizer, augmented.transpose(1, 2) @ y)
    torch.testing.assert_close(w, expected[:, :-1], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(b, expected[:, -1:], atol=1e-10, rtol=1e-10)


def test_layer_selection_and_fitting_recover_a_known_permutation():
    torch.manual_seed(123)
    source = tuple(tuple(torch.randn(2, 120, 4) for _ in range(2)) for _ in range(3))
    target = tuple(tuple(2 * x + 1 for x in source[j]) for j in (2, 0))
    supports, scores = select_layers(source, target, 1, penalty=1e-8)
    assert supports == [[2], [0]]
    module = AffineMap(2, 4, supports, 'headwise')
    report = fit_map(module, source, target, penalty=1e-8)
    assert max(r['mse'] for r in report) < 1e-12
    assert len(scores['component_r2']) == 2


def test_cachelink_starts_at_ridge_and_receives_residual_gradients():
    model = tiny()
    base = AffineMap(2, 4, [[0], [1]], 'dense')
    for p in base.parameters():
        p.data.normal_(std=0.1)
    residual = CacheLink(base, 5, 7)
    with torch.no_grad():
        cache = prefill(model, [1, 2, 3, 4])
        expected = base(cache, model, model)
    actual = residual(cache, model, model)
    for pair, reference in zip(actual, expected):
        for x, y in zip(pair, reference):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
    sum(x.square().mean() for pair in actual for x in pair).backward()
    assert sum(float(p.grad.abs().sum()) for p in residual.heads_k.parameters()) > 0
    assert all(p.grad is None for p in residual.base.parameters())


def test_manual_query_attention_and_layer_propagation_match_qwen():
    model = tiny()
    prefix, suffix = [1, 2, 3, 4, 5], [8, 9, 10]
    with torch.no_grad():
        cache = prefill(model, prefix)
        expected = continue_logits(model, suffix, cache).logits
        hidden = model.model.embed_tokens(torch.tensor([suffix]))
        phases = tuple(p[..., len(prefix):, :] for p in rope_phases(model, len(prefix) + len(suffix)))
        for i, layer in enumerate(model.model.layers):
            out, native, weights = query_readouts(layer, hidden, cache[i], cache[i], phases, len(prefix))
            torch.testing.assert_close(out, native, atol=0, rtol=0)
            hidden = advance_query(layer, hidden, out)
        actual = model.lm_head(model.model.norm(hidden))
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_readout_energy_constraint_and_linear_response():
    torch.manual_seed(5)
    x = torch.randn(2, 100, 5).double()
    y = torch.randn(2, 100, 4).double()
    gram, cross = x.transpose(1, 2) @ x, x.transpose(1, 2) @ y
    metric = torch.eye(5).double().repeat(2, 1, 1)
    budget = torch.tensor([0.001, 100.0]).double()
    delta, report = constrained_readout_fit(gram, cross, metric, budget)
    assert report[0]['mu'] > 0 and report[1]['mu'] == 0
    assert report[0]['update_energy'] <= float(budget[0]) * (1 + 1e-10)
    # Equation 3 includes the history-mass intercept, not an unconditional bias.
    attention = torch.rand(2, 3, 100).double() / 200
    base = torch.randn(2, 5, 4).double()
    before = attention @ (x @ base)
    after = attention @ (x @ (base + delta))
    torch.testing.assert_close(after - before, (attention @ x) @ delta, atol=1e-12, rtol=1e-12)
