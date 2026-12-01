"""Mechanism tests: float64 algebra and random tiny CPU Qwen3; no downloads."""
import io
import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.architecture_routed_lazy import (
    RoutedLazyBridge, build_bridge, lazy_affine_attention,
)
from cis6200_llm_research.handoff.models import continue_logits, freeze, kl, prefill, unpack


def materialize(source_k, source_v, routes, source_heads, km, kb, vm, vb):
    """Test-only oracle. Deployment has no such operation."""
    keys, values = [], []
    for b in range(source_k.shape[0]):
        bk, bv = [], []
        for h in range(routes.shape[1]):
            hk, hv = [], []
            for i in range(routes.shape[2]):
                e = int(routes[b, h, i])
                s = int(source_heads[h, e])
                hk.append(source_k[b, s, i] @ km[h, e] + kb[h, e])
                hv.append(source_v[b, s, i] @ vm[h, e] + vb[h, e])
            bk.append(torch.stack(hk))
            bv.append(torch.stack(hv))
        keys.append(torch.stack(bk))
        values.append(torch.stack(bv))
    return torch.stack(keys), torch.stack(values)


def materialized_state(bridge, state):
    result = []
    for l in range(bridge.target_layers):
        sk, sv = state.source_cache[int(bridge.source_layer_ids[l])]
        k, v = materialize(sk, sv, state.routes[l], bridge.expert_source_heads[l],
                           bridge.key_maps[l], bridge.key_bias[l], bridge.value_maps[l], bridge.value_bias[l])
        nk, nv = state.native_tail[l]
        result.append((torch.cat((k, nk), -2), torch.cat((v, nv), -2)))
    return tuple(result)


@pytest.mark.parametrize("training_gates", [False, True])
@pytest.mark.parametrize("native_length", [0, 4])
def test_float64_exact_affine_identity_bias_gqa_causality_and_map_gradients(training_gates, native_length):
    torch.manual_seed(101)
    batch, hs, hkv, hq, n, ds, dt, experts, tokens = 2, 3, 2, 6, 9, 4, 5, 3, 4
    dtype = torch.float64
    q = torch.randn(batch, hq, tokens, dt, dtype=dtype)
    sk, sv = [torch.randn(batch, hs, n, ds, dtype=dtype) for _ in range(2)]
    nk, nv = [torch.randn(batch, hkv, native_length, dt, dtype=dtype) for _ in range(2)]
    routes = torch.randint(experts, (batch, hkv, n), dtype=torch.int16)
    # Include an empty routed group; unequal source head routing by target head.
    routes[0, 0] = 0
    heads = torch.tensor([[2, 0, 1], [1, 2, 0]])
    maps = [torch.randn(hkv, experts, ds, dt, dtype=dtype, requires_grad=True) for _ in range(2)]
    biases = [torch.randn(hkv, experts, dt, dtype=dtype, requires_grad=True) for _ in range(2)]
    km, vm = maps
    kb, vb = biases
    # Nonconsecutive logical positions force masks to use positions, not array offsets.
    pp = torch.arange(n) * 2
    np = torch.arange(native_length) * 2 + 2 * n
    qp = torch.tensor([[0, 8, 18, 24], [2, 10, 20, 24]])
    gates = None
    if training_gates:
        scores = torch.randn(batch, hkv, n, experts, dtype=dtype, requires_grad=True)
        soft = scores.softmax(-1)
        gates = torch.nn.functional.one_hot(routes.long(), experts).to(dtype) + (soft - soft.detach())
    actual = lazy_affine_attention(q, sk, sv, routes, heads, km, kb, vm, vb, nk, nv,
                                   query_positions=qp, prefix_positions=pp,
                                   native_positions=np, scaling=0.37, gates=gates)
    mk, mv = materialize(sk, sv, routes, heads, km, kb, vm, vb)
    keys = torch.cat((mk, nk), -2).repeat_interleave(hq // hkv, dim=1)
    values = torch.cat((mv, nv), -2).repeat_interleave(hq // hkv, dim=1)
    scores_ref = (q * 0.37) @ keys.transpose(-1, -2)
    allowed = torch.cat((pp, np))[None, None, None, :] <= qp[:, None, :, None]
    expected = scores_ref.masked_fill(~allowed, -torch.inf).softmax(-1) @ values
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    probe = torch.randn_like(actual)
    params = [km, kb, vm, vb]
    actual_grads = torch.autograd.grad((actual * probe).sum(), params, retain_graph=True)
    expected_grads = torch.autograd.grad((expected * probe).sum(), params)
    for a, e in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, e, atol=3e-11, rtol=3e-11)


@pytest.fixture(params=["eager", "sdpa"])
def setup(request):
    torch.set_num_threads(1)
    torch.manual_seed(620003)

    def model(width, layers, dim):
        cfg = Qwen3Config(hidden_size=width, intermediate_size=40, num_hidden_layers=layers,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=dim,
                          vocab_size=48, max_position_embeddings=128,
                          attention_dropout=0.0, attention_bias=True)
        cfg._attn_implementation = request.param
        return freeze(Qwen3ForCausalLM(cfg))

    a, b = model(16, 2, 4), model(24, 3, 6)
    bridge = build_bridge(a, b, {"experts_per_head": 2, "router_temperature": 0.7})
    # Exercise actual affine biases, rather than relying on zero initialization.
    with torch.no_grad():
        bridge.key_bias.normal_(0, 0.2)
        bridge.value_bias.normal_(0, 0.1)
    source_cache = prefill(a, [1, 2, 3, 4, 5])
    return a, b, bridge, source_cache


def test_qwen_materialized_equivalence_multitoken_generation_and_immutable_state(setup):
    a, b, bridge, cache = setup
    bridge.eval()
    state = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    with torch.no_grad():
        oracle = continue_logits(b, [6, 7, 8], materialized_state(bridge, state))
        actual, advanced = bridge.continue_logits(b, [6, 7, 8], state)
        torch.testing.assert_close(actual, oracle.logits, atol=2e-7, rtol=2e-6)
        for pair, native in zip(advanced.native_tail, unpack(oracle.past_key_values)):
            for x, y in zip(pair, native):
                torch.testing.assert_close(x, y[..., 5:, :], atol=3e-7, rtol=3e-6)
        # All previous fresh entries survive across repeated one-token generation.
        for token in (9, 10, 11):
            expected = continue_logits(b, [token], unpack(oracle.past_key_values), last_only=True)
            actual, advanced = bridge.continue_logits(b, [token], advanced, last_only=True)
            torch.testing.assert_close(actual, expected.logits, atol=3e-7, rtol=3e-6)
            oracle = expected
        assert advanced.tail_length == 6
        assert advanced.native_tail[0][0].shape[-2] == 6
        again, _ = bridge.continue_logits(b, [6, 7, 8], state)
        repeated_oracle = continue_logits(b, [6, 7, 8], materialized_state(bridge, state)).logits
        torch.testing.assert_close(again, repeated_oracle, atol=2e-7, rtol=2e-6)
    assert state.tail_length == 0
    assert all(k.shape[-2] == 0 for k, _ in state.native_tail)
    assert cache[0][0].shape[-2] == 5
    assert all("forward" not in layer.self_attn.__dict__ for layer in b.model.layers)


def test_native_identity_reader_control(setup):
    _, b, _, _ = setup
    bridge = build_bridge(b, b, {"experts_per_head": 1}).eval()
    with torch.no_grad():
        bridge.key_maps.copy_(torch.eye(6).expand_as(bridge.key_maps))
        bridge.value_maps.copy_(torch.eye(6).expand_as(bridge.value_maps))
        cache = prefill(b, [1, 2, 3, 4, 5])
        state = bridge.compile(cache, b, b, [1, 2, 3, 4, 5])
        actual, _ = bridge.continue_logits(b, [6, 7, 8], state)
        expected = continue_logits(b, [6, 7, 8], cache).logits
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)


def test_multitoken_matches_incremental_and_future_is_masked(setup):
    a, b, bridge, cache = setup
    bridge.eval()
    initial = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    with torch.no_grad():
        whole, _ = bridge.continue_logits(b, [6, 7, 8], initial)
        changed_future, _ = bridge.continue_logits(b, [6, 13, 15], initial)
        torch.testing.assert_close(whole[:, :1], changed_future[:, :1], atol=0, rtol=0)
        pieces, state = [], initial
        for token in [6, 7, 8]:
            out, state = bridge.continue_logits(b, [token], state)
            pieces.append(out)
        torch.testing.assert_close(whole, torch.cat(pieces, 1), atol=2e-7, rtol=2e-6)


def test_router_map_gradients_frozen_models_reload_and_actual_update(setup):
    a, b, bridge, cache = setup
    before_models = [p.detach().clone() for m in (a, b) for p in m.parameters()]
    before_router = bridge.router_weight.detach().clone()
    before_maps = bridge.key_maps.detach().clone()
    assert not ({id(p) for p in bridge.parameters()} & {id(p) for m in (a, b) for p in m.parameters()})
    with torch.no_grad():
        teacher = continue_logits(b, [6, 7, 8], prefill(b, [1, 2, 3, 4, 5])).logits
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=0.01)
    state = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    assert state.gates is not None
    student, _ = bridge.continue_logits(b, [6, 7, 8], state)
    loss = kl(teacher, student)
    loss.backward()
    for p in bridge.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before_router, bridge.router_weight)
    assert not torch.equal(before_maps, bridge.key_maps)
    for old, p in zip(before_models, [p for m in (a, b) for p in m.parameters()]):
        assert p.grad is None and torch.equal(old, p)
    bridge.eval()
    state = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    expected, _ = bridge.continue_logits(b, [6, 7, 8], state)
    saved = io.BytesIO()
    torch.save(bridge.state_dict(), saved)
    saved.seek(0)
    restored = build_bridge(a, b, {"experts_per_head": 2, "router_temperature": 0.7}).eval()
    restored.load_state_dict(torch.load(saved, weights_only=True))
    actual, _ = restored.continue_logits(b, [6, 7, 8], restored.compile(cache, a, b, [1, 2, 3, 4, 5]))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_st_hard_forward_equals_deployment_and_has_router_gradient(setup):
    a, b, bridge, cache = setup
    training = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    train_out, _ = bridge.continue_logits(b, [6, 7], training)
    bridge.eval()
    deployment = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    assert deployment.gates is None
    deploy_out, _ = bridge.continue_logits(b, [6, 7], deployment)
    torch.testing.assert_close(train_out, deploy_out, atol=2e-7, rtol=2e-6)
    train_out.square().sum().backward()
    assert bridge.router_weight.grad.abs().sum() > 0
    for gate, route in zip(training.gates, training.routes):
        torch.testing.assert_close(gate, torch.nn.functional.one_hot(route.long(), 2).to(gate), atol=0, rtol=0)


def test_routes_depend_on_each_positions_source_content(setup):
    a, b, bridge, cache = setup
    bridge.eval()
    with torch.no_grad():
        bridge.router_weight.zero_()
        bridge.router_bias.zero_()
        bridge.router_weight[..., 0] = 1
    synthetic = tuple((torch.zeros_like(k), torch.zeros_like(v)) for k, v in cache)
    for k, _ in synthetic:
        k[:, 0, :, 0] = 1
        k[:, 1, :, 0] = -1
    state = bridge.compile(synthetic, a, b, [1, 2, 3, 4, 5])
    changed = tuple((k.clone(), v.clone()) for k, v in synthetic)
    for k, _ in changed:
        k[:, 0, 2, 0] = -2
    other = bridge.compile(changed, a, b, [1, 2, 3, 4, 5])
    for old, new in zip(state.routes, other.routes):
        assert torch.all(old[:, :, 2] != new[:, :, 2])
        assert torch.equal(old[:, :, [0, 1, 3, 4]], new[:, :, [0, 1, 3, 4]])


def test_storage_costs_and_source_cache_aliases(setup):
    a, b, bridge, cache = setup
    bridge.eval()
    state = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    for kept, original in zip(state.source_cache, cache):
        assert kept[0].data_ptr() == original[0].data_ptr()
        assert kept[1].data_ptr() == original[1].data_ptr()
    info = bridge.diagnostics(state)
    json.dumps(info)
    assert info['materialized_target_prefix_bytes'] == 0
    assert info['source_cache_bytes'] == 2 * 2 * 1 * 2 * 5 * 4 * 4
    assert info['route_id_bytes'] == 3 * 1 * 2 * 5 * 2
    assert info['training_gate_bytes'] == 0
    assert info['retained_state_tensor_bytes'] == info['source_cache_bytes'] + info['route_id_bytes']
    assert info['routing']['compile_score_dot_flops'] == 4 * 1 * 5 * 3 * 2 * 2 * 4
    assert info['costs']['unavailable_total_flops']
    with torch.no_grad():
        _, advanced = bridge.continue_logits(b, [6, 7], state)
    advanced_info = bridge.diagnostics(advanced)
    assert advanced_info['native_tail_bytes'] == 3 * 2 * 1 * 2 * 2 * 6 * 4
    assert advanced_info['costs']['known_one_query_reader_matmul_flops_at_current_tail'] - info['costs']['known_one_query_reader_matmul_flops_at_current_tail'] == 3 * 4 * 4 * 2 * 6
    bridge.train()
    training_info = bridge.diagnostics(bridge.compile(cache, a, b, [1, 2, 3, 4, 5]))
    assert training_info['training_gate_bytes'] == 3 * 1 * 2 * 5 * 2 * 4
    assert training_info['routing']['training_scores_all_experts']


def test_reader_operation_count_matches_tiny_eager_profiler(setup):
    a, b, bridge, cache = setup
    bridge.eval()
    state = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    l = 0
    q = torch.randn(1, 4, 1, 6)
    nk, nv = torch.randn(1, 2, 2, 6), torch.randn(1, 2, 2, 6)
    with torch.no_grad(), torch.profiler.profile(with_flops=True) as profiler:
        lazy_affine_attention(q, *cache[0], state.routes[l], bridge.expert_source_heads[l],
                              bridge.key_maps[l], bridge.key_bias[l], bridge.value_maps[l], bridge.value_bias[l],
                              nk, nv, query_positions=torch.tensor([6]))
    measured = sum(e.flops for e in profiler.key_averages() if e.key in ('aten::mm', 'aten::bmm', 'aten::addmm', 'aten::mv'))
    active = sum(torch.unique(state.routes[l][0, h]).numel() for h in range(2))
    # The key-bias matrix-vector dot is profiler-counted as mv, which PyTorch's
    # with_flops currently leaves at zero. Account separately below.
    expected_without_bias_dot = 4 * 4 * 5 * 4 + active * 4 * 2 * 4 * 6 + 4 * 4 * 2 * 6
    assert measured == expected_without_bias_dot


def test_scope_restores_instance_and_class_forwards_after_exception(setup, monkeypatch):
    a, b, bridge, cache = setup
    state = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    attn = b.model.layers[0].self_attn
    original = attn.forward
    # Preserve an existing instance override as well as the usual class method.
    monkeypatch.setattr(attn, 'forward', original)
    expected = [layer.self_attn.forward for layer in b.model.layers]

    def broken(*args, **kwargs):
        raise RuntimeError('intentional projection failure')

    monkeypatch.setattr(b.model.layers[1].self_attn.q_proj, 'forward', broken)
    with pytest.raises(RuntimeError, match='intentional projection'):
        bridge.continue_logits(b, [6, 7], state)
    assert [layer.self_attn.forward for layer in b.model.layers] == expected
    assert 'forward' in attn.__dict__
    assert all('forward' not in layer.self_attn.__dict__ for layer in b.model.layers[1:])


def test_frozen_and_configuration_requirements(setup):
    a, b, bridge, cache = setup
    with pytest.raises(ValueError, match='expert count'):
        build_bridge(a, b, {'experts_per_head': 3})
    with pytest.raises(ValueError, match='Prefix IDs'):
        bridge.compile(cache, a, b, [1])
    b.requires_grad_(True)
    with pytest.raises(ValueError, match='Freeze'):
        bridge.compile(cache, a, b, [1, 2, 3, 4, 5])


def test_unselected_extreme_expert_cannot_underflow_hard_training_partition():
    q = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    sk = sv = torch.ones(1, 1, 3, 1, dtype=torch.float64)
    routes = torch.zeros(1, 1, 3, dtype=torch.int16)
    heads = torch.zeros(1, 2, dtype=torch.long)
    maps = torch.zeros(1, 2, 1, 1, dtype=torch.float64)
    kb = torch.tensor([[[0.0], [10000.0]]], dtype=torch.float64)
    vb = torch.tensor([[[2.0], [400.0]]], dtype=torch.float64)
    nk = nv = torch.empty(1, 1, 0, 1, dtype=torch.float64)
    logits = torch.zeros(1, 1, 3, 2, dtype=torch.float64, requires_grad=True)
    soft = logits.softmax(-1)
    gates = torch.nn.functional.one_hot(routes.long(), 2).to(soft) + soft - soft.detach()
    actual = lazy_affine_attention(q, sk, sv, routes, heads, maps, kb, maps, vb, nk, nv,
                                   query_positions=torch.tensor([3]), gates=gates)
    torch.testing.assert_close(actual, torch.full_like(actual, 2), atol=0, rtol=0)
    actual.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_reader_checkpointing_preserves_gradients_after_patch_restoration(setup):
    a, b, checkpointed, cache = setup
    plain = build_bridge(a, b, {'experts_per_head': 2, 'router_temperature': 0.7,
                               'checkpoint_reader': False})
    plain.load_state_dict(checkpointed.state_dict())
    outs = []
    for module in (checkpointed, plain):
        state = module.compile(cache, a, b, [1, 2, 3, 4, 5])
        output, _ = module.continue_logits(b, [6, 7, 8], state)
        assert all('forward' not in layer.self_attn.__dict__ for layer in b.model.layers)
        output.square().sum().backward()
        outs.append(output)
    torch.testing.assert_close(*outs, atol=0, rtol=0)
    for p, q in zip(checkpointed.parameters(), plain.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)


def test_router_dot_cost_matches_cpu_profiler(setup):
    a, b, bridge, cache = setup
    bridge.eval()
    with torch.no_grad(), torch.profiler.profile(with_flops=True) as profiler:
        state = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
    measured = sum(e.flops for e in profiler.key_averages() if e.key in ('aten::mm', 'aten::bmm', 'aten::addmm'))
    assert measured == bridge.diagnostics(state)['routing']['compile_score_dot_flops']


def test_batched_qwen_continuation_matches_separate_calls(setup):
    a, b, bridge, cache = setup
    bridge.eval()
    double_cache = tuple((k.repeat(2, 1, 1, 1), v.repeat(2, 1, 1, 1)) for k, v in cache)
    state = bridge.compile(double_cache, a, b, [1, 2, 3, 4, 5])
    with torch.no_grad():
        batch, _ = bridge.continue_logits(b, [[6, 7], [8, 9]], state)
        initial = bridge.compile(cache, a, b, [1, 2, 3, 4, 5])
        separate = [bridge.continue_logits(b, ids, initial)[0] for ids in ([6, 7], [8, 9])]
    torch.testing.assert_close(batch, torch.cat(separate), atol=2e-7, rtol=2e-6)


def test_shared_harness_objective_generation_and_storage_contract(setup):
    from cis6200_llm_research.handoff.architecture_experiment import (
        generate, objective, retained_tensor_bytes,
    )
    a, b, bridge, cache = setup
    row = dict(prefix_ids=[1, 2, 3, 4, 5], query_ids=[6, 7], continuation_ids=[8, 9, 10])
    total, behavior, auxiliary = objective(bridge, row, a, b)
    assert total.item() == behavior.item() and auxiliary.item() == 0
    total.backward()
    assert bridge.router_weight.grad.abs().sum() > 0
    bridge.eval()

    class Tokenizer:
        def decode(self, tokens, skip_special_tokens=True):
            return ' '.join(str(t) for t in tokens)

    with torch.no_grad():
        state = bridge.compile(cache, a, b, row['prefix_ids'])
        assert retained_tensor_bytes(state) == bridge.diagnostics(state)['retained_state_tensor_bytes']
        text, tokens, logits, info = generate(bridge, b, Tokenizer(), row['query_ids'], state, 4)
    assert text and 1 <= len(tokens) <= 4
    assert logits.shape == (1, 48)
    assert info['final_retained_tensor_bytes'] > retained_tensor_bytes(state)
    assert state.tail_length == 0
    assert all('forward' not in layer.self_attn.__dict__ for layer in b.model.layers)
