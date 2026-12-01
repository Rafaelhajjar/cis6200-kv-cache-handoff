"""Mechanism controls on random CPU Qwen3; no model downloads or benchmarks."""
import io
import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.architecture_boundary_reentry import (
    BoundaryState, Region, build_bridge, execute_regions,
)
from cis6200_llm_research.handoff.models import continue_logits, freeze, kl, prefill
from cis6200_llm_research.handoff.still import collect_source_state


@pytest.fixture
def setup():
    torch.set_num_threads(1)
    torch.manual_seed(620002)
    def model(width, layers, attention="eager"):
        config = Qwen3Config(hidden_size=width, intermediate_size=40, num_hidden_layers=layers,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                            vocab_size=41, max_position_embeddings=128, attention_dropout=0.0)
        config._attn_implementation = attention
        return freeze(Qwen3ForCausalLM(config))
    a, b = model(16, 3), model(24, 6)
    settings = dict(boundary_rank=12, max_layer_tokens=40, max_attention_pairs=200,
                    regions=[dict(start_layer=2, stop_layer=3, start_token=2, stop_token=5),
                             dict(start_layer=4, stop_layer=6, start_token=2, stop_token=5)])
    bridge = build_bridge(a, b, settings)
    ids = [1, 2, 3, 4, 5, 6, 7]
    return a, b, bridge, prefill(a, ids), ids


def test_interior_tile_skips_lower_blocks_and_disjoint_reentry_executes(setup):
    a, b, bridge, source, ids = setup
    calls = []
    handles = []
    for index, block in enumerate(b.model.layers):
        def capture(module, args, kwargs, index=index):
            calls.append((index, args[0].shape[1], kwargs["cache_position"].tolist()))
        handles.append(block.register_forward_pre_hook(capture, with_kwargs=True))
    try:
        state = bridge.compile(source, a, b, ids)
    finally:
        for handle in handles:
            handle.remove()
    assert calls == [(2, 3, [2, 3, 4]), (4, 3, [2, 3, 4]), (5, 3, [2, 3, 4])]
    baseline = bridge._translate(source)
    for layer in (0, 1, 3):
        for actual, expected in zip(state.cache[layer], baseline[layer]):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for layer in (2, 4, 5):
        for actual, expected in zip(state.cache[layer], baseline[layer]):
            torch.testing.assert_close(actual[:, :, [0, 1, 5, 6]], expected[:, :, [0, 1, 5, 6]], atol=0, rtol=0)
            assert not torch.equal(actual[:, :, 2:5], expected[:, :, 2:5])
    d = bridge.diagnostics(state)
    assert d["executed_layer_tokens"] == 9
    assert d["attention_rectangle_pairs"] == 45
    assert d["causal_pairs"] == 36
    assert d["regions"][1]["reentry"]
    assert d["known_compile_matmul_flops"] > d["local_target_matmul_flops"] > 0
    assert d["source_cache_retained_bytes"] == 0
    json.dumps(d)


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_native_boundary_and_exterior_control_reconstructs_native_cache(setup, attention):
    _, b, bridge, _, ids = setup
    b.config._attn_implementation = attention
    native = collect_source_state(b, ids, offload=False)
    regions = bridge.plan(len(ids))
    seen = []
    def native_entry(region, exterior, previous):
        seen.append((region.start_layer, previous is not None))
        return native.hidden[region.start_layer][:, region.start_token:region.stop_token]
    rebuilt, _ = execute_regions(b, native.cache, regions, native_entry)
    assert seen == [(2, False), (4, True)]
    for actual, expected in zip(rebuilt, native.cache):
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, atol=5e-7, rtol=1e-5)
    control = BoundaryState(rebuilt, len(ids), {"continuation_tokens": 0})
    logits, _ = bridge.continue_logits(b, [8, 9, 10], control)
    torch.testing.assert_close(logits, continue_logits(b, [8, 9, 10], native.cache).logits,
                               atol=5e-7, rtol=1e-5)


def test_boundaries_receive_actual_exterior_and_previous_exit(setup):
    a, b, bridge, source, ids = setup
    baseline = bridge._translate(source)
    region = bridge.plan(len(ids))[0]
    original = bridge._features(source, baseline, region)
    changed = list(baseline)
    changed[2] = tuple(t.clone() for t in changed[2])
    for t in changed[2]:
        t[:, :, :2] += 3
    actual = bridge._features(source, tuple(changed), region)
    assert not torch.equal(actual, original)
    boundary = bridge.boundaries["2"]
    assert not torch.equal(boundary(original), boundary(actual))
    x = torch.randn(1, 3, b.config.hidden_size)
    assert not torch.equal(boundary(original, x), boundary(original, x+1))
    # Causal exterior summary excludes future suffix positions.
    changed = list(baseline)
    changed[2] = tuple(t.clone() for t in changed[2])
    for t in changed[2]:
        t[:, :, 5:] += 100
    torch.testing.assert_close(original, bridge._features(source, tuple(changed), region), atol=0, rtol=0)


def test_gradients_reach_all_entry_predictors_through_frozen_local_blocks(setup):
    a, b, bridge, source, ids = setup
    before_models = [p.clone() for model in (a, b) for p in model.parameters()]
    teacher = continue_logits(b, [8, 9, 10], prefill(b, ids)).logits.detach()
    old = {k: p.clone() for k, p in bridge.named_parameters()}
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=0.01)
    intermediates = {}
    handles = []
    for depth in (2, 4):
        def retain(module, args, out, depth=depth):
            out.retain_grad()
            intermediates[depth] = out
        handles.append(b.model.layers[depth].mlp.register_forward_hook(retain))
    try:
        state = bridge.compile(source, a, b, ids)
    finally:
        for handle in handles:
            handle.remove()
    student, _ = bridge.continue_logits(b, [8, 9, 10], state)
    loss = kl(teacher, student)
    loss.backward()
    for output in intermediates.values():
        assert output.grad is not None and output.grad.abs().sum() > 0
    for depth in ("2", "4"):
        for part in (bridge.boundaries[depth].input, bridge.boundaries[depth].output):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in part.parameters())
            assert sum(p.grad.abs().sum() for p in part.parameters()) > 0
    assert bridge.boundaries["4"].previous.weight.grad.abs().sum() > 0
    assert bridge.maps.grad.abs().sum() > 0
    optimizer.step()
    assert all(any(not torch.equal(old[k], p) for k, p in bridge.named_parameters() if k.startswith("boundaries."+depth))
               for depth in ("2", "4"))
    for original, p in zip(before_models, [p for model in (a, b) for p in model.parameters()]):
        assert p.grad is None and torch.equal(original, p)
    assert not ({id(p) for p in bridge.parameters()} & {id(p) for model in (a, b) for p in model.parameters()})
    assert not any(k.startswith(("model.", "source_model.", "target_model.")) for k in bridge.state_dict())


def test_causal_multitoken_continuation_matches_repeated_single_steps_and_is_immutable(setup):
    a, b, bridge, source, ids = setup
    state = bridge.compile(source, a, b, ids)
    snapshot = tuple(tuple(t.clone() for t in pair) for pair in state.cache)
    whole, whole_state = bridge.continue_logits(b, [8, 9, 10], state)
    current, parts = state, []
    for token in [8, 9, 10]:
        logits, current = bridge.continue_logits(b, [token], current)
        parts.append(logits)
    torch.testing.assert_close(whole, torch.cat(parts, 1), atol=5e-7, rtol=1e-5)
    for pair, other in zip(whole_state.cache, current.cache):
        for x, y in zip(pair, other):
            torch.testing.assert_close(x, y, atol=5e-7, rtol=1e-5)
    for pair, other in zip(state.cache, snapshot):
        for x, y in zip(pair, other):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
    assert state.metadata["continuation_tokens"] == 0
    assert bridge.diagnostics(current)["native_tail_tokens"] == 3
    last, _ = bridge.continue_logits(b, [8, 9, 10], state, last_only=True)
    torch.testing.assert_close(last, whole[:, -1:], atol=5e-7, rtol=1e-5)


def test_budget_planner_adjacent_exit_exchange_and_interleaved_spatial_regions(setup):
    _, b, bridge, _, ids = setup
    bridge.settings.update(max_layer_tokens=5, max_attention_pairs=20)
    regions = bridge.plan(len(ids))
    assert sum(r.tokens*(r.stop_layer-r.start_layer) for r in regions) <= 5
    assert sum(r.tokens*r.stop_token*(r.stop_layer-r.start_layer) for r in regions) <= 20
    native = collect_source_state(b, ids, offload=False)
    adjacent = [Region(2, 3, 2, 5), Region(3, 4, 2, 5)]
    calls = []
    def entry(region, actual, previous):
        calls.append(region.start_layer)
        return native.hidden[region.start_layer][:, region.start_token:region.stop_token]
    rebuilt, records = execute_regions(b, native.cache, adjacent, entry)
    assert calls == [2] and not records[1]["learned_entry"]
    # Crossed depth ranges require layer-major scheduling, with earlier tokens
    # repaired first at a common layer. This is a native consistency control.
    crossed = [Region(1, 4, 4, 7), Region(2, 5, 0, 3)]
    rebuilt, _ = execute_regions(b, native.cache, crossed, entry)
    for pair, other in zip(rebuilt, native.cache):
        for x, y in zip(pair, other):
            torch.testing.assert_close(x, y, atol=5e-7, rtol=1e-5)


def test_bounded_calibration_and_fresh_reload(setup):
    a, b, bridge, source, ids = setup
    rows = [dict(prefix_ids=ids, query_ids=[8], continuation_ids=[9]) for _ in range(3)]
    diagnostics = bridge.calibrate(a, b, rows, dict(max_rows=2, max_prefix_tokens=6, max_samples=8, ridge=0.01))
    assert diagnostics["rows"] == 2
    assert diagnostics["source_tokens"] == diagnostics["target_tokens"] == 12
    assert diagnostics["boundary_samples"] > 0
    expected = bridge.compile(source, a, b, ids)
    stream = io.BytesIO()
    torch.save(bridge.state_dict(), stream)
    stream.seek(0)
    fresh = build_bridge(a, b, bridge.settings)
    fresh.load_state_dict(torch.load(stream, weights_only=True))
    actual = fresh.compile(source, a, b, ids)
    for pair, other in zip(actual.cache, expected.cache):
        for x, y in zip(pair, other):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
    x, _ = fresh.continue_logits(b, [8, 9], actual)
    y, _ = bridge.continue_logits(b, [8, 9], expected)
    torch.testing.assert_close(x, y, atol=0, rtol=0)
    assert all(not layer._forward_pre_hooks for layer in b.model.layers)


def test_no_region_control_and_reject_invalid_models_or_regions(setup):
    a, b, _, source, ids = setup
    bridge = build_bridge(a, b, dict(regions=[]))
    state = bridge.compile(source, a, b, ids)
    assert bridge.diagnostics(state)["executed_layer_tokens"] == 0
    b.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        bridge.compile(source, a, b, ids)
    b.requires_grad_(False)
    bridge = build_bridge(a, b, dict(regions=[
        dict(start_layer=1, stop_layer=3, start_token=1, stop_token=4),
        dict(start_layer=2, stop_layer=4, start_token=2, stop_token=5)]))
    with pytest.raises(ValueError, match="Overlapping"):
        bridge.plan(len(ids))


def test_known_matmul_counts_match_eager_cpu_profiler(setup):
    a, b, bridge, source, ids = setup
    with torch.no_grad(), torch.profiler.profile(with_flops=True) as profiler:
        state = bridge.compile(source, a, b, ids)
    measured = sum(e.flops for e in profiler.key_averages()
                   if e.key in ("aten::mm", "aten::bmm", "aten::addmm"))
    assert measured == bridge.diagnostics(state)["known_compile_matmul_flops"]


def test_future_source_entries_cannot_change_earlier_repaired_entries(setup):
    a, b, bridge, source, ids = setup
    changed = tuple(tuple(t.clone() for t in pair) for pair in source)
    for pair in changed:
        for tensor in pair:
            tensor[:, :, 5:] += 100
    with torch.no_grad():
        actual = bridge.compile(changed, a, b, ids)
        original = bridge.compile(source, a, b, ids)
    for pair, other in zip(actual.cache, original.cache):
        for x, y in zip(pair, other):
            torch.testing.assert_close(x[:, :, :5], y[:, :, :5], atol=0, rtol=0)


def test_calibration_cleans_native_capture_hooks_on_failure(setup, monkeypatch):
    a, b, bridge, _, ids = setup
    def broken(*args, **kwargs):
        raise RuntimeError("intentional native trace failure")
    monkeypatch.setattr(b.model.layers[3], "forward", broken)
    with pytest.raises(RuntimeError, match="intentional"):
        bridge.calibrate(a, b, [dict(prefix_ids=ids)], dict(max_rows=1, max_prefix_tokens=6, max_samples=6))
    assert all(not layer._forward_pre_hooks for layer in b.model.layers)


def test_matching_batch_and_native_continuation(setup):
    a, b, bridge, source, ids = setup
    source = tuple(tuple(t.repeat(2, 1, 1, 1) for t in pair) for pair in source)
    state = bridge.compile(source, a, b, [ids, ids])
    logits, following = bridge.continue_logits(b, [[8, 9], [10, 11]], state)
    assert logits.shape == (2, 2, 41)
    assert following.cache[0][0].shape == (2, 2, 9, 4)
    assert bridge.diagnostics(state)["executed_layer_tokens"] == 18


def test_sequence_dependent_rope_uses_full_prefix_length(setup):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    _, b, bridge, _, ids = setup
    b.config.max_position_embeddings = 4
    b.config.rope_scaling = dict(rope_type="dynamic", factor=2.0)
    b.model.rotary_emb = Qwen3RotaryEmbedding(b.config)
    native = collect_source_state(b, ids, offload=False)
    # Reset rotary state to prove local execution does not require a preceding
    # native B prefill to set its dynamic frequencies.
    b.model.rotary_emb = Qwen3RotaryEmbedding(b.config)
    def entry(region, exterior, previous):
        return native.hidden[region.start_layer][:, region.start_token:region.stop_token]
    rebuilt, _ = execute_regions(b, native.cache, bridge.plan(len(ids)), entry)
    for pair, other in zip(rebuilt, native.cache):
        for x, y in zip(pair, other):
            torch.testing.assert_close(x, y, atol=5e-7, rtol=1e-5)
