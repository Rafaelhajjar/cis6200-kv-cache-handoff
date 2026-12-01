"""Tiny random CPU models only: no released weights, data downloads, or MPS."""
from dataclasses import replace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.models import continue_logits, freeze, kl, rope_phases
from cis6200_llm_research.handoff.still import (
    StillBridge, StillSpec, collect_source_state, load_still, project_target_hidden, save_still,
)


@pytest.fixture
def setup():
    torch.set_num_threads(1)
    torch.manual_seed(6200)
    def model(width, layers):
        config = Qwen3Config(hidden_size=width, intermediate_size=32, num_hidden_layers=layers,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                            vocab_size=48, max_position_embeddings=128, attention_dropout=0.0)
        config._attn_implementation = "eager"
        return freeze(Qwen3ForCausalLM(config))
    a, b = model(16, 2), model(24, 3)
    spec = StillSpec(width=16, heads=4, slots=3, blocks=2, output_hidden=32, token_chunk=3)
    bridge = StillBridge(a.config, b.config, spec)
    return a, b, bridge


def test_layer_entrances_reconstruct_the_exact_native_cache(setup):
    _, b, _ = setup
    state = collect_source_state(b, [1, 2, 3, 4, 5, 6, 7])
    assert len(state.hidden) == b.config.num_hidden_layers
    hidden = torch.stack(state.hidden, dim=2)
    rebuilt = project_target_hidden(hidden, b, rope_phases(b, 7))
    for pair, native in zip(rebuilt, state.cache):
        for actual, expected in zip(pair, native):
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    with torch.no_grad():
        torch.testing.assert_close(continue_logits(b, [8, 9], rebuilt).logits,
                                   continue_logits(b, [8, 9], state.cache).logits,
                                   atol=1e-7, rtol=1e-6)
    assert state.hidden_bytes == 3 * 7 * 24 * 4
    assert all(not layer._forward_pre_hooks for layer in b.model.layers)


def test_capture_removes_hooks_on_failure(setup, monkeypatch):
    a, _, _ = setup
    def broken(*args, **kwargs):
        raise RuntimeError("intentional forward failure")
    monkeypatch.setattr(a.model.layers[1], "forward", broken)
    with pytest.raises(RuntimeError, match="intentional"):
        collect_source_state(a, [1, 2])
    assert all(not layer._forward_pre_hooks for layer in a.model.layers)


def test_source_memory_is_token_local_and_receiver_independent(setup):
    _, b, bridge = setup
    x = torch.randn(1, 5, 2, 16)
    with torch.no_grad():
        original = bridge.encoder(x)
        changed = x.clone()
        changed[:, 2] += torch.randn_like(changed[:, 2])
        actual = bridge.encoder(changed)
        torch.testing.assert_close(original[:, [0, 1, 3, 4]], actual[:, [0, 1, 3, 4]], atol=0, rtol=0)
        assert not torch.equal(original[:, 2], actual[:, 2])
        # Updating receiver-specific queries never changes the stored source memory.
        bridge.decoder.queries.add_(1)
        torch.testing.assert_close(original, bridge.encoder(x), atol=0, rtol=0)
    assert original.shape == (1, 5, 3, 16)
    assert not ({id(p) for p in bridge.parameters()} & {id(p) for p in b.parameters()})


def test_gradient_flows_through_native_receiver_and_both_neural_modules(setup):
    a, b, bridge = setup
    state = collect_source_state(a, [1, 2, 3, 4, 5], keep_cache=False)
    native = collect_source_state(b, [1, 2, 3, 4, 5]).cache
    before = [p.clone() for model in (a, b) for p in model.parameters()]
    with torch.no_grad():
        teacher = continue_logits(b, [6, 7], native).logits
    cache = bridge(state.hidden, b)
    assert all(k.shape == (1, 2, 5, 4) and v.shape == k.shape for k, v in cache)
    loss = kl(teacher, continue_logits(b, [6, 7], cache).logits)
    loss.backward()
    for part in (bridge.encoder, bridge.decoder):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in part.parameters())
        assert sum(p.grad.abs().sum().item() for p in part.parameters()) > 0
    for old, parameter in zip(before, [p for model in (a, b) for p in model.parameters()]):
        assert parameter.grad is None and torch.equal(old, parameter)
    assert native[0][0].shape[-2] == 5


def test_chunking_and_checkpointing_preserve_outputs_and_gradients(setup):
    a, b, chunked = setup
    whole = StillBridge(a.config, b.config, replace(chunked.spec, token_chunk=128, checkpoint_chunks=False))
    whole.load_state_dict(chunked.state_dict())
    state = collect_source_state(a, [1, 2, 3, 4, 5, 6, 7], keep_cache=False)
    outputs = [module(state.hidden, b) for module in (chunked, whole)]
    for actual, expected in zip(*outputs):
        for x, y in zip(actual, expected):
            # Different chunk sizes change float32 GEMM reduction shapes.
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)
    for cache in outputs:
        sum(x.square().mean() for pair in cache for x in pair).backward()
    for p, q in zip(chunked.parameters(), whole.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-5)


def test_checkpoint_reload_and_resume_are_exact(setup, tmp_path):
    a, b, bridge = setup
    state = collect_source_state(a, [1, 2, 3, 4], keep_cache=False)
    identity = {"source": "tiny-a", "target": "tiny-b", "data_sha256": "tiny-fixture"}
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=1e-3)
    def step(module, opt):
        opt.zero_grad(set_to_none=True)
        cache = module(state.hidden, b)
        loss = sum(t.square().mean() for pair in cache for t in pair)
        loss.backward()
        opt.step()
        return loss.item()
    step(bridge, optimizer)
    path = tmp_path / "bridge.pt"
    save_still(path, bridge, identity=identity, optimizer=optimizer, step=1, history=[{"step": 1}])
    expected = step(bridge, optimizer)
    restored, saved = load_still(path, a.config, b.config, identity=identity)
    opt = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    opt.load_state_dict(saved["optimizer"])
    assert step(restored, opt) == expected
    for p, q in zip(bridge.parameters(), restored.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    assert saved["step"] == 1 and saved["history"] == [{"step": 1}]
    with pytest.raises(ValueError, match="identity mismatch"):
        load_still(path, a.config, b.config, identity={**identity, "target": "other"})


def test_rejects_incompatible_inputs_and_unfrozen_receiver(setup):
    a, b, bridge = setup
    state = collect_source_state(a, [1, 2, 3], keep_cache=False)
    with pytest.raises(ValueError, match="per source layer"):
        bridge(state.hidden[:-1], b)
    b.requires_grad_(True)
    with pytest.raises(ValueError, match="Freeze"):
        bridge(state.hidden, b)
    with pytest.raises(ValueError, match="divisible"):
        StillSpec(width=15, heads=4)


def test_operation_estimate_matches_tiny_eager_profiler(setup):
    a, b, bridge = setup
    state = collect_source_state(a, [1, 2, 3, 4, 5], keep_cache=False)
    # Replace only SDPA with its exactly equivalent explicit attention for FLOP accounting.
    from cis6200_llm_research.handoff import still
    original = still.F.scaled_dot_product_attention
    def eager(q, k, v, **kwargs):
        return ((q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5).softmax(-1) @ v
    still.F.scaled_dot_product_attention = eager
    try:
        with torch.no_grad(), torch.profiler.profile(with_flops=True) as prof:
            bridge(state.hidden, b)
    finally:
        still.F.scaled_dot_product_attention = original
    measured = sum(e.flops for e in prof.key_averages() if e.key in ("aten::mm", "aten::bmm", "aten::addmm"))
    assert bridge.matmul_flops(5) == measured
