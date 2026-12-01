import copy

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.common import digest, model_flops
from cis6200_llm_research.handoff.data import answerable, audit, score, summarize
from cis6200_llm_research.handoff.methods import LinearBridge, Ridge, load_checkpoint, save_checkpoint
from cis6200_llm_research.handoff.models import (continue_logits, freeze, kl, mount, prefill,
                                               rope_phases, rotate, unpack)


@pytest.fixture
def pair():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    c = Qwen3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                   vocab_size=64, max_position_embeddings=256, attention_dropout=0.0)
    c._attn_implementation = "eager"
    return freeze(Qwen3ForCausalLM(c)), freeze(Qwen3ForCausalLM(copy.deepcopy(c)))


def test_native_cache_roundtrip_continuation_and_isolation(pair):
    _, b = pair
    prefix, suffix = [1, 2, 3, 4, 5], [7, 8, 9]
    with torch.no_grad():
        cache = prefill(b, prefix)
        full = continue_logits(b, prefix + suffix).logits[:, len(prefix):]
        split = continue_logits(b, suffix, cache).logits
        again = continue_logits(b, suffix, unpack(mount(cache))).logits
        torch.testing.assert_close(full, split, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(split, again, atol=0, rtol=0)
        assert cache[0][0].shape[-2] == len(prefix)
        extended = continue_logits(b, suffix, cache).past_key_values
        assert extended.get_seq_length() == len(prefix) + len(suffix)


@pytest.mark.parametrize("layout", ["headwise", "dense"])
@pytest.mark.parametrize("layers", [1, 2])
def test_bridge_gradient_and_freezing(pair, layout, layers):
    a, b = pair
    bridge = LinearBridge(a.config, b.config, layout, layers)
    before = [p.clone() for model in pair for p in model.parameters()]
    with torch.no_grad():
        ca, cb = prefill(a, [1, 2, 3, 4]), prefill(b, [1, 2, 3, 4])
        teacher = continue_logits(b, [7, 8], cb).logits
    student = continue_logits(b, [7, 8], bridge(ca, a, b)).logits
    kl(teacher, student).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bridge.parameters())
    assert sum(float(p.grad.abs().sum()) for p in bridge.parameters()) > 0
    for previous, parameter in zip(before, [p for model in pair for p in model.parameters()]):
        assert parameter.grad is None
        assert torch.equal(previous, parameter)


def test_rope_inverse_with_quantized_phases(pair):
    a, _ = pair
    phases = tuple(t.bfloat16().float() for t in rope_phases(a, 19))
    x = torch.randn(1, 2, 19, 4)
    torch.testing.assert_close(rotate(rotate(x, phases), phases, True), x, atol=1e-6, rtol=1e-6)


def test_ridge_recovers_known_affine_map(pair):
    a, b = pair
    bridge = LinearBridge(a.config, b.config)
    stats = Ridge(bridge)
    n = 100
    phases = rope_phases(a, n)
    x = tuple((torch.randn(1, 2, n, 4), torch.randn(1, 2, n, 4)) for _ in range(2))
    ca = tuple((rotate(k, phases), v) for k, v in x)
    cb = tuple((rotate(2 * k + 3, phases), -0.5 * v + 1) for k, v in x)
    stats.add(bridge, ca, cb, a, b)
    stats.solve(bridge, 1e-8)
    for actual, expected in zip(bridge(ca, a, b), cb):
        for p, q in zip(actual, expected):
            torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-6)


def test_checkpoint_resume_matches_uninterrupted_training(pair, tmp_path):
    a, b = pair
    bridge = LinearBridge(a.config, b.config)
    optimizer = torch.optim.Adam(bridge.parameters(), lr=1e-3)
    cfg = {"source": {"id": "tiny-a", "revision": "a" * 40},
           "target": {"id": "tiny-b", "revision": "b" * 40}}
    with torch.no_grad():
        ca, cb = prefill(a, [1, 2, 3]), prefill(b, [1, 2, 3])
        teacher = continue_logits(b, [4, 5], cb).logits

    def step(module, opt):
        opt.zero_grad(set_to_none=True)
        loss = kl(teacher, continue_logits(b, [4, 5], module(ca, a, b)).logits)
        loss.backward()
        opt.step()
        return float(loss.detach())

    step(bridge, optimizer)
    path = tmp_path / "bridge.pt"
    save_checkpoint(path, bridge, cfg, "data-hash", optimizer, 1)
    expected_loss = step(bridge, optimizer)
    restored, saved = load_checkpoint(path, a, b, cfg)
    opt = torch.optim.Adam(restored.parameters(), lr=1e-3)
    opt.load_state_dict(saved["optimizer"])
    assert step(restored, opt) == expected_loss
    for p, q in zip(bridge.parameters(), restored.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    changed = copy.deepcopy(cfg)
    changed["target"]["revision"] = "c" * 40
    with pytest.raises(ValueError, match="mismatch"):
        load_checkpoint(path, a, b, changed)


def test_scoring_and_leakage():
    assert not answerable("UNANSWERABLE")
    assert not answerable("The answer is not found in the document.", "NA")
    assert answerable("September 5, 2023.", "The event occurred on September 5, 2023.")
    assert score("The RED, fox!", ["red fox"]) == {"em": 1, "f1": 1}
    assert score("red fox", ["red bird"])["f1"] == 0.5
    rows = [dict(example_id="1", document_id="same", context_text="a", context_sha256=digest("a"), split="dev"),
            dict(example_id="2", document_id="same", context_text="b", context_sha256=digest("b"), split="test")]
    with pytest.raises(ValueError, match="leakage"):
        audit(rows)


def test_bootstrap_is_paired_and_zero_denominator_is_flagged():
    rows = [dict(source_name="debug", length_variant=256, document_id=str(i), method=m,
                 em=0.5, f1=0.5) for i in range(4) for m in ("native", "no_context", "identity")]
    result = summarize(rows, draws=50)["debug/256"]["metrics"]["em"]["identity"]
    assert result["recovered_context_benefit"] is None
    assert result["delta_native_ci95"] == [0, 0]
    rows[-1]["f1"] = 1
    assert summarize(rows, draws=50) == summarize(rows, draws=50)
    with pytest.raises(ValueError, match="Unpaired"):
        summarize(rows[:-1], draws=50)


def test_matmul_estimate_matches_torch_profiler(pair):
    _, b = pair
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad(), torch.profiler.profile(with_flops=True) as prof:
        b(ids, logits_to_keep=1)
    measured = sum(event.flops for event in prof.key_averages() if event.key in ("aten::mm", "aten::bmm", "aten::addmm"))
    # Include the tiny rotary frequency outer product, but exclude elementwise ops.
    assert measured == model_flops(b.config, 4, logits=1)
