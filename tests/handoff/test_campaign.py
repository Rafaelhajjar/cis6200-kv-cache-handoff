import importlib.util
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.models import freeze, generate, prefill, continue_logits


def campaign():
    path = Path(__file__).resolve().parents[2] / 'scripts/run_four_baselines.py'
    spec = importlib.util.spec_from_file_location('campaign_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CFG = dict(max_new_tokens=4)
    return module


def tiny():
    torch.set_num_threads(1)
    torch.manual_seed(13)
    config = Qwen3Config(hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                         vocab_size=48, max_position_embeddings=128, eos_token_id=47)
    config._attn_implementation = 'eager'
    return freeze(Qwen3ForCausalLM(config))


class Tokenizer:
    def decode(self, ids, **kwargs):
        return ' '.join(map(str, ids))

    def encode(self, text, **kwargs):
        return [int(s) for s in text.split()]


def test_instrumented_generation_matches_existing_generation_and_preserves_cache():
    c, model, tokenizer = campaign(), tiny(), Tokenizer()
    with torch.no_grad():
        cache = prefill(model, [1, 2, 3, 4])
        expected = generate(model, tokenizer, [6, 7], cache, 4)
        result = c.generate_trace(model, tokenizer, [6, 7], cache)
        assert result['token_ids'] == expected[1]
        torch.testing.assert_close(result['first_logits'], expected[2][0], atol=0, rtol=0)
        assert len(result['token_trace']['entropy']) == len(result['token_ids'])
        assert cache[0][0].shape[-2] == 4


def test_gold_probe_aligns_first_and_subsequent_answer_tokens():
    c, model, tokenizer = campaign(), tiny(), Tokenizer()
    prefix, query, answer = [1, 2, 3], [8, 9], [12, 13]
    with torch.no_grad():
        cache = prefill(model, prefix)
        logits, diagnostic = c.gold_probe(model, tokenizer, {'answers': ['12 13']}, query, cache)
        whole = continue_logits(model, prefix + query + answer[:-1]).logits[0, len(prefix) + len(query) - 1:]
        torch.testing.assert_close(logits, whole, atol=1e-6, rtol=1e-5)
        expected = whole.log_softmax(-1)[torch.arange(2), answer]
        torch.testing.assert_close(torch.tensor(diagnostic['gold_logprob']), expected, atol=1e-6, rtol=1e-5)
        metrics = c.cache_diagnostics(cache, cache)
        assert all(v == 0 for layer in metrics['layers'] for kind in ('K', 'V') for v in layer[kind]['nmse'])
