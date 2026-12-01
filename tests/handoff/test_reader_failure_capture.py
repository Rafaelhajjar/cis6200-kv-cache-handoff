"""Diagnostic reconstructions must match actual Qwen attention before use."""
import sys
from pathlib import Path
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from capture_reader_failures import capture,materialize
from cis6200_llm_research.handoff.models import prefill,continue_logits
from cis6200_llm_research.handoff.architecture_routed_lazy import RoutedLazyBridge


def test_captured_query_cache_reconstruct_actual_gqa_attention():
    torch.manual_seed(6)
    cfg=Qwen3Config(vocab_size=50,hidden_size=32,intermediate_size=48,
                   num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8)
    model=Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
    with torch.no_grad():
        native=prefill(model,[1,2,3,4,5])
        logits,layers=capture(model,[6,7,8],native,[1,2],[2,3],True)
        expected=continue_logits(model,[6,7,8],native).logits
        torch.testing.assert_close(logits,expected)
        for layer in layers:
            assert layer['reconstruction_max_error']<1e-6
            torch.testing.assert_close(layer['attention_weights'].sum(-1),torch.ones(1,4,2))
            assert layer['query'].shape==(1,4,2,8)
        bridge=RoutedLazyBridge(cfg,cfg,dict(experts_per_head=2,checkpoint_reader=False)).eval().requires_grad_(False)
        state=bridge.compile(native,model,model,[1,2,3,4,5])
        mapped=materialize(bridge,state)
        ordinary=continue_logits(model,[6,7,8],mapped).logits
        lazy,_=bridge.continue_logits(model,[6,7,8],state)
        torch.testing.assert_close(ordinary,lazy,atol=1e-6,rtol=1e-5)
