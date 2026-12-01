"""Behavioral tests for sequential reusable-prefix inference, CPU only."""
import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'src')]
import torch,pytest
from transformers import Qwen3Config,Qwen3ForCausalLM
from cis6200_llm_research.handoff import models
from baseline_quality_cost import serving as s,mechanisms as m

@torch.no_grad()
def test_reusable_prefix_sequential_logits_and_reset():
    torch.manual_seed(93)
    b=Qwen3ForCausalLM(Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8)).eval().requires_grad_(False)
    prefix=models.prefill(b,[4,5,6,7]);saved=tuple(tuple(t.clone() for t in p) for p in prefix)
    cache=s.reusable_prefix(prefix,12)
    storage=[(l.key_buffer.data_ptr(),l.value_buffer.data_ptr()) for l in cache.layers]
    for suffix,history in [([8,9,10],[11,12,13,14]),([20],[23]),([8,9,10],[11,12,13,14])]:
        for layer in cache.layers:
            layer.key_buffer[...,4:,:].fill_(float('nan'));layer.value_buffer[...,4:,:].fill_(float('nan'))
        expected=m.continue_tokens(b,suffix,prefix,keep=1);s.reset_prefix(cache);actual=s.forward_ids(b,suffix,cache)
        torch.testing.assert_close(actual.logits,expected.logits,atol=2e-7,rtol=2e-6)
        for token in history[:-1]:
            expected=s.forward_ids(b,[token],expected.past_key_values);actual=s.forward_ids(b,[token],actual.past_key_values)
            torch.testing.assert_close(actual.logits,expected.logits,atol=2e-7,rtol=2e-6)
        for layer,original in zip(cache.layers,saved):
            torch.testing.assert_close(layer.key_buffer[...,:4,:],original[0],rtol=0,atol=0)
            torch.testing.assert_close(layer.value_buffer[...,:4,:],original[1],rtol=0,atol=0)
        assert storage==[(l.key_buffer.data_ptr(),l.value_buffer.data_ptr()) for l in cache.layers]
    assert all(torch.equal(x,y) for p,q in zip(prefix,saved) for x,y in zip(p,q))
    with pytest.raises(ValueError,match='capacity'):s.forward_ids(b,list(range(20)),cache)

@torch.no_grad()
def test_forced_replay_really_sequential_and_full_vocabulary():
    torch.manual_seed(93)
    b=Qwen3ForCausalLM(Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8)).eval().requires_grad_(False)
    prefix=models.prefill(b,[4,5]);cache=s.reusable_prefix(prefix,16);calls=[];sizes=[]
    first=b.register_forward_pre_hook(lambda mod,args,kw:calls.append(kw['input_ids'].shape[-1]),with_kwargs=True)
    second=b.lm_head.register_forward_hook(lambda mod,args,out:sizes.append(out.shape[-1]))
    try:
        decisions,cache=s.forced_replay(b,[8,9,10],[11,12,13,151645],cache)
        one,_=s.forced_replay(b,[8,9,10],[151645],cache)
    finally:first.remove();second.remove()
    assert calls==[3,1,1,1,3] and sizes==[128]*5 and decisions.shape==(4,) and one.shape==(1,)
    prepared=s.reusable_prefix(prefix,16,identity=('doc1','weights1','ordinary'))
    with pytest.raises(ValueError,match='identity'):
        s.generate_prefix(b,None,[8],None,prepared=prepared,expected_identity=('doc2','weights1','ordinary'))
