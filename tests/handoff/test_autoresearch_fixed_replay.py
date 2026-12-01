"""CPU parity, logical-position and identical-workload timing contracts."""
from pathlib import Path
import sys
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from run_no_distillation_comparison import PostRopeMap
from autoresearch_dense_reader import DenseQABridge
from autoresearch_fixed_replay import replay_native,replay_bridge,modelled_amortization,parse_question_counts
from cis6200_llm_research.handoff.models import freeze,prefill,continue_logits


class Tokenizer:
    def decode(self,tokens,**kwargs):return ' '.join(map(str,tokens))


@pytest.mark.parametrize('forced',[[8],[8,2,9,2]])
def test_native_and_factorized_replay_match_full_forced_logits_and_tail_positions(forced):
    torch.manual_seed(28)
    cfg=Qwen3Config(vocab_size=31,hidden_size=32,intermediate_size=48,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,eos_token_id=2)
    cfg._attn_implementation='sdpa'
    b=freeze(Qwen3ForCausalLM(cfg))
    mapper=PostRopeMap(2,8,[[0],[1]],'dense')
    with torch.no_grad():
        for w in mapper.weights:w.copy_(torch.eye(16)[None])
    bridge=DenseQABridge(mapper,cfg,cfg).eval().requires_grad_(False)
    prefix,suffix=[1,3,4,5,6],[7,8,9]
    with torch.no_grad():
        source=prefill(b,prefix)
        state=bridge.compile(source,b,b,prefix)
        expected=continue_logits(b,suffix+forced[:-1],source).logits[:,len(suffix)-1:].argmax(-1)[0].tolist()
        traces=[]
        handle=b.register_forward_pre_hook(lambda module,args,kwargs:traces.append(kwargs['cache_position'].tolist()),with_kwargs=True)
        try:
            native=replay_native(b,Tokenizer(),suffix,source,forced)
            native_positions=list(traces);traces.clear()
            factored=replay_bridge(bridge,b,Tokenizer(),suffix,state,forced)
            bridge_positions=list(traces)
        finally:handle.remove()
    assert native[1]==factored[1]==forced
    assert native[2]==factored[2]==expected
    wanted=[list(range(len(prefix),len(prefix)+len(suffix)))]+[[len(prefix)+len(suffix)+i] for i in range(len(forced)-1)]
    assert native_positions==bridge_positions==wanted
    for result in (native,factored):
        timing=result[3]
        assert timing['consumed_suffix_and_forced_tokens']==len(suffix)+len(forced)-1
        assert len(timing['observed_argmax_ids'])==len(forced)
        assert timing['generation_seconds']>=timing['query_first_token_seconds']
    # The middle EOS did not end the four-token workload early.
    assert len(native_positions)==len(forced)


def test_question_amortization_pays_prefix_once_for_both_transferred_and_native():
    counts=parse_question_counts('16,1,4')
    assert counts==[1,4,16]
    transfer=modelled_amortization(2.,.5,3.,counts)
    native=modelled_amortization(4.,.5,None,counts)
    assert transfer[-1]['total_seconds_from_existing_A_cache']==10.
    assert transfer[-1]['total_seconds_including_source_A_prefill']==13.
    assert native[-1]['total_seconds_from_existing_A_cache']==12.
    assert native[-1]['total_seconds_including_source_A_prefill']==12.
    for bad in ('','0','1,1','a'):
        with pytest.raises(ValueError):parse_question_counts(bad)


def test_postrun_primary_token_join_requires_full_coverage_and_reports_mismatch(tmp_path):
    import hashlib,json
    from autoresearch_fixed_replay import compare_primary_tokens
    campaign=tmp_path/'lazy_mixed-v1'
    evaluation=campaign/'evaluate-validation-final'
    benchmark=campaign/'benchmark-validation-final-d8-t64'
    evaluation.mkdir(parents=True);(benchmark/'records').mkdir(parents=True)
    dump=lambda path,value:Path(path).write_text(json.dumps(value))
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    dump(campaign/'identity.json',dict(config='fixture'))
    (campaign/'final.pt').write_bytes(b'fixture checkpoint bytes; never loaded')
    identity=dict(arm='lazy_mixed',timing_mode='free',selected_examples=['x'],repetitions=2,
        checkpoint='final',split='validation',native_B_included=False,
        training_identity_sha256=digest(campaign/'identity.json'),checkpoint_sha256=digest(campaign/'final.pt'))
    dump(benchmark/'identity.json',identity)
    ih=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    dump(evaluation/'summary.json',dict(status='evaluation_complete',checkpoint='final',split='validation',count=1))
    dump(campaign/'evaluate-summary.json',dict(models_unchanged=True))
    primary=dict(example_id='x',document_id='d',length_variant=256,prediction='42',token_ids=[4,2],answers=['42'],em=1.,f1=1.)
    dump(evaluation/'x.json',primary)
    for repetition in (0,1):
        dump(benchmark/'records'/f'{repetition}.json',dict(identity_sha256=ih,conditions=[dict(primary,
            method='lazy_mixed',repetition=repetition)]))
    dump(benchmark/'summary.json',dict(status='complete',count=2))
    result=compare_primary_tokens(benchmark,evaluation,'lazy_mixed')
    assert result['status']=='complete_match' and result['expected_comparisons']==2
    changed=dict(primary,method='lazy_mixed',repetition=1,token_ids=[9,2])
    dump(benchmark/'records/1.json',dict(identity_sha256=ih,conditions=[changed]))
    assert compare_primary_tokens(benchmark,evaluation,'lazy_mixed')['status']=='mismatch'
    (benchmark/'records/1.json').unlink()
    assert compare_primary_tokens(benchmark,evaluation,'lazy_mixed')['status']=='incomplete'
    identity['timing_mode']='gold-replay';dump(benchmark/'identity.json',identity)
    with pytest.raises(ValueError,match='supplied labels'):
        compare_primary_tokens(benchmark,evaluation,'lazy_mixed')
