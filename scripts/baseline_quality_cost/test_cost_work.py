"""Regression checks for excluded diagnostics and real sequential replay."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import sys,time
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'src')]
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from baseline_quality_cost import cost_work as w

def native_work():
    torch.manual_seed(73);torch.set_num_threads(2)
    b=Qwen3ForCausalLM(Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8)).eval().requires_grad_(False)
    work=w.Work.__new__(w.Work);work.mode='native_B';work.id='native_B';work.target=work.b=b;work.a=None
    work.module=None;work.optimized=True;work.raw=False;work.tokenizer=None
    work.direct=SimpleNamespace(stats=Counter(),scratch={});work.spec={'checkpoint':{'sha256':'fixed-fixture'}}
    return work

def test_controlled_cost_executes_suffix_then_Lminus1_full_vocab_steps():
    work=native_work();calls=[];vocab=[]
    first=work.b.register_forward_pre_hook(lambda mod,args,kwargs:calls.append(kwargs['input_ids'].shape[-1]),with_kwargs=True)
    second=work.b.lm_head.register_forward_hook(lambda mod,args,out:vocab.append(out.shape[-1]))
    rows=[{'document_id':'d','example_id':'q1','prefix_ids':[4,5,6],'suffix_ids':[7,8,9],'gold_ids':[10,11,151645]},
          {'document_id':'d','example_id':'q2','prefix_ids':[4,5,6],'suffix_ids':[12],'gold_ids':[151645]}]
    try:result=w.workload(work,rows,'full-pipeline',True)
    finally:first.remove();second.remove()
    assert calls==[3,1,1,1] and vocab==[128]*4
    assert [r['subsequent_token_transitions'] for r in result['records']]==[2,0]
    assert [len(r['greedy_decision_ids']) for r in result['records']]==[3,1]
    assert result['records'][1]['decode_seconds_per_transition'] is None

def test_document_timer_excludes_all_storage_diagnostics(monkeypatch):
    work=native_work();real=w.unique_bytes
    def slow(values):time.sleep(.03);return real(values)
    monkeypatch.setattr(w,'unique_bytes',slow)
    rows=[{'document_id':'d','example_id':f'q{i}','prefix_ids':[4,5,6],'suffix_ids':[7,8],'gold_ids':[10,151645]} for i in range(2)]
    started=time.perf_counter();result=w.workload(work,rows,'full-pipeline',True);elapsed=time.perf_counter()-started
    assert elapsed-result['document_workload_seconds']>.075
