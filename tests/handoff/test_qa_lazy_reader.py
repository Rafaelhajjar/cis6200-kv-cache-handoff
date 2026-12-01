"""The new kernel must preserve the original router and map gradients."""
from pathlib import Path
import sys
import pytest
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from qa_lazy_reader import QALazyAttention
from cis6200_llm_research.handoff.architecture_routed_lazy import lazy_affine_attention
from cis6200_llm_research.handoff.architecture_routed_lazy import RoutedLazyBridge
from cis6200_llm_research.handoff.models import freeze,prefill
from transformers import Qwen3Config,Qwen3ForCausalLM
from run_lazy_qa_gate import gold_objective


@pytest.mark.parametrize('native_length',[0,3])
@pytest.mark.parametrize('batch',[1,2])
def test_batched_training_matches_original_forward_and_all_gradients(native_length,batch):
    torch.manual_seed(620005)
    h,e,g,n,t,ds,dt=2,3,2,7,3,4,5
    def rand(*shape):return torch.randn(*shape,dtype=torch.float64,requires_grad=True)
    q=rand(batch,h*g,t,dt);sk=rand(batch,4,n,ds);sv=rand(batch,4,n,ds)
    km=rand(h,e,ds,dt);vm=rand(h,e,ds,dt);kb=rand(h,e,dt);vb=rand(h,e,dt)
    nk=rand(batch,h,native_length,dt);nv=rand(batch,h,native_length,dt)
    raw=rand(batch,h,n,e);soft=raw.softmax(-1);routes=raw.argmax(-1).to(torch.int16)
    gates=F.one_hot(routes.long(),e).to(soft)+(soft-soft.detach())
    heads=torch.tensor([[0,2,3],[1,0,2]])
    kwargs=dict(query_positions=torch.tensor([[2,9,14]]).expand(batch,-1),
                prefix_positions=torch.arange(n)*2,native_positions=torch.arange(native_length)+12,
                scaling=.37,gates=gates)
    args=(q,sk,sv,routes,heads,km,kb,vm,vb,nk,nv)
    expected=lazy_affine_attention(*args,**kwargs);actual=QALazyAttention()(*args,**kwargs)
    torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-11)
    probe=torch.randn_like(expected)
    params=(q,sk,sv,km,kb,vm,vb,raw)+((nk,nv) if native_length else ())
    a=torch.autograd.grad((actual*probe).sum(),params,retain_graph=True)
    b=torch.autograd.grad((expected*probe).sum(),params)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-10)


def test_gold_qa_loss_reaches_maps_and_router_with_frozen_models_and_eos(monkeypatch):
    import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
    monkeypatch.setattr(implementation,'lazy_affine_attention',QALazyAttention())
    torch.manual_seed(8)
    cfg=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
                   num_attention_heads=4,num_key_value_heads=2,head_dim=8)
    a,b=[freeze(Qwen3ForCausalLM(cfg)) for _ in range(2)]
    bridge=RoutedLazyBridge(cfg,cfg,dict(experts_per_head=2,checkpoint_reader=True)).train()
    with torch.no_grad():source=prefill(a,[1,2,3,4])
    row=dict(prefix_ids=[1,2,3,4],suffix_ids=[5,6,7],gold_ids=[8,9,2])
    loss,logits=gold_objective(bridge,a,b,row,source)
    assert logits.shape==(1,3,40)
    expected=F.cross_entropy(logits.reshape(-1,40),torch.tensor([8,9,2]))
    torch.testing.assert_close(loss,expected)
    loss.backward()
    assert all(p.grad is None for model in (a,b) for p in model.parameters())
    for p in (bridge.key_maps,bridge.value_maps,bridge.router_weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
