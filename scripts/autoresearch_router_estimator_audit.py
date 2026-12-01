"""CPU-only audit of existing hard-forward / soft-backward router derivatives."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import FunctionType,SimpleNamespace
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT/"src"))


def reader_function(inactive_cap=None):
    """Clone existing bytecode with a process-local cap constant; no file edit."""
    from qa_lazy_reader import QALazyAttention
    original=QALazyAttention.__call__
    if inactive_cap is None:return original
    namespace=dict(original.__globals__)
    namespace["math"]=SimpleNamespace(log=lambda value:4*inactive_cap)
    clone=FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    clone.__kwdefaults__=original.__kwdefaults__
    return clone


def replicated_case(length=1,inactive_score=1000.,cap=None):
    """Shared router parameter, repeated identical source entries, no native tail."""
    import torch
    from qa_lazy_reader import QALazyAttention
    theta=torch.tensor([1.,0.],dtype=torch.float32,requires_grad=True)
    soft=theta.softmax(-1)[None,None,None,:].expand(1,1,length,2)
    route=torch.zeros(1,1,length,dtype=torch.long)
    hard=torch.nn.functional.one_hot(route,2).float()
    gates=hard+(soft-soft.detach())
    sk=torch.zeros(1,2,length,1);sk[:,1]=inactive_score
    sv=torch.ones_like(sk);sv[:,1]=2.
    query=torch.ones(1,1,1,1)
    maps=torch.ones(1,2,1,1);bias=torch.zeros(1,2,1)
    native=torch.empty(1,1,0,1)
    out=reader_function(cap)(QALazyAttention(),query,sk,sv,route,torch.tensor([[0,1]]),
        maps,bias,maps,bias,native,native,query_positions=torch.tensor([length]),scaling=1.,gates=gates)
    out.sum().backward()
    return dict(length=length,inactive_score=inactive_score,cap=cap,hard_forward=float(out.detach().flatten()[0]),
                router_gradient=theta.grad.tolist(),router_gradient_norm=float(theta.grad.norm()))


def forward_gradient_case(cap=None,materialized=False):
    """Nontrivial selected attention with maps, query and native-tail gradients."""
    import torch
    from qa_lazy_reader import QALazyAttention
    generator=torch.Generator().manual_seed(620028)
    n,d=7,2
    query=torch.tensor([[[[1.,.3]]]],requires_grad=True)
    sk=torch.randn(1,2,n,d,generator=generator)*.2;sk[:,1,:,0]+=100.
    sv=torch.randn(1,2,n,d,generator=generator)
    km=torch.eye(d).reshape(1,1,d,d).repeat(1,2,1,1).requires_grad_()
    vm=(torch.eye(d).reshape(1,1,d,d).repeat(1,2,1,1)+torch.randn(1,2,d,d,generator=generator)*.1).requires_grad_()
    kb=torch.zeros(1,2,d,requires_grad=True);vb=torch.zeros(1,2,d,requires_grad=True)
    nk=torch.randn(1,1,1,d,generator=generator,requires_grad=True)
    nv=torch.randn(1,1,1,d,generator=generator,requires_grad=True)
    theta=torch.tensor([1.,0.],requires_grad=True)
    soft=theta.softmax(-1)[None,None,None,:].expand(1,1,n,2)
    route=torch.zeros(1,1,n,dtype=torch.long)
    gates=torch.nn.functional.one_hot(route,2).float()+(soft-soft.detach())
    if materialized:
        mk=sk[:,0]@km[0,0]+kb[0,0];mv=sv[:,0]@vm[0,0]+vb[0,0]
        keys=torch.cat((mk[:,None],nk),-2);values=torch.cat((mv[:,None],nv),-2)
        weights=(query@keys.transpose(-1,-2)).softmax(-1)
        out=weights@values
    else:
        out=reader_function(cap)(QALazyAttention(),query,sk,sv,route,torch.tensor([[0,1]]),
            km,kb,vm,vb,nk,nv,query_positions=torch.tensor([n]),scaling=1.,gates=gates)
    loss=(out*torch.tensor([.7,-.4])).sum()
    named=dict(query=query,key_maps=km,key_bias=kb,value_maps=vm,value_bias=vb,native_key=nk,native_value=nv)
    loss.backward()
    return dict(output=out.detach(),gradients={name:value.grad.detach() for name,value in named.items()},
                router_gradient=None if theta.grad is None else theta.grad.detach())


def run_audit():
    import torch
    torch.set_num_threads(2)
    default=forward_gradient_case()
    cap0=forward_gradient_case(0.)
    materialized=forward_gradient_case(materialized=True)
    comparisons={}
    for label,other in (("default_vs_cap0",cap0),("default_vs_materialized",materialized)):
        comparisons[label]=dict(output_max_abs=float((default["output"]-other["output"]).abs().max()),
            raw_gradient_max_abs={name:float((value-other["gradients"][name]).abs().max()) for name,value in default["gradients"].items()})
    current=[replicated_case(n) for n in (1,8,256,4096)]
    bounded=[replicated_case(n,cap=0.) for n in (1,8,256,4096)]
    cap=math.log(torch.finfo(torch.float32).max)/4
    p=math.exp(1)/(math.exp(1)+1)
    expected=math.sqrt(2)*p*(1-p)*math.exp(cap)
    return dict(scope="CPU tensor operations only, no LM or GPU",
        existing_float32_inactive_cap=cap,maximum_inactive_exponential=math.exp(cap),
        replication_current=current,replication_cap_zero=bounded,
        expected_router_gradient_norm_scalar_formula=expected,
        nontrivial_forward_and_gradient_parity=comparisons,
        nontrivial_router_gradient_norm=dict(default=float(default["router_gradient"].norm()),
            cap_zero=float(cap0["router_gradient"].norm())),
        interpretation="The existing normalization is length-normalized. Huge finite gradients can arise from the intended inactive-expert surrogate response; cap0 changes that biased surrogate without changing hard forward or raw map/query gradients in these probes.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True);args=parser.parse_args()
    result=run_audit()
    paths=["scripts/qa_lazy_reader.py","src/cis6200_llm_research/handoff/architecture_routed_lazy.py",
           "scripts/autoresearch_router_estimator_audit.py"]
    result["source_sha256"]={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"output":str(output),"comparisons":result["nontrivial_forward_and_gradient_parity"],
                      "router_norms":result["nontrivial_router_gradient_norm"]}))


if __name__=="__main__":main()

