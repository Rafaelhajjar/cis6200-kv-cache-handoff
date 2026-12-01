"""Scientific-boundary checks for the new reconstruction-only comparison."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen3Config

PATH=Path(__file__).resolve().parents[2]/"scripts/run_no_distillation_comparison.py"
spec=importlib.util.spec_from_file_location("no_distillation",PATH)
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_post_rope_fixed_and_dense_recover_same_affine_data():
    torch.manual_seed(12)
    heads,positions,dim=2,100,4
    x=tuple(torch.randn(heads,positions,dim) for _ in range(2))
    weights=[torch.randn(heads,dim,dim) for _ in range(2)]
    biases=[torch.randn(heads,1,dim) for _ in range(2)]
    y=tuple(x[k]@weights[k]+biases[k] for k in range(2))
    for layout in ("headwise","dense"):
        module=runner.PostRopeMap(heads,dim,[[0]],layout)
        runner.fit_map(module,(x,),(y,),pseudoinverse=True)
        actual=module((tuple(t[None] for t in x),))
        for a,b in zip(actual[0],y):
            torch.testing.assert_close(a[0],b,atol=2e-5,rtol=2e-5)


def test_hard_route_loss_and_gradients_use_selected_expert_forward():
    torch.manual_seed(4)
    h,e,n,d=2,3,16,4
    xk,xv=[torch.randn(h,e,n,d) for _ in range(2)]
    yk,yv=[torch.randn(h,n,d) for _ in range(2)]
    params=[torch.randn(h,e,d,d,requires_grad=True),torch.randn(h,e,d,requires_grad=True),
            torch.randn(h,e,d,d,requires_grad=True),torch.randn(h,e,d,requires_grad=True),
            torch.randn(h,e,2*d,requires_grad=True),torch.randn(h,e,requires_grad=True)]
    soft_loss=runner.expected_hard_mse(xk,xv,yk,yv,*params)
    hard_loss=runner.expected_hard_mse(xk,xv,yk,yv,*params,straight_through=False)
    torch.testing.assert_close(soft_loss,hard_loss)
    soft_loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert params[-2].grad.abs().sum()>0


def test_sampled_rope_resets_positions_per_document():
    config=Qwen3Config(hidden_size=16,num_hidden_layers=1,num_attention_heads=2,
        num_key_value_heads=2,head_dim=8,intermediate_size=32)
    k=torch.ones(2,4,8)
    payload=dict(source=((k,k),),target=((k,k),),
        provenance=[dict(positions=[0,3]),dict(positions=[0,3])])
    source,target=runner.sampled_post_rope(payload,config)
    torch.testing.assert_close(source[0][0][:,0],source[0][0][:,2])
    torch.testing.assert_close(source[0][0][:,1],source[0][0][:,3])
    assert not torch.allclose(source[0][0][:,0],source[0][0][:,1])
    torch.testing.assert_close(source[0][0],target[0][0])
