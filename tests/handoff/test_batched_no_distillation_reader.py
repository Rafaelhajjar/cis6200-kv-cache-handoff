import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from no_distillation_batched_reader import BatchedLazyAttention
from no_distillation_chunked_reader import ChunkedLazyAttention
from cis6200_llm_research.handoff.architecture_routed_lazy import lazy_affine_attention


@pytest.mark.parametrize('tail',[0,3])
@pytest.mark.parametrize('batch',[1,2])
@pytest.mark.parametrize('reader_class',[BatchedLazyAttention,ChunkedLazyAttention])
@pytest.mark.parametrize('length',[7,259])
def test_batched_reader_matches_original_with_gqa_biases_padding_and_causality(tail,batch,reader_class,length):
    torch.manual_seed(19)
    h,e,n,d,dt,g,t=2,3,length,4,6,2,3
    q=torch.randn(batch,h*g,t,dt,dtype=torch.float64)
    sk,sv=[torch.randn(batch,4,n,d,dtype=q.dtype) for _ in range(2)]
    routes=torch.randint(e,(batch,h,n));routes[0,0]=0
    heads=torch.tensor([[0,1,2],[1,2,3]])
    km,vm=[torch.randn(h,e,d,dt,dtype=q.dtype) for _ in range(2)]
    kb,vb=[torch.randn(h,e,dt,dtype=q.dtype) for _ in range(2)]
    nk,nv=[torch.randn(batch,h,tail,dt,dtype=q.dtype) for _ in range(2)]
    # Early queries mask some source and native positions; later queries see all.
    qp=torch.tensor([2,n,n+2])
    args=(q,sk,sv,routes,heads,km,kb,vm,vb,nk,nv)
    expected=lazy_affine_attention(*args,query_positions=qp)
    reader=reader_class()
    actual=reader(*args,query_positions=qp)
    torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(reader(*args,query_positions=qp),expected,atol=1e-11,rtol=1e-11)
    assert len(reader.cache)==1
    reader.clear()
    assert not reader.cache
