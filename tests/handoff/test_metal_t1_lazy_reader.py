"""CPU algebra/eligibility checks; no shader compilation or MPS runtime calls."""
import importlib.util
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

SCRIPTS=Path(__file__).resolve().parents[2]/'scripts'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('metal_t1_candidate',SCRIPTS/'metal_t1_lazy_reader.py')
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
smoke_spec=importlib.util.spec_from_file_location('metal_t1_smoke',SCRIPTS/'smoke_metal_t1_lazy_reader.py')
smoke=importlib.util.module_from_spec(smoke_spec);smoke_spec.loader.exec_module(smoke)
from no_distillation_chunked_reader import ChunkedLazyAttention

torch.set_num_threads(2)


def example(n=19,r=7,route='balanced',positions='standard',strided=False,dtype=torch.float64,full=False):
    gen=torch.Generator(device='cpu').manual_seed(137+n+r)
    h,hq,e,ds,dt,hs=(8,16,4,128,128,8) if full else (2,4,3,6,8,3)
    def rand(*shape):return torch.randn(shape,generator=gen,dtype=dtype,device='cpu')*.3
    q=rand(1,hq,1,dt)
    sk,sv=rand(1,hs,n,ds),rand(1,hs,n,ds)
    km,vm=rand(h,e,ds,dt),rand(h,e,ds,dt)
    kb,vb=rand(h,e,dt),rand(h,e,dt)
    nk,nv=rand(1,h,r,dt),rand(1,h,r,dt)
    routes=torch.stack([(torch.arange(n)+j)%e for j in range(h)])[None].to(torch.int16)
    if route=='single':routes.zero_()
    if route=='skewed':routes[...,max(1,n-2):]=e-1;routes[...,:max(1,n-2)]=0
    heads=torch.stack([(torch.arange(e)+j)%hs for j in range(h)])
    pp=torch.arange(n,dtype=torch.int64)
    np=torch.arange(n,n+r,dtype=torch.int64)
    qp=torch.tensor([n+r-1],dtype=torch.int64)
    if positions=='masked':
        pp=pp*3+11;np=torch.arange(r,dtype=torch.int64)*2+4
        qp=torch.tensor([max(12,n)],dtype=torch.int64)
    if positions=='native_only':pp=pp+10000;np=torch.arange(r,dtype=torch.int64);qp=torch.tensor([max(0,r//2)],dtype=torch.int64)
    if strided:
        sk=rand(1,hs,ds,n).transpose(-1,-2);sv=rand(1,hs,ds,n).transpose(-1,-2)
        km=rand(h,e,dt,ds).transpose(-1,-2);vm=rand(h,e,dt,ds).transpose(-1,-2)
        if r:nk=rand(1,h,dt,r).transpose(-1,-2);nv=rand(1,h,dt,r).transpose(-1,-2)
    args=(q,sk,sv,routes,heads,km,kb,vm,vb,nk,nv)
    kwargs=dict(query_positions=qp,prefix_positions=pp,native_positions=np,scaling=dt**-.5)
    return args,kwargs


@pytest.mark.parametrize('n,r',[(1,0),(2,1),(19,7),(129,0),(263,131)])
@pytest.mark.parametrize('route',['balanced','single','skewed'])
@pytest.mark.parametrize('positions',['standard','masked'])
def test_staged_cpu_algebra_matches_frozen_chunked(n,r,route,positions):
    args,kwargs=example(n,r,route,positions)
    snapshots=[x.clone() for x in args]
    expected=ChunkedLazyAttention()(*args,**kwargs)
    actual=candidate.staged_t1_cpu_reference(*args,**kwargs,block_size=7)
    torch.testing.assert_close(actual,expected,rtol=2e-12,atol=2e-12,equal_nan=True)
    for x,copy in zip(args,snapshots):assert torch.equal(x,copy)


def test_native_only_mask_and_strided_non_square_maps():
    args,kwargs=example(17,13,'skewed','native_only',True)
    assert not args[1].is_contiguous() and not args[5].is_contiguous()
    expected=ChunkedLazyAttention()(*args,**kwargs)
    actual=candidate.staged_t1_cpu_reference(*args,**kwargs,block_size=3)
    torch.testing.assert_close(actual,expected,rtol=2e-12,atol=2e-12)
    assert torch.isfinite(actual).all()


def test_one_joint_normalizer_not_per_expert_softmax():
    args,kwargs=example(19,7)
    args=list(args);args[6]=args[6].clone();args[6][:,0]+=6
    expected=ChunkedLazyAttention()(*args,**kwargs)
    actual=candidate.staged_t1_cpu_reference(*args,**kwargs,block_size=2)
    torch.testing.assert_close(actual,expected,rtol=2e-12,atol=2e-12)


def test_fully_masked_row_retains_reference_nan_behavior():
    args,kwargs=example(5,0)
    kwargs['query_positions']=torch.tensor([-100])
    assert torch.isnan(ChunkedLazyAttention()(*args,**kwargs)).all()
    assert torch.isnan(candidate.staged_t1_cpu_reference(*args,**kwargs)).all()


def test_cpu_fallback_never_compiles_and_preserves_reference(monkeypatch):
    def prohibited(*a,**k):raise AssertionError('CPU test attempted shader compilation')
    monkeypatch.setattr(torch.mps,'compile_shader',prohibited)
    args,kwargs=example()
    reader=candidate.MetalT1LazyAttention()
    with torch.no_grad():actual=reader(*args,**kwargs)
    torch.testing.assert_close(actual,ChunkedLazyAttention()(*args,**kwargs),rtol=0,atol=0)
    assert reader.library is None and reader.stats['metal_calls']==0 and reader.stats['fallback_device']==1
    reader.clear();assert not reader.reference.cache and not reader.workspaces


def test_grad_enabled_path_delegates_without_silent_detach(monkeypatch):
    monkeypatch.setattr(torch.mps,'compile_shader',lambda *a:(_ for _ in ()).throw(AssertionError('compile')))
    args,kwargs=example(7,3)
    args=list(args);args[0]=args[0].requires_grad_()
    reader=candidate.MetalT1LazyAttention();out=reader(*args,**kwargs)
    out.sum().backward()
    assert reader.stats['fallback_grad_enabled']==1 and args[0].grad is not None


def test_gates_retain_frozen_inference_rejection():
    args,kwargs=example()
    with pytest.raises(ValueError,match='inference only'):
        candidate.MetalT1LazyAttention()(*args,**kwargs,gates=torch.ones(1))


@pytest.mark.parametrize('change,reason',[
    ('query_t','query_shape'),('query_dtype','dtype'),('map_stride','layout'),
    ('source_heads','route_head_shape'),('query_position_dtype','query_positions'),
    ('native_position_shape','native_positions'),('scaling','scaling'),('query_stride','layout')])
def test_metadata_guards_without_claiming_gpu_validation(change,reason):
    args,kwargs=example(3,2,dtype=torch.float32,full=True)
    args=list(args)
    if change=='query_t':args[0]=args[0].expand(1,16,2,128)
    if change=='query_dtype':args[0]=args[0].double()
    if change=='map_stride':args[5]=args[5].transpose(-1,-2)
    if change=='source_heads':args[4]=args[4][:,:3]
    if change=='query_position_dtype':kwargs['query_positions']=kwargs['query_positions'].int()
    if change=='native_position_shape':kwargs['native_positions']=torch.arange(3)
    if change=='scaling':kwargs['scaling']=.5
    if change=='query_stride':args[0]=torch.empty((1,16,1,256),dtype=torch.float32)[...,::2]
    assert candidate.layout_rejection(*args,**kwargs)==reason


def test_supported_metadata_is_not_a_gpu_execution_test():
    args,kwargs=example(3,0,dtype=torch.float32,full=True)
    assert candidate.layout_rejection(*args,**kwargs) is None
    reader=candidate.MetalT1LazyAttention()
    with torch.no_grad():reader(*args,**kwargs)
    assert reader.stats['metal_calls']==0 and reader.library is None


def test_multi_token_cpu_fallback_and_logical_workspace_accounting(monkeypatch):
    monkeypatch.setattr(torch.mps,'compile_shader',lambda *a:(_ for _ in ()).throw(AssertionError('compile')))
    args,kwargs=example(7,3)
    args=list(args);args[0]=args[0].expand(1,4,2,8).clone()
    kwargs['query_positions']=torch.tensor([8,9])
    reader=candidate.MetalT1LazyAttention()
    with torch.no_grad():actual=reader(*args,**kwargs)
    torch.testing.assert_close(actual,ChunkedLazyAttention()(*args,**kwargs),rtol=0,atol=0)
    memory=reader.memory_accounting()
    assert memory['additional_persistent_workspace_bytes']==0
    assert memory['unchanged_reference_packed_cache_logical_bytes']>0
    reader.workspaces['cpu_test_only']=(torch.zeros(5),torch.zeros(3,dtype=torch.int64))
    assert reader.memory_accounting()['additional_persistent_workspace_bytes']==44
    reader.clear();assert reader.memory_accounting()['unchanged_reference_packed_cache_logical_bytes']==0


def test_default_smoke_is_a_no_torch_no_output_dry_run(tmp_path):
    result=subprocess.run([sys.executable,str(SCRIPTS/'smoke_metal_t1_lazy_reader.py'),'--mode','qa-all'],
                          cwd=tmp_path,capture_output=True,text=True,check=True)
    value=json.loads(result.stdout)
    assert value['status']=='prepared_not_executed' and value['torch_imported'] is False
    assert not list(tmp_path.iterdir())


def test_live_natural64_pid_rejects_before_import_or_writes(tmp_path):
    code=f'''import importlib.util,sys,json,os
from pathlib import Path
spec=importlib.util.spec_from_file_location("smoke",{str(SCRIPTS/'smoke_metal_t1_lazy_reader.py')!r})
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.ROOT=Path({str(tmp_path)!r})
try:
    m.execution_guard(999999999,os.getpid())
except RuntimeError as error:
    print(json.dumps(dict(error=str(error),torch_imported='torch' in sys.modules)))
    sys.exit(2)
raise AssertionError('Live process was not rejected')
'''
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    value=json.loads(result.stdout)
    assert result.returncode==2 and 'Natural64 predecessor is live' in value['error'] and value['torch_imported'] is False
    assert not list(tmp_path.iterdir())


def test_absent_pid_requires_both_successful_terminals_and_records_hashes(tmp_path,monkeypatch):
    monkeypatch.setattr(smoke,'ROOT',tmp_path)
    monkeypatch.setattr(smoke.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1))
    natural=tmp_path/'reports/2026-11-28-autoresearch-natural64-launch/execution.jsonl'
    context=tmp_path/'reports/2026-11-28-autoresearch/context-execution.jsonl'
    for path,stage in [(natural,'natural64_decision_ready'),(context,'context_decision_ready')]:
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(dict(stage=stage))+'\n')
    result=smoke.execution_guard(31909,33400)
    assert set(result)=={'Natural64','Context'} and result['Natural64']['event_log_sha256']==smoke.sha(natural)
    natural.write_text(json.dumps(dict(stage='natural64_stage_terminal'))+'\n')
    with pytest.raises(RuntimeError,match='Natural64 plan did not complete'):smoke.execution_guard(31909,33400)


@pytest.mark.parametrize('returncode',[0,2])
def test_pid_check_accepts_only_exact_absence(returncode,monkeypatch):
    monkeypatch.setattr(smoke.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=returncode))
    with pytest.raises(RuntimeError,match='Natural64 predecessor is live or absence check failed'):
        smoke.execution_guard(31909,33400)


def test_stage_progression_rejects_missing_failed_or_changed_prior_parity(tmp_path,monkeypatch):
    monkeypatch.setattr(smoke,'SPRINT',tmp_path)
    args=argparse.Namespace(mode='qa-two',run_tag='candidate',checkpoint='final',campaign_tag='v1')
    pins={'reader.py':'fixed'};folder=tmp_path/'reader-prototypes/candidate/random-final'
    with pytest.raises(FileNotFoundError):smoke.require_prior_parity(args,pins)
    folder.mkdir(parents=True)
    identity=dict(source_sha256=pins,run_tag='candidate',campaign_tag='v1',checkpoint='final')
    summary=dict(status='complete',mode='random',result=dict(cases=9,all_close=True,inputs_unchanged=True,
        reader_stats=dict(metal_calls=8,fallback_layout=1)))
    (folder/'identity.json').write_text(json.dumps(identity));(folder/'summary.json').write_text(json.dumps(summary))
    assert set(smoke.require_prior_parity(args,pins))=={'random'}
    with pytest.raises(RuntimeError,match='code/selection differs'):smoke.require_prior_parity(args,{'reader.py':'changed'})
    summary['result']['reader_stats']['metal_calls']=0;(folder/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(RuntimeError,match='coverage'):smoke.require_prior_parity(args,pins)
    summary['result']['reader_stats']['metal_calls']=8;(folder/'summary.json').write_text(json.dumps(summary))
    (folder/'FAILED.json').write_text('{}')
    with pytest.raises(RuntimeError,match='did not complete'):smoke.require_prior_parity(args,pins)
