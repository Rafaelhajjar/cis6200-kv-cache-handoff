"""CPU-only direct-source algebra and metadata tests; no MPS calls/compile."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
import torch

SCRIPTS=Path(__file__).resolve().parents[2]/'scripts';sys.path.insert(0,str(SCRIPTS))
from no_distillation_chunked_reader import ChunkedLazyAttention
from metal_direct_lazy_reader import MetalDirectLazyAttention,layout_rejection,staged_direct_cpu_reference,stride_metadata
spec=importlib.util.spec_from_file_location('direct_smoke',SCRIPTS/'smoke_metal_direct_lazy_reader.py')
smoke=importlib.util.module_from_spec(spec);spec.loader.exec_module(smoke)
torch.set_num_threads(2)


def example(t=2,n=19,r=7,route='balanced',mask='standard',strided=False,full=False):
    generator=torch.Generator(device='cpu').manual_seed(619+t+n+r)
    h,hq,e,ds,dt,hs=(8,16,4,128,128,8) if full else (2,4,3,6,8,3)
    dtype=torch.float32 if full else torch.float64
    def rand(*shape):return torch.randn(shape,generator=generator,dtype=dtype,device='cpu')*.3
    q=rand(1,hq,t,dt);sk,sv=rand(1,hs,n,ds),rand(1,hs,n,ds)
    km,vm=rand(h,e,ds,dt),rand(h,e,ds,dt);kb,vb=rand(h,e,dt),rand(h,e,dt)
    nk,nv=rand(1,h,r,dt),rand(1,h,r,dt)
    routes=torch.stack([(torch.arange(n)+j)%e for j in range(h)])[None].to(torch.int16)
    if route=='single':routes.zero_()
    if route=='skewed':routes[...,:max(1,n-2)]=0;routes[...,max(1,n-2):]=e-1
    heads=torch.stack([(torch.arange(e)+j)%hs for j in range(h)])
    pp=torch.arange(n);np=torch.arange(n,n+r);qp=torch.arange(n,n+t)
    if mask=='mixed':pp=pp*3+11;np=torch.arange(r)*2;qp=torch.arange(t)+max(0,n//2)
    if mask=='native_only':pp+=10000;np=torch.arange(r);qp=torch.arange(t)+max(0,r//2)
    if mask=='fully_masked':qp=torch.arange(t)-10000
    if strided:
        q=rand(1,t,hq,dt*2).transpose(1,2)[...,1::2]
        sk=rand(1,n,hs,ds*2).transpose(1,2)[...,1::2]
        sv=rand(1,hs,ds*2,n+1).transpose(-1,-2)[:,:,1:,:ds]
        nk=rand(1,r,h,dt*2).transpose(1,2)[...,1::2]
        nv=rand(1,h,dt*2,r+1).transpose(-1,-2)[:,:,1:,:dt]
        def position_view(x):
            base=torch.empty(x.numel()*2+1,dtype=x.dtype);base[1::2]=x;return base[1::2]
        pp,np,qp=[position_view(x) for x in [pp,np,qp]]
        base=torch.empty((1,h,n*2+1),dtype=routes.dtype);base[...,1::2]=routes;routes=base[...,1::2]
    args=(q,sk,sv,routes,heads,km,kb,vm,vb,nk,nv)
    return args,dict(query_positions=qp,prefix_positions=pp,native_positions=np,scaling=dt**-.5)


@pytest.mark.parametrize('t,n,r',[(1,1,0),(2,19,7),(7,129,131),(64,3,2),(128,3,0)])
@pytest.mark.parametrize('route',['balanced','single','skewed'])
@pytest.mark.parametrize('mask',['standard','mixed'])
def test_direct_position_chunk_algebra_matches_frozen_reader(t,n,r,route,mask):
    args,kwargs=example(t,n,r,route,mask,strided=True)
    before=[x.clone() for x in args]+[x.clone() for x in kwargs.values() if isinstance(x,torch.Tensor)]
    actual=staged_direct_cpu_reference(*args,**kwargs,block_size=7)
    expected=ChunkedLazyAttention()(*args,**kwargs)
    torch.testing.assert_close(actual,expected,rtol=3e-12,atol=3e-12,equal_nan=True)
    for x,y in zip(list(args)+[x for x in kwargs.values() if isinstance(x,torch.Tensor)],before):assert torch.equal(x,y)


@pytest.mark.parametrize('mask',['native_only','fully_masked'])
def test_explicit_masks_and_native_multiple_chunks(mask):
    args,kwargs=example(7,19,131,'skewed',mask,True)
    actual=staged_direct_cpu_reference(*args,**kwargs,block_size=13)
    expected=ChunkedLazyAttention()(*args,**kwargs)
    torch.testing.assert_close(actual,expected,rtol=3e-12,atol=3e-12,equal_nan=True)
    assert bool(torch.isnan(actual).all()) if mask=='fully_masked' else bool(torch.isfinite(actual).all())


def test_default_positions_2d_query_positions_and_nonzero_biases():
    args,kwargs=example(4,23,7,'skewed')
    args=list(args);args[6]=args[6]+4*torch.arange(3,dtype=torch.float64)[None,:,None]
    kwargs=dict(query_positions=kwargs['query_positions'][None])
    torch.testing.assert_close(staged_direct_cpu_reference(*args,**kwargs,block_size=5),ChunkedLazyAttention()(*args,**kwargs),rtol=3e-12,atol=3e-12)


@pytest.mark.parametrize('t',[1,2,64,128])
def test_full_supported_metadata_accepts_strided_storage(t):
    args,kwargs=example(t,3,2,strided=True,full=True)
    assert args[0].storage_offset()>0 and not args[0].is_contiguous() and not args[1].is_contiguous()
    assert args[2].stride()!=args[1].stride() and args[3].stride()[-1]==2
    assert layout_rejection(*args,**kwargs) is None


@pytest.mark.parametrize('change,reason',[('too_many_tokens','query_shape'),('dtype','dtype'),('route_dtype','route_head_dtype'),
    ('map_layout','map_head_layout'),('query_positions','query_positions'),('native_positions','native_positions'),('capacity','capacity')])
def test_layout_and_capacity_guards(change,reason):
    args,kwargs=example(2,3,2,full=True);args=list(args)
    if change=='too_many_tokens':args[0]=torch.empty(1,16,129,128)
    if change=='dtype':args[1]=args[1].double()
    if change=='route_dtype':args[3]=args[3].long()
    if change=='map_layout':args[5]=args[5].transpose(-1,-2)
    if change=='query_positions':kwargs['query_positions']=torch.arange(3)
    if change=='native_positions':kwargs['native_positions']=torch.arange(3)
    if change=='capacity':
        args[9]=torch.empty(1,8,128*129,128);args[10]=args[9];kwargs['native_positions']=torch.arange(128*129)
    assert layout_rejection(*args,**kwargs)==reason


def test_cpu_fallback_is_honest_no_shader_and_preserves_gradients(monkeypatch):
    monkeypatch.setattr(torch.mps,'compile_shader',lambda *a:(_ for _ in ()).throw(AssertionError('MPS compile prohibited')))
    args,kwargs=example(2,7,3);args=list(args);args[0].requires_grad_()
    reader=MetalDirectLazyAttention();result=reader(*args,**kwargs);result.sum().backward()
    assert args[0].grad is not None and reader.stats['pack_fallback_calls']==1 and reader.library is None
    assert reader.memory_accounting()['fallback_packed_cache_logical_bytes']>0
    reader.clear();assert not reader.reference.cache and not reader.scratch


def test_one_grow_only_scratch_set_reuses_across_layer_like_calls():
    reader=MetalDirectLazyAttention()
    first=reader._workspace('partial',100,'cpu');second=reader._workspace('partial',30,'cpu')
    assert first.data_ptr()==second.data_ptr() and second.numel()==100
    reader._workspace('pulled',10,'cpu');reader._workspace('partial',200,'cpu')
    memory=reader.memory_accounting()
    assert len(reader.scratch)==2 and memory['additional_persistent_workspace_bytes']==840
    assert memory['peak_workspace_growth_live_logical_bytes']==1240
    assert memory['source_or_query_contiguous_copy_bytes']==0
    reader.clear();assert reader.memory_accounting()['additional_persistent_workspace_bytes']==0


@pytest.mark.parametrize('explicit',[True,False])
def test_actual_stride_payload_field_order_for_offset_views(explicit):
    args,kwargs=example(7,129,131,strided=True,full=True)
    q,k,v,routes,_,_,_,_,_,nk,nv=args
    qp=kwargs['query_positions'][None];pp=kwargs['prefix_positions'] if explicit else None
    np=kwargs['native_positions'] if explicit else None
    values=stride_metadata(q,k,v,routes,nk,nv,qp,pp,np)
    assert values[:7]==[7,129,131,2,4,int(explicit),int(explicit)]
    assert values[7:22]==list(q.stride()[1:]+k.stride()[1:]+v.stride()[1:]+nk.stride()[1:]+nv.stride()[1:])
    assert values[22:]==[*routes.stride()[1:],qp.stride()[-1],2 if explicit else 0,2 if explicit else 0]


def test_default_cli_does_not_import_torch_or_write(tmp_path):
    result=subprocess.run([sys.executable,str(SCRIPTS/'smoke_metal_direct_lazy_reader.py'),'--mode','qa-all'],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['torch_imported'] is False and not list(tmp_path.iterdir())


def test_live_supervisor_rejects_before_logs_and_outputs(monkeypatch,tmp_path):
    monkeypatch.setattr(smoke,'ROOT',tmp_path)
    monkeypatch.setattr(smoke.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0))
    with pytest.raises(RuntimeError,match='Natural64 predecessor is live'):smoke.execution_guard(31909,33449)
    assert not list(tmp_path.iterdir())


def test_prior_random_requires_multi_token_shader_coverage_and_zero_pack_fallback(tmp_path,monkeypatch):
    monkeypatch.setattr(smoke,'SPRINT',tmp_path);pins={'direct':'fixed'}
    args=argparse.Namespace(mode='qa-two',run_tag='direct',checkpoint='final',campaign_tag='v1')
    folder=tmp_path/'reader-prototypes/direct/random-final';folder.mkdir(parents=True)
    (folder/'identity.json').write_text(json.dumps(dict(source_sha256=pins,run_tag='direct',campaign_tag='v1',checkpoint='final')))
    records=random_records()
    summary=dict(status='complete',mode='random',result=dict(cases=10,all_close=True,inputs_unchanged=True,records=records,
        reader_stats=dict(metal_calls=10,pack_fallback_calls=0,multi_token_metal_calls=8)))
    (folder/'random-records.json').write_text(json.dumps(records))
    (folder/'summary.json').write_text(json.dumps(summary));assert smoke.require_prior_parity(args,pins)
    summary['result']['reader_stats']['pack_fallback_calls']=1;(folder/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(RuntimeError,match='coverage'):smoke.require_prior_parity(args,pins)


def random_records():
    records=[];multi=0
    for index,(n,r,t,route,mask) in enumerate(smoke.RANDOM_CASES):
        multi+=int(t>1);nan=mask=='fully_masked'
        records.append(dict(case=index,n=n,r=r,t=t,route=route,mask=mask,
            reader_stats=dict(metal_calls=index+1,pack_fallback_calls=0,multi_token_metal_calls=multi),
            memory=dict(fallback_packed_cache_logical_bytes=0),assert_close_passed=True,inputs_unchanged=True,
            finite=not nan,all_nan_in_both=nan,max_abs_error=None if nan else 1e-7,reference_max_abs=None if nan else .1,
            relative_L2=None if nan else 1e-6,
            query_contiguous=mask!='strided',input_strides=dict(q=[1024,128,256,2]),input_storage_offsets=dict(q=1)))
    return records


@pytest.mark.parametrize('problem',['duplicate','raw_missing_pass','tolerance','masked','stride','prefill'])
def test_raw_random_validation_rejects_incomplete_or_wrong_case_evidence(problem):
    records=random_records();smoke.validate_random_records(records)
    if problem=='duplicate':records[1]['case']=0
    if problem=='raw_missing_pass':records[1]['assert_close_passed']=False
    if problem=='tolerance':records[1]['max_abs_error']=.1
    if problem=='masked':records[6]['all_nan_in_both']=False
    if problem=='stride':records[7]['input_storage_offsets']['q']=0
    if problem=='prefill':records[1]['reader_stats']['multi_token_metal_calls']=0
    with pytest.raises(RuntimeError):smoke.validate_random_records(records)


def qa_records(tmp_path,monkeypatch):
    monkeypatch.setattr(smoke,'ROOT',tmp_path);result=[]
    for key in smoke.TWO_CASES:
        path=tmp_path/(key+'.json');primary=dict(token_ids=[5,151645],prediction='correct',em=1.0,f1=1.0)
        path.write_text(json.dumps(primary))
        result.append(dict(example_id=key,candidate_token_ids=primary['token_ids'],reference_token_ids=primary['token_ids'],
            candidate_prediction='correct',reference_prediction='correct',candidate_score=dict(em=1.0,f1=1.0),reference_score=dict(em=1.0,f1=1.0),
            exact_tokens=True,metal_calls_during_free_generation=56,multi_token_metal_calls_during_free_generation=28,
            reader_stats=dict(pack_fallback_calls=0),memory=dict(fallback_packed_cache_logical_bytes=0),
            primary_join_exact=True,primary_record=path.name,primary_record_sha256=smoke.sha(path),
            gold_replay=dict(tokens=2,max_abs_logit_error=1e-4,relative_L2=1e-6,argmax_equal=True)))
    return result


@pytest.mark.parametrize('problem',['gold','duplicate','pack','prefill','primary'])
def test_raw_qa_validation_rechecks_gold_coverage_and_primary_join(problem,tmp_path,monkeypatch):
    records=qa_records(tmp_path,monkeypatch);smoke.validate_qa_records(records,smoke.TWO_CASES)
    if problem=='gold':records[0]['gold_replay']['max_abs_logit_error']=.003
    if problem=='duplicate':records[1]['example_id']=records[0]['example_id']
    if problem=='pack':records[0]['reader_stats']['pack_fallback_calls']=1
    if problem=='prefill':records[0]['multi_token_metal_calls_during_free_generation']=0
    if problem=='primary':(tmp_path/records[0]['primary_record']).write_text('{}')
    with pytest.raises(RuntimeError):smoke.validate_qa_records(records,smoke.TWO_CASES)


def test_primary_phase_attestation_requires_all34_and_matching_frozen_event(tmp_path,monkeypatch):
    monkeypatch.setattr(smoke,'ROOT',tmp_path);campaign=tmp_path/'campaign';directory=campaign/'evaluate-validation-final';directory.mkdir(parents=True)
    rows=[dict(example_id=str(i),document_id='doc'+str(i%8),length_variant='natural',answers=['answer']) for i in range(34)]
    for row in rows:(directory/(row['example_id']+'.json')).write_text(json.dumps(dict(row,prediction='answer',token_ids=[5,151645],em=1.0,f1=1.0)))
    summary=dict(status='evaluation_complete',step=720,split='validation',checkpoint='final',count=34)
    (directory/'summary.json').write_text(json.dumps(summary))
    event=dict(stage='evaluation_complete',arm='lazy_natural',step=720,split='validation',checkpoint='final',count=34,
               models_unchanged=True,frozen_model_hashes=smoke.MODELS)
    (campaign/'events.jsonl').write_text(json.dumps(event)+'\n')
    primary,attest=smoke.primary_panel(campaign,'final',720,rows)
    assert len(primary)==len(attest['record_sha256'])==34
    with pytest.raises(RuntimeError,match='summary differs'):smoke.primary_panel(campaign,'final',120,rows)
    event['models_unchanged']=False;(campaign/'events.jsonl').write_text(json.dumps(event)+'\n')
    with pytest.raises(RuntimeError,match='completion event'):smoke.primary_panel(campaign,'final',720,rows)
