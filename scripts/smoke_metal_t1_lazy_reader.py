"""Explicitly gated Metal prototype parity only. Never trains or times deployment.

Default is a no-Torch dry-run. Root must explicitly request MPS execution after
the context and natural64 supervisors exited successfully; no automatic
observation, wait, retry or launch of another stage exists.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SPRINT=ROOT/'results/autoresearch/20261128-qa-interface'
MODELS=['37ce4d954309df4412e5d3a46228ba19c8c4638e8fcf8c68c87101bae12040d2',
        'd55c150054c4fa9fb08996002825bd376a336d06378c9ce1e34d3bd1ad59b3b7']
FROZEN_NATURAL='f17060ec7a7000dba5c7a50b3bfb9c7036f668b27ea601feff65b18aeedbe43d'
TWO_CASES=['oeytdtwu-q4','zxguquid-q4']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def execution_guard(context_pid,natural64_pid):
    attestations={}
    for name,pid,relative,terminal in [
        ('Natural64',natural64_pid,'reports/2026-11-28-autoresearch-natural64-launch/execution.jsonl','natural64_decision_ready'),
        ('Context',context_pid,'reports/2026-11-28-autoresearch/context-execution.jsonl','context_decision_ready')]:
        if pid is None or pid<=1:raise RuntimeError('Actual completed '+name+' supervisor PID>1 required')
        p=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
        if p.returncode!=1:raise RuntimeError(name+' predecessor is live or absence check failed')
        log=ROOT/relative
        rows=[json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        if not rows or rows[-1].get('stage')!=terminal:raise RuntimeError(name+' plan did not complete')
        attestations[name]=dict(actual_pid_supplied_by_operator=pid,absence_ps_returncode=p.returncode,
                                terminal_stage=terminal,event_log=relative,event_log_sha256=sha(log))
    return attestations


def require_prior_parity(args,pins):
    """Do not advance stages after code drift, failure or vacuous coverage."""
    required=[] if args.mode=='random' else ['random']+(['qa-two'] if args.mode=='qa-all' else [])
    attestations={}
    for mode in required:
        folder=SPRINT/'reader-prototypes'/args.run_tag/(mode+'-'+args.checkpoint)
        identity=json.loads((folder/'identity.json').read_text())
        summary=json.loads((folder/'summary.json').read_text())
        if (folder/'FAILED.json').exists() or summary.get('status')!='complete' or summary.get('mode')!=mode:
            raise RuntimeError('Prior parity stage did not complete: '+mode)
        if identity.get('source_sha256')!=pins or any(identity.get(k)!=getattr(args,k) for k in ('run_tag','campaign_tag','checkpoint')):
            raise RuntimeError('Prior parity stage code/selection differs: '+mode)
        result=summary['result']
        if mode=='random':
            if result.get('cases')!=9 or result.get('all_close') is not True or result.get('inputs_unchanged') is not True or result.get('reader_stats',{}).get('metal_calls')!=8 or result.get('reader_stats',{}).get('fallback_layout')!=1:
                raise RuntimeError('Prior random stage lacks required fast-path/fallback coverage')
        elif result.get('cases')!=2 or result.get('all_raw_tokens_and_scores_exact') is not True or result.get('frozen_models_unchanged') is not True or result.get('adapter_parameters_and_buffers_unchanged') is not True or result.get('checkpoint_unchanged') is not True:
            raise RuntimeError('Prior two-case QA stage lacks exact/frozen parity')
        if mode=='qa-two':
            checkpoint=SPRINT/'campaigns'/('lazy_natural-'+args.campaign_tag)/(args.checkpoint+'.pt')
            if result.get('checkpoint_sha256')!=sha(checkpoint):raise RuntimeError('Checkpoint bytes changed since prior two-case QA parity')
        attestations[mode]=dict(identity_sha256=sha(folder/'identity.json'),summary_sha256=sha(folder/'summary.json'))
    return attestations


def random_smoke(torch,Reader,Reference,output):
    cases=[(1,0,'single','standard'),(17,1,'balanced','masked'),(129,33,'skewed','standard'),
           (1280,129,'balanced','native_only'),(2048,64,'single','standard'),(4096,65,'balanced','masked'),
           (5,3,'balanced','fully_masked'),(19,7,'balanced','strided_query'),(23,5,'balanced','default_positions')]
    reader=Reader();records=[]
    for index,(n,r,route,mask) in enumerate(cases):
        gen=torch.Generator(device='cpu').manual_seed(620028730+index)
        def rand(*shape):return (torch.randn(shape,generator=gen,device='cpu',dtype=torch.float32)*.15).to('mps')
        q=rand(1,16,1,256)[...,::2] if mask=='strided_query' else rand(1,16,1,128)
        sk,sv=rand(1,8,n,128),rand(1,8,n,128)
        km,vm=rand(8,4,128,128),rand(8,4,128,128);kb,vb=rand(8,4,128),rand(8,4,128)
        nk,nv=rand(1,8,r,128),rand(1,8,r,128)
        routes=torch.stack([(torch.arange(n)+j)%4 for j in range(8)])[None].to(torch.int16)
        if route=='single':routes.zero_()
        if route=='skewed':routes[...,:max(1,n-2)]=0;routes[...,max(1,n-2):]=3
        heads=torch.stack([(torch.arange(4)+j)%8 for j in range(8)])
        pp=torch.arange(n,dtype=torch.int64);np=torch.arange(n,n+r,dtype=torch.int64);qp=torch.tensor([n+r-1])
        if mask=='masked':pp=pp*3;np=torch.arange(r)*2;qp=torch.tensor([max(0,n//2)])
        if mask=='native_only':pp=pp+10000;np=torch.arange(r);qp=torch.tensor([max(0,r//2)])
        if mask=='fully_masked':qp=torch.tensor([-100])
        routes,heads,pp,np,qp=[t.to('mps') for t in [routes,heads,pp,np,qp]]
        args=(q,sk,sv,routes,heads,km,kb,vm,vb,nk,nv)
        kwargs=dict(query_positions=qp,prefix_positions=pp,native_positions=np)
        if mask=='default_positions':kwargs=dict(query_positions=qp)
        copies=[t.cpu().clone() for t in args]+[pp.cpu().clone(),np.cpu().clone(),qp.cpu().clone()]
        reader.clear();before=dict(reader.stats);expected=Reference()(*args,**kwargs);actual=reader(*args,**kwargs)
        torch.mps.synchronize()
        a,b=actual.cpu(),expected.cpu();difference=a-b
        expected_nan=mask=='fully_masked'
        record=dict(case=index,n=n,r=r,route=route,mask=mask,
                    max_abs_error=None if expected_nan else float(difference.abs().max()),
                    relative_L2=None if expected_nan else float(difference.norm()/b.norm().clamp_min(1e-12)),
                    finite=bool(torch.isfinite(a).all()),all_nan_in_both=bool(torch.isnan(a).all() and torch.isnan(b).all()),
                    query_contiguous=q.is_contiguous(),reader_stats=dict(reader.stats),memory=reader.memory_accounting())
        records.append(record);write(output/'random-records.json',records)
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-5,equal_nan=True)
        assert record['all_nan_in_both'] if expected_nan else record['finite']
        if mask=='strided_query':
            assert not q.is_contiguous() and reader.stats['fallback_layout']-before.get('fallback_layout',0)==1
            assert reader.stats['metal_calls']==before.get('metal_calls',0)
        else:assert reader.stats['metal_calls']-before.get('metal_calls',0)==1
        for tensor,copy in zip(list(args)+[pp,np,qp],copies):assert torch.equal(tensor.cpu(),copy)
    assert reader.stats['metal_calls']==len(cases)-1 and reader.stats['fallback_layout']==1
    return dict(cases=len(cases),all_close=True,inputs_unchanged=True,reader_stats=dict(reader.stats),memory=reader.memory_accounting(),records=records)


def real_qa_smoke(torch,Reader,args,output):
    from run_no_distillation_comparison import BASE,freeze,prefill,parameter_hash,generate_lazy,AutoModelForCausalLM,AutoTokenizer
    from run_autoresearch_qa import make_bridge,read_rows
    from cis6200_llm_research.handoff.data import score
    import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
    config_path=ROOT/'configs/handoff/autoresearch-qa-20261128.json';config=json.loads(config_path.read_text())
    manifest=ROOT/config['natural_manifest']
    if manifest!=SPRINT/'data/natural.jsonl' or sha(manifest)!=FROZEN_NATURAL:raise RuntimeError('Only frozen development panel supported; no holdout')
    campaign=SPRINT/'campaigns'/('lazy_natural-'+args.campaign_tag)
    training_identity=json.loads((campaign/'identity.json').read_text());training=json.loads((campaign/'summary.json').read_text())
    if training_identity['config']!=config or training_identity['arm']!='lazy_natural' or training_identity['tag']!=args.campaign_tag:raise RuntimeError('Training identity mismatch')
    if training['status']!='training_complete' or training['step']!=720 or training['frozen_model_hashes']!=MODELS or not training['models_unchanged']:raise RuntimeError('Unverified training campaign')
    dependencies={p:sha(ROOT/p) for p in training_identity['code']}
    if dependencies!=training_identity['code']:raise RuntimeError('Frozen training code drift')
    checkpoint=campaign/(args.checkpoint+'.pt');checkpoint_hash=sha(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)
    step=720 if args.checkpoint=='final' else training['best']['step']
    if saved['identity']!=training_identity or saved['step']!=step:raise RuntimeError('Checkpoint selected-step/identity mismatch')
    write(output/'qa-input-identity.json',dict(manifest_sha256=sha(manifest),config_sha256=sha(config_path),
        training_identity_sha256=sha(campaign/'identity.json'),training_summary_sha256=sha(campaign/'summary.json'),
        checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=checkpoint_hash,step=step,
        training_code_sha256=dependencies,final_holdout_used=False))
    rows=[r for r in read_rows(manifest) if r['split']=='validation' and r.get('answerable',True)]
    assert len(rows)==34 and len({r['document_id'] for r in rows})==8
    if args.mode=='qa-two':rows=[r for r in rows if r['example_id'] in TWO_CASES]
    expected_ids=set(TWO_CASES) if args.mode=='qa-two' else {r['example_id'] for r in rows}
    assert {r['example_id'] for r in rows}==expected_ids
    models=[freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/role,local_files_only=True,
                dtype=torch.float32,attn_implementation='sdpa').to('mps')) for role in ['source','target']]
    a,b=models;before=[parameter_hash(m) for m in models]
    if before!=MODELS:raise RuntimeError('Unexpected frozen models')
    tokenizer=AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
    bridge,reference,_=make_bridge('lazy_natural',a,b,config)
    bridge.load_state_dict(saved['state']);del saved
    bridge.eval().requires_grad_(False);adapter_before=parameter_hash(bridge)
    buffers_before={k:v.cpu().clone() for k,v in bridge.named_buffers()}
    reader=Reader();old_reader=implementation.lazy_affine_attention;records=[]
    def gold_replay(row,state,active):
        implementation.lazy_affine_attention=active
        logits,current=bridge.continue_logits(b,row['suffix_ids'],state,last_only=True)
        values=[logits[0,-1].float().cpu()]
        for token in row['gold_ids'][:-1]:
            logits,current=bridge.continue_logits(b,[token],current,last_only=True)
            values.append(logits[0,-1].float().cpu())
        return torch.stack(values)
    try:
        for row in rows:
            reference.clear();reader.clear()
            source=prefill(a,row['prefix_ids']);state=bridge.compile(source,a,b,row['prefix_ids'])
            record=dict(example_id=row['example_id'],document_id=row['document_id'])
            if row['example_id'] in TWO_CASES:
                original=gold_replay(row,state,reference);modified=gold_replay(row,state,reader)
                diff=modified-original
                record['gold_replay']=dict(tokens=len(row['gold_ids']),max_abs_logit_error=float(diff.abs().max()),
                    relative_L2=float(diff.norm()/original.norm().clamp_min(1e-12)),argmax_equal=bool(torch.equal(original.argmax(-1),modified.argmax(-1))))
                write(output/'partial-record.json',record)
                if record['gold_replay']['max_abs_logit_error']>2e-3 or record['gold_replay']['relative_L2']>2e-5 or not record['gold_replay']['argmax_equal']:
                    raise RuntimeError('Gold replay parity gate failed')
            implementation.lazy_affine_attention=reference
            pred0,tok0,_,_=generate_lazy(bridge,b,tokenizer,row['suffix_ids'],state,64)
            implementation.lazy_affine_attention=reader
            prior=reader.stats['metal_calls']
            pred1,tok1,_,_=generate_lazy(bridge,b,tokenizer,row['suffix_ids'],state,64)
            calls=reader.stats['metal_calls']-prior
            record.update(reference_prediction=pred0,reference_token_ids=tok0,candidate_prediction=pred1,candidate_token_ids=tok1,
                          reference_score=score(pred0,row['answers']),candidate_score=score(pred1,row['answers']),
                          exact_tokens=tok0==tok1,metal_calls_during_free_generation=calls,
                          expected_metal_calls=28*max(0,len(tok1)-1),reader_stats=dict(reader.stats))
            record['memory']=reader.memory_accounting()
            records.append(record);write(output/'records.json',records)
            print(json.dumps(dict(stage='qa_parity_record',example_id=row['example_id'],exact_tokens=record['exact_tokens'],metal_calls=calls)),flush=True)
            if tok0!=tok1 or pred0!=pred1 or record['reference_score']!=record['candidate_score']:raise RuntimeError('Exact free-generation parity gate failed')
            if calls!=record['expected_metal_calls']:raise RuntimeError('Vacuous/partial fast-path coverage')
            assert state.tail_length==0 and all(k.shape[-2]==v.shape[-2]==0 for k,v in state.native_tail)
            del source,state
    finally:
        implementation.lazy_affine_attention=old_reader
        after=[parameter_hash(m) for m in models];adapter_after=parameter_hash(bridge)
        verified=dict(frozen_models_before=before,frozen_models_after=after,
            adapter_parameters_before=adapter_before,adapter_parameters_after=adapter_after,
            adapter_buffers_unchanged=all(torch.equal(v.cpu(),buffers_before[k]) for k,v in bridge.named_buffers()),
            checkpoint_unchanged=sha(checkpoint)==checkpoint_hash,
            training_code_unchanged=dependencies=={p:sha(ROOT/p) for p in dependencies},
            zero_optimizer_updates=True,global_reader_restored=implementation.lazy_affine_attention is old_reader)
        write(output/'frozen-verification.json',verified)
        if before!=after or after!=MODELS or adapter_before!=adapter_after or not all(verified[k] for k in
            ('adapter_buffers_unchanged','checkpoint_unchanged','training_code_unchanged','global_reader_restored')):
            raise RuntimeError('Frozen-state verification failed')
    assert len(records)==len(expected_ids) and reader.stats['metal_calls']>0
    return dict(cases=len(records),all_raw_tokens_and_scores_exact=True,zero_optimizer_updates=True,
                frozen_models_unchanged=True,frozen_model_hashes=after,adapter_parameters_and_buffers_unchanged=True,
                checkpoint_unchanged=True,checkpoint_sha256=checkpoint_hash,step=step,
                training_identity_unchanged=True,reader_stats=dict(reader.stats),memory=reader.memory_accounting(),records=records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-mps',action='store_true')
    parser.add_argument('--mode',choices=['random','qa-two','qa-all'],default='random')
    parser.add_argument('--prior-context-supervisor-pid',type=int)
    parser.add_argument('--prior-natural64-supervisor-pid',type=int)
    parser.add_argument('--campaign-tag',default='v1')
    parser.add_argument('--checkpoint',choices=['final','best'],default='final')
    parser.add_argument('--run-tag',default='metal-t1-v1')
    args=parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.run_tag) or not re.fullmatch('[A-Za-z0-9_-]+',args.campaign_tag):raise ValueError('Simple tags required')
    if not args.execute_mps:
        print(json.dumps(dict(status='prepared_not_executed',mode=args.mode,torch_imported='torch' in sys.modules,
                             requires='Explicit --execute-mps, actual absent context/natural64 PIDs and successful terminal proofs, compute lock, ordered parity stages; no timing/training')));return
    predecessors=execution_guard(args.prior_context_supervisor_pid,args.prior_natural64_supervisor_pid)
    source_files=[Path(__file__).resolve(),ROOT/'scripts/metal_t1_lazy_reader.py',ROOT/'scripts/no_distillation_chunked_reader.py',ROOT/'scripts/no_distillation_batched_reader.py']
    pins={str(p.relative_to(ROOT)):sha(p) for p in source_files}
    prior_parity=require_prior_parity(args,pins)
    output=SPRINT/'reader-prototypes'/args.run_tag/(args.mode+'-'+args.checkpoint)
    if output.exists():raise RuntimeError('Output exists; inspect rather than automatically retry')
    lock=(ROOT/'results/handoff/.compute.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    output.mkdir(parents=True,exist_ok=False)
    try:
        import torch
        from metal_t1_lazy_reader import MetalT1LazyAttention,METAL_SOURCE
        from no_distillation_chunked_reader import ChunkedLazyAttention
        torch.set_num_threads(4)
        write(output/'identity.json',dict(mode=args.mode,run_tag=args.run_tag,checkpoint=args.checkpoint,campaign_tag=args.campaign_tag,
            source_sha256=pins,metal_source_sha256=hashlib.sha256(METAL_SOURCE.encode()).hexdigest(),torch=torch.__version__,
            optimization=False,final_holdout_used=False,predecessor_attestations=predecessors,prior_parity=prior_parity,
            shader_invocation_allowed_only_after_explicit_gate=True))
        with torch.no_grad():
            result=random_smoke(torch,MetalT1LazyAttention,ChunkedLazyAttention,output) if args.mode=='random' else real_qa_smoke(torch,MetalT1LazyAttention,args,output)
        assert pins=={str(p.relative_to(ROOT)):sha(p) for p in source_files}
        write(output/'summary.json',dict(status='complete',mode=args.mode,result=result,final_holdout_used=False,
            scope='Parity only; no deployment timing, architecture/training change or accuracy claim'))
        print(json.dumps(dict(status='complete',output=str(output),mode=args.mode)),flush=True)
    except BaseException as error:
        write(output/'FAILED.json',dict(status='failed',error_type=type(error).__name__,message=str(error),automatic_retry=False))
        raise
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
