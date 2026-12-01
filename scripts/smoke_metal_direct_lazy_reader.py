"""Explicitly gated direct-source Metal prototype parity only. Never trains or times deployment.

Default is a no-Torch dry-run. Root must explicitly request MPS execution after
the context and natural64 supervisors exited successfully; no automatic
observation, wait, retry or launch of another stage exists.
"""
import argparse
import fcntl
import hashlib
import json
import math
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
RANDOM_CASES=[(1,0,1,'single','standard'),(17,2,2,'balanced','masked'),(129,33,7,'skewed','standard'),
    (1280,129,2,'balanced','native_only'),(2048,64,1,'single','standard'),(4096,65,2,'balanced','masked'),
    (5,3,2,'balanced','fully_masked'),(19,7,7,'balanced','strided'),
    (23,64,64,'balanced','default_positions'),(129,131,128,'skewed','strided')]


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
        raw_path=folder/('random-records.json' if mode=='random' else 'records.json')
        raw=json.loads(raw_path.read_text())
        if raw!=result.get('records'):raise RuntimeError('Prior stage raw records differ from summary')
        if mode=='random':
            if result.get('cases')!=10 or result.get('all_close') is not True or result.get('inputs_unchanged') is not True or result.get('reader_stats',{}).get('metal_calls')!=10 or result.get('reader_stats',{}).get('pack_fallback_calls',0)!=0 or result.get('reader_stats',{}).get('multi_token_metal_calls',0)<6:
                raise RuntimeError('Prior random stage lacks required fast-path/fallback coverage')
            validate_random_records(raw)
        elif result.get('cases')!=2 or result.get('all_raw_tokens_and_scores_exact') is not True or result.get('frozen_models_unchanged') is not True or result.get('adapter_parameters_and_buffers_unchanged') is not True or result.get('checkpoint_unchanged') is not True:
            raise RuntimeError('Prior two-case QA stage lacks exact/frozen parity')
        if mode=='qa-two':
            checkpoint=SPRINT/'campaigns'/('lazy_natural-'+args.campaign_tag)/(args.checkpoint+'.pt')
            if result.get('checkpoint_sha256')!=sha(checkpoint):raise RuntimeError('Checkpoint bytes changed since prior two-case QA parity')
            validate_qa_records(raw,TWO_CASES)
        attestations[mode]=dict(identity_sha256=sha(folder/'identity.json'),summary_sha256=sha(folder/'summary.json'))
    return attestations


def validate_random_records(records):
    if len(records)!=len(RANDOM_CASES) or {r.get('case') for r in records}!=set(range(len(RANDOM_CASES))):
        raise RuntimeError('Random raw-case coverage differs')
    multi=0
    for index,(record,spec) in enumerate(zip(records,RANDOM_CASES)):
        n,r,t,route,mask=spec;multi+=int(t>1)
        if any(record.get(k)!=v for k,v in dict(case=index,n=n,r=r,t=t,route=route,mask=mask).items()):raise RuntimeError('Random raw-case identity differs')
        stats=record.get('reader_stats',{});memory=record.get('memory',{})
        if stats.get('metal_calls')!=index+1 or stats.get('pack_fallback_calls',0)!=0 or stats.get('multi_token_metal_calls',0)!=multi or memory.get('fallback_packed_cache_logical_bytes')!=0:
            raise RuntimeError('Random raw-case direct coverage differs')
        if record.get('assert_close_passed') is not True or record.get('inputs_unchanged') is not True:raise RuntimeError('Random raw-case missing completed checks')
        if mask=='fully_masked':
            if record.get('all_nan_in_both') is not True or record.get('finite') is not False or record.get('max_abs_error') is not None:raise RuntimeError('Random all-masked parity differs')
        else:
            maximum=record.get('max_abs_error');bound=record.get('reference_max_abs')
            if record.get('finite') is not True or not isinstance(maximum,(int,float)) or not math.isfinite(maximum) or maximum<0 or not isinstance(bound,(int,float)) or not math.isfinite(bound) or maximum>2e-5*(1+bound):raise RuntimeError('Random finite raw-case tolerance differs')
            relative=record.get('relative_L2')
            if not isinstance(relative,(int,float)) or not math.isfinite(relative) or relative<0:raise RuntimeError('Random finite relative error invalid')
        if mask=='strided' and (record.get('query_contiguous') is not False or record.get('input_storage_offsets',{}).get('q',0)<=0 or record.get('input_strides',{}).get('q',[0])[-1]!=2):raise RuntimeError('Random stride coverage differs')


def validate_qa_records(records,expected_ids):
    if len(records)!=len(expected_ids) or {r.get('example_id') for r in records}!=set(expected_ids):raise RuntimeError('QA raw-case coverage differs')
    for record in records:
        tokens=record.get('candidate_token_ids')
        if not isinstance(tokens,list) or not tokens or len(tokens)>64 or any(type(x) is not int or x<0 for x in tokens) or tokens!=record.get('reference_token_ids') or record.get('candidate_prediction')!=record.get('reference_prediction') or record.get('candidate_score')!=record.get('reference_score') or record.get('exact_tokens') is not True:raise RuntimeError('QA raw-case token/text/score parity differs')
        values=record.get('candidate_score',{})
        if set(values)!={'em','f1'} or any(not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=1 for x in values.values()):raise RuntimeError('QA raw-case score fields invalid')
        if record.get('metal_calls_during_free_generation')!=28*len(tokens) or record.get('multi_token_metal_calls_during_free_generation')!=28 or record.get('reader_stats',{}).get('pack_fallback_calls',0)!=0 or record.get('memory',{}).get('fallback_packed_cache_logical_bytes')!=0:raise RuntimeError('QA raw-case question/decode coverage differs')
        if record.get('primary_join_exact') is not True or sha(ROOT/record['primary_record'])!=record.get('primary_record_sha256'):raise RuntimeError('QA primary join proof differs')
        primary=json.loads((ROOT/record['primary_record']).read_text())
        if primary.get('token_ids')!=tokens or primary.get('prediction')!=record['candidate_prediction'] or {k:primary.get(k) for k in record['candidate_score']}!=record['candidate_score']:raise RuntimeError('QA raw-case primary saved output differs')
        if record['example_id'] in TWO_CASES:
            gold=record.get('gold_replay',{})
            if not isinstance(gold.get('tokens'),int) or gold['tokens']<1 or gold.get('argmax_equal') is not True:raise RuntimeError('QA raw-case gold coverage differs')
            if any(not isinstance(gold.get(k),(int,float)) or not math.isfinite(gold[k]) or not 0<=gold[k]<=limit for k,limit in [('max_abs_logit_error',2e-3),('relative_L2',2e-5)]):raise RuntimeError('QA raw-case gold tolerance differs')


def primary_panel(campaign,checkpoint,step,rows):
    directory=campaign/('evaluate-validation-'+checkpoint);summary_path=directory/'summary.json'
    summary=json.loads(summary_path.read_text());wanted=dict(status='evaluation_complete',step=step,split='validation',checkpoint=checkpoint,count=34)
    if any(summary.get(k)!=v for k,v in wanted.items()):raise RuntimeError('Primary phase summary differs')
    expected={r['example_id']:r for r in rows};paths={p.stem:p for p in directory.glob('*.json') if p.name!='summary.json'}
    if len(rows)!=34 or len(expected)!=34 or set(paths)!=set(expected):raise RuntimeError('Primary phase raw34 coverage differs')
    events=[json.loads(line) for line in (campaign/'events.jsonl').read_text().splitlines() if line.strip()]
    matches=[x for x in events if all(x.get(k)==v for k,v in dict(stage='evaluation_complete',arm='lazy_natural',step=step,split='validation',checkpoint=checkpoint,count=34).items())]
    if not matches or matches[-1].get('models_unchanged') is not True or matches[-1].get('frozen_model_hashes')!=MODELS:raise RuntimeError('Primary phase frozen completion event differs')
    primary={k:json.loads(path.read_text()) for k,path in paths.items()}
    for key,value in primary.items():
        if any(value.get(field)!=expected[key].get(field) for field in ('example_id','document_id','length_variant','answers')):raise RuntimeError('Primary phase example/reference identity differs')
    return primary,dict(summary_sha256=sha(summary_path),event=matches[-1],
        record_sha256={str(path.relative_to(ROOT)):sha(path) for path in paths.values()})


def random_smoke(torch,Reader,Reference,output):
    cases=RANDOM_CASES
    reader=Reader();records=[]
    for index,(n,r,t,route,mask) in enumerate(cases):
        gen=torch.Generator(device='cpu').manual_seed(620028730+index)
        def rand(*shape):return (torch.randn(shape,generator=gen,device='cpu',dtype=torch.float32)*.15).to('mps')
        q=rand(1,16,t,128)
        sk,sv=rand(1,8,n,128),rand(1,8,n,128)
        km,vm=rand(8,4,128,128),rand(8,4,128,128);kb,vb=rand(8,4,128),rand(8,4,128)
        nk,nv=rand(1,8,r,128),rand(1,8,r,128)
        routes=torch.stack([(torch.arange(n)+j)%4 for j in range(8)])[None].to(torch.int16)
        if route=='single':routes.zero_()
        if route=='skewed':routes[...,:max(1,n-2)]=0;routes[...,max(1,n-2):]=3
        heads=torch.stack([(torch.arange(4)+j)%8 for j in range(8)])
        pp=torch.arange(n,dtype=torch.int64);np=torch.arange(n,n+r,dtype=torch.int64);qp=torch.arange(n,n+t,dtype=torch.int64)
        if mask=='masked':pp=pp*3;np=torch.arange(r)*2;qp=torch.arange(t)+max(0,n//2)
        if mask=='native_only':pp=pp+10000;np=torch.arange(r);qp=torch.arange(t)+max(0,r//2)
        if mask=='fully_masked':qp=torch.arange(t)-10000
        routes,heads,pp,np,qp=[t.to('mps') for t in [routes,heads,pp,np,qp]]
        if mask=='strided':
            q=rand(1,t,16,256).transpose(1,2)[...,1::2]
            sk=rand(1,n,8,256).transpose(1,2)[...,1::2]
            sv=rand(1,8,256,n+1).transpose(-1,-2)[:,:,1:,:128]
            nk=rand(1,r,8,256).transpose(1,2)[...,1::2]
            nv=rand(1,8,256,r+1).transpose(-1,-2)[:,:,1:,:128]
            def strided_position(x):
                storage=torch.empty(x.numel()*2+1,device='mps',dtype=x.dtype);storage[1::2]=x;return storage[1::2]
            pp,np,qp=[strided_position(x) for x in [pp,np,qp]]
            route_storage=torch.empty((1,8,n*2+1),device='mps',dtype=routes.dtype)
            route_storage[...,1::2]=routes;routes=route_storage[...,1::2]
        args=(q,sk,sv,routes,heads,km,kb,vm,vb,nk,nv)
        kwargs=dict(query_positions=qp,prefix_positions=pp,native_positions=np)
        if mask=='default_positions':kwargs=dict(query_positions=qp)
        copies=[t.cpu().clone() for t in args]+[pp.cpu().clone(),np.cpu().clone(),qp.cpu().clone()]
        reader.clear();before=dict(reader.stats);expected=Reference()(*args,**kwargs);actual=reader(*args,**kwargs)
        torch.mps.synchronize()
        a,b=actual.cpu(),expected.cpu();difference=a-b
        expected_nan=mask=='fully_masked'
        record=dict(case=index,n=n,r=r,t=t,route=route,mask=mask,
                    max_abs_error=None if expected_nan else float(difference.abs().max()),
                    reference_max_abs=None if expected_nan else float(b.abs().max()),
                    relative_L2=None if expected_nan else float(difference.norm()/b.norm().clamp_min(1e-12)),
                    finite=bool(torch.isfinite(a).all()),all_nan_in_both=bool(torch.isnan(a).all() and torch.isnan(b).all()),
                    input_strides={name:list(x.stride()) for name,x in [('q',q),('sk',sk),('sv',sv),('nk',nk),('nv',nv),('routes',routes)]},
                    input_storage_offsets={name:x.storage_offset() for name,x in [('q',q),('sk',sk),('sv',sv),('nk',nk),('nv',nv),('routes',routes)]},
                    query_contiguous=q.is_contiguous(),reader_stats=dict(reader.stats),memory=reader.memory_accounting())
        records.append(record);write(output/'random-records.json',records)
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-5,equal_nan=True)
        assert record['all_nan_in_both'] if expected_nan else record['finite']
        if mask=='strided':assert not q.is_contiguous() and not sk.is_contiguous() and not nv.is_contiguous()
        assert reader.stats['metal_calls']-before.get('metal_calls',0)==1 and reader.stats['pack_fallback_calls']==0
        assert reader.memory_accounting()['fallback_packed_cache_logical_bytes']==0
        for tensor,copy in zip(list(args)+[pp,np,qp],copies):assert torch.equal(tensor.cpu(),copy)
        record.update(assert_close_passed=True,inputs_unchanged=True);write(output/'random-records.json',records)
    assert reader.stats['metal_calls']==len(cases) and reader.stats['pack_fallback_calls']==0
    assert reader.stats['multi_token_metal_calls']>=6
    validate_random_records(records)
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
    primary,primary_attestation=primary_panel(campaign,args.checkpoint,step,rows)
    identity_path=output/'qa-input-identity.json';identity=json.loads(identity_path.read_text());identity['primary_panel']=primary_attestation;write(identity_path,identity)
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
            prior_multi=reader.stats['multi_token_metal_calls']
            pred1,tok1,_,_=generate_lazy(bridge,b,tokenizer,row['suffix_ids'],state,64)
            calls=reader.stats['metal_calls']-prior
            multi_calls=reader.stats['multi_token_metal_calls']-prior_multi
            record.update(reference_prediction=pred0,reference_token_ids=tok0,candidate_prediction=pred1,candidate_token_ids=tok1,
                          reference_score=score(pred0,row['answers']),candidate_score=score(pred1,row['answers']),
                          exact_tokens=tok0==tok1,metal_calls_during_free_generation=calls,
                          expected_metal_calls=28*len(tok1),reader_stats=dict(reader.stats))
            record.update(multi_token_metal_calls_during_free_generation=multi_calls,
                          expected_multi_token_metal_calls=28*int(len(row['suffix_ids'])>1))
            record['memory']=reader.memory_accounting()
            prior=primary[row['example_id']]
            primary_path=campaign/('evaluate-validation-'+args.checkpoint)/(row['example_id']+'.json')
            primary_score=score(prior['prediction'],row['answers'])
            record.update(primary_record=str(primary_path.relative_to(ROOT)),primary_record_sha256=sha(primary_path),
                primary_join_exact=tok0==tok1==prior['token_ids'] and pred0==pred1==prior['prediction'] and
                    record['reference_score']==record['candidate_score']==primary_score=={k:prior[k] for k in primary_score})
            records.append(record);write(output/'records.json',records)
            print(json.dumps(dict(stage='qa_parity_record',example_id=row['example_id'],exact_tokens=record['exact_tokens'],metal_calls=calls)),flush=True)
            if tok0!=tok1 or pred0!=pred1 or record['reference_score']!=record['candidate_score']:raise RuntimeError('Exact free-generation parity gate failed')
            if calls!=record['expected_metal_calls'] or reader.stats['pack_fallback_calls']!=0:raise RuntimeError('Vacuous/partial direct-source coverage or packed fallback')
            if multi_calls!=record['expected_multi_token_metal_calls']:raise RuntimeError('Question-prefill direct coverage differs')
            if not record['primary_join_exact'] or tokenizer.decode(prior['token_ids'],skip_special_tokens=True).strip()!=prior['prediction']:raise RuntimeError('Primary saved-output join failed')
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
    validate_qa_records(records,expected_ids)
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
    parser.add_argument('--run-tag',default='metal-direct-v1')
    args=parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.run_tag) or not re.fullmatch('[A-Za-z0-9_-]+',args.campaign_tag):raise ValueError('Simple tags required')
    if not args.execute_mps:
        print(json.dumps(dict(status='prepared_not_executed',mode=args.mode,torch_imported='torch' in sys.modules,
                             requires='Explicit --execute-mps, actual absent context/natural64 PIDs and successful terminal proofs, compute lock, ordered parity stages; no timing/training')));return
    predecessors=execution_guard(args.prior_context_supervisor_pid,args.prior_natural64_supervisor_pid)
    source_files=[Path(__file__).resolve(),ROOT/'scripts/metal_direct_lazy_reader.py',ROOT/'scripts/no_distillation_chunked_reader.py',ROOT/'scripts/no_distillation_batched_reader.py']
    pins={str(p.relative_to(ROOT)):sha(p) for p in source_files}
    prior_parity=require_prior_parity(args,pins)
    output=SPRINT/'reader-prototypes'/args.run_tag/(args.mode+'-'+args.checkpoint)
    if output.exists():raise RuntimeError('Output exists; inspect rather than automatically retry')
    lock=(ROOT/'results/handoff/.compute.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    output.mkdir(parents=True,exist_ok=False)
    try:
        import torch
        from metal_direct_lazy_reader import MetalDirectLazyAttention,METAL_SOURCE
        from no_distillation_chunked_reader import ChunkedLazyAttention
        torch.set_num_threads(4)
        write(output/'identity.json',dict(mode=args.mode,run_tag=args.run_tag,checkpoint=args.checkpoint,campaign_tag=args.campaign_tag,
            source_sha256=pins,metal_source_sha256=hashlib.sha256(METAL_SOURCE.encode()).hexdigest(),torch=torch.__version__,
            optimization=False,final_holdout_used=False,predecessor_attestations=predecessors,prior_parity=prior_parity,
            shader_invocation_allowed_only_after_explicit_gate=True))
        with torch.no_grad():
            result=random_smoke(torch,MetalDirectLazyAttention,ChunkedLazyAttention,output) if args.mode=='random' else real_qa_smoke(torch,MetalDirectLazyAttention,args,output)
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
