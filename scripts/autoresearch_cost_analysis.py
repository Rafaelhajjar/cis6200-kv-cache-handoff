"""CPU saved-benchmark audit; no timing/model jobs and no invented measurements."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import string

PROJECT=Path(__file__).resolve().parents[1]
NATIVE='native_B_full_reread'
EOS_IDS=frozenset((151645,151643))  # Pinned Qwen generation configs for both frozen models.
TIMINGS=('source_A_prefill_seconds','compile_seconds','packing_seconds','materialization_seconds','preparation_seconds',
         'query_first_token_seconds','generation_seconds','decode_transition_seconds',
         'answer_seconds_from_existing_A_cache','end_to_end_seconds_including_A_prefill')
MEMORY=('source_A_prefix_bytes','deployment_prefix_storage_bytes','deployment_incremental_prefix_bytes',
        'total_prefix_bytes_if_A_retained','logical_B_native_tail_bytes_after_generation',
        'total_logical_cache_bytes_if_A_retained','deployable_logical_cache_bytes_if_A_released')
SOURCES={}


def sha(path):
    path=Path(path);value=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(1024*1024):value.update(block)
    result=value.hexdigest();SOURCES[str(path.resolve())]=dict(sha256=result,bytes=path.stat().st_size)
    return result


def read(path,default=None,lines=False):
    path=Path(path)
    if not path.exists():return default
    payload=path.read_bytes();SOURCES[str(path.resolve())]=dict(sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload))
    return [json.loads(x) for x in payload.splitlines() if x.strip()] if lines else json.loads(payload)


def normalized(value):
    return re.sub(r'\b(a|an|the)\b',' ',value.lower().translate(str.maketrans('','',string.punctuation))).split()


def score(prediction,answers):
    p=normalized(prediction);em=f1=0.
    for answer in answers:
        a=normalized(answer);common=sum((Counter(p)&Counter(a)).values())
        em=max(em,float(p==a));f1=max(f1,2*common/(len(p)+len(a)) if p or a else 1.)
    return dict(em=em,f1=f1)


def close(a,b):return isinstance(a,(int,float)) and math.isfinite(a) and math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9)


def nonnegative(value):return type(value) in (int,float) and math.isfinite(value) and value>=0


def cohort_signature(rows):
    fields=('example_id','document_id','split','length_variant','context_sha256','question','answers','prefix_ids','suffix_ids','gold_ids')
    selected=sorted(({k:r.get(k) for k in fields} for r in rows),key=lambda r:r['example_id'])
    return hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()


def validate_condition(c,row,identity,method,rep,decode=None,tail_unit=None):
    for field,value in [('method',method),('repetition',rep),('example_id',row['example_id']),('document_id',row['document_id']),('length_variant',row['length_variant'])]:
        if c.get(field)!=value:raise ValueError('Condition differs: '+field)
    mode=identity['timing_mode'];tokens=c.get('token_ids');native=method==NATIVE
    if c.get('timing_mode')!=mode or not isinstance(tokens,list) or not tokens or any(type(t) is not int or t<0 for t in tokens):
        raise ValueError('Invalid mode/token sequence')
    stop_ids=c.get('generation_eos_token_ids',[])
    if not stop_ids or any(type(t) is not int or t<0 for t in stop_ids) or frozenset(stop_ids)!=EOS_IDS:raise ValueError('Generation stop IDs differ from both pinned EOS IDs')
    count=len(tokens);transitions=count-1
    if c.get('gold_eos_token_id')!=row['gold_ids'][-1]:raise ValueError('Gold EOS metadata differs from case')
    if c.get('generated_tokens')!=count or c.get('decode_transitions')!=transitions:raise ValueError('Token/transition count mismatch')
    for field in TIMINGS:
        if field in ('source_A_prefill_seconds','decode_transition_seconds'):continue
        if not nonnegative(c.get(field)):raise ValueError('Missing finite timing: '+field)
    if not close(c['answer_seconds_from_existing_A_cache'],c['preparation_seconds']+c['generation_seconds']):raise ValueError('Existing-A total formula differs')
    source=c.get('source_A_prefill_seconds')
    if native:
        if source is not None:raise ValueError('Native B must not charge A prefill')
    elif not nonnegative(source):raise ValueError('Missing source prefill timing')
    if not close(c['end_to_end_seconds_including_A_prefill'],(source or 0)+c['answer_seconds_from_existing_A_cache']):raise ValueError('Including-A total formula differs')
    if c['generation_seconds']<c['query_first_token_seconds']:raise ValueError('Generation precedes first-token timing')
    if transitions:
        if not close(c.get('decode_transition_seconds'),(c['generation_seconds']-c['query_first_token_seconds'])/transitions):raise ValueError('Decode-transition denominator/formula differs')
    elif c.get('decode_transition_seconds') is not None:raise ValueError('One output has no decode transition')
    components=sum(c[k] for k in ('compile_seconds','packing_seconds','materialization_seconds'))
    if not native and not close(c['preparation_seconds'],components):raise ValueError('Transfer preparation component sum differs')
    if native and components!=0:raise ValueError('Native B has transfer preparation components')
    if mode=='gold-replay':
        if tokens!=row['gold_ids'] or c.get('forced_token_ids')!=tokens:raise ValueError('Replay tokens must exactly equal case gold')
        if any(c.get(k) is not None for k in ('prediction','terminated_with_eos','em','f1')):raise ValueError('Forced replay cannot claim answer quality/stopping')
        if len(c.get('replay_observed_argmax_ids',[]))!=count or c.get('consumed_suffix_and_forced_tokens')!=len(row['suffix_ids'])+transitions:
            raise ValueError('Replay response/tail count differs')
    else:
        if count>identity['max_new_tokens'] or any(t in stop_ids for t in tokens[:-1]):raise ValueError('Invalid free-generation stop/cap sequence')
        valid=tokens[-1] in stop_ids
        if c.get('terminated_with_eos')!=valid or (not valid and count!=identity['max_new_tokens']):raise ValueError('Invalid free stop flag/early end')
        if not isinstance(c.get('prediction'),str):raise ValueError('Free prediction text absent')
        if decode is not None and decode(tokens)!=c['prediction']:raise ValueError('Free token decode differs')
        measured=score(c['prediction'],row['answers'])
        if any(not close(c.get(k),v) for k,v in measured.items()):raise ValueError('Free answer scores differ from references')
    memory=c.get('memory',{})
    if any(type(memory.get(k)) is not int or memory[k]<0 for k in MEMORY):raise ValueError('Missing unique-cache byte fields')
    if memory['total_prefix_bytes_if_A_retained']!=memory['source_A_prefix_bytes']+memory['deployment_incremental_prefix_bytes']:
        raise ValueError('Unique source/deployment union bytes inconsistent')
    if not 0<=memory['deployment_incremental_prefix_bytes']<=memory['deployment_prefix_storage_bytes']<=memory['total_prefix_bytes_if_A_retained']:
        raise ValueError('Unique storage overlap inequalities inconsistent')
    tail=memory['logical_B_native_tail_bytes_after_generation']
    if tail_unit is not None and tail!=tail_unit*(len(row['suffix_ids'])+transitions):raise ValueError('Logical native tail bytes differ from consumed tokens')
    if memory['total_logical_cache_bytes_if_A_retained']!=memory['total_prefix_bytes_if_A_retained']+tail or memory['deployable_logical_cache_bytes_if_A_released']!=memory['deployment_prefix_storage_bytes']+tail:
        raise ValueError('Logical cache totals inconsistent')
    amortized=c.get('modelled_amortization',[]);counts=identity['amortization_questions']
    if len(amortized)!=len(counts):raise ValueError('Amortization count coverage differs')
    for item,n in zip(amortized,counts):
        if item.get('questions')!=n:raise ValueError('Amortization question counts differ')
        expected=dict(once_only_preparation_seconds=c['preparation_seconds'],query_decode_seconds_per_question=c['generation_seconds'],
            total_seconds_from_existing_A_cache=c['preparation_seconds']+n*c['generation_seconds'],
            total_seconds_including_source_A_prefill=(source or 0)+c['preparation_seconds']+n*c['generation_seconds'])
        if any(not close(item.get(k),v) for k,v in expected.items()):raise ValueError('Amortization arithmetic differs')
    return c


def average_repetitions(conditions,selected,identity):
    indexed=defaultdict(list)
    for c in conditions:indexed[c['method'],c['example_id']].append(c)
    result=[]
    for (method,key),reps in sorted(indexed.items()):
        if sorted(c['repetition'] for c in reps)!=[0,1]:continue
        if reps[0]['token_ids']!=reps[1]['token_ids']:continue
        row=selected[key];fields=TIMINGS+('generated_tokens','decode_transitions')
        metrics={k:statistics.mean(c[k] for c in reps) if all(c.get(k) is not None for c in reps) else None for k in fields}
        memory={k:statistics.mean(c['memory'][k] for c in reps) for k in MEMORY}
        amortization=[dict(questions=item['questions'],**{k:statistics.mean(c['modelled_amortization'][i][k] for c in reps)
            for k in ('once_only_preparation_seconds','query_decode_seconds_per_question','total_seconds_from_existing_A_cache','total_seconds_including_source_A_prefill')})
            for i,item in enumerate(reps[0]['modelled_amortization'])]
        for item in amortization:
            for scope,field in [('existing_A','total_seconds_from_existing_A_cache'),('including_A','total_seconds_including_source_A_prefill')]:
                metrics[f'modelled_N{item["questions"]}_{scope}_seconds']=item[field]
        result.append(dict(method=method,example_id=key,document_id=row['document_id'],length_variant=str(row['length_variant']),repetitions_averaged=2,
            token_ids=reps[0]['token_ids'],metrics=metrics,memory=memory,amortization=amortization,
            free_generation_quality=score(reps[0]['prediction'],row['answers']) if identity['timing_mode']=='free' else None))
    return result


def checkpoint_path(campaign,label):
    return campaign/'checkpoints'/f'step-{int(label):06d}.pt' if label.isdigit() else campaign/(label+'.pt')


def summary_errors(summary,conditions):
    groups=defaultdict(list)
    for c in conditions:groups[c['method'],str(c['length_variant'])].append(c)
    saved={(g['method'],g['length_variant']):g for g in summary.get('results',[])}
    errors=[]
    if set(saved)!=set(groups) or len(saved)!=len(summary.get('results',[])):return ['Saved summary method/length groups differ from raw records']
    for key,rows in groups.items():
        actual=saved[key]
        if actual.get('tokens_deterministic') is not True or (rows[0].get('timing_mode')=='gold-replay' and actual.get('replay_responses_deterministic') is not True):
            errors.append('Saved summary lacks repetition determinism: '+str(key))
        if actual.get('repetitions')!=len(rows) or actual.get('examples')!=len({r['example_id'] for r in rows}) or not close(actual.get('mean_generated_tokens'),statistics.mean(r['generated_tokens'] for r in rows)):
            errors.append('Saved summary counts/output lengths differ: '+str(key))
        for metric in TIMINGS:
            values=[r[metric] for r in rows if r.get(metric) is not None]
            wanted=statistics.median(values) if values else None;value=actual.get('median_seconds',{}).get(metric)
            if (wanted is None and value is not None) or (wanted is not None and not close(value,wanted)):
                errors.append('Saved summary median differs: '+str(key)+'/'+metric)
    return errors


def primary_token_join(folder,identity,conditions,step):
    """Use the primary outdir's own completion, never latest global summary."""
    if identity['timing_mode']!='free':return dict(status='not_applicable_to_forced_replay',quality_claim=False)
    directory=folder.parent/f'evaluate-{identity["split"]}-{identity["checkpoint"]}'
    summary=read(directory/'summary.json',{})
    if not summary:return dict(status='unavailable',reason='No primary free-generation evaluation for this split/checkpoint')
    events=read(folder.parent/'events.jsonl',[],True)
    complete=summary.get('status')=='evaluation_complete' and summary.get('step')==step and summary.get('checkpoint')==identity['checkpoint'] and summary.get('split')==identity['split']
    complete=complete and any(e.get('stage')=='evaluation_complete' and e.get('checkpoint')==identity['checkpoint'] and e.get('split')==identity['split']
        and e.get('step')==step and e.get('count')==summary.get('count') and e.get('elapsed_seconds')==summary.get('elapsed_seconds') and e.get('models_unchanged') is True for e in events)
    items=[]
    for c in conditions:
        if c['method']!=identity['arm']:continue
        primary=read(directory/(c['example_id']+'.json'),{})
        items.append(dict(example_id=c['example_id'],repetition=c['repetition'],present=bool(primary),
            tokens_equal=c['token_ids']==primary.get('token_ids'),prediction_equal=c['prediction']==primary.get('prediction'),
            metadata_equal=all(c[k]==primary.get(k) for k in ('example_id','document_id','length_variant')),
            scores_equal=all(c[k]==primary.get(k) for k in ('em','f1'))))
    equal=complete and bool(items) and len(items)==2*len(identity['selected_examples']) and all(all(r[k] for k in ('present','tokens_equal','prediction_equal','metadata_equal','scores_equal')) for r in items)
    return dict(status='complete_match' if equal else 'mismatch_or_unverified',primary_completion_verified=complete,comparisons=items,
        scope='Only selected benchmark cases; benchmark actual output lengths/quality remain explicit if deployment implementation differs')


def audit_benchmark(folder,project,decode=None,tail_unit=None):
    folder=Path(folder).resolve();identity=read(folder/'identity.json',{});errors=[]
    base=dict(benchmark_id=str(folder),name=folder.name,path=str(folder),errors=errors,verified_complete=False,_conditions=[],_cases=[])
    if not identity:return dict(base,errors=['Missing benchmark identity'])
    base.update(arm=identity.get('arm'),timing_mode=identity.get('timing_mode','free'),identity_sha256=sha(folder/'identity.json'),
                frozen_code_sha256=identity.get('code',{}),token_text_decode_verified=(decode is not None) if identity.get('timing_mode')=='free' else None,_identity=identity)
    if identity.get('split') not in ('validation','diagnostic'):
        return dict(base,errors=['Refused non-development benchmark before reading selected cases'])
    canonical=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    try:
        rows=read(folder/'selected-examples.json',[])
        selected={r['example_id']:r for r in rows}
        if not rows or len(selected)!=len(rows) or any(r.get('split')!=identity['split'] or not r.get('answerable',True) for r in rows):raise ValueError('Selected cases empty/duplicate or outside eligible split')
        if identity.get('selected_examples')!=[r['example_id'] for r in rows]:raise ValueError('Selection order/IDs differ from frozen identity')
        if identity.get('repetitions')!=2 or identity.get('timing_mode') not in ('free','gold-replay'):raise ValueError('Need exactly two repetitions and explicit free/gold-replay mode')
        counts=identity.get('amortization_questions',[])
        if not counts or any(type(n) is not int or n<1 for n in counts) or counts!=sorted(set(counts)):raise ValueError('Invalid amortization question counts')
        base.update(case_signature=cohort_signature(rows),selected_cases=len(rows),selected_families=len({r['document_id'] for r in rows}),
                    selected_example_ids=identity['selected_examples'],_selected=selected)
        campaign=folder.parent;training=read(campaign/'identity.json',{});training_env=read(campaign/'environment.json',{})
        if sha(campaign/'identity.json')!=identity['training_identity_sha256']:errors.append('Original training identity hash differs')
        if any(training.get(k)!=identity.get(k) for k in ('arm','tag')):errors.append('Training arm/tag differs from benchmark identity')
        config=training['config'];manifest=project/config['natural_manifest' if 'natural' in identity['arm'] else 'synthetic_manifest']
        if sha(manifest)!=identity['manifest_sha256'] or training.get('manifest_sha256')!=identity['manifest_sha256']:errors.append('Manifest hashes differ from training/benchmark identity')
        # Frozen sprint manifests contain only authorized train/development rows.
        # Tie the selected snapshot back to the exact original manifest rows.
        payload=manifest.read_bytes()
        manifest_rows=json.loads(payload) if payload.lstrip().startswith(b'[') else [json.loads(line) for line in payload.splitlines() if line.strip()]
        original={r['example_id']:r for r in manifest_rows if r.get('example_id') in selected}
        if len(original)!=len(rows) or any(original.get(r['example_id'])!=r for r in rows):errors.append('Selected cases differ from frozen manifest rows')
        if sha(checkpoint_path(campaign,identity['checkpoint']))!=identity['checkpoint_sha256']:errors.append('Checkpoint file hash differs')
        for path,value in identity.get('code',{}).items():
            snapshot=folder/'code'/path
            if not snapshot.exists() or sha(snapshot)!=value:errors.append('Missing/changed frozen source snapshot: '+path)
        environment=read(folder/'environment.json',{});verification=read(folder/'frozen-verification.json',{})
        if environment.get('torch')!=training_env.get('torch') or environment.get('dtype')!='torch.float32':errors.append('Benchmark runtime/dtype differs from frozen float32 training protocol')
        model_hashes=training_env.get('frozen_model_hashes',[]);actual=environment.get('frozen_hashes',{})
        if len(model_hashes)!=2 or [actual.get('source'),actual.get('target')]!=model_hashes:errors.append('Benchmark models do not match original training environment')
        if verification.get('before')!=actual or verification.get('after')!=actual or not all(verification.get(k) is True for k in ('models_unchanged','adapter_unchanged','checkpoint_file_unchanged')):
            errors.append('Frozen model/adapter/checkpoint verification incomplete')
        adapter_bytes=environment.get('adapter_parameter_bytes')
        if type(adapter_bytes) is not int or adapter_bytes<=0:errors.append('Adapter parameter byte count absent')
        if training_env.get('adapter_parameters') is not None and adapter_bytes!=4*training_env['adapter_parameters']:errors.append('Adapter parameter bytes differ from float32 training parameter count')
        if environment.get('checkpoint_step')!=config.get('training',{}).get('steps') and identity['checkpoint']=='final':errors.append('Final checkpoint step differs from declared training budget')
        base.update(environment=environment,adapter_parameter_bytes=adapter_bytes,checkpoint_sha256=identity['checkpoint_sha256'],
                    checkpoint_step=environment.get('checkpoint_step'),training_recipe=training,
                    total_model_FLOPs=None,allocator_peak_bytes=None)
        methods=[identity['arm']]+([NATIVE] if identity['native_B_included'] else [])
        found={}
        for path in sorted((folder/'records').glob('*.json')):
            wrapper=read(path)
            try:
                if wrapper.get('identity_sha256')!=canonical:raise ValueError('Raw record identity differs')
                cs=wrapper.get('conditions',[])
                if len(cs)!=len(methods) or {c.get('method') for c in cs}!=set(methods):raise ValueError('Missing/duplicate/foreign methods')
                key=cs[0]['example_id'];rep=cs[0]['repetition']
                if key not in selected or rep not in (0,1):raise ValueError('Unknown case/repetition')
                if path.name!=hashlib.sha256(key.encode()).hexdigest()+f'-{rep}.json':raise ValueError('Record filename does not match case/repetition')
                if (key,rep) in found:raise ValueError('Duplicate case/repetition wrapper')
                for c in cs:validate_condition(c,selected[key],identity,c['method'],rep,decode,tail_unit)
                found[key,rep]=cs
            except (ValueError,KeyError,TypeError) as exc:errors.append(path.name+': '+str(exc))
        expected={(key,rep) for key in selected for rep in (0,1)}
        if set(found)!=expected:errors.append('Incomplete exact case/repetition coverage')
        conditions=[c for cs in found.values() for c in cs]
        for method in methods:
            for key in selected:
                reps=[c for c in conditions if c['method']==method and c['example_id']==key]
                if len(reps)==2 and reps[0]['token_ids']!=reps[1]['token_ids']:errors.append('Token nondeterminism across repetitions: '+method+'/'+key)
                if len(reps)==2 and identity['timing_mode']=='gold-replay' and reps[0]['replay_observed_argmax_ids']!=reps[1]['replay_observed_argmax_ids']:
                    errors.append('Replay response nondeterminism across repetitions: '+method+'/'+key)
        summary=read(folder/'summary.json',{});events=read(folder/'events.jsonl',[],True)
        terminal=summary.get('status')=='complete' and summary.get('identity_sha256')==canonical and summary.get('count')==len(conditions)==len(rows)*2*len(methods)
        completed=any(e.get('stage')=='complete' and e.get('count')==len(conditions) and e.get('examples')==len(rows) for e in events)
        if not terminal or not completed:errors.append('Matching complete summary/event not available')
        expected_summary=dict(examples=len(rows),documents=len({r['document_id'] for r in rows}),repetitions=2,
                              timing_mode=identity['timing_mode'],amortization_questions=counts,native_B_included=identity['native_B_included'])
        if any(summary.get(k)!=v for k,v in expected_summary.items()):errors.append('Summary workload metadata differs from identity/cases')
        if summary.get('verification')!=verification:errors.append('Summary verification differs from separate frozen-verification file')
        errors.extend(summary_errors(summary,conditions))
        if summary.get('total_model_FLOPs') is not None or summary.get('allocator_peak_bytes') is not None:errors.append('Unsupported full-model FLOPs/allocator-peak claim')
        if identity['arm'].startswith('dense') and identity.get('dense_parity_requested'):
            parity=summary.get('parity',{})
            if parity.get('status')!='checked_after_timing' or parity.get('exact_generated_tokens_equal') is not True:errors.append('Requested dense materialized/factorized token parity not verified')
        cases=average_repetitions(conditions,selected,identity)
        base.update(verified_complete=not errors,raw_wrappers=len(found),expected_wrappers=len(expected),valid_conditions=len(conditions),
                    expected_conditions=len(expected)*len(methods),case_method_means=len(cases),_conditions=conditions,_cases=cases,
                    recorded_summary=summary,case_means=cases,
                    event_window_utc=dict(first=events[0].get('utc'),last=events[-1].get('utc')) if events else None,
                    primary_free_generation_parity=primary_token_join(folder,identity,conditions,environment.get('checkpoint_step')))
    except (ValueError,KeyError,TypeError,IndexError,OSError) as exc:errors.append('Could not verify benchmark: '+type(exc).__name__+': '+str(exc))
    return base


def metric_summary(cases,container='metrics'):
    fields=sorted({k for row in cases for k in row[container]})
    result={}
    for field in fields:
        valid=[r for r in cases if r[container].get(field) is not None]
        grouped=defaultdict(list)
        for r in valid:grouped[r['document_id']].append(r[container][field])
        result[field]=dict(available_cases=len(valid),expected_cases=len(cases),families=len(grouped),
            mean_case_value=statistics.mean(r[container][field] for r in valid) if valid else None,
            mean_equal_family_value=statistics.mean(statistics.mean(v) for v in grouped.values()) if grouped else None)
    return result


def grouped_summary(benchmark):
    result=[]
    for method in sorted({r['method'] for r in benchmark['_cases']}):
        all_cases=[r for r in benchmark['_cases'] if r['method']==method]
        for length in sorted({r['length_variant'] for r in all_cases})+['all']:
            cases=[r for r in all_cases if length=='all' or r['length_variant']==length]
            quality=None
            if benchmark['timing_mode']=='free':
                quality={metric:dict(case_mean=statistics.mean(r['free_generation_quality'][metric] for r in cases),
                    equal_family_mean=statistics.mean(statistics.mean(r['free_generation_quality'][metric] for r in cases if r['document_id']==d)
                        for d in {r['document_id'] for r in cases})) for metric in ('em','f1')}
            result.append(dict(method=method,length_variant=length,cases=len(cases),families=len({r['document_id'] for r in cases}),
                repetitions_averaged_within_case=2,timings=metric_summary(cases),unique_cache_bytes=metric_summary(cases,'memory'),
                adapter_parameter_bytes=0 if method==NATIVE else benchmark.get('adapter_parameter_bytes'),free_generation_quality=quality,
                memory_scope='Unique retained storage plus logical native tail; excludes model/adapter weights, transient mounts/workspace and allocator peak. Native B can discard irrelevant A storage.',
                native_reference_cache_field='deployable_logical_cache_bytes_if_A_released' if method==NATIVE else None))
    return result


def paired_family(left,right,expected_ids,metric,draws=2000,seed=620028,ratio=False):
    a={r['example_id']:r for r in left};b={r['example_id']:r for r in right};groups=defaultdict(list)
    if set(a)!=set(expected_ids) or set(b)!=set(expected_ids):return dict(ready=False,reason='Incomplete exact paired-case coverage',ci95=None,delta=None)
    for key in sorted(expected_ids):
        if a[key]['document_id']!=b[key]['document_id']:return dict(ready=False,reason='Paired family identity differs',ci95=None,delta=None)
        x,y=a[key]['metrics'].get(metric),b[key]['metrics'].get(metric)
        if x is None or y is None or (ratio and x<=0):return dict(ready=False,reason='Metric unavailable or nonpositive ratio denominator for at least one paired case',ci95=None,delta=None)
        groups[a[key]['document_id']].append(y/x if ratio else y-x)
    values=[statistics.mean(groups[d]) for d in sorted(groups)]
    if not values:return dict(ready=False,reason='No paired families',ci95=None,delta=None)
    rng=random.Random(seed);samples=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(draws))
    def q(p):
        x=(len(samples)-1)*p;lo,hi=math.floor(x),math.ceil(x)
        return samples[lo]+(samples[hi]-samples[lo])*(x-lo)
    return dict(ready=True,metric=metric,delta=statistics.mean(values),ci95=[q(.025),q(.975)],
                estimand='equal-family mean of per-case right/left ratios' if ratio else 'equal-family mean of per-case right-minus-left differences',
                direction='right_over_left' if ratio else 'right_minus_left',cases=len(expected_ids),families=len(values),
                repetitions_are_averaged=True,draws=draws,seed=seed,small_family_sample=len(values)<10,
                uncertainty_scope='Case/family variation only; sequential-job/system-load and timing-repetition uncertainty are not captured')


def compatibility(left,right,mode_link=False):
    a,b=left.get('_identity',{}),right.get('_identity',{});errors=[]
    if not left.get('verified_complete') or not right.get('verified_complete'):errors.append('One or both benchmark jobs are incomplete/unverified')
    if not left.get('case_signature') or left.get('case_signature')!=right.get('case_signature'):errors.append('Full selected case signatures differ')
    fields=['manifest_sha256','selected_examples','repetitions','split','checkpoint','amortization_questions','config_sha256','code','native_B_included']
    if not mode_link and a.get('timing_mode')=='free':fields+=['max_new_tokens']
    if mode_link:fields+=['checkpoint_sha256','training_identity_sha256']
    else:fields+=['timing_mode']
    for field in fields:
        if a.get(field)!=b.get(field):errors.append('Workload identity differs: '+field)
    ea,eb=left.get('environment',{}),right.get('environment',{})
    for field in ('torch','device','dtype','checkpoint_step'):
        if ea.get(field)!=eb.get(field):errors.append('Execution environment/checkpoint step differs: '+field)
    for role in ('source','target'):
        if ea.get('frozen_hashes',{}).get(role)!=eb.get('frozen_hashes',{}).get(role):errors.append('Frozen LM hash differs: '+role)
    if mode_link and (ea.get('frozen_hashes',{}).get('adapter')!=eb.get('frozen_hashes',{}).get('adapter') or ea.get('adapter_parameter_bytes')!=eb.get('adapter_parameter_bytes')):
        errors.append('Free/replay loaded adapter identity differs')
    if not mode_link and a.get('timing_mode')=='gold-replay':
        at={(r['method'],r['example_id'],r['repetition']):r['token_ids'] for r in left['_conditions']}
        bt={(r['method'],r['example_id'],r['repetition']):r['token_ids'] for r in right['_conditions']}
        for key in a.get('selected_examples',[]):
            for rep in (0,1):
                if at.get((a['arm'],key,rep))!=bt.get((b['arm'],key,rep)):errors.append('Matched replay token IDs differ')
    return errors


def compare_cases(left,right,left_id,right_id,expected,draws):
    output=[];lengths=sorted({r['length_variant'] for r in left+right})
    for length in lengths+['all']:
        a=[r for r in left if length=='all' or r['length_variant']==length]
        b=[r for r in right if length=='all' or r['length_variant']==length]
        ids={key for key,row in expected.items() if length=='all' or str(row['length_variant'])==length}
        fields=sorted({k for row in a+b for k in row['metrics']})
        output.append(dict(left=left_id,right=right_id,length_variant=length,
            metrics={field:dict(difference=paired_family(a,b,ids,field,draws),ratio=paired_family(a,b,ids,field,draws,ratio=True)) for field in fields}))
    return output


def break_even(left,right,include_A=False):
    """Local linear cost P+first+T*decode, not measured longer serving."""
    if not left or not right:return dict(status='undefined',reason='Missing matched cases',transitions=None)
    def params(rows):
        grouped=defaultdict(list)
        for r in rows:
            m=r['metrics']
            if m.get('decode_transition_seconds') is None:return None
            intercept=m['preparation_seconds']+m['query_first_token_seconds']+((m.get('source_A_prefill_seconds') or 0) if include_A else 0)
            grouped[r['document_id']].append((intercept,m['decode_transition_seconds']))
        return tuple(statistics.mean(statistics.mean(v[i] for v in values) for values in grouped.values()) for i in (0,1))
    a,b=params(left),params(right)
    scope='Local linear extrapolation from one matched-gold replay workload; not measured long-generation throughput; ignores growing-cache/nonlinear effects'
    if a is None or b is None:return dict(status='undefined',reason='No decode transition in at least one case',transitions=None,scope=scope)
    da,db=a[0]-b[0],a[1]-b[1]
    observed=[r['metrics']['decode_transitions'] for r in left+right]
    base=dict(left_intercept_seconds=a[0],right_intercept_seconds=b[0],left_seconds_per_transition=a[1],right_seconds_per_transition=b[1],
              right_minus_left_at_zero=-da,right_minus_left_slope=-db,crossover_uncertainty_not_estimated=True,
              cost_scope='including_source_A_once' if include_A else 'existing_A_cache',observed_transition_range=[min(observed),max(observed)],scope=scope)
    if abs(db)<1e-15:return dict(base,status='undefined',reason='Parallel equal-slope lines' if abs(da)>=1e-15 else 'Identical local lines: every transition count ties',transitions=None)
    t=-da/db
    return dict(base,status='negative_crossover' if t<0 else 'within_observed_range' if min(observed)-1e-9<=t<=max(observed)+1e-9 else 'outside_observed_range',
                transitions=t,nonnegative_crossover=t>=0,
                right_minus_left_at_observed_range=[-(da+db*value) for value in [min(observed),max(observed)]])


def analyses(benchmarks,draws):
    local=[];cross=[];links=[];crossovers=[]
    for job in benchmarks:
        if not job.get('verified_complete') or not job.get('_identity',{}).get('native_B_included'):continue
        native=[r for r in job['_cases'] if r['method']==NATIVE];arm=[r for r in job['_cases'] if r['method']==job['arm']]
        values=compare_cases(native,arm,job['benchmark_id']+'::'+NATIVE,job['benchmark_id']+'::'+job['arm'],job['_selected'],draws)
        local.append(dict(benchmark_id=job['benchmark_id'],timing_mode=job['timing_mode'],comparisons=values,
                          interpretation='Native B is the within-job local reference; positive time deltas / ratios above1 mean transfer costs more'))
        if job['timing_mode']=='gold-replay':
            for length in sorted({r['length_variant'] for r in arm}):
                a=[r for r in native if r['length_variant']==length];b=[r for r in arm if r['length_variant']==length]
                crossovers.append(dict(left=job['benchmark_id']+'::'+NATIVE,right=job['benchmark_id']+'::'+job['arm'],length_variant=length,
                                       existing_A=break_even(a,b),including_A=break_even(a,b,True)))
    for a,b in itertools.combinations(benchmarks,2):
        if not a.get('_identity') or not b.get('_identity'):continue
        if a['arm']==b['arm'] and a['timing_mode']!=b['timing_mode']:
            errors=compatibility(a,b,True)
            links.append(dict(left=a['benchmark_id'],right=b['benchmark_id'],ready=not errors,errors=errors,
                free_generation_caps_equal=a['_identity']['max_new_tokens']==b['_identity']['max_new_tokens'],
                purpose='Same checkpoint/cases; free generation quality and output lengths remain separate from forced-token timing'))
        if a['arm']==b['arm'] or a['timing_mode']!=b['timing_mode']:continue
        errors=compatibility(a,b)
        entry=dict(left=a['benchmark_id'],right=b['benchmark_id'],timing_mode=a['timing_mode'],ready=not errors,errors=errors,
            primary_per_token_comparison=a['timing_mode']=='gold-replay',architecture_only_comparison=False,
            checkpoint_hashes=[a.get('checkpoint_sha256'),b.get('checkpoint_sha256')],
            limitation='Separate sequential arm jobs; raw times and local-native normalization do not remove thermal/system-load/order effects or prove optimal GPU implementation',comparisons=[])
        if not errors:
            left=[r for r in a['_cases'] if r['method']==a['arm']];right=[r for r in b['_cases'] if r['method']==b['arm']]
            entry['comparisons']=compare_cases(left,right,a['benchmark_id']+'::'+a['arm'],b['benchmark_id']+'::'+b['arm'],a['_selected'],draws)
            if a['_identity']['native_B_included'] and b['_identity']['native_B_included']:
                normalized=[]
                for job,cases in [(a,left),(b,right)]:
                    native={r['example_id']:r for r in job['_cases'] if r['method']==NATIVE};values=[]
                    for row in cases:
                        value=dict(row);value['metrics']={k:(v/native[row['example_id']]['metrics'][k] if v is not None and native[row['example_id']]['metrics'].get(k) not in (None,0) else None) for k,v in row['metrics'].items()}
                        values.append(value)
                    normalized.append(values)
                entry['relative_to_each_jobs_native']=compare_cases(*normalized,a['benchmark_id'],b['benchmark_id'],a['_selected'],draws)
            if a['timing_mode']=='gold-replay':
                for length in sorted({r['length_variant'] for r in left}):
                    x=[r for r in left if r['length_variant']==length];y=[r for r in right if r['length_variant']==length]
                    crossovers.append(dict(left=a['benchmark_id'],right=b['benchmark_id'],length_variant=length,
                                           existing_A=break_even(x,y),including_A=break_even(x,y,True)))
        cross.append(entry)
    return dict(within_job_native_comparisons=local,cross_arm_comparisons=cross,free_replay_workload_links=links,local_linear_break_even=crossovers)


def public(value):
    if isinstance(value,dict):return {k:public(v) for k,v in value.items() if not k.startswith('_')}
    if isinstance(value,list):return [public(v) for v in value]
    return value


def analyze(paths,project=PROJECT,draws=2000):
    global SOURCES
    SOURCES={};project=Path(project).resolve();paths=[Path(p).resolve() for p in paths]
    if len(set(paths))!=len(paths):raise ValueError('Duplicate benchmark directories after canonical resolution')
    if draws<1:raise ValueError('Positive bootstrap draws required')
    decoder=None;decoder_status='not needed: no benchmark inputs';tail_unit=None
    if paths:
        model=project/'results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target'
        cfg=read(model/'config.json',{})
        if cfg:
            scalar_bytes=4  # Frozen benchmark uses float32; checked against environment below.
            head_dim=cfg['head_dim'] if 'head_dim' in cfg else cfg['hidden_size']//cfg['num_attention_heads']
            tail_unit=2*cfg['num_hidden_layers']*cfg['num_key_value_heads']*head_dim*scalar_bytes
        if (model/'tokenizer.json').exists():
            try:
                from tokenizers import Tokenizer
                tok=Tokenizer.from_file(str(model/'tokenizer.json'));sha(model/'tokenizer.json')
                decoder=lambda tokens:tok.decode(tokens,skip_special_tokens=True).strip();decoder_status='pinned tokenizer; CPU decode only'
            except ImportError:decoder_status='tokenizers unavailable; token text decode not independently verified'
        else:decoder_status='tokenizer snapshot absent; token text decode not independently verified'
    jobs=[audit_benchmark(path,project,decoder,tail_unit) for path in paths]
    for job in jobs:job['grouped_costs']=grouped_summary(job)
    result=dict(schema=1,generated_utc=datetime.now(timezone.utc).isoformat(),benchmark_count=len(jobs),
        status='no_benchmarks_available' if not jobs else 'complete_inputs_verified' if all(j.get('verified_complete') for j in jobs) else 'partial_or_invalid_inputs',
        timing_results_available=any(j.get('verified_complete') for j in jobs),benchmarks=jobs,decoder_status=decoder_status,
        **analyses(jobs,draws),total_model_FLOPs=None,allocator_peak_bytes=None,
        metric_contract='Average2 repetitions within each exact case first. Equal-gold replay is primary per-token comparison. Free generation reports actual output length and QA separately. Family bootstrap never treats repeats or length variants as independent.',
        limitations=['Sequential arm jobs and system/thermal load; each native B is a local within-job reference.',
            'Concrete Python/MPS packing and native/dense prefix-mount cloning costs are included; no optimal GPU/kernel or throughput claim.',
            'Retained storage excludes model/adapter weights, transient clones/workspace and allocator peak; adapter bytes reported separately.',
            'N-question amortization and transition break-even are models, not measured repeated-question or long-generation serving.',
            'Forced replay does not measure answer accuracy, learned stopping or free-generation quality.'],source_hashes=SOURCES)
    return public(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='results/autoresearch/20261128-qa-interface',help='Discover only this root/campaigns/*/benchmark-* when no explicit dirs supplied')
    parser.add_argument('--benchmark-dir',action='append',default=[],help='Exact saved benchmark directory; repeat for both arms/modes')
    parser.add_argument('--output',required=True);parser.add_argument('--draws',type=int,default=2000);args=parser.parse_args()
    resolve=lambda p:Path(p) if Path(p).is_absolute() else PROJECT/p
    paths=[resolve(p) for p in args.benchmark_dir] if args.benchmark_dir else sorted(p for p in (resolve(args.root)/'campaigns').glob('*/benchmark-*') if p.is_dir())
    result=analyze(paths,draws=args.draws);target=resolve(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n');temporary.replace(target)
    print(json.dumps(dict(status=result['status'],benchmarks=result['benchmark_count'],timing_results_available=result['timing_results_available'],output=str(target))))


if __name__=='__main__':main()
