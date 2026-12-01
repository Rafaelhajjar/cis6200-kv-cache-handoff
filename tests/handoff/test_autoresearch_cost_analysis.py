"""Pure JSON/metric fixtures: no measured benchmark results or model execution."""
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import statistics
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import autoresearch_cost_analysis as audit


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def put_lines(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def byte_sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_job(project,arm='lazy_mixed',mode='gold-replay'):
    rows=[dict(example_id=f'{doc}-{length}',document_id=doc,split='validation',length_variant=length,answerable=True,
        context_sha256=f'context-{doc}-{length}',question=f'Question{doc}',answers=['12345678'],prefix_ids=[1,2,3],suffix_ids=[4,5],gold_ids=[7,8,151645])
        for doc in ('a','b') for length in (256,2048,4096)]
    manifest=project/'data.jsonl';put_lines(manifest,rows)
    config=dict(root='results/sprint',synthetic_manifest='data.jsonl',natural_manifest='data.jsonl',training={'steps':720},evaluation={'max_new_tokens':64})
    config_path=project/'config.json';put(config_path,config)
    campaign=project/'results/sprint/campaigns'/f'{arm}-v1'
    training=dict(arm=arm,tag='v1',config=config,manifest_sha256=byte_sha(manifest),code={})
    put(campaign/'identity.json',training)
    parameter_count=10 if arm.startswith('lazy') else 20
    put(campaign/'environment.json',dict(torch='fixtureTorch',frozen_model_hashes=['S','T'],adapter_parameters=parameter_count))
    checkpoint=campaign/'final.pt';checkpoint.write_bytes(('fixture bytes, never deserialized:'+arm).encode())
    workload='gold-replay' if mode=='gold-replay' else 't64';folder=campaign/f'benchmark-validation-final-d2-{workload}'
    code={}
    for name in ['scripts/autoresearch_benchmark.py','scripts/autoresearch_fixed_replay.py']:
        snapshot=folder/'code'/name;snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_text('# fixture code bytes, never imported\n');code[name]=byte_sha(snapshot)
    identity=dict(arm=arm,tag='v1',split='validation',checkpoint='final',checkpoint_sha256=byte_sha(checkpoint),config_sha256=byte_sha(config_path),
        training_identity_sha256=byte_sha(campaign/'identity.json'),manifest_sha256=byte_sha(manifest),selected_examples=[r['example_id'] for r in rows],
        max_new_tokens=64,repetitions=2,timing_mode=mode,amortization_questions=[1,4],native_B_included=True,dense_parity_requested=False,code=code)
    put(folder/'identity.json',identity);put(folder/'selected-examples.json',rows)
    ih=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    hashes=dict(source='S',target='T',adapter=arm)
    environment=dict(torch='fixtureTorch',device='fixture:cpu',dtype='torch.float32',frozen_hashes=hashes,checkpoint_step=720,adapter_parameter_bytes=4*parameter_count)
    put(folder/'environment.json',environment)
    verification=dict(models_unchanged=True,adapter_unchanged=True,checkpoint_file_unchanged=True,before=hashes,after=hashes)
    put(folder/'frozen-verification.json',verification)
    all_conditions=[]
    for row in rows:
        for rep in (0,1):
            conditions=[]
            for method in [audit.NATIVE,arm]:
                native=method==audit.NATIVE;lazy=method.startswith('lazy')
                if native:
                    factor=1 if arm.startswith('lazy') else 2
                    prep=(1+2*rep)*factor;first=(.1+.2*rep)*factor;decode=(.2+.2*rep)*factor
                elif lazy:prep=.5+.2*rep;first=.2+.2*rep;decode=.4+.2*rep
                else:prep=1.1+.2*rep;first=.1+.2*rep;decode=.2+.2*rep
                generation=first+2*decode;source=None if native else .25+.2*rep
                deployment=80 if lazy else 48;incremental=32 if lazy else 48;union=48+incremental;tail=64
                memory=dict(source_A_prefix_bytes=48,deployment_prefix_storage_bytes=deployment,deployment_incremental_prefix_bytes=incremental,
                    total_prefix_bytes_if_A_retained=union,logical_B_native_tail_bytes_after_generation=tail,total_logical_cache_bytes_if_A_retained=union+tail,
                    deployable_logical_cache_bytes_if_A_released=deployment+tail)
                c=dict(method=method,example_id=row['example_id'],document_id=row['document_id'],length_variant=row['length_variant'],repetition=rep,
                    timing_mode=mode,token_ids=row['gold_ids'],generation_eos_token_ids=[151645,151643],gold_eos_token_id=151645,
                    generated_tokens=3,decode_transitions=2,source_A_prefill_seconds=source,
                    compile_seconds=.2 if lazy else 0.,packing_seconds=prep-.2 if lazy else 0.,materialization_seconds=prep if not native and not lazy else 0.,
                    preparation_seconds=prep,query_first_token_seconds=first,generation_seconds=generation,decode_transition_seconds=decode,
                    answer_seconds_from_existing_A_cache=prep+generation,end_to_end_seconds_including_A_prefill=(source or 0)+prep+generation,
                    prediction=None if mode=='gold-replay' else '12345678',terminated_with_eos=None if mode=='gold-replay' else True,
                    em=None if mode=='gold-replay' else 1.,f1=None if mode=='gold-replay' else 1.,memory=memory,
                    modelled_amortization=[dict(questions=n,once_only_preparation_seconds=prep,query_decode_seconds_per_question=generation,
                        total_seconds_from_existing_A_cache=prep+n*generation,total_seconds_including_source_A_prefill=(source or 0)+prep+n*generation) for n in [1,4]])
                if mode=='gold-replay':c.update(forced_token_ids=row['gold_ids'],replay_observed_argmax_ids=[9,9,151645],consumed_suffix_and_forced_tokens=4)
                conditions.append(c);all_conditions.append(c)
            put(folder/'records'/(hashlib.sha256(row['example_id'].encode()).hexdigest()+f'-{rep}.json'),dict(identity_sha256=ih,conditions=conditions))
    groups=defaultdict(list)
    for c in all_conditions:groups[c['method'],str(c['length_variant'])].append(c)
    results=[]
    for (method,length),cs in groups.items():
        results.append(dict(method=method,length_variant=length,repetitions=len(cs),examples=len({c['example_id'] for c in cs}),tokens_deterministic=True,
            replay_responses_deterministic=True if mode=='gold-replay' else None,mean_generated_tokens=3,
            median_seconds={k:statistics.median(c[k] for c in cs if c[k] is not None) if any(c[k] is not None for c in cs) else None for k in audit.TIMINGS}))
    put(folder/'summary.json',dict(status='complete',identity_sha256=ih,count=24,examples=6,documents=2,repetitions=2,timing_mode=mode,
        amortization_questions=[1,4],native_B_included=True,results=results,parity={'status':'not_requested'},verification=verification,total_model_FLOPs=None,allocator_peak_bytes=None))
    put_lines(folder/'events.jsonl',[dict(stage='complete',count=24,examples=6)])
    if mode=='free':
        primary=campaign/'evaluate-validation-final';summary=dict(status='evaluation_complete',step=720,split='validation',checkpoint='final',count=6,elapsed_seconds=2.)
        put(primary/'summary.json',summary)
        put_lines(campaign/'events.jsonl',[dict(stage='evaluation_complete',step=720,split='validation',checkpoint='final',count=6,elapsed_seconds=2.,models_unchanged=True)])
        for r in rows:put(primary/(r['example_id']+'.json'),dict(example_id=r['example_id'],document_id=r['document_id'],length_variant=r['length_variant'],token_ids=r['gold_ids'],prediction='12345678',em=1.,f1=1.))
    return folder


def test_two_rep_means_precede_family_comparison_and_replay_has_no_quality(tmp_path):
    folder=fixture_job(tmp_path)
    result=audit.analyze([folder],project=tmp_path,draws=30)
    job=result['benchmarks'][0]
    assert job['verified_complete'] and len(job['case_means'])==12
    row=next(r for r in job['case_means'] if r['method']=='lazy_mixed')
    assert row['repetitions_averaged']==2 and row['metrics']['decode_transition_seconds']==pytest.approx(.5)
    assert row['metrics']['preparation_seconds']==pytest.approx(.6)
    assert row['metrics']['modelled_N4_existing_A_seconds']==pytest.approx(.6+4*1.3)
    assert row['free_generation_quality'] is None and result['total_model_FLOPs'] is None and result['allocator_peak_bytes'] is None
    paired=result['within_job_native_comparisons'][0]['comparisons'][-1]['metrics']['decode_transition_seconds']['difference']
    assert paired['families']==2 and paired['cases']==6 and paired['delta']==pytest.approx(.2)
    assert paired['ci95']==pytest.approx([.2,.2])


def test_cross_arm_replay_matches_workload_and_keeps_each_jobs_native(tmp_path):
    lazy=fixture_job(tmp_path);dense=fixture_job(tmp_path,'dense_mixed')
    result=audit.analyze([dense,lazy],project=tmp_path,draws=30)
    cross=result['cross_arm_comparisons'][0]
    assert cross['ready'] and cross['primary_per_token_comparison'] and not cross['architecture_only_comparison']
    allcost=cross['comparisons'][-1]['metrics']['decode_transition_seconds']
    assert allcost['difference']['delta']==pytest.approx(.2)
    assert allcost['ratio']['delta']==pytest.approx(.5/.3)
    normalized=cross['relative_to_each_jobs_native'][-1]['metrics']['decode_transition_seconds']['ratio']
    assert normalized['delta']==pytest.approx((.5/.3)/(.3/.6))
    crossover=next(v for v in result['local_linear_break_even'] if v['left']==str(dense) and v['right']==str(lazy))
    assert crossover['existing_A']['transitions']==pytest.approx(2.5)
    assert crossover['existing_A']['status']=='outside_observed_range'


def test_free_and_replay_link_by_exact_checkpoint_and_cases_without_quality_leak(tmp_path):
    replay=fixture_job(tmp_path);free=fixture_job(tmp_path,mode='free')
    result=audit.analyze([replay,free],project=tmp_path,draws=20)
    assert len(result['free_replay_workload_links'])==1 and result['free_replay_workload_links'][0]['ready']
    assert not result['cross_arm_comparisons']
    freeresult=next(j for j in result['benchmarks'] if j['timing_mode']=='free')
    assert freeresult['primary_free_generation_parity']['status']=='complete_match'
    assert all(r['free_generation_quality']['em']==1 for r in freeresult['case_means'])
    replayresult=next(j for j in result['benchmarks'] if j['timing_mode']=='gold-replay')
    assert all(r['free_generation_quality'] is None for r in replayresult['case_means'])


@pytest.mark.parametrize('change,match',[
    (lambda c:c.update(decode_transition_seconds=999),'denominator/formula'),
    (lambda c:c.update(answer_seconds_from_existing_A_cache=999),'Existing-A total'),
    (lambda c:c['memory'].update(total_prefix_bytes_if_A_retained=999),'union bytes'),
    (lambda c:c['modelled_amortization'][0].update(total_seconds_from_existing_A_cache=999),'Amortization arithmetic'),
    (lambda c:c.update(token_ids=[9,8,151645]),'exactly equal case gold'),
    (lambda c:c.update(em=1.),'cannot claim answer quality'),
])
def test_corrupt_raw_metrics_quarantine_inference(tmp_path,change,match):
    folder=fixture_job(tmp_path);path=next((folder/'records').glob('*.json'));v=json.loads(path.read_text());change(v['conditions'][-1]);put(path,v)
    result=audit.analyze([folder],project=tmp_path,draws=10);job=result['benchmarks'][0]
    assert not job['verified_complete'] and any(match in e for e in job['errors'])
    assert not result['within_job_native_comparisons'] and not result['timing_results_available']


def test_missing_rep_prevents_pair_ci_and_repetition_is_not_an_independent_case(tmp_path):
    folder=fixture_job(tmp_path);next((folder/'records').glob('*.json')).unlink()
    result=audit.analyze([folder],project=tmp_path,draws=10);job=result['benchmarks'][0]
    assert not job['verified_complete'] and job['raw_wrappers']==11 and job['expected_wrappers']==12
    assert job['case_method_means']==10 and not result['within_job_native_comparisons']


def test_bootstrap_gives_equal_family_weight_not_rep_or_length_weight():
    left=[dict(example_id=str(i),document_id='a' if i<4 else 'b',metrics={'m':0}) for i in range(5)]
    right=[dict(r,metrics={'m':1 if r['document_id']=='a' else 0}) for r in left]
    report=audit.paired_family(left,right,{r['example_id'] for r in left},'m',draws=50)
    assert report['delta']==.5 and report['families']==2 and report['cases']==5
    report=audit.paired_family(left,right[:-1],{r['example_id'] for r in left},'m',draws=50)
    assert not report['ready'] and report['ci95'] is None


def test_mismatched_reused_case_id_blocks_cross_arm_comparison(tmp_path):
    lazy=fixture_job(tmp_path);dense=fixture_job(tmp_path,'dense_mixed')
    selected=json.loads((dense/'selected-examples.json').read_text());selected[0]['suffix_ids']=[99];put(dense/'selected-examples.json',selected)
    result=audit.analyze([lazy,dense],project=tmp_path,draws=10)
    cross=result['cross_arm_comparisons'][0]
    assert not cross['ready'] and 'Full selected case signatures differ' in cross['errors'] and not cross['comparisons']


def test_finalholdout_refused_before_selected_text_is_read(tmp_path,monkeypatch):
    folder=fixture_job(tmp_path);identity=json.loads((folder/'identity.json').read_text());identity['split']='final_holdout';put(folder/'identity.json',identity)
    (folder/'selected-examples.json').write_text('Protected sentinel invalidJSON; must not read')
    result=audit.analyze([folder],project=tmp_path,draws=10)
    assert not result['benchmarks'][0]['verified_complete']
    assert 'before reading selected cases' in result['benchmarks'][0]['errors'][0]


def test_break_even_negative_undefined_and_observed_statuses():
    def row(prep,first,decode,trans=2):return [dict(document_id='a',metrics=dict(preparation_seconds=prep,query_first_token_seconds=first,decode_transition_seconds=decode,decode_transitions=trans,source_A_prefill_seconds=.1))]
    assert audit.break_even(row(1,0,.2),row(2,0,.2))['status']=='undefined'
    assert audit.break_even(row(1,0,.2),row(2,0,.4))['status']=='negative_crossover'
    point=audit.break_even(row(1,0,.4),row(1.4,0,.2))
    assert point['transitions']==pytest.approx(2.)
    assert point['status']=='within_observed_range'


def test_empty_readiness_does_not_invent_timings_and_duplicate_inputs_fail(tmp_path):
    result=audit.analyze([],project=tmp_path)
    assert result['status']=='no_benchmarks_available' and not result['timing_results_available']
    assert result['benchmarks']==result['cross_arm_comparisons']==result['local_linear_break_even']==[]
    folder=fixture_job(tmp_path)
    with pytest.raises(ValueError,match='Duplicate benchmark'):audit.analyze([folder,folder/'..'/folder.name],project=tmp_path)


def test_primary_join_uses_own_completion_not_latest_global_summary(tmp_path):
    folder=fixture_job(tmp_path,mode='free')
    put(folder.parent/'evaluate-summary.json',dict(checkpoint='best',models_unchanged=False,status='incomplete'))
    result=audit.analyze([folder],project=tmp_path,draws=10)
    assert result['benchmarks'][0]['primary_free_generation_parity']['status']=='complete_match'
    put_lines(folder.parent/'events.jsonl',[])
    result=audit.analyze([folder],project=tmp_path,draws=10)
    assert result['benchmarks'][0]['primary_free_generation_parity']['status']=='mismatch_or_unverified'


def test_native_does_not_charge_A_and_summary_medians_are_independently_checked(tmp_path):
    folder=fixture_job(tmp_path)
    path=next((folder/'records').glob('*.json'));raw=json.loads(path.read_text());raw['conditions'][0]['source_A_prefill_seconds']=.2;put(path,raw)
    result=audit.analyze([folder],project=tmp_path,draws=10)
    assert any('must not charge A' in e for e in result['benchmarks'][0]['errors'])
    folder=fixture_job(tmp_path)
    saved=json.loads((folder/'summary.json').read_text());saved['results'][0]['median_seconds']['generation_seconds']=999;put(folder/'summary.json',saved)
    result=audit.analyze([folder],project=tmp_path,draws=10)
    assert any('summary median differs' in e for e in result['benchmarks'][0]['errors'])


def test_changed_checkpoint_bytes_block_all_inference(tmp_path):
    folder=fixture_job(tmp_path);(folder.parent/'final.pt').write_bytes(b'changed checkpoint bytes')
    result=audit.analyze([folder],project=tmp_path,draws=10)
    assert not result['benchmarks'][0]['verified_complete']
    assert any('Checkpoint file hash differs' in e for e in result['benchmarks'][0]['errors'])


def test_selected_snapshot_must_match_actual_frozen_manifest(tmp_path):
    folder=fixture_job(tmp_path)
    rows=json.loads((folder/'selected-examples.json').read_text());rows[0]['question']='Reused ID with a changed question';put(folder/'selected-examples.json',rows)
    result=audit.analyze([folder],project=tmp_path,draws=10)
    assert not result['benchmarks'][0]['verified_complete']
    assert any('Selected cases differ from frozen manifest rows' in e for e in result['benchmarks'][0]['errors'])


def test_both_pinned_EOS_ids_are_required_and_alternate_stop_is_valid(tmp_path):
    folder=fixture_job(tmp_path,mode='free')
    path=next((folder/'records').glob('*.json'));raw=json.loads(path.read_text())
    row=json.loads((folder/'selected-examples.json').read_text())[0];identity=json.loads((folder/'identity.json').read_text())
    condition=next(c for c in raw['conditions'] if c['method']==audit.NATIVE)
    row=next(r for r in json.loads((folder/'selected-examples.json').read_text()) if r['example_id']==condition['example_id'])
    condition['token_ids'][-1]=151643
    audit.validate_condition(condition,row,identity,audit.NATIVE,condition['repetition'])
    condition['generation_eos_token_ids']=[151645]
    with pytest.raises(ValueError,match='both pinned EOS IDs'):
        audit.validate_condition(condition,row,identity,audit.NATIVE,condition['repetition'])
