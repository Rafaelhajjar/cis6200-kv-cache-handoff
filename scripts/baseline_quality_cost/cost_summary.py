"""Independent full-matrix acceptance and equal-document paired cost summaries."""
from collections import defaultdict
from pathlib import Path
import argparse,json,random,sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_load

def accepted(job):
    folder=c.C/'jobs'/job/'v1';cfg=c.load(folder/'config.json');summary=c.load(folder/'summary.json')
    parent=c.load(c.C/'control/jobs'/f'{job}--v1.json')
    c.require(parent['status']==summary['status']=='complete' and parent['exit_code']==0 and
        parent['summary_sha256']==c.sha(c.path(folder/'summary.json')) and parent['config_sha256']==summary['config_sha256']==c.sha(c.path(folder/'config.json')) and
        not c.path(folder/'FAILED.json').exists(),'Cost parent/child lacks terminal acceptance')
    c.require(summary['code_config_unchanged'] and summary['input_pins_unchanged'] and summary['models_unchanged'] and
        summary['physical_model_files_unchanged'] and summary['model_hooks_forwards_and_registrations_restored'] and
        summary['models_frozen_and_eval'],'Cost frozen-state proof incomplete')
    def refs(value):
        if isinstance(value,dict):
            if set(value)=={'path','sha256'}:c.require(c.sha(c.path(value['path']))==value['sha256'],'Cost configuration reference changed')
            else:
                for item in value.values():refs(item)
        elif isinstance(value,list):
            for item in value:refs(item)
    refs(cfg)
    for name,digest in cfg['code_pins'].items():
        c.require(c.sha(c.path(folder/'code'/name))==digest,'Cost archived executable changed')
    return cfg,summary

def nonnegative(value):return type(value) in (int,float) and math.isfinite(value) and value>=0

def environment_validity(record,protocol):
    trace=record['environment_trace'];c.require(isinstance(trace,list) and trace and isinstance(record['environment_trace_errors'],list) and record['environment_before']==trace[0] and
        record['environment_after']==trace[-1],'Cost environment boundary/trace mismatch')
    criteria=protocol['invalidity'];reasons=set()
    if max(r['memory_pressure_level'] for r in trace)>=criteria['critical_pressure_level_at_least']:reasons.add('critical_OS_memory_pressure')
    if max(r['swap_used_bytes'] for r in trace)-trace[0]['swap_used_bytes']>criteria['swap_growth_bytes']:reasons.add('swap_growth_above256MiB')
    if min(r['internal_free_bytes'] for r in trace)<criteria['disk_reserve_bytes']:reasons.add('disk_reserve_below4GiB')
    if record['environment_trace_errors']:reasons.add('environment_observation_failed')
    c.require(set(record['invalid_reasons'])==reasons and type(record['valid_environment']) is bool and
        record['valid_environment']==(not reasons),'Cost environment validity/retry cause was misclassified')
    return not reasons

def complete_attempt_shape(record,mode,rep,doc,ids,method_order,boundaries):
    c.require((record['mode'],record['rep'],record['document_id'],record['questions'])==(mode,rep,doc,len(ids)) and
              record['method_order']==method_order,'Retry changed paired-block identity/order')
    seen=set()
    for item in record['measurements']:
        pair=(item['method_id'],item['boundary'])
        c.require(pair not in seen and pair in {(key,boundary) for key in method_order for boundary in boundaries} and
            item['questions']==len(ids) and [r['case_id'] for r in item['records']]==ids,'Incomplete paired retry measurement')
        seen.add(pair);document_metrics(item)
    c.require(seen=={(key,boundary) for key in method_order for boundary in boundaries},'Whole paired retry was not completed')

def document_metrics(measurement):
    rows=measurement['records'];transitions=sum(r['subsequent_token_transitions'] for r in rows)
    memory=measurement['memory_snapshot_after_last_question']
    rates=[r['decode_seconds']/r['subsequent_token_transitions'] for r in rows if r['subsequent_token_transitions']]
    c.require(nonnegative(measurement['document_workload_seconds']) and all(nonnegative(v) for k,v in memory.items()
        if k in ('state_unique_storage_bytes','adapter_unique_storage_bytes','active_receiver_weight_unique_storage_bytes',
                 'mps_current_allocated_bytes','mps_driver_allocated_bytes')),'Invalid total/memory observation')
    for key in ('isolated_source_preparation_seconds','isolated_handoff_preparation_seconds'):
        c.require(measurement[key] is None or nonnegative(measurement[key]),'Invalid isolated preparation time')
    if all('answer_token_complete_seconds' in row for row in rows):
        c.require(sum(r['answer_token_complete_seconds'] for r in rows)<=measurement['document_workload_seconds']+1e-5,
                  'Complete question intervals exceed independent document clock')
    return {'switch_to_first_token_seconds':sum(r['switch_to_first_token_seconds'] for r in rows)/len(rows),
        'answer_seconds_per_question':measurement['document_workload_seconds']/len(rows),
        'decode_seconds_per_transition':None if not rates else sum(rates)/len(rates),
        'token_weighted_decode_seconds_per_transition':None if not transitions else sum(r['decode_seconds'] for r in rows if r['subsequent_token_transitions'])/transitions,
        'decode_eligible_questions':len(rates),
        'mean_output_tokens':sum(r['output_tokens'] for r in rows)/len(rows),
        'isolated_source_preparation_seconds':measurement['isolated_source_preparation_seconds'],
        'isolated_handoff_preparation_seconds':measurement['isolated_handoff_preparation_seconds'],
        'logical_state_and_adapter_bytes':memory['state_unique_storage_bytes']+memory['adapter_unique_storage_bytes'],
        'logical_retained_state_bytes':memory['state_unique_storage_bytes'],
        'adapter_weight_bytes':memory['adapter_unique_storage_bytes'],
        'active_receiver_weight_bytes':memory['active_receiver_weight_unique_storage_bytes'],
        'process_current_allocated_bytes_snapshot':memory['mps_current_allocated_bytes'],
        'process_driver_allocated_bytes_snapshot':memory['mps_driver_allocated_bytes']}

def standalone_B(cfg,summary,main_cfg,panel,index,protocol):
    c.require(cfg['entrypoint']=='scripts/baseline_quality_cost/native_b_only.py' and
        cfg['cost_protocol']==main_cfg['cost_protocol'] and cfg['cost_panel']==main_cfg['cost_panel'] and
        cfg['input_pins']==main_cfg['input_pins'] and
        summary['only_B_loaded'] and not summary['source_A_ever_loaded'] and
        summary['model_parameter_buffer_hashes']==[c.original.FROZEN_MODEL_STATE_HASHES[1]],'Standalone B residency/input proof missing')
    controls=[r for r in main_cfg['participants'] if r['mode']=='native_B']
    c.require(len(controls)==1 and cfg['participant']==controls[0],'Standalone/main B checkpoint/generation differ')
    for name,digest in cfg['code_pins'].items():
        if name in main_cfg['code_pins']:c.require(digest==main_cfg['code_pins'][name],'Standalone/main shared code differs')
    required={'scripts/baseline_quality_cost/'+name for name in
              ('common.py','runtime.py','observed_job.py','mechanisms.py','serving.py','cost_work.py','cost.py','locations.py')}
    c.require(required<=set(cfg['code_pins']) and required<=set(main_cfg['code_pins']),'Standalone shared helper pins missing')
    docs={d['document_id']:d for d in panel['documents']};grouped=defaultdict(list)
    for ref in summary['blocks']:
        c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Standalone block changed');record=c.load(ref['path'])
        key=(record['rep'],record['document_id'],record['questions']);grouped[key].append(record)
    expected={(rep,doc,n) for rep in range(4) for doc in docs for n in (1,4)}
    c.require(set(grouped)==expected,'Standalone B64-block matrix incomplete')
    values=defaultdict(lambda:defaultdict(list));invalid=0
    for (rep,doc,n),attempts in grouped.items():
        attempts.sort(key=lambda r:r['retry']);c.require([r['retry'] for r in attempts] in ([0],[0,1]),'Standalone retry sequence invalid')
        valid=[r for r in attempts if environment_validity(r,protocol)]
        c.require(len(valid)==1 and valid[0] is attempts[-1],'Standalone retry must preserve one last valid observation')
        invalid+=len(attempts)-1;ids=docs[doc]['question_ids'][:n]
        for attempt in attempts:
            seen=set()
            for item in attempt['measurements']:
                boundary=item['boundary'];c.require(boundary in ('full-pipeline','prepared-state') and boundary not in seen and
                    item['method_id']==controls[0]['id'] and item['questions']==n and item['resident_model_roles']==['B'] and
                    [r['case_id'] for r in item['records']]==ids,'Standalone boundary/question/residency mismatch')
                seen.add(boundary)
                c.require(not item['memory_snapshot_after_last_question']['idle_shared_lazy_workspace_present_in_process'],
                          'Standalone B retained lazy workspace')
                for row in item['records']:
                    source=index[row['case_id']];length=len(source['gold_ids'])
                    c.require(row['document_id']==doc and row['forced_history'] and row['output_tokens']==length and
                        row['subsequent_token_transitions']==length-1 and len(row['greedy_decision_ids'])==length and
                        row['question_tokens']==len(source['suffix_ids']) and row['prefix_tokens']==len(source['prefix_ids']) and
                        all(nonnegative(row[k]) for k in ('decode_seconds','switch_to_first_token_seconds','question_first_token_seconds',
                            'answer_token_complete_seconds','question_token_complete_seconds')) and
                        row['decode_seconds']<=row['question_token_complete_seconds']-row['question_first_token_seconds']+1e-6,
                        'Standalone history/interval mismatch')
                metric=document_metrics(item)
                if attempt is valid[0]:values[(boundary,n)][doc].append(metric)
            c.require(seen=={'full-pipeline','prepared-state'},'Standalone boundary missing')
    summaries=[]
    for (boundary,n),documents in sorted(values.items()):
        c.require(set(documents)==set(docs) and all(len(v)==4 for v in documents.values()),'Standalone equal-doc/repetition coverage incomplete')
        perdoc={doc:{metric:(None if all(r[metric] is None for r in rows) else
            sum(r[metric] for r in rows if r[metric] is not None)/sum(r[metric] is not None for r in rows))
            for metric in rows[0]} for doc,rows in sorted(documents.items())}
        metrics={metric:{'mean':None if not (vals:=[d[metric] for d in perdoc.values() if d[metric] is not None]) else sum(vals)/len(vals),
                         'documents':len(vals)} for metric in next(iter(perdoc.values()))}
        summaries.append({'boundary':boundary,'questions_per_document':n,'metrics':metrics,'per_document':perdoc})
    c.require(nonnegative(summary['fresh_B_instance_weight_load_seconds']),'Invalid standalone B load probe')
    return {'status':'accepted_standalone_B64_blocks','resident_models':['B'],'weight_load_seconds':summary['fresh_B_instance_weight_load_seconds'],
        'serving_summaries':summaries,'raw_blocks':summary['blocks'],'invalid_attempts_preserved':invalid,
        'inference_scope':'Separate B-only process control; not simultaneous multi-method paired timings'}

def main():
    import numpy as np,lazy_accuracy_selection as scoring
    from baseline_quality_cost.quality_proof import accepted_generation
    p=argparse.ArgumentParser();p.add_argument('--job',action='append',required=True);p.add_argument('--standalone-job',required=True)
    p.add_argument('--quality',required=True);p.add_argument('--out',required=True);args=p.parse_args()
    c.require(len(args.job)==2 and len(set(args.job))==2,'Both exact complementary cost parts required')
    entries=[accepted(job) for job in args.job];first=entries[0][0]
    c.require(first['cost_protocol']==c.ref(c.C/'control/COST-PROTOCOL-V3.json') and
        first['cost_panel']==c.ref(c.C/'control/COST-PANEL.json'),'Cost inputs differ from frozen campaign protocol/panel')
    protocol=c.load(first['cost_protocol']['path']);sets=[set(protocol['execution_chunks'][name]) for name in
        ('part0_global_block_indices','part1_global_block_indices')]
    c.require({frozenset(cfg['block_indices']) for cfg,_ in entries}=={frozenset(v) for v in sets},'Missing/replaced cost subset')
    for cfg,summary in entries:
        c.require(cfg['participants']==first['participants'] and cfg['cost_protocol']==first['cost_protocol'] and
            cfg['cost_panel']==first['cost_panel'] and cfg['code_pins']==first['code_pins'] and cfg['input_pins']==first['input_pins'] and
            cfg['resources']==first['resources'] and summary['executed_global_block_indices']==cfg['block_indices'] and
            summary['controlled_block_count']==summary['natural_block_count']==32 and summary['reader_fallbacks']==0,
            'Cost parts differ in participant/protocol/code/coverage')
        c.require(summary['model_parameter_buffer_hashes']==list(c.original.FROZEN_MODEL_STATE_HASHES),'Wrong cost model states')
    panel=c.load(first['cost_panel']['path']);data,guard,modelcfg=c.inputs();index={r['example_id']:r for r in data['dev']}
    bydoc=defaultdict(list)
    for row in index.values():bydoc[row['document_id']].append(row)
    for rows in bydoc.values():rows.sort(key=lambda r:r['example_id'])
    plans=[]
    for rep in range(4):
        for doc_index,doc in enumerate(panel['documents']):
            for n_index,n in enumerate((1,4)):plans.append(('controlled',rep,doc_index,n_index,doc['document_id'],doc['question_ids'][:n]))
    for rep in range(2):
        for doc_index,doc in enumerate(sorted(bydoc)):plans.append(('natural',rep,doc_index,0,doc,[r['example_id'] for r in bydoc[doc]]))
    specs={r['id']:r for r in first['participants']};order=sorted(specs);random.Random(62003021).shuffle(order)
    generations={key:accepted_generation(spec['generation'])[0] for key,spec in specs.items()}
    expected={key:{r['case_id']:r for r in m['records']} for key,m in generations.items()}
    blocks=defaultdict(list);raw_refs=[]
    for cfg,summary in entries:
        for ref in summary['blocks']:
            c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Cost block changed');record=c.load(ref['path'])
            c.require(record['block'] in cfg['block_indices'],'Block belongs to other subset');blocks[record['block']].append(record);raw_refs.append(ref)
    c.require(set(blocks)==set(range(128)),'Incomplete global cost matrix')
    measurements=[];invalid=[];natural_seen=defaultdict(set)
    for number,records in sorted(blocks.items()):
        records.sort(key=lambda r:r['retry']);c.require([r['retry'] for r in records] in ([0],[0,1]),'Invalid retry sequence')
        valid=[r for r in records if environment_validity(r,protocol)]
        c.require(len(valid)==1 and valid[0] is records[-1] and all(not r['valid_environment'] for r in records[:-1]),
                  'Must retain one last environment-valid block, never pick fastest retry')
        invalid.extend(r for r in records if not r['valid_environment']);block=valid[0]
        mode,rep,doc_index,n_index,doc_id,ids=plans[number]
        c.require((block['mode'],block['rep'],block['document_id'],block['questions'])==(mode,rep,doc_id,len(ids)) and
            not block['invalid_reasons'] and not block['environment_trace_errors'],'Cost block metadata/environment mismatch')
        rotation=(rep*(8 if mode=='controlled' else 32)+doc_index+n_index)%len(order)
        c.require(block['method_order']==order[rotation:]+order[:rotation],'Prescribed balanced method order changed')
        boundaries=('required-source','full-pipeline','prepared-state') if mode=='controlled' else ('full-pipeline',)
        for attempt in records:
            complete_attempt_shape(attempt,mode,rep,doc_id,ids,order[rotation:]+order[:rotation],boundaries)
        seen=set()
        for item in block['measurements']:
            key,boundary=item['method_id'],item['boundary'];c.require(key in specs and boundary in boundaries and (key,boundary) not in seen,'Missing/duplicate/wrong cost measurement')
            seen.add((key,boundary));c.require([r['case_id'] for r in item['records']]==ids and item['questions']==len(ids),'Wrong cost questions/order')
            for row in item['records']:
                length=len(index[row['case_id']]['gold_ids']) if mode=='controlled' else len(row['token_ids'])
                c.require(row['document_id']==doc_id and row['output_tokens']==length and row['subsequent_token_transitions']==length-1 and
                    row['forced_history']==(mode=='controlled') and row['prefix_tokens']==len(index[row['case_id']]['prefix_ids']) and
                    all(nonnegative(row[k]) for k in ('decode_seconds','switch_to_first_token_seconds','question_first_token_seconds',
                        'answer_token_complete_seconds','question_token_complete_seconds')) and
                    row['answer_token_complete_seconds']>=row['switch_to_first_token_seconds'],'Invalid timing/history/transition count')
                raw=specs[key]['mode']=='mapper' and c.load(specs[key]['checkpoint']['path'])['kind']=='headwise'
                c.require(row['question_tokens']==len(index[row['case_id']]['suffix_ids'])+int(raw) and
                    row['decode_seconds']<=row['question_token_complete_seconds']-row['question_first_token_seconds']+1e-6,
                    'Wrong holdback boundary or inconsistent decode interval')
                if mode=='natural':
                    wanted=expected[key][row['case_id']];c.require(row['token_ids']==wanted['token_ids'] and row['answer']==wanted['answer'],
                        'Natural cost output differs from accepted quality output');natural_seen[(key,rep)].add(row['case_id'])
                else:c.require(len(row['greedy_decision_ids'])==length,'Controlled full-vocabulary selections missing')
            measurements.append({'mode':mode,'rep':rep,'document_id':doc_id,'questions_per_document':len(ids),'method_id':key,
                'boundary':boundary,'ordinary_A_cache_applicable':item['ordinary_A_cache_applicable'],**document_metrics(item)})
        c.require(seen=={(key,boundary) for key in specs for boundary in boundaries},'Incomplete paired method/boundary block')
    c.require(all(natural_seen[(key,rep)]==set(index) for key in specs for rep in range(2)),'Natural135 coverage missing in a repetition')
    # Natural doc question counts differ; aggregate the full panel as one
    # stratum, preserving equal document weight and both repetitions.
    grouped=defaultdict(lambda:defaultdict(list))
    metric_names=list(document_metrics(blocks[0][-1]['measurements'][0]))
    for row in measurements:
        n=row['questions_per_document'] if row['mode']=='controlled' else 'all'
        grouped[(row['mode'],row['boundary'],n,row['method_id'])][row['document_id']].append(row)
    summaries=[];vectors={}
    for (mode,boundary,n,key),documents in sorted(grouped.items(),key=lambda p:str(p[0])):
        c.require(len(documents)==(8 if mode=='controlled' else 32) and
            all(len(rows)==(4 if mode=='controlled' else 2) for rows in documents.values()),'Repetition/doc weights incomplete')
        perdoc={doc:{metric:(None if all(r[metric] is None for r in rows) else
            sum(r[metric] for r in rows if r[metric] is not None)/sum(r[metric] is not None for r in rows))
            for metric in metric_names} for doc,rows in sorted(documents.items())}
        values={metric:([d[metric] for d in perdoc.values() if d[metric] is not None]) for metric in metric_names}
        metrics={metric:({'mean':sum(v)/len(v),'documents':len(v)} if v else {'mean':None,'documents':0}) for metric,v in values.items()}
        summaries.append({'mode':mode,'boundary':boundary,'questions_per_document':n,'method_id':key,
            'checkpoint_key':generations[key]['trial_id']+'@'+str(generations[key]['step']),'metrics':metrics,'per_document':perdoc,
            'ordinary_A_cache_applicable':not (specs[key]['mode']=='mapper' and c.load(specs[key]['checkpoint']['path'])['kind']=='headwise')})
        vectors[(mode,boundary,n,key)]=perdoc
    contrasts=[]
    for summary in summaries:
        mode,boundary,n,key=(summary[k] for k in ('mode','boundary','questions_per_document','method_id'))
        for reference in [k for k,v in specs.items() if v['mode']=='native_B' or (v['mode']=='lazy' and generations[k]['method']=='lazy_kd')]:
            if key==reference:continue
            left,right=vectors[(mode,boundary,n,key)],vectors[(mode,boundary,n,reference)]
            for metric in ('switch_to_first_token_seconds','answer_seconds_per_question','decode_seconds_per_transition'):
                docs=[doc for doc in left if left[doc][metric] is not None and right[doc][metric] is not None]
                if not docs:continue
                delta=np.array([left[doc][metric]-right[doc][metric] for doc in docs]);rng=np.random.default_rng(62003001)
                draws=rng.integers(0,len(docs),size=(20000,len(docs)));distribution=delta[draws].mean(1)
                contrasts.append({'mode':mode,'boundary':boundary,'questions_per_document':n,'method_id':key,'reference':reference,
                    'metric':metric,'difference':float(delta.mean()),'documents':len(docs),
                    'paired_document_bootstrap_95_percentile':np.percentile(distribution,[2.5,97.5]).tolist(),
                    'left_ordinary_A_cache_applicable':next(r['ordinary_A_cache_applicable'] for r in summaries if r['method_id']==key),
                    'reference_ordinary_A_cache_applicable':next(r['ordinary_A_cache_applicable'] for r in summaries if r['method_id']==reference),
                    'input_state_scope':'Required source representations may differ; raw-key method is N/A for ordinary-A-only handoff' if boundary=='required-source' else boundary})
    bcfg,bsummary=accepted(args.standalone_job);standalone=standalone_B(bcfg,bsummary,first,panel,index,protocol)
    quality=scoring.read_sealed(c.path(args.quality))
    for ref in [quality['join']]+quality['gradebooks']:
        c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Quality analysis reference changed')
    from baseline_quality_cost.analyse import validate,summarize
    joined,registered,cases,eligible,quality_manifests,books=validate(quality['join']['path'],[r['path'] for r in quality['gradebooks']])
    rebuilt,_,_=summarize(joined,cases,quality_manifests,books)
    c.require(quality['summaries']==rebuilt,'Quality summary differs from original sealed judgments')
    manifest_refs={r['checkpoint_key']:r['manifest'] for r in joined['generations']}
    for key,spec in specs.items():
        point=generations[key]['trial_id']+'@'+str(generations[key]['step'])
        c.require(manifest_refs[point]==spec['generation'],'Cost/quality checkpoint display-key collision')
    quality_index={s['checkpoint_key']:s['metric_fraction'] for s in quality['summaries']}
    for summary in summaries:
        c.require(summary['checkpoint_key'] in quality_index,'Missing same-checkpoint quality score');summary['grounded_QA_fraction']=quality_index[summary['checkpoint_key']]
    output={'schema':1,'status':'accepted_full_development_cost_matrix','model_judged_quality':True,'human_reviewed':False,
        'parts':args.job,'standalone_B_job':args.standalone_job,'quality':c.ref(args.quality),'cost_protocol':first['cost_protocol'],
        'analysis_code':c.ref('scripts/baseline_quality_cost/cost_summary.py'),'bootstrap_draws':20000,'bootstrap_seed':62003001,
        'global_blocks':128,'invalid_attempts_preserved':len(invalid),'raw_blocks':raw_refs,'summaries':summaries,'contrasts':contrasts,
        'standalone_B':{**standalone,'summary':c.ref(c.C/'jobs'/args.standalone_job/'v1/summary.json')},
        'uncertainty':'Document bootstrap of selected development workloads; not training-seed/judge uncertainty or production throughput; memory snapshots not exact peaks',
        'memory_scope':'Main process includes residentA+B and idle sharedlazyworkspace; active state/adapter and separate B-only control reported distinctly'}
    c.require(not c.path(args.out).exists(),'Immutable cost summary exists');c.write(c.path(args.out),output)
    print(json.dumps({'status':output['status'],'blocks':128,'summaries':len(summaries),'contrasts':len(contrasts),'invalid_attempts_preserved':len(invalid)}))

if __name__=='__main__':main()
