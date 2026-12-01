"""Source-only final-test rubric validation, blinded packets and sealed analysis."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_ref,internal_load
import lazy_accuracy_selection as score
PROTOCOL='Judge only minimal facts explicitly asked. All asked facts must be complete and every answer claim source-supported. Do not demand unasked context. Unassessable answers score zero without an automatic hallucination label.'
ELIGIBILITY_POLICY={'include':'Every question with a unique source-supported answer; difficulty and model behavior are never exclusion reasons',
    'allowed_exclusion_codes':['source_does_not_support_unique_answer','question_is_ambiguous','source_internal_contradiction'],
    'freeze':'Independently authored and audited using source/question only, before any candidate output',
    'excluded_cases':'All exclusions retain a written reason and literal relevant source evidence'}

def checked(reference):
    c.require(set(reference)=={'path','sha256'} and c.sha(c.path(reference['path']))==reference['sha256'],'Final reference changed')
    return c.load(reference['path'])

def validate_requirements(source_ref,requirements_ref):
    source=checked(source_ref);rubric=checked(requirements_ref)
    c.require(source['schema_version']==1 and source['split']=='test','Final rubric requires test source-only packet')
    cases=score.unique_records(source['cases'],'case_id','test source')
    c.require(len(cases)==490 and len({r['document_id'] for r in cases.values()})==128,'Final source population changed')
    c.require(all(set(row)=={'case_id','document_id','source','question'} and all(isinstance(v,str) and v for v in row.values())
        for row in cases.values()),'Final source contains invalid fields')
    c.require(rubric['schema_version']==1 and rubric['source_sha256']==source_ref['sha256'] and rubric['frozen_before_candidates'] is True
        and rubric['audit']['accepted'] is True and rubric['audit']['reviewer_id'] and rubric['author_id'] and
        rubric['author_id']!=rubric['audit']['reviewer_id'],'Final rubric must be independently authored/audited before candidates')
    score.timestamp(rubric['frozen_at'])
    eligible=score.unique_ids(rubric['eligible_case_ids'],'test eligible cases')
    excluded=score.unique_records(rubric['exclusions'],'case_id','test exclusion')
    c.require(eligible and eligible|set(excluded)==set(cases) and not eligible&set(excluded),'Eligibility/exclusion partition changed')
    for key,row in excluded.items():
        c.require(set(row)=={'case_id','reason_code','reason','evidence_quotes'} and row['reason_code'] in ELIGIBILITY_POLICY['allowed_exclusion_codes'] and
            isinstance(row['reason'],str) and row['reason'].strip() and
            isinstance(row['evidence_quotes'],list) and row['evidence_quotes'] and
            all(isinstance(q,str) and q and q in cases[key]['source'] for q in row['evidence_quotes']),
            'Test exclusion requires a source-grounded reason')
    requirements=score.unique_records(rubric['cases'],'case_id','test requirements')
    c.require(set(requirements)==eligible,'Final requirements must cover every eligible case exactly')
    for key,row in requirements.items():
        c.require(set(row)=={'case_id','requirements'},'Invalid requirement case fields')
        reqs=score.unique_records(row['requirements'],'requirement_id','test requirement')
        c.require(reqs,'Eligible final case has no requirements')
        for req in reqs.values():
            c.require(set(req)=={'requirement_id','text','evidence_quotes'} and isinstance(req['text'],str) and req['text'].strip()
                and isinstance(req['evidence_quotes'],list) and req['evidence_quotes'] and
                all(isinstance(q,str) and q and q in cases[key]['source'] for q in req['evidence_quotes']),'Final requirement evidence is not literal source text')
    return cases,requirements,eligible

def accepted_generation(reference):
    manifest=checked(reference)
    c.require(manifest['split']=='test' and manifest['max_new_tokens']==64,'Wrong final generation protocol')
    file=c.path(reference['path']);cfg=internal_load(file.parent/'config.json')
    c.require(cfg['entrypoint']=='scripts/baseline_quality_cost/final_test_generate.py' and
        file.parent==c.path(c.C/'jobs'/cfg['job']/cfg['attempt']) and file.name=='test-generation.json','Invalid final generation namespace')
    summary_ref=internal_ref(file.parent/'summary.json');proof=checked(summary_ref)
    parent_ref=c.ref(c.C/'control/jobs'/f'{cfg["job"]}--{cfg["attempt"]}.json');parent=checked(parent_ref)
    c.require(parent['status']==proof['status']=='complete' and parent['exit_code']==0 and
        parent['summary_sha256']==summary_ref['sha256'] and parent['config_sha256']==c.sha(file.parent/'config.json')==proof['config_sha256']
        and not(file.parent/'FAILED.json').exists(),'Final generation parent/child not terminally accepted')
    for flag in ('models_unchanged','physical_model_files_unchanged','input_pins_unchanged','code_config_unchanged',
                 'model_hooks_forwards_and_registrations_restored','models_frozen_and_eval','sealed_test_opened','global_reader_restored','requirement_free_generation'):
        c.require(proof[flag] is True,'Final generation proof lacks '+flag)
    c.require(proof['training_updates']==0 and proof['model_parameter_buffer_hashes']==list(c.original.FROZEN_MODEL_STATE_HASHES)
        and manifest['frozen_verification']==summary_ref and manifest['test_release']==cfg['test_release']==proof['test_release']
        and manifest['participant']==cfg['participant']==proof['participant'] and
        manifest['source_only']==cfg['source_only'] and manifest['requirements']==cfg['test_requirements']
        and manifest['prompt']==cfg['input_pins']['prompt'] and checked(manifest['output'])['records']==manifest['records']==proof['records'],
        'Final generation identity/records changed')
    release=checked(cfg['test_release']);participants=checked(release['participants'])['participants']
    analysis=checked(release['analysis_freeze'])
    c.require(cfg['code_pins']==analysis['test_engine_code_pins'] and cfg['input_pins']==analysis['input_pins'],
              'Final executable/input pins differ from frozen analysis')
    c.require(cfg['participant_manifest']==release['participants'] and manifest['participant'] in participants,'Final method not frozen')
    c.require(cfg['job']=='final-test-'+manifest['participant']['id'].replace('@','-step') and cfg['attempt']=='v1',
              'Final method has a noncanonical repeated attempt')
    from baseline_quality_cost.final_test_rubric import validate as validate_rubric
    rubric_freeze=validate_rubric(cfg['rubric_freeze'],cfg['test_release'],cfg['source_only'],cfg['test_requirements'])
    c.require(manifest['rubric_freeze']==cfg['rubric_freeze']==proof['rubric_freeze'] and
        parent['started_epoch']>=score.timestamp(rubric_freeze['frozen_at']).timestamp(),'Final method predates canonical rubric freeze')
    access=checked(proof['participant_access'])
    c.require(access['participant']==manifest['participant'] and access['job']==cfg['job'] and access['attempt']=='v1' and
        access['config_sha256']==proof['config_sha256'] and access['rubric_freeze']==cfg['rubric_freeze'],
        'Final method access reservation differs')
    validate_requirements(manifest['source_only'],manifest['requirements'])
    rubric=checked(manifest['requirements'])
    c.require(parent['started_epoch']>=score.timestamp(rubric['frozen_at']).timestamp(),'Final generation began before source-only rubric freeze')
    expected_gates=c.load(c.MODEL_CONFIG)['native_gate_case_ids']
    c.require(proof['dev_parity']==[{'case_id':key,'exact_tokens_and_text':True} for key in expected_gates],
              'Final engine lacks exact checkpoint-specific development parity')
    c.require(len(manifest['records'])==490 and len({r['case_id'] for r in manifest['records']})==490,'Final case coverage incomplete')
    for row in manifest['records']:
        c.require(set(row)=={'case_id','answer','token_ids','eos','hit_cap'} and isinstance(row['answer'],str) and
            isinstance(row['token_ids'],list) and 1<=len(row['token_ids'])<=64 and
            all(type(t) is int and 0<=t<151936 for t in row['token_ids']) and
            all(t not in c.EOS for t in row['token_ids'][:-1]) and type(row['eos']) is bool and type(row['hit_cap']) is bool and
            row['eos']==(row['token_ids'][-1] in c.EOS) and row['hit_cap']==(len(row['token_ids'])==64 and not row['eos']) and
            (row['eos'] or row['hit_cap']),'Final token/stop/record schema changed')
    for name,digest in cfg['code_pins'].items():
        c.require(c.sha(file.parent/'code'/name)==digest,'Final archived executable changed')
    return manifest,{'parent':parent_ref,'summary':summary_ref}

def pack(generations,out):
    c.require(not c.path(out).exists(),'Final packet folder is immutable')
    accepted=[(c.ref(path),*accepted_generation(c.ref(path))) for path in generations]
    first=accepted[0][1];source_ref=first['source_only'];req_ref=first['requirements']
    cases,reqs,eligible=validate_requirements(source_ref,req_ref)
    candidates={};crosswalk=[];methods=[];seen=set()
    for reference,manifest,proof in accepted:
        c.require(manifest['source_only']==source_ref and manifest['requirements']==req_ref and manifest['test_release']==first['test_release'] and
            manifest['rubric_freeze']==first['rubric_freeze'],
            'Final generations use different frozen inputs')
        spec=manifest['participant'];key=spec['id'];c.require(key not in seen,'Duplicate final method');seen.add(key)
        rows=score.unique_records(manifest['records'],'case_id','test generation')
        c.require(set(rows)==set(cases),'Final source/generation case identity differs')
        for case_id in sorted(eligible):
            value={'case_id':case_id,'source_sha256':score.digest(cases[case_id]),'requirements_sha256':score.digest(reqs[case_id]),'answer':rows[case_id]['answer']}
            digest=score.digest(value);value.update(candidate_id='c_'+digest,candidate_sha256=digest)
            candidates[value['candidate_id']]=value
            crosswalk.append({'checkpoint_key':key,'case_id':case_id,'candidate_id':value['candidate_id']})
        methods.append({'manifest':reference,'participant':spec,'proof':proof})
    packet={'schema_version':1,'split':'test','source_sha256':source_ref['sha256'],'requirements_sha256':req_ref['sha256'],
        'source_cases':[cases[k] for k in sorted(eligible)],'requirements':[reqs[k] for k in sorted(eligible)],
        'candidates':[candidates[k] for k in sorted(candidates)],'protocol':PROTOCOL,'metric':score.METRIC,'human_reviewed':False}
    c.path(out).mkdir(parents=True)
    packet_path=out+'/packet.json';score.write_json(c.path(packet_path),score.sealed(packet));packet_ref=c.ref(packet_path)
    for label in ('a','b'):
        aliases={f'a{i:05d}':r for i,r in enumerate(packet['candidates'])};bycase=defaultdict(list)
        for alias,value in aliases.items():bycase[value['case_id']].append({'alias':alias,'answer':value['answer']})
        documents={}
        for case in packet['source_cases']:
            doc=documents.setdefault(case['document_id'],{'document_id':case['document_id'],'source':case['source'],'questions':[]})
            doc['questions'].append({'case_id':case['case_id'],'question':case['question'],'requirements':reqs[case['case_id']]['requirements'],
                'candidates':bycase[case['case_id']]})
        c.write(c.path(out+f'/anonymous-{label}.json'),{'schema_version':1,'packet':packet_ref,'source_sha256':source_ref['sha256'],
            'requirements_sha256':req_ref['sha256'],'reviewer_id':'quality-cost-final-rater-'+label,'documents':[documents[k] for k in sorted(documents)],
            'aliases':aliases,'protocol':packet['protocol'],'metric':packet['metric'],'human_reviewed':False,'other_reviewer_records_visible':False})
    frozen=checked(first['test_release']);expected={v['id'] for v in checked(frozen['participants'])['participants']}
    join={'schema_version':1,'split':'test','packet':packet_ref,'source':source_ref,'requirements':req_ref,
        'rubric_freeze':first['rubric_freeze'],
        'test_release':first['test_release'],'generations':methods,'crosswalk':sorted(crosswalk,key=lambda r:(r['checkpoint_key'],r['case_id'])),
        'complete_frozen_participants':seen==expected,'eligible_questions':len(eligible),'excluded_questions':len(cases)-len(eligible)}
    score.write_json(c.path(out+'/join.json'),score.sealed(join));return {'packet':packet_ref,'join':c.ref(out+'/join.json'),'unique_candidates':len(candidates)}

def analyse(join_path,grades,out):
    from baseline_quality_cost.analyse import summarize
    join=score.read_sealed(c.path(join_path));checked(join['packet']);packet=score.read_sealed(c.path(join['packet']['path']))
    c.require(join['complete_frozen_participants'],'Final analysis requires every frozen participant')
    cases,reqs,eligible=validate_requirements(join['source'],join['requirements'])
    rebuilt=[];manifests={};candidates={}
    for row in join['generations']:
        manifest,proof=accepted_generation(row['manifest']);c.require(proof==row['proof'] and manifest['participant']==row['participant'],'Final provenance changed')
        c.require(manifest['test_release']==join['test_release'] and manifest['source_only']==join['source'] and
            manifest['requirements']==join['requirements'] and manifest['rubric_freeze']==join['rubric_freeze'] and
            {r['case_id'] for r in manifest['records']}==set(cases),'Final generation/join/source population differs')
        spec=manifest['participant'];manifests[spec['id']]={**manifest,'records':[r for r in manifest['records'] if r['case_id'] in eligible]}
        for result in manifest['records']:
            key=result['case_id']
            if key not in eligible:continue
            value={'case_id':key,'source_sha256':score.digest(cases[key]),'requirements_sha256':score.digest(reqs[key]),'answer':result['answer']}
            digest=score.digest(value);value.update(candidate_id='c_'+digest,candidate_sha256=digest)
            candidates[value['candidate_id']]=value
            rebuilt.append({'checkpoint_key':spec['id'],'case_id':key,'candidate_id':value['candidate_id']})
    frozen=checked(join['test_release']);expected={v['id'] for v in checked(frozen['participants'])['participants']}
    c.require(len(join['generations'])==len(manifests) and set(manifests)==expected,'Final analysis omitted/duplicated a frozen participant')
    c.require(sorted(rebuilt,key=lambda r:(r['checkpoint_key'],r['case_id']))==join['crosswalk'],'Final crosswalk changed')
    c.require(packet['candidates']==[candidates[k] for k in sorted(candidates)] and
        packet['source_cases']==[cases[k] for k in sorted(eligible)] and packet['requirements']==[reqs[k] for k in sorted(eligible)] and
        packet['source_sha256']==join['source']['sha256'] and packet['requirements_sha256']==join['requirements']['sha256'] and
        packet['protocol']==PROTOCOL and packet['metric']==score.METRIC,'Final anonymous packet changed')
    books=[]
    for path in grades:
        seal=score.read_sealed(c.path(path));c.require(seal['packet']==join['packet'] and checked(seal['raw_gradebook'])==seal['gradebook'],'Final grade seal changed')
        score.validate_gradebook(seal['gradebook'],packet,join['packet']);books.append(seal['gradebook'])
    c.require(len(books)==2 and books[0]['reviewer_id']!=books[1]['reviewer_id'],'Two independent final reviewers required')
    summaries,questions,exact=summarize(join,cases,manifests,books)
    # Resample documents as the independent unit; retain all selected seeds.
    import numpy as np
    documents=sorted({cases[k]['document_id'] for k in eligible});by_method=defaultdict(dict)
    for summary in summaries:
        by_method[summary['checkpoint_key']]={r['document_id']:r['numerator']/r['denominator'] for r in summary['per_document']}
    families=[];family_vectors={}
    specifications={r['participant']['id']:r['participant'] for r in join['generations']}
    for family in ('kv_lingo','dense_qa','cachelink'):
        points=sorted(key for key,spec in specifications.items() if spec['method']==family)
        if not points:continue
        selection=c.load(c.C/'selections'/f'{family}.json');deterministic=selection['cumulative_step']==0
        c.require(len(points)==(1 if deterministic else 3),'Final family omits a frozen seed')
        if not deterministic:c.require({specifications[k]['seed'] for k in points}=={62002911,62003012,62003013},'Final family seed identities changed')
        values=[next(s['metric_fraction'] for s in summaries if s['checkpoint_key']==key) for key in points]
        perdoc={d:sum(by_method[key][d] for key in points)/len(points) for d in documents}
        family_vectors[family+'_selected_seed_mean']=perdoc
        families.append({'family':family,'checkpoint_keys':points,'mean_QA_fraction':sum(values)/len(values),
            'sample_seed_standard_deviation':None if deterministic else float(np.std(values,ddof=1)),
            'minimum_QA_fraction':min(values),'maximum_QA_fraction':max(values),'trained_seeds':0 if deterministic else 3,
            'deterministic_function_reference':deterministic,'per_document':perdoc})
    baseline='lazy_kd@720';c.require(baseline in by_method,'Fixed lazy primary reference missing')
    rng=np.random.default_rng(62003001);draws=rng.integers(0,len(documents),size=(20000,len(documents)));contrasts=[]
    for key,values in sorted({**by_method,**family_vectors}.items()):
        if key==baseline:continue
        delta=np.array([values[d]-by_method[baseline][d] for d in documents])
        means=delta[draws].mean(1);bounds=np.quantile(means,[.025,.975])
        contrasts.append({'method':key,'reference':baseline,'paired_document_mean_difference':float(delta.mean()),
            'paired_document_bootstrap_95_percentile_interval':bounds.tolist(),'draws':20000,'seed':62003001,
            'kind':'primary_frozen_family_seed_mean' if key in family_vectors else 'secondary_saved_system'})
    value={'status':'one_shot_model_judged_final_test_complete','human_reviewed':False,'join':c.ref(join_path),
        'gradebooks':[c.ref(path) for path in grades],'summaries':summaries,'family_seed_summaries':families,'questions':questions,'contrasts':contrasts,
        'eligible_questions':len(eligible),'excluded_questions':490-len(eligible),'documents':len(documents),
        'token_summary_population':'Eligible cases only; all490 raw outputs retained separately in generation manifests',
        'all_selected_seeds_reported':True,'post_test_selection_or_training_permitted':False,
        'metric':score.METRIC,'uncertainty_unit':'document','human_validation':'pending'}
    c.require(not c.path(out).exists(),'Final analysis output is immutable')
    score.write_json(c.path(out),score.sealed(value));return c.ref(out)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    v=sub.add_parser('validate-requirements');v.add_argument('--source',required=True);v.add_argument('--requirements',required=True)
    b=sub.add_parser('pack');b.add_argument('--generation',action='append',required=True);b.add_argument('--out',required=True)
    a=sub.add_parser('analyse');a.add_argument('--join',required=True);a.add_argument('--grade',action='append',required=True);a.add_argument('--out',required=True)
    args=p.parse_args()
    if args.action=='validate-requirements':
        cases,reqs,eligible=validate_requirements(c.ref(args.source),c.ref(args.requirements));result={'status':'source_only_rubric_valid','eligible':len(eligible),'excluded':len(cases)-len(eligible)}
    elif args.action=='pack':result=pack(args.generation,args.out)
    else:result=analyse(args.join,args.grade,args.out)
    print(json.dumps(result))
if __name__=='__main__':main()

