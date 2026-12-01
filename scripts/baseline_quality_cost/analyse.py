"""Validated model-judged development summaries and per-family frozen selection."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_load

def validate(join_path,grade_paths):
    import lazy_accuracy_selection as s
    from baseline_quality_cost.quality_proof import accepted_generation
    def checked(ref):
        c.path(ref['path']) # Preserve the stricter sealed-payload boundary.
        return s.check_ref(ref,c.ROOT)
    join=s.read_sealed(c.path(join_path))
    c.require(join['registration']==c.ref(c.C/'control/QA-REGISTRATION.json') and
        join['source']==c.ref(c.D/'data/dev-source-only.json') and
        join['requirements']==c.ref(c.D/'control/REQUIREMENTS.json'),'Join differs from campaign frozen registration/source/rubric')
    for key in ('registration','source','requirements','packet'):checked(join[key])
    registration,cases,requirements,rubric,expected,eligible=s.validate_inputs(
        join['registration']['path'],join['source']['path'],join['requirements']['path'],c.ROOT)
    packet=s.read_sealed(checked(join['packet']))
    c.require(packet['source_cases']==[cases[k] for k in sorted(eligible)] and
        packet['requirements']==[requirements[k] for k in sorted(eligible)],'Packet source/rubric drift')
    candidates={x['candidate_id']:x for x in packet['candidates']};walk=[];seen=set();manifests={}
    for generation in join['generations']:
        manifest,_=accepted_generation(generation['manifest']);c.require(manifest==generation['provenance'],'Generation provenance changed')
        key=s.checkpoint_key(manifest['trial_id'],manifest['step']);c.require(key in expected and key not in seen and
            manifest['method']==expected[key]['method'],'Generation identity outside registration')
        seen.add(key);manifests[key]=manifest
        c.require(manifest['prompt_sha256']==registration['prompt_sha256'] and manifest['source_sha256']==join['source']['sha256'] and
            manifest['max_new_tokens']==64,'Generation protocol drift')
        for name in ('checkpoint','generation_code','input_identity','output','frozen_verification'):checked(manifest[name])
        c.require(s.load_json(checked(manifest['output']))['records']==manifest['records'],'Output/provenance mismatch')
        rows=s.unique_records(manifest['records'],'case_id','generation record');c.require(set(rows)==eligible,'Incomplete generation')
        for case_id,row in rows.items():
            candidate={'case_id':case_id,'source_sha256':s.digest(cases[case_id]),'requirements_sha256':s.digest(requirements[case_id]),'answer':row['answer']}
            digest=s.digest(candidate);candidate.update(candidate_id='c_'+digest,candidate_sha256=digest)
            c.require(candidates.get(candidate['candidate_id'])==candidate,'Candidate/source/answer changed')
            walk.append({'checkpoint_key':key,'case_id':case_id,'candidate_id':candidate['candidate_id']})
    c.require(join['crosswalk']==sorted(walk,key=lambda r:(r['checkpoint_key'],r['case_id'])) and
        set(candidates)=={r['candidate_id'] for r in walk},'Packet crosswalk/coverage changed')
    c.require(len(grade_paths)==2,'Exactly two independently sealed gradebooks required')
    books=[]
    for path in grade_paths:
        envelope=s.read_sealed(c.path(path));c.require(envelope['packet']==join['packet'],'Grade packet changed')
        raw=s.load_json(checked(envelope['raw_gradebook']));c.require(raw==envelope['gradebook'],'Grade raw/seal changed')
        s.validate_gradebook(raw,packet,join['packet']);books.append(raw)
    c.require(books[0]['reviewer_id']!=books[1]['reviewer_id'],'Reviewer identities must differ')
    acceptance=internal_load(c.path(join_path).parent/'PACK-ACCEPTANCE.json')
    c.require(acceptance['packet']==join['packet'] and acceptance['join']==c.ref(join_path),'Packet acceptance identity changed')
    for label,book in zip(('a','b'),books):
        metadata=acceptance['reuse_provenance'][label]
        own=s.load_json(checked(metadata['out']));authority=s.read_sealed(checked(metadata['reuse_provenance']))
        old_packet=s.read_sealed(checked(authority['packet']));checked(authority['raw_gradebook'])
        old_records=s.validate_gradebook(authority['gradebook'],old_packet,authority['packet'])
        old_candidates={r['candidate_id']:r for r in old_packet['candidates']}
        reusable={key for key in candidates if old_candidates.get(key)==candidates[key]}
        c.require(own['reviewer_id']==book['reviewer_id']==authority['gradebook']['reviewer_id'] and
            own['packet_sha256']==join['packet']['sha256'] and own['source_sha256']==packet['source_sha256'] and
            own['requirements_sha256']==packet['requirements_sha256'],'Reused reviewer/packet identity changed')
        own_records={r['candidate_id']:r for r in own['records']};final_records={r['candidate_id']:r for r in book['records']}
        c.require(len(own_records)==len(own['records'])==metadata['reused'] and set(own_records)==reusable and
            all(own_records[key]==old_records[key]==final_records[key] for key in reusable),'Previously sealed judgment was revised/dropped')
    return join,registration,cases,expected,manifests,books

def summarize(join,cases,manifests,books):
    indices=[{r['candidate_id']:r for r in b['records']} for b in books];questions=[];grouped=defaultdict(list)
    outputs={k:{r['case_id']:r for r in m['records']} for k,m in manifests.items()}
    for row in join['crosswalk']:
        a,b=[book[row['candidate_id']] for book in indices]
        accepted=lambda g:g['assessable'] and g['complete'] and g['supported']
        record={**row,'document_id':cases[row['case_id']]['document_id'],'accepted':int(accepted(a) and accepted(b)),
            'uncertain':not(a['assessable'] and b['assessable']),
            'incomplete':any(g['assessable'] and not g['complete'] for g in (a,b)),
            'explicit_wrong_or_unsupported_claim':bool(a['wrong_or_unsupported_claims'] or b['wrong_or_unsupported_claims']),
            'reviewer_disagreement':any(a[k]!=b[k] for k in ('assessable','complete','supported')),
            'missing_requirement_ids_union':sorted(set(a['missing_requirement_ids']+b['missing_requirement_ids']))}
        questions.append(record);grouped[row['checkpoint_key']].append(record)
    summaries=[];exact={}
    for key,rows in sorted(grouped.items()):
        docs=defaultdict(list)
        for row in rows:docs[row['document_id']].append(row['accepted'])
        value=sum((Fraction(sum(v),len(v)) for v in docs.values()),Fraction())/len(docs);exact[key]=value
        tokens=[r['token_ids'] for r in outputs[key].values()]
        summaries.append({'checkpoint_key':key,'metric_fraction':float(value),'exact_metric':[value.numerator,value.denominator],
            'question_numerator':sum(r['accepted'] for r in rows),'question_denominator':len(rows),'documents':len(docs),
            'uncertain_questions':sum(r['uncertain'] for r in rows),'incomplete_questions':sum(r['incomplete'] for r in rows),
            'explicit_wrong_or_unsupported_claim_questions':sum(r['explicit_wrong_or_unsupported_claim'] for r in rows),
            'reviewer_disagreement_questions':sum(r['reviewer_disagreement'] for r in rows),
            'eos_questions':sum(bool(t) and t[-1] in c.EOS for t in tokens),
            'cap_without_eos_questions':sum(len(t)==64 and t[-1] not in c.EOS for t in tokens),
            'mean_output_tokens':sum(map(len,tokens))/len(tokens),
            'per_document':[{'document_id':d,'numerator':sum(v),'denominator':len(v)} for d,v in sorted(docs.items())]})
    return summaries,questions,exact

def select_families(job_output,expected,manifests,exact):
    selectable={k:v for k,v in expected.items() if v['selectable']}
    c.require(set(selectable)<=set(manifests),'Entire firstseed/width screen must be complete before any selection')
    catalog=c.load(c.C/'control/TRAINING-CATALOG.json')['entries'];records=[]
    for family in ('kv_lingo','dense_qa','cachelink','cfm','cachebridge'):
        candidates=[(key,item) for key,item in selectable.items() if item['method']==family]
        c.require(len(candidates)==(6 if family in ('kv_lingo','dense_qa','cachelink') else 2),'Family screen coverage differs')
        key,point=min(candidates,key=lambda pair:(-exact[pair[0]],pair[1]['step'],pair[1]['trial_id']))
        recipe=next((r for r in catalog if r['checkpoint_name']==point['trial_id']),None)
        record={'schema':1,'status':'frozen_before_replication','frozen_at':c.utc(),'family':family,
            'checkpoint_key':key,'trial_id':point['trial_id'],'cumulative_step':point['step'],
            'learning_rate':None if recipe is None or point['step']==0 else recipe['learning_rate'],
            'selected_recipe':recipe,'checkpoint':manifests[key]['checkpoint'],
            'metric_fraction':float(exact[key]),'metric_exact':[exact[key].numerator,exact[key].denominator],
            'replica_seeds':[] if recipe is None else [62003012,62003013],
            'initializer_replication_limit':'Deterministic zero-update initializers are identical references, not independent trained successes' if point['step']==0 else None,
            'analysis':c.ref(job_output),'selection_rule':'Highest joint equal-document QA; earlier cumulative step; lexical trial ID',
            'human_reviewed':False,'development_selection_optimism':True}
        target=c.C/'selections'/f'{family}.json';c.require(not c.path(target).exists(),'Family selection is immutable');c.write(c.path(target),record)
        records.append(c.ref(target))
    c.write(c.path(c.C/'selections/SCREEN-FREEZE.json'),{'status':'firstseed_screen_frozen','frozen_at':c.utc(),'families':records,
        'analysis':c.ref(job_output),'lazy_retrained':False,'replicas_may_retune':False})
    return records

def main():
    import lazy_accuracy_selection as s
    p=argparse.ArgumentParser();p.add_argument('--join',required=True);p.add_argument('--grade',action='append',required=True)
    p.add_argument('--out',required=True);p.add_argument('--select',action='store_true');args=p.parse_args()
    join,registration,cases,expected,manifests,books=validate(args.join,args.grade)
    summaries,questions,exact=summarize(join,cases,manifests,books)
    out={'status':'model_judged_development_snapshot','human_reviewed':False,'metric':s.METRIC,
        'analysis_code':c.ref('scripts/baseline_quality_cost/analyse.py'),
        'training_catalog':c.ref(c.C/'control/TRAINING-CATALOG.json'),
        'join':c.ref(args.join),'gradebooks':[c.ref(path) for path in args.grade],'summaries':summaries,'questions':questions,
        'complete_registered_batch':join['complete_registered_batch'],'selection_requested':args.select,
        'counts_note':'Incomplete and explicit wrong-claim counts can overlap. Unassessable is separate and not automatically hallucination.',
        'inference_limit':'Exploratory development results after repeated historical selection; no confirmed accuracy claim before held-out/human review'}
    s.write_json(c.path(args.out),s.sealed(out))
    selected=select_families(args.out,expected,manifests,exact) if args.select else None
    print(json.dumps({'summaries':[{k:v for k,v in r.items() if k!='per_document'} for r in summaries],'selections':selected}))

if __name__=='__main__':main()
