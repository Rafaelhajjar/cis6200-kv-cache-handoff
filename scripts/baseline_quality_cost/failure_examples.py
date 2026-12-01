"""Small outcome-selected development examples; no new model runs or grading."""
from collections import defaultdict
from pathlib import Path
import argparse,hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.analyse import validate,summarize
import lazy_accuracy_selection as score

def create(quality_path,participant_path,out):
    quality=score.read_sealed(c.path(quality_path))
    for ref in [quality['join']]+quality['gradebooks']:
        c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Failure evidence reference changed')
    join,registration,cases,expected,manifests,books=validate(quality['join']['path'],[r['path'] for r in quality['gradebooks']])
    rows,questions,exact=summarize(join,cases,manifests,books)
    c.require(quality['summaries']==rows and quality['questions']==questions,'Failure QA differs from sealed judgments')
    participants=c.load(participant_path);c.require(participants['stage']=='firstseed','Failure examples use fixed firstseed comparison')
    keys={r['id'] for r in participants['participants']};c.require(keys<=set(manifests),'A selected method has no accepted QA')
    references={r['checkpoint_key']:r['manifest'] for r in join['generations']}
    c.require(all(references[r['id']]==r['generation'] for r in participants['participants']),'Failure examples use another checkpoint')
    judged={(r['checkpoint_key'],r['case_id']):r for r in questions}
    challengers={r['id'] for r in participants['participants'] if r['method'] in ('kv_lingo','dense_qa','cachelink')}
    lazy='lazy_kd@720';native='native_B@0';c.require(challengers and {lazy,native}<=keys,'Required matched comparators missing')
    core=challengers|{lazy,native};hashed=lambda key:hashlib.sha256(('62003035|'+key).encode()).hexdigest()
    strata=[
        ('challenger_accepts_lazy_misses',lambda q:not judged[lazy,q]['accepted'] and any(judged[k,q]['accepted'] for k in challengers)),
        ('lazy_accepts_challenger_misses',lambda q:judged[lazy,q]['accepted'] and any(not judged[k,q]['accepted'] for k in challengers)),
        ('lazy_accepts_native_B_misses',lambda q:judged[lazy,q]['accepted'] and not judged[native,q]['accepted']),
        ('all_primary_systems_miss',lambda q:all(not judged[k,q]['accepted'] for k in core))]
    chosen=[];used=set()
    for stratum,predicate in strata:
        count=0
        for key in sorted(cases,key=hashed):
            doc=cases[key]['document_id']
            if doc in used or not predicate(key):continue
            chosen.append((stratum,key));used.add(doc);count+=1
            if count==2:break
    outputs={key:{r['case_id']:r for r in manifests[key]['records']} for key in keys}
    requirements={r['case_id']:r['requirements'] for r in score.read_sealed(c.path(join['packet']['path']))['requirements']}
    examples=[];body=['# Matched development failure examples','',
        'These examples were selected by observed outcome strata for interpretation. They are not a representative accuracy sample. All answers are saved outputs; no intervention, new generation or regrading was performed.','']
    for stratum,key in chosen:
        case=cases[key];facts=requirements[key]
        answers=[{'checkpoint_key':method,'answer':outputs[method][key]['answer'],'token_ids':outputs[method][key]['token_ids'],
            'joint_accepted':judged[method,key]['accepted'],'uncertain':judged[method,key]['uncertain'],
            'incomplete':judged[method,key]['incomplete'],'wrong_or_unsupported_claim':judged[method,key]['explicit_wrong_or_unsupported_claim'],
            'missing_requirement_ids':judged[method,key]['missing_requirement_ids_union']} for method in sorted(keys)]
        examples.append({'stratum':stratum,'case':case,'requirements':facts,'answers':answers})
        body += ['---','',f'## {key} — {stratum}','',case['question'],'','Required source facts:','']
        for req in facts:
            body += ['- '+req['text']]
            body += ['  > '+q.replace('\n',' ') for q in req['evidence_quotes']]
        for row in answers:
            body += ['',f'**{row["checkpoint_key"]}** — joint QA {row["joint_accepted"]}; incomplete {row["incomplete"]}; wrong claim {row["wrong_or_unsupported_claim"]}', '',
                row['answer'] or '*(Empty answer)*']
        body+=['']
    c.require(not c.path(out).exists(),'Failure example folder immutable');c.path(out).mkdir(parents=True)
    c.write(c.path(out+'/examples.json'),{'status':'matched_development_examples','quality':c.ref(quality_path),
        'participants':c.ref(participant_path),'selection_seed':62003035,'examples':examples,'new_model_runs':0,'new_judgments':0,
        'inference':'Qualitative outcome-selected examples; no causal isolation or population-rate estimate'})
    c.path(out+'/REVIEW.md').write_text('\n'.join(body)+'\n')
    return {'examples':len(examples),'data':c.ref(out+'/examples.json'),'review':c.ref(out+'/REVIEW.md')}

def main():
    p=argparse.ArgumentParser();p.add_argument('--quality',required=True);p.add_argument('--participants',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(create(a.quality,a.participants,a.out)))
if __name__=='__main__':main()

