"""Balanced method-blind human packet; generating it is not human validation."""
from collections import defaultdict
from pathlib import Path
import argparse,csv,hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
import lazy_accuracy_selection as score

def create(join_path,out,quality_path=None):
    c.require(not c.path(out).exists(),'Human packet is immutable')
    policy=c.load(c.C/'control/HUMAN-VALIDATION-POLICY.json')
    join=score.read_sealed(c.path(join_path));packet=score.read_sealed(c.path(join['packet']['path']))
    c.require(c.sha(c.path(join['packet']['path']))==join['packet']['sha256'],'Human source packet changed')
    candidates={r['candidate_id']:r for r in packet['candidates']};cases={r['case_id']:r for r in packet['source_cases']}
    reqs={r['case_id']:r['requirements'] for r in packet['requirements']}
    final=join.get('split')=='test'
    if final:
        c.require(join['complete_frozen_participants'],'Final human validation requires every frozen participant')
        release_ref=join['test_release'];c.require(c.sha(c.path(release_ref['path']))==release_ref['sha256'],'Human release changed')
        release=c.load(release_ref['path']);ref=release['participants']
        c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Human participant freeze changed')
        expected={r['id'] for r in c.load(ref['path'])['participants']}
        actual=[r['participant']['id'] for r in join['generations']]
        c.require(len(actual)==len(set(actual)) and set(actual)==expected,'Final human packet omits/duplicates a frozen method')
        pairs=[(r['checkpoint_key'],r['case_id']) for r in join['crosswalk']]
        c.require(len(pairs)==len(set(pairs)) and set(pairs)=={(key,case_id) for key in expected for case_id in cases},
                  'Final human method/case crosswalk is incomplete')
    c.require(all(r['candidate_id'] in candidates and candidates[r['candidate_id']]['case_id']==r['case_id']
        for r in join['crosswalk']),'Human answer/source crosswalk changed')
    doccases=defaultdict(list)
    for key,case in cases.items():doccases[case['document_id']].append(key)
    hashed=lambda value:hashlib.sha256((str(policy['seed'])+'|'+value).encode()).hexdigest()
    docs=sorted(doccases,key=hashed)[:policy['primary_random_documents']]
    chosen=[min(doccases[d],key=hashed) for d in docs];random_cases=set(chosen)
    if quality_path is not None:
        quality=score.read_sealed(c.path(quality_path));c.require(quality['join']==c.ref(join_path),'Human supplement quality uses another packet')
        disagreements=defaultdict(int)
        for row in quality['questions']:disagreements[row['case_id']]+=int(row['reviewer_disagreement'])
        for key in sorted((k for k in cases if disagreements[k]>0),key=lambda k:(-disagreements[k],hashed(k))):
            if cases[key]['document_id'] in docs:continue
            chosen.append(key);docs.append(cases[key]['document_id'])
            if len(chosen)-len(random_cases)>=policy['supplementary_disagreement_cases']:break
    # The primary sample depends only on source IDs, never model grades.
    selected=[];walk=defaultdict(list)
    for row in join['crosswalk']:walk[row['case_id']].append(row)
    for case_id in chosen:
        ids=sorted({r['candidate_id'] for r in walk[case_id]},key=lambda key:hashed(case_id+'|'+key))
        for candidate_id in ids:
            selected.append({'case_id':case_id,'candidate_id':candidate_id,
                'stratum':'source_selected_random' if case_id in random_cases else 'diagnostic_reviewer_disagreement'})
    c.path(out).mkdir(parents=True)
    numbered={row['candidate_id']:f'H{i+1:03d}' for i,row in enumerate(selected)}
    private=[{**r,'human_alias':numbered[r['candidate_id']],
        'stratum':'source_selected_random' if key in random_cases else 'diagnostic_reviewer_disagreement'} for key in chosen for r in walk[key]]
    body=['# Human answer review','', 'Human validation is pending. Judge each answer from the source and the facts asked. Assess completeness and source support separately; do not supply missing facts from your own knowledge. Method identities and prior scores are hidden.','']
    for number,case_id in enumerate(chosen,1):
        case=cases[case_id];body+=['---','',f'## Case {number}', '',case['source'],'', '**Question:** '+case['question'],'','**Facts the answer must supply:**','']
        body += ['- '+req['text'] for req in reqs[case_id]];body+=['']
        for row in [r for r in selected if r['case_id']==case_id]:
            alias=numbered[row['candidate_id']];answer=candidates[row['candidate_id']]['answer']
            body += [f'### {alias}','',answer or '*(Empty answer)*','','Complete asked facts: ___   Every claim supported: ___   Unassessable: ___','', 'Missing facts, unsupported claims, source evidence and notes: ___','']
    (c.path(out)/'REVIEW.md').write_text('\n'.join(body)+'\n')
    with (c.path(out)/'judgments.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['human_alias','complete','supported','unassessable','missing_facts','unsupported_claims','source_evidence','notes'])
        writer.writeheader()
        for row in selected:writer.writerow({'human_alias':numbered[row['candidate_id']]})
    c.write(c.path(out+'/PRIVATE-CROSSWALK.json'),{'join':c.ref(join_path),'records':private,'hidden_from_human':True})
    acceptance={'status':'balanced_method_blind_human_packet_prepared_not_validated','human_reviewed':False,'policy':c.ref(c.C/'control/HUMAN-VALIDATION-POLICY.json'),
        'scope':'all_frozen_final_participants' if final else 'interim_development_methods_only_not_final_validation',
        'source_packet':join['packet'],'documents':len(docs),'questions':len(chosen),'unique_answers':len(selected),
        'primary_source_selected_questions':len(random_cases),'supplementary_diagnostic_questions':len(chosen)-len(random_cases),
        'method_cases':dict(sorted((key,sum(r['checkpoint_key']==key for r in private)) for key in {r['checkpoint_key'] for r in private})),
        'review':c.ref(out+'/REVIEW.md'),'blank_judgments':c.ref(out+'/judgments.csv'),
        'supplementary_status':'included available reviewer-disagreement cases; diagnostic only' if quality_path else 'pending model-judgment summary',
        'primary_packet_resampled_using_outcomes':False}
    c.write(c.path(out+'/ACCEPTANCE.json'),acceptance);return acceptance

def main():
    p=argparse.ArgumentParser();p.add_argument('--join',required=True);p.add_argument('--out',required=True);p.add_argument('--quality')
    a=p.parse_args();print(json.dumps(create(a.join,a.out,a.quality)))
if __name__=='__main__':main()

