"""Anonymous cumulative QA packets with exact sealed-judgment reuse only."""
from collections import defaultdict
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c

def main():
    import lazy_accuracy_selection as score
    p=argparse.ArgumentParser();p.add_argument('--batch',required=True);p.add_argument('--generation',action='append',required=True)
    p.add_argument('--authority-a',required=True);p.add_argument('--authority-b',required=True);args=p.parse_args()
    c.require(args.batch.isdigit(),'Numeric immutable batch ID required')
    folder=c.C/'scoring'/('batch-'+args.batch);c.require(not c.path(folder).exists(),'Immutable scoring batch exists')
    from baseline_quality_cost.quality_proof import accepted_generation
    acceptances={}
    for path in args.generation:
        _,proof=accepted_generation(c.ref(path));acceptances[path]=proof
    metadata=score.build_candidate_pack(str(c.C/'control/QA-REGISTRATION.json'),str(c.D/'data/dev-source-only.json'),
        str(c.D/'control/REQUIREMENTS.json'),args.generation,str(folder),c.ROOT)
    packet=score.read_sealed(c.path(metadata['packet']['path']));reused={};reuse_metadata={}
    for label,authority in [('a',args.authority_a),('b',args.authority_b)]:
        prior=score.read_sealed(c.path(authority))
        for key in ('packet','raw_gradebook'):c.path(prior[key]['path'])
        out=folder/f'reused-{label}.json'
        reuse_metadata[label]=score.reusable_gradebook(authority,metadata['packet']['path'],str(out),c.ROOT)
        reused[label]=c.load(out)
        c.write(c.path(folder/f'reuse-metadata-{label}.json'),reuse_metadata[label])
    c.require(reused['a']['reviewer_id']!=reused['b']['reviewer_id'],'Reviewers are not independent')
    requirements={r['case_id']:r['requirements'] for r in packet['requirements']}
    for label in ('a','b'):
        have={r['candidate_id'] for r in reused[label]['records']};aliases={};candidates=defaultdict(list)
        for number,candidate in enumerate(sorted(packet['candidates'],key=lambda r:r['candidate_id'])):
            if candidate['candidate_id'] in have:continue
            alias=f'a{number:05d}';aliases[alias]=candidate
            candidates[candidate['case_id']].append({'alias':alias,'answer':candidate['answer']})
        documents={}
        for case in packet['source_cases']:
            if not candidates[case['case_id']]:continue
            doc=documents.setdefault(case['document_id'],{'document_id':case['document_id'],'source':case['source'],'questions':[]})
            c.require(doc['source']==case['source'],'Document source mismatch')
            doc['questions'].append({'case_id':case['case_id'],'question':case['question'],
                'requirements':requirements[case['case_id']],'candidates':candidates[case['case_id']]})
        view={'schema_version':1,'packet':metadata['packet'],'source_sha256':packet['source_sha256'],
            'requirements_sha256':packet['requirements_sha256'],'reviewer_id':reused[label]['reviewer_id'],
            'documents':[documents[d] for d in sorted(documents)],'aliases':aliases,
            'protocol':packet['protocol'],'metric':packet['metric'],'human_reviewed':False,
            'own_exact_reused_records':c.ref(folder/f'reused-{label}.json'),'other_reviewer_records_visible':False}
        c.write(c.path(folder/f'anonymous-{label}.json'),view)
    c.write(c.path(folder/'PACK-ACCEPTANCE.json'),{'status':'anonymous_packet_prepared_not_graded','packet':metadata['packet'],
        'join':metadata['join'],'reuse_provenance':reuse_metadata,'method_identities_visible_to_reviewers':False,
        'generation_acceptances':acceptances,
        'new_candidates':{k:len(v['remaining_candidate_ids']) for k,v in reuse_metadata.items()},'sealed_test_opened':False})
    print(json.dumps({'packet':metadata['packet'],'unique_candidates':metadata['unique_candidates'],
                     'new_candidates':{k:len(v['remaining_candidate_ids']) for k,v in reuse_metadata.items()}}))

if __name__=='__main__':main()
