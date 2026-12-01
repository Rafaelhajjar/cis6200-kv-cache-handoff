"""Late, explicitly frozen source extraction; ordinary trainer guards stay closed.

Importing this module never reads a test payload. No release file is created
here: a separately reviewed completion/freeze must exist before extraction.
"""
from datetime import datetime,timezone
from pathlib import Path
import argparse,fcntl,hashlib,json,os,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_load

RELEASE=c.C/'control/FINAL-TEST-RELEASE.json'
SEALED=c.D/'data/sealed/test.jsonl'
DEST=c.C/'test-eval'

def release(expected_sha256):
    file=c.path(RELEASE)
    c.require(file.exists(),'Final test is closed: no reviewed method/replica/analysis freeze')
    c.require(c.sha(file)==expected_sha256,'Final test release digest differs')
    value=c.load(RELEASE)
    c.require(value['status']=='methods_replicas_and_analysis_frozen' and value['training_finished'] and
        value['replicas_finished'] and value['development_costs_finished'] and value['no_further_training_or_selection'],
        'Final test prerequisites incomplete')
    c.require(value['sealed_path']==str(SEALED) and value['expected_documents']==128 and value['expected_questions']==490 and
        len(value['sealed_sha256'])==64 and value['model_parameter_buffer_hashes']==list(c.original.FROZEN_MODEL_STATE_HASHES),
        'Final test/model identity changed')
    resources=c.load(c.C/'control/RESOURCES-V2.json')
    c.require(value['deadline_utc']==resources['deadline_utc'] and datetime.now(timezone.utc)<datetime.fromisoformat(resources['deadline_utc']),
              'Final test release exceeds original campaign deadline')
    required=('participants','screen_freeze','replication_acceptance','cost_acceptance','analysis_freeze','independent_acceptance','guard')
    for key in required:
        ref=value[key];c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Final test prerequisite changed: '+key)
    c.require(c.load(value['screen_freeze']['path'])['status']=='firstseed_screen_frozen' and
        c.load(value['replication_acceptance']['path'])['status']=='replication_complete' and
        c.load(value['cost_acceptance']['path'])['status']=='all_required_development_costs_complete' and
        c.load(value['independent_acceptance']['path'])['status']=='accepted_for_one_shot_test',
        'Final freeze lacks accepted screen/replication/cost/independent review')
    c.require(value['guard']==c.ref(c.D/'data/TRAINER-GUARD.json'),'Final test must retain original trainer guard')
    c.require(value['split_manifest']==c.ref(c.D/'data/SPLIT-MANIFEST.json'),'Final test must retain original split metadata')
    sealed=c.load(value['split_manifest']['path'])['files']['sealed_test']
    c.require(sealed=={'path':str(SEALED),'sha256':value['sealed_sha256'],'bytes':value['sealed_bytes'],
        'documents':128,'examples':490},'Final test identity differs from canonical sealed metadata')
    for path in c.path(c.C/'control/jobs').glob('*.json'):
        c.require(internal_load(path)['status'] not in ('running','starting'),'A model job is active before final source release')
    from baseline_quality_cost.final_test_freeze import validate_completion_graph
    graph=validate_completion_graph(value)
    c.require(datetime.now(timezone.utc)<datetime.fromisoformat(resources['deadline_utc']),'Campaign deadline expired during graph validation')
    value={**value,'actual_preopen_cost_rechecks':graph['actual_preopen_cost_rechecks']}
    return value

def _extract(expected_sha256):
    frozen=release(expected_sha256)
    c.require(not c.path(DEST/'SOURCE-ACCEPTANCE.json').exists(),'Final source extraction already accepted; reuse its immutable outputs')
    access=c.C/'control/TEST-ACCESS-RECEIPT.json'
    c.require(not c.path(access).exists(),'Preserve prior test access receipt; no extraction retry is authorized')
    guard=c.load(frozen['guard']['path'])
    c.require(str(SEALED) in guard['denied']['paths'],'Test payload is absent from original deny-list')
    # Deliberate late-only reader: this is the sole protected-path exception,
    # reached AFTER all freeze, reference, time and inactivity gates above.
    source=c.ROOT/SEALED
    c.require(source.resolve()==source.absolute(),'Sealed source symlink redirection refused')
    opened_at=c.utc()
    intent={'status':'sealed_access_reserved_no_automatic_retry','reserved_at':opened_at,
        'release':c.ref(RELEASE),'model_generation_performed':False,
        'actual_preopen_cost_rechecks':frozen['actual_preopen_cost_rechecks']}
    c.path(access).parent.mkdir(parents=True,exist_ok=True)
    with c.path(access).open('x') as stream:
        json.dump(intent,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    with source.open('rb') as stream:blob=stream.read(64*1024**2+1)
    actual=hashlib.sha256(blob).hexdigest()
    receipt={'status':'sealed_payload_opened_after_frozen_release','opened_at':opened_at,'release':c.ref(RELEASE),
             'payload_sha256':actual,'bytes_read':len(blob),'model_generation_performed':False,
             'actual_preopen_cost_rechecks':frozen['actual_preopen_cost_rechecks']}
    c.write(c.path(access),receipt)
    c.require(len(blob)==frozen['sealed_bytes'] and len(blob)<=64*1024**2 and actual==frozen['sealed_sha256'],'Sealed payload size/digest differs from frozen metadata')
    rows=[json.loads(line) for line in blob.decode().splitlines() if line.strip()];del blob
    c.require(len(rows)==490 and len({r['example_id'] for r in rows})==490 and
        {r['document_id'] for r in rows}==set(guard['denied']['document_ids']),'Sealed case/document population changed')
    inputs=[];cases=[];prefixes={}
    for row in rows:
        c.require(row['split']=='test' and row['example_id'] in guard['denied']['example_ids'] and
            row['context_sha256'] in guard['denied']['context_sha256'] and
            hashlib.sha256(row['context_text'].encode()).hexdigest()==row['context_sha256'],'Sealed source/case/split identity changed')
        p,q=row['prefix_ids'],row['suffix_ids']
        c.require(p and q and len(p)+len(q)+64<=4288 and all(type(t) is int and 0<=t<151936 for t in p+q),
                  'Sealed prompt exceeds declared token/runtime support')
        if row['document_id'] in prefixes:c.require(prefixes[row['document_id']]==p,'Sealed document prefix differs across questions')
        prefixes[row['document_id']]=p
        inputs.append({k:row[k] for k in ('example_id','document_id','context_text','question','prefix_ids','suffix_ids')})
        cases.append({'case_id':row['example_id'],'document_id':row['document_id'],'source':row['context_text'],'question':row['question']})
    del rows
    token_path=DEST/'source-questions.jsonl';c.path(token_path).parent.mkdir(parents=True,exist_ok=True)
    with c.path(token_path).open('x') as stream:
        for row in inputs:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    source_path=DEST/'source-only.json';c.require(not c.path(source_path).exists(),'Immutable test source pack exists')
    c.write(c.path(source_path),{'schema_version':1,'split':'test','cases':sorted(cases,key=lambda r:r['case_id'])})
    acceptance={'status':'source_only_extraction_complete_not_evaluated','release':c.ref(RELEASE),'access_receipt':c.ref(access),
        'tokenized_source_questions':c.ref(token_path),'source_only':c.ref(source_path),'documents':128,'questions':490,
        'answers_gold_support_annotations_copied':False,'model_generation_performed':False,
        'next_gate':'Independently authored/audited source-only eligibility and requirements frozen before any test generation'}
    c.write(c.path(DEST/'SOURCE-ACCEPTANCE.json'),acceptance);return acceptance

def extract(expected_sha256):
    lock=c.path('results/handoff/.compute.lock');lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _extract(expected_sha256)

def main():
    p=argparse.ArgumentParser();p.add_argument('--release-sha256',required=True);p.add_argument('--execute',action='store_true');args=p.parse_args()
    result=extract(args.release_sha256) if args.execute else {'status':'release_validated_unrun','release':release(args.release_sha256)}
    print(json.dumps(result))

if __name__=='__main__':main()
