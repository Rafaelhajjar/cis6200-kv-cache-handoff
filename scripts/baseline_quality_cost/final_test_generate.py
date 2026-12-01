"""Frozen final-test generation. No fitting, selection or protected-path reads."""
from collections import defaultdict
from pathlib import Path
import json,sys
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.observed_job import Job as ObservedJob
from baseline_quality_cost.locations import internal_ref
from baseline_quality_cost.final_test_scoring import validate_requirements
from baseline_quality_cost.quality_proof import accepted_generation

class Job(ObservedJob):
    def proof(self):
        result=super().proof()
        c.require(c.load(self.cfg['test_access']['path'])['status']=='sealed_payload_opened_after_frozen_release',
                  'Final test access receipt changed')
        result.update(sealed_test_opened=True,test_release=self.cfg['test_release'],test_access=self.cfg['test_access'],
            test_source=self.cfg['test_source'],test_requirements=self.cfg['test_requirements'],training_updates=0,
            rubric_freeze=self.cfg['rubric_freeze'])
        if hasattr(self,'participant_access'):result['participant_access']=self.participant_access
        return result

def preflight(job):
    cfg=job.cfg;release=c.load(cfg['test_release']['path'])
    c.require(cfg['test_release']==c.ref(c.C/'control/FINAL-TEST-RELEASE.json') and
        release['status']=='methods_replicas_and_analysis_frozen' and release['no_further_training_or_selection'],
        'Final-test freeze not present')
    c.require(cfg['participant_manifest']==release['participants'],'Final participant freeze differs')
    analysis=c.load(release['analysis_freeze']['path'])
    c.require(analysis['test_engine_code_pins']==cfg['code_pins'] and analysis['input_pins']==cfg['input_pins'],
              'Final engine/input identity differs from pre-test analysis freeze')
    participants=c.load(cfg['participant_manifest']['path'])['participants']
    c.require(cfg['participant'] in participants and sum(v['id']==cfg['participant']['id'] for v in participants)==1,
              'Final method differs from frozen participants')
    source=c.load(cfg['source_acceptance']['path'])
    c.require(source['status']=='source_only_extraction_complete_not_evaluated' and source['release']==cfg['test_release'] and
        source['access_receipt']==cfg['test_access'] and source['tokenized_source_questions']==cfg['test_source'] and
        source['source_only']==cfg['source_only'],'Test source extraction identity differs')
    receipt=c.load(cfg['test_access']['path'])
    c.require(receipt['status']=='sealed_payload_opened_after_frozen_release' and receipt['release']==cfg['test_release'],
              'No accepted frozen-release source access')
    cases,requirements,eligible=validate_requirements(cfg['source_only'],cfg['test_requirements'])
    from baseline_quality_cost.final_test_rubric import validate
    validate(cfg['rubric_freeze'],cfg['test_release'],cfg['source_only'],cfg['test_requirements'])
    c.require(datetime.fromisoformat(c.load(cfg['test_requirements']['path'])['frozen_at'])<=datetime.now(timezone.utc),
              'Final rubric freeze timestamp is in the future')
    rows=[json.loads(line) for line in c.path(cfg['test_source']['path']).read_text().splitlines() if line.strip()]
    allowed={'example_id','document_id','context_text','question','prefix_ids','suffix_ids'}
    c.require(len(rows)==490 and len(cases)==490 and len({r['document_id'] for r in rows})==128 and
        len({r['example_id'] for r in rows})==490 and {r['example_id'] for r in rows}==set(cases),'Test population differs')
    for row in rows:
        c.require(set(row)==allowed and cases[row['example_id']]=={'case_id':row['example_id'],'document_id':row['document_id'],
            'source':row['context_text'],'question':row['question']},'Test token/source/question identity differs')
    generation,_=accepted_generation(cfg['participant']['generation'])
    return [c.strip_generation(r) for r in rows],generation

def main():
    with Job() as job:
        rows,dev=preflight(job)
        from baseline_quality_cost.final_test_rubric import reserve_participant
        job.participant_access=reserve_participant(job)
        a,b,tokenizer=job.load_models();import torch
        import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
        from metal_direct_lazy_reader import MetalDirectLazyAttention
        from baseline_quality_cost.cost_work import Work,workload,timed_question,describe_question
        direct=MetalDirectLazyAttention();original=implementation.lazy_affine_attention
        implementation.lazy_affine_attention=direct;records=[];parity=[]
        try:
            with torch.no_grad():
                work=Work(job,job.cfg['participant'],a,b,tokenizer,direct)
                expected={r['case_id']:r for r in dev['records']}
                for case in job.modelcfg['native_gate_case_ids']:
                    row=c.strip_generation(next(r for r in job.data['dev'] if r['example_id']==case))
                    actual=workload(work,[row],'full-pipeline',False)['records'][0]
                    c.require(actual['token_ids']==expected[case]['token_ids'] and actual['answer']==expected[case]['answer'],
                        'Late-test engine differs from frozen development generation')
                    parity.append({'case_id':case,'exact_tokens_and_text':True})
                job.event('test_engine_dev_parity_passed',cases=parity)
                grouped=defaultdict(list)
                for row in rows:grouped[row['document_id']].append(row)
                for doc,group in sorted(grouped.items()):
                    job.check();c.require(all(r['prefix_ids']==group[0]['prefix_ids'] for r in group),'Test document prefix changed')
                    source=work.source(group[0])
                    session=work.prepare(group[0],source,max(len(work.suffix(r))+64 for r in group));del source
                    for row in sorted(group,key=lambda r:r['example_id']):
                        job.check();raw=timed_question(work,session,row)
                        result=describe_question(work,row,None,raw)
                        records.append({k:result[k] for k in ('case_id','answer','token_ids','eos','hit_cap')})
                        c.write(job.attempt/'records.json',{'records':records})
                        job.event('test_answer_generated',case_id=row['example_id'],count=len(records),tokens=len(result['token_ids']))
                    del session;torch.mps.empty_cache()
                work.verify();del work
        finally:
            implementation.lazy_affine_attention=original
        c.require(implementation.lazy_affine_attention is original,'Global lazy reader was not restored')
        c.require(len(records)==490 and {r['case_id'] for r in records}=={r['example_id'] for r in rows},'Incomplete final generation')
        records.sort(key=lambda r:r['case_id'])
        output=job.attempt/'output.json';c.write(output,{'records':records})
        result=job.finish(output=internal_ref(output),records=records,participant=job.cfg['participant'],
            participant_manifest=job.cfg['participant_manifest'],dev_parity=parity,global_reader_restored=True,
            requirement_free_generation=True,source_documents=128,source_questions=490)
        manifest={'schema_version':1,'split':'test','participant':job.cfg['participant'],'output':internal_ref(output),
            'records':records,'source_only':job.cfg['source_only'],'requirements':job.cfg['test_requirements'],
            'test_release':job.cfg['test_release'],'max_new_tokens':64,'prompt':job.cfg['input_pins']['prompt'],
            'rubric_freeze':job.cfg['rubric_freeze'],
            'frozen_verification':internal_ref(job.attempt/'summary.json'),'quality_status':'pending_independent_reviewers'}
        c.write(job.attempt/'test-generation.json',manifest)

if __name__=='__main__':main()

