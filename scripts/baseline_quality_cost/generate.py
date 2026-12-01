"""Exact guarded development QA for one frozen shared-training mapper."""
from collections import defaultdict
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.observed_job import Job
from baseline_quality_cost.artifacts import load_mapper
from baseline_quality_cost.provenance import accepted_mapper,registered_generation
from baseline_quality_cost.locations import internal_ref

def main():
    with Job() as job:
        cfg=job.cfg;desc=accepted_mapper(job,cfg['checkpoint']);registered_generation(job,desc)
        a,b,tokenizer=job.load_models();import torch
        from cis6200_llm_research.handoff import models as h
        from baseline_quality_cost import mechanisms as m,serving as s
        mapper=load_mapper(job,cfg['checkpoint'],torch);before=c.original.state_hash(mapper,torch)
        # Labels/source requirements are never passed to mapping or generation.
        rows=[c.strip_generation(r) for r in job.data['dev']]
        c.require(len(rows)==135 and len({r['document_id'] for r in rows})==32,'Wrong development population')
        def source_for(row):
            prefix,_=m.boundary(row,isinstance(mapper,m.HeadwiseKV))
            if isinstance(mapper,m.HeadwiseKV):
                captures=m.capture_prefix(a,prefix,cpu=False);return m.as_raw(captures)
            return h.prefill(a,prefix)
        parity=[];optimized=True
        with torch.no_grad():
            for case_id in job.modelcfg['native_gate_case_ids']:
                job.check();row=next(r for r in rows if r['example_id']==case_id)
                source=source_for(row);mapped=mapper(source,a,b);_,suffix=m.boundary(row,isinstance(mapper,m.HeadwiseKV))
                reference=s.generate_prefix(b,tokenizer,suffix,mapped,optimized=False)
                efficient=s.generate_prefix(b,tokenizer,suffix,mapped,optimized=True)
                equal=reference==efficient;optimized=optimized and equal
                parity.append({'case_id':case_id,'exact_tokens_and_text':equal,'reference_tokens':reference['token_ids'],
                               'optimized_tokens':efficient['token_ids']})
                del source,mapped;torch.mps.empty_cache()
            job.event('serving_parity',optimized=optimized,cases=parity,
                fallback_rule='Any sentinel difference selects DynamicCache reference globally for this checkpoint')
            bydoc=defaultdict(list)
            for row in rows:bydoc[row['document_id']].append(row)
            records=[];started_at=c.utc()
            for doc_id,group in sorted(bydoc.items()):
                job.check();c.require(all(r['prefix_ids']==group[0]['prefix_ids'] for r in group),'Document prefix changed across questions')
                source=source_for(group[0]);mapped=mapper(source,a,b);del source
                max_suffix=max(len(m.boundary(r,isinstance(mapper,m.HeadwiseKV))[1]) for r in group)
                identity=(doc_id,cfg['checkpoint']['sha256'],'raw-holdback' if isinstance(mapper,m.HeadwiseKV) else 'ordinary-full-prefix')
                prepared=s.reusable_prefix(mapped,max_suffix+64,identity=identity) if optimized else None
                if optimized:del mapped
                for row in sorted(group,key=lambda r:r['example_id']):
                    job.check();_,suffix=m.boundary(row,isinstance(mapper,m.HeadwiseKV));started=time.perf_counter()
                    answer=s.generate_prefix(b,tokenizer,suffix,None if optimized else mapped,optimized=optimized,prepared=prepared,expected_identity=identity)
                    records.append({'case_id':row['example_id'],**answer})
                    c.write(job.attempt/'records.json',{'records':records})
                    job.event('answer_generated',case_id=row['example_id'],count=len(records),seconds=time.perf_counter()-started,
                              tokens=len(answer['token_ids']))
                if not optimized:del mapped
                del prepared;torch.mps.empty_cache()
        c.require(c.original.state_hash(mapper,torch)==before,'Generation changed mapper state')
        c.require({r['case_id'] for r in records}=={r['example_id'] for r in rows} and len(records)==135,'Incomplete generation')
        records.sort(key=lambda r:r['case_id'])
        output=job.attempt/'output.json';c.write(output,{'records':records})
        code=job.attempt/'frozen-code.json';c.write(code,{'code_pins':cfg['code_pins'],
            'archived_sources':{name:internal_ref(job.attempt/'code'/name) for name in cfg['code_pins']}})
        identity=job.attempt/'input-identity.json';c.write(identity,{'input_pins':cfg['input_pins'],'checkpoint':cfg['checkpoint'],
            'prompt':cfg['input_pins']['prompt'],'mode':'dev','cap':64,'no_gold_passed_to_generation':True})
        # The accepted summary pins the exact output and all executable/input/model proofs.
        result=job.finish(output=internal_ref(output),records=records,checkpoint=cfg['checkpoint'],
            optimized_prefix_storage=optimized,parity=parity,mapper_parameter_buffer_sha256=before,
            raw_key_method=isinstance(mapper,m.HeadwiseKV),training_updates=0)
        manifest={'schema_version':1,'trial_id':cfg['trial_id'],'method':cfg['method'],'step':cfg['step'],
            'checkpoint':cfg['checkpoint'],'generation_code':internal_ref(code),'input_identity':internal_ref(identity),'output':internal_ref(output),
            'source_sha256':cfg['input_pins']['source_cases']['sha256'],'prompt_sha256':cfg['input_pins']['prompt']['sha256'],
            'requirements_gate':cfg['input_pins']['requirements'],'max_new_tokens':64,'generated_at':started_at,
            'ce_diagnostic':None,'records':records,'frozen_verification':internal_ref(job.attempt/'summary.json'),
            'quality_status':'pending_two_independent_reviewers'}
        c.write(job.attempt/'generation.json',manifest)

if __name__=='__main__':main()
