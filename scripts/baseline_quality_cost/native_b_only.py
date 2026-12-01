"""Separate B-only process: weight-load probe and standalone serving control."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.observed_job import Job
from baseline_quality_cost.locations import internal_ref

def main():
    with Job() as job:
        sys.path.insert(0,str(c.ROOT/'src'));import torch
        import legacy_bounded_loader as loader,run_legacy_same135_v2 as legacy
        from cis6200_llm_research.handoff import models as h
        from baseline_quality_cost.cost_work import Work,workload,synchronize
        from baseline_quality_cost.cost import checked_generation,EnvironmentTrace
        from metal_direct_lazy_reader import MetalDirectLazyAttention
        torch.set_num_threads(4);job.torch=torch;legacy.validate_config(job.modelcfg)
        start=time.perf_counter();b=loader.load_frozen_model(c.path(job.modelcfg['model_directories']['target']),h,torch);synchronize(b.device)
        weight_load_seconds=time.perf_counter()-start
        job.models=[b];job.before=[c.original.state_hash(b,torch)];job.capture_structure()
        c.require(job.before==[c.original.FROZEN_MODEL_STATE_HASHES[1]],'Wrong standalone B state')
        job.tokenizer=h.AutoTokenizer.from_pretrained(c.path(job.modelcfg['model_directories']['target']),local_files_only=True,trust_remote_code=False)
        with torch.no_grad():
            parity=legacy.native_gate(job.modelcfg,job.data['dev'],c.load(job.modelcfg['native_b_generation']['path']),b,job.tokenizer,h,job.limits)
        c.write(job.attempt/'native-parity.json',parity)
        spec=job.cfg['participant'];expected=checked_generation(job,spec);direct=MetalDirectLazyAttention()
        work=Work(job,spec,None,b,job.tokenizer,direct)
        panel=c.load(job.cfg['cost_panel']['path']);index={r['example_id']:r for r in job.data['dev']};blocks=[]
        with torch.no_grad():
            longest=max(index.values(),key=lambda r:(len(r['prefix_ids']),r['example_id']))
            workload(work,[c.strip_generation(longest)],'full-pipeline',False)
            for case_id in job.modelcfg['native_gate_case_ids']:
                row=workload(work,[c.strip_generation(index[case_id])],'full-pipeline',False)['records'][0]
                c.require(row['token_ids']==expected[case_id]['token_ids'],'Standalone B optimized parity failed')
            for rep in range(4):
                for document in panel['documents']:
                    for count in (1,4):
                        for retry in range(2):
                            job.check();group=[index[x] for x in document['question_ids'][:count]]
                            measurements=[]
                            with EnvironmentTrace() as trace:
                                for boundary in ('full-pipeline','prepared-state'):
                                    trace.mark(method_id=spec['id'],stage='before_standalone_serving',boundary=boundary)
                                    result=workload(work,group,boundary,True)
                                    trace.mark(method_id=spec['id'],stage='after_standalone_serving',boundary=boundary)
                                    result.update(resident_model_roles=['B'],observed_memory_scope='Standalone process with B only; A was never loaded; no idle lazy workspace')
                                    measurements.append(result)
                            before,after=trace.records[0],trace.records[-1];reasons=trace.reasons()
                            record={'rep':rep,'document_id':document['document_id'],'questions':count,'retry':retry,
                                'environment_before':before,'environment_after':after,'valid_environment':not reasons,
                                'invalid_reasons':reasons,'measurements':measurements,'environment_trace':trace.records,
                                'environment_trace_errors':trace.errors}
                            file=job.attempt/'blocks'/f'{rep}-{document["document_id"]}-n{count}-retry{retry}.json';c.write(file,record);blocks.append(internal_ref(file))
                            job.event('standalone_B_block',document_id=document['document_id'],rep=rep,questions=count,retry=retry,valid=not reasons)
                            if not reasons:break
                            c.require(retry==0,'Standalone B resource flags persisted across complete retry')
        job.finish(blocks=blocks,only_B_loaded=True,source_A_ever_loaded=False,
            fresh_B_instance_weight_load_seconds=weight_load_seconds,
            loading_scope='Native checkpoint CPU load and bounded FP32/MPS transfer; integrity hashing and native gate outside timer; filesystem cache warmth uncontrolled',
            resident_model_roles=['B'],allocator_measurements='Snapshots, not exact peaks',training_updates=0)

if __name__=='__main__':main()
