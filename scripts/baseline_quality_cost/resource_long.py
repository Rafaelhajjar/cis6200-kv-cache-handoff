"""Full-model longest-context CacheLink gate; every update is discarded."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.runtime import Job

def main():
    with Job() as job:
        a,b,tokenizer=job.load_models();import torch
        from cis6200_llm_research.handoff.baselines import AffineMap
        from baseline_quality_cost.training_adapters import CheckpointedCacheLinkQA
        from baseline_quality_cost.learning import prepare,enable_mapper,step
        rows=job.data['train'];criteria={
            'max_prefix':lambda r:len(r['prefix_ids']),
            'max_question_answer':lambda r:len(r['suffix_ids'])+len(r['gold_ids'])-1,
            'max_total_context':lambda r:len(r['prefix_ids'])+len(r['suffix_ids'])+len(r['gold_ids'])-1,
            'max_student_attention':lambda r:(len(r['suffix_ids'])+len(r['gold_ids'])-1)*(len(r['prefix_ids'])+len(r['suffix_ids'])+len(r['gold_ids'])-1)}
        chosen={};selections={}
        for label,key in criteria.items():
            row=max(rows,key=lambda r:(key(r),r['example_id']));chosen[row['example_id']]=row;selections[label]=row['example_id']
        torch.manual_seed(62003040)
        with torch.device('mps'):
            base=AffineMap(8,128,[[(i+j)%28 for j in range(8)] for i in range(28)],'dense')
            with torch.no_grad():
                for w in base.weights:w[0,:1024,:].copy_(torch.eye(1024,device='mps'))
            mapper=CheckpointedCacheLinkQA(base)
        params=enable_mapper(mapper,'cachelink');opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0,foreach=False)
        records=[]
        for row in chosen.values():
            job.check();cache,probabilities=prepare(a,b,row);torch.mps.synchronize();started=time.perf_counter()
            values=step(mapper,a,b,row,cache,probabilities,opt,params,False,.1)
            torch.mps.synchronize();c.require(all(bool(torch.isfinite(p).all()) for p in params),'Nonfinite post-step parameters')
            records.append(dict(example_id=row['example_id'],prefix_tokens=len(row['prefix_ids']),
                suffix_tokens=len(row['suffix_ids']),gold_tokens=len(row['gold_ids']),seconds=time.perf_counter()-started,
                mps_current_allocated_bytes=torch.mps.current_allocated_memory(),mps_driver_allocated_bytes=torch.mps.driver_allocated_memory(),**values))
            job.event('long_context_passed',**records[-1]);del cache,probabilities;torch.mps.empty_cache()
        del opt,params,mapper,base;torch.mps.empty_cache()
        job.finish(records=records,source_only_extrema=selections,selected_training_updates=0,discarded_mechanical_updates=len(records),
                   checkpointed_architecture_unchanged=True,weights_selected_or_reused=False)

if __name__=='__main__':main()
