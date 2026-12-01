"""One training-feature pass per side; exact shared FP64 covariance blocks.

Overlapping CFM supports reuse sufficient statistics rather than re-reading
the same corpus for every target layer. Objectives, positions, ridge, support
order, head layouts and rounded-FP32 Bridge energy metric remain unchanged.
"""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.runtime import Job
from baseline_quality_cost.artifacts import feature_inputs,read_features,save_mapper

def main():
    with Job() as job:
        sys.path.insert(0,str(c.ROOT/'src'));import torch
        from baseline_quality_cost.block_statistics import BlockMoments
        from baseline_quality_cost.fit_multilayer import source_metric_and_energy
        from cis6200_llm_research.handoff.baselines import AffineMap
        torch.set_num_threads(4);records=feature_inputs(job)
        init=c.load(job.cfg['initialize_summary']['path']);parent=c.load(job.cfg['initialize_receipt']['path'])
        c.require(init['status']==parent['status']=='complete' and parent['exit_code']==0 and
            parent['summary_sha256']==job.cfg['initialize_summary']['sha256'] and init['layer_supports']==job.cfg['layer_supports'],
            'Layer support producer not terminally accepted')
        supports=c.load(job.cfg['layer_supports']['path'])['supports']
        c.require(all(supports['2'][i]==supports['8'][i][:2] for i in range(28)),'Nested support ranks changed')
        configs={'cfm2':('dense',2),'cfm8':('dense',8),'compact2':('headwise',2),'compact8':('headwise',8)}
        field_records={};statistics={};diagnostics=[]
        for side,field in enumerate(('key','value')):
            moments=BlockMoments(28,8,128,supports['8']);field_records[field]=[]
            job.event('shared_block_allocated',side=field,gram_blocks=len(moments.xx),cross_blocks=len(moments.xy),
                      logical_statistics_bytes=sum(t.numel()*t.element_size() for t in list(moments.xx.values())+list(moments.xy.values())))
            for number,record in enumerate(records,1):
                job.check();start=time.perf_counter();features=read_features(job,record,torch)
                moments.add(features['source'][field],features['target'][field]);del features
                job.event('shared_blocks_accumulated',side=field,documents=number,of=len(records),seconds=time.perf_counter()-start)
            statistics[field]=job.store.save(f'calibration/shared-{field}-moments.pt',moments.payload(),torch)
            job.store.verify(statistics[field],deep=True)
            for layer in range(28):
                job.check();start=time.perf_counter();payload={'schema':1,'target_layer':layer,'field':field,'maps':{},'bridge_constraints':{}}
                for name,(layout,k) in configs.items():
                    moment=moments.moments(supports[str(k)][layer],layer,layout=='dense')
                    w,b,diag=moment.solve();w,b=w.float(),b.float()
                    payload['maps'][name]={field:{'weight':w,'bias':b}}
                    diagnostics.append({'method':name,'layer':layer,'side':side,**diag})
                    if side==1 and name.startswith('compact'):payload['bridge_constraints'][name]=source_metric_and_energy(moment,w,b,torch)
                    del moment,w,b
                artifact=job.store.save(f'calibration/shared-layer-{layer:02d}-{field}.pt',payload,torch)
                job.store.verify(artifact,deep=True);field_records[field].append({'layer':layer,'artifact':artifact})
                c.write(job.attempt/'field-records.json',{'fields':field_records,'statistics':statistics})
                job.event('shared_layer_side_fitted',layer=layer,side=field,seconds=time.perf_counter()-start);del payload
            del moments;gc.collect()
        outputs={}
        for name,(layout,k) in configs.items():
            job.check();module=AffineMap(8,128,supports[str(k)],layout)
            with torch.no_grad():
                for side,field in enumerate(('key','value')):
                    for record in field_records[field]:
                        payload=job.store.load(record['artifact'],torch);layer=record['layer'];values=payload['maps'][name][field]
                        module.weights[2*layer+side].copy_(values['weight']);module.biases[2*layer+side].copy_(values['bias']);del payload,values
            outputs[name]=save_mapper(job,'initial-'+name,module,'affine',module.spec,torch,
                extra={'features':job.cfg['features'],'layer_supports':job.cfg['layer_supports'],'shared_statistics':statistics})
            job.event('mapper_saved',method=name,descriptor=outputs[name]);del module;gc.collect()
        layer_file=c.C/'calibration/LAYER-MAPS.json'
        # Bridge consumes only value-side source metrics; the key maps are in
        # the complete assembled mapper descriptors and separately pinned here.
        c.write(c.path(layer_file),{'schema':1,'layers':field_records['value'],'field_maps':field_records,'statistics':statistics,'methods':outputs})
        job.finish(methods=outputs,layer_maps=c.ref(layer_file),statistics=statistics,fitting_diagnostics=diagnostics,training_updates=0,
            fitting_implementation='Shared source-layer FP64 sufficient-statistic blocks; same ridge objectives/layouts; changed floating point summation order',
            feature_input_validation='Capture-stageSHA/equality; current frozen manifest+metadata; no renewed full feature SHA')

if __name__=='__main__':main()
