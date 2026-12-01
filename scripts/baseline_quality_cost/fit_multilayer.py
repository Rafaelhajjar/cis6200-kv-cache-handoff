"""CPU FP64 CFM/compact-head fits, one target layer at a time."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.runtime import Job
from baseline_quality_cost.artifacts import feature_inputs,read_features,save_mapper

def feature_matrix(tensors,support,dense):
    import torch
    if dense:
        return torch.cat([tensors[j].transpose(0,1).reshape(1,tensors.shape[-2],-1) for j in support],-1)
    return torch.cat([tensors[j] for j in support],-1)

def source_metric_and_energy(moment,w,b,torch):
    # Same stabilized source-energy metric and 1% residual budget as calibration recipe.
    h,din,_=w.shape;metric=torch.zeros(h,din+1,din+1,dtype=torch.float64)
    metric[:,:din,:din]=moment.xx/moment.n
    metric[:,:din,-1]=moment.sx/moment.n;metric[:,-1,:din]=moment.sx/moment.n;metric[:,-1,-1]=1.
    metric+=1e-4*torch.eye(din+1,dtype=torch.float64)
    wd,bd=w.double(),b[:,0,:].double()
    sse=(moment.yy-2*(wd*moment.xy).sum(1)+(wd*(moment.xx@wd)).sum(1)
         -2*bd*moment.sy+2*bd*(moment.sx[:,None,:]@wd)[:,0,:]+moment.n*bd.square()).sum(-1)
    return {'metric':metric,'residual_energy':sse.clamp_min(0)/moment.n,'positions':moment.n}

def main():
    with Job() as job:
        sys.path.insert(0,str(c.ROOT/'src'));import torch
        from baseline_quality_cost.statistics import RidgeMoments
        from cis6200_llm_research.handoff.baselines import AffineMap
        torch.set_num_threads(4);records=feature_inputs(job)
        support_metadata=c.load(job.cfg['layer_supports']['path']);supports=support_metadata['supports']
        configurations={'cfm2':('dense',2),'cfm8':('dense',8),'compact2':('headwise',2),'compact8':('headwise',8)}
        layers=[];all_diagnostics=[]
        for layer in range(28):
            job.check();payload={'schema':1,'target_layer':layer,'maps':{name:{} for name in configurations},'bridge_constraints':{}}
            for side,field in enumerate(('key','value')):
                moments={name:RidgeMoments(1 if layout=='dense' else 8,k*(1024 if layout=='dense' else 128),1024 if layout=='dense' else 128)
                         for name,(layout,k) in configurations.items()}
                started=time.perf_counter()
                for record in records:
                    job.check();features=read_features(job,record,torch);source=features['source'][field];target=features['target'][field][layer]
                    for name,(layout,k) in configurations.items():
                        x=feature_matrix(source,supports[str(k)][layer],layout=='dense')
                        y=target.transpose(0,1).reshape(1,target.shape[1],1024) if layout=='dense' else target
                        moments[name].add(x,y)
                    del features,source,target,x,y
                for name,moment in moments.items():
                    w,b,diagnostic=moment.solve();w,b=w.float(),b.float()
                    payload['maps'][name][field]={'weight':w,'bias':b}
                    all_diagnostics.append({'method':name,'layer':layer,'side':side,**diagnostic})
                    if side==1 and name.startswith('compact'):
                        payload['bridge_constraints'][name]=source_metric_and_energy(moment,w,b,torch)
                del moments,moment,w,b
                job.event('layer_side_fitted',layer=layer,side=field,seconds=time.perf_counter()-started)
            artifact=job.store.save(f'calibration/layer-{layer:02d}.pt',payload,torch)
            job.store.verify(artifact,deep=True);layers.append({'layer':layer,'artifact':artifact})
            c.write(job.attempt/'layer-records.json',{'layers':layers});del payload
        # Assemble one method at a time; do not keep every multi-GiB mapper resident.
        outputs={}
        for name,(layout,k) in configurations.items():
            job.check();module=AffineMap(8,128,supports[str(k)],layout)
            with torch.no_grad():
                for record in layers:
                    payload=job.store.load(record['artifact'],torch);layer=record['layer']
                    for side,field in enumerate(('key','value')):
                        module.weights[2*layer+side].copy_(payload['maps'][name][field]['weight'])
                        module.biases[2*layer+side].copy_(payload['maps'][name][field]['bias'])
                    del payload
            outputs[name]=save_mapper(job,'initial-'+name,module,'affine',module.spec,torch,
                       extra={'features':job.cfg['features'],'layer_supports':job.cfg['layer_supports']})
            job.event('mapper_saved',method=name,descriptor=outputs[name]);del module
        layer_file=c.C/'calibration/LAYER-MAPS.json';c.write(c.path(layer_file),{'schema':1,'layers':layers,'methods':outputs})
        job.finish(methods=outputs,layer_maps=c.ref(layer_file),fitting_diagnostics=all_diagnostics,training_updates=0,
                   feature_input_validation='Capture-stageSHA/equality; currentfrozenmanifest+metadata; no claimofrenewedfullfeatureSHA')

if __name__=='__main__':main()
