"""Shared-training streamed layer probes and same-layer mapper initializers."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.runtime import Job
from baseline_quality_cost.artifacts import feature_inputs,read_features,save_mapper

def main():
    with Job() as job:
        sys.path.insert(0,str(c.ROOT/'src'));import torch
        from baseline_quality_cost.statistics import RidgeMoments,HeadLayerMoments
        from baseline_quality_cost.mechanisms import HeadwiseKV
        from cis6200_llm_research.handoff.baselines import AffineMap
        torch.set_num_threads(4);records=feature_inputs(job)
        layer_stats=[HeadLayerMoments(28,8,128) for _ in range(2)]
        dense=[[RidgeMoments(1,1024,1024) for _ in range(2)] for _ in range(28)]
        raw=[[RidgeMoments(8,128,128,False) for _ in range(2)] for _ in range(28)]
        for number,record in enumerate(records,1):
            job.check();start=time.perf_counter();features=read_features(job,record,torch)
            for kind,field in enumerate(('key','value')):
                sx,ty=features['source'][field],features['target'][field]
                layer_stats[kind].add(list(sx),list(ty))
                for layer in range(28):
                    x=sx[layer].transpose(0,1).reshape(1,sx.shape[-2],1024)
                    y=ty[layer].transpose(0,1).reshape(1,ty.shape[-2],1024)
                    dense[layer][kind].add(x,y)
                    rawfield='raw_k' if kind==0 else 'value'
                    raw[layer][kind].add(features['source'][rawfield][layer],features['target'][rawfield][layer])
            job.event('accumulated',documents=number,of=256,document_id=record['document_id'],seconds=time.perf_counter()-start)
            del features,sx,ty,x,y
        components=torch.stack([s.scores() for s in layer_stats]);combined=components.mean((0,2))
        supports={str(k):[sorted(range(28),key=lambda j:(-float(combined[j,l]),j))[:k] for l in range(28)] for k in (2,8)}
        positions=layer_stats[0].n;support_file=c.C/'calibration/LAYER-SUPPORTS.json'
        c.write(c.path(support_file),{'source':'matched-headK/VtrainingR2','positions':layer_stats[0].n,'supports':supports,
                                    'component_r2':components.tolist(),'mean_r2':combined.tolist(),'features':job.cfg['features']})
        del layer_stats,components,combined
        models={'kv_lingo':HeadwiseKV(),'dense_qa':AffineMap(8,128,[[i] for i in range(28)],'dense')};diagnostics=[]
        with torch.no_grad():
            for layer in range(28):
                for side in range(2):
                    w,bias,diag=raw[layer][side].solve(pseudoinverse=True)
                    models['kv_lingo'].weights[2*layer+side].copy_(w.float())
                    diagnostics.append({'method':'kv_lingo','layer':layer,'side':side,**diag})
                    w,bias,diag=dense[layer][side].solve()
                    models['dense_qa'].weights[2*layer+side].copy_(w.float())
                    models['dense_qa'].biases[2*layer+side].copy_(bias.float())
                    diagnostics.append({'method':'dense_qa','layer':layer,'side':side,**diag})
        del dense,raw
        refs={name:save_mapper(job,'initial-'+name,module,'headwise' if name=='kv_lingo' else 'affine',module.spec,torch,
                             extra={'features':job.cfg['features'],'positions':positions}) for name,module in models.items()}
        job.finish(methods=refs,layer_supports=c.ref(support_file),fitting_diagnostics=diagnostics,
                   feature_input_validation='FeaturecaptureSHA/equalityverifiedonce; metadata/manifestcheckedthisstage',training_updates=0)

if __name__=='__main__':main()
