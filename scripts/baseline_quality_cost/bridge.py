"""Stream full histories for native-style constrained CacheBridge calibration."""
from pathlib import Path
import hashlib,random,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.observed_job import Job
from baseline_quality_cost.artifacts import load_mapper,save_mapper

def key_hash(module,torch):
    h=hashlib.sha256()
    for i in range(0,len(module.weights),2):
        for tensor in (module.weights[i],module.biases[i]):
            for block in c.original.tensor_hash_chunks(tensor,torch):h.update(block)
    return h.hexdigest()

def choose_panel(rows):
    bydoc={}
    for row in rows:bydoc.setdefault(row['document_id'],[]).append(row)
    eligible=sorted(doc for doc,rs in bydoc.items() if len(rs)>=4)
    c.require(len(eligible)>=24,'Need24trainingarticles with4questions for native-sized readout calibration')
    random.Random(62003031).shuffle(eligible)
    return [{'document_id':doc,'prefix_ids':bydoc[doc][0]['prefix_ids'],
             'queries':[{'example_id':r['example_id'],'suffix_ids':r['suffix_ids']} for r in sorted(bydoc[doc],key=lambda r:r['example_id'])[:4]]}
            for doc in sorted(eligible[:24])]

def calibrate(job,module,k,a,b,panel,constraints,h,torch):
    import cis6200_llm_research.handoff.baselines as methods
    states={q['example_id']:b.model.embed_tokens(torch.tensor([q['suffix_ids']],device=b.device)).cpu()
            for doc in panel for q in doc['queries']}
    reports=[];keys_before=key_hash(module,torch);heads,dim=module.heads,module.dim
    for layer_index,layer in enumerate(b.model.layers):
        job.check();started=time.perf_counter();i=2*layer_index+1;width=module.weights[i].shape[-2]+1
        gram=torch.zeros(heads,width,width,dtype=torch.float64);cross=torch.zeros(heads,width,dim,dtype=torch.float64);pool=[]
        for doc in panel:
            job.check();source=h.prefill(a,doc['prefix_ids']);native=h.prefill(b,doc['prefix_ids'])
            content=methods.content_cache(source,a);n=len(doc['prefix_ids']);history_phases=h.rope_phases(b,n)
            mk,mv=module.raw_layer(content,layer_index);mapped=(h.rotate(mk,history_phases),mv)
            values=module.features(content,layer_index,1);augmented=torch.cat([values,torch.ones(*values.shape[:-1],1,device=b.device)],-1)
            for query in doc['queries']:
                hidden=states[query['example_id']].to(b.device);q=len(query['suffix_ids'])
                phases=tuple(p[...,n:,:] for p in h.rope_phases(b,n+q))
                om,on,attention=methods.query_readouts(layer,hidden,mapped,native[layer_index],phases,n)
                groups=attention.shape[1]//heads
                x=(attention[0].reshape(heads,groups*q,n)@augmented).cpu().double()
                residual=(on-om)[0].reshape(heads,groups*q,dim).cpu().double()
                weight=1/(len(doc['queries'])*x.shape[1])
                gram.add_(x.transpose(1,2)@x,alpha=weight);cross.add_(x.transpose(1,2)@residual,alpha=weight)
            # Retain only this target layer's source V features and fixed mapped K.
            # This avoids archiving full histories or repeating A/B prefills in pass2.
            pool.append({'doc':doc,'keys':mapped[0].cpu(),'values':values.cpu()})
            del source,native,content,mk,mv,mapped,values,augmented,om,on,attention,x,residual,hidden
        layer_data=job.store.load(constraints[layer_index]['artifact'],torch)
        c.require(layer_data['target_layer']==layer_index,'Readout constraint layer mismatch')
        energy=layer_data['bridge_constraints'][f'compact{k}'];metric=energy['metric'];bound=.01*energy['residual_energy']
        c.require(metric.shape==(heads,width,width) and bound.shape==(heads,),'Readout constraint dimensions mismatch')
        delta,diagnostic=methods.constrained_readout_fit(gram,cross,metric,bound)
        oldw=module.weights[i].cpu().double();oldb=module.biases[i].cpu().double()
        module.weights[i].add_(delta[:,:-1].to(module.weights[i]));module.biases[i].add_(delta[:,-1:].to(module.biases[i]))
        actual=torch.cat([module.weights[i].cpu().double()-oldw,module.biases[i].cpu().double()-oldb],1)
        actual_energy=(actual*(metric@actual)).sum((1,2))
        c.require(bool((actual_energy<=bound*(1+1e-4)+1e-12).all()),'FP32foldedVupdate exceeds source-energy bound')
        for cached in pool:
            doc=cached['doc'];n=len(doc['prefix_ids']);values=cached['values'].to(b.device)
            mapped=(cached['keys'].to(b.device),(values@module.weights[i]+module.biases[i])[None])
            for query in doc['queries']:
                hidden=states[query['example_id']].to(b.device);q=len(query['suffix_ids'])
                phases=tuple(p[...,n:,:] for p in h.rope_phases(b,n+q))
                om,_,_=methods.query_readouts(layer,hidden,mapped,mapped,phases,n)
                advanced=methods.advance_query(layer,hidden,om)
                c.require(bool(torch.isfinite(advanced).all()),'Nonfinite calibrated query state')
                states[query['example_id']]=advanced.cpu()
        reports.append({'layer':layer_index,'heads':diagnostic,'actual_folded_energy':actual_energy.tolist(),
                        'energy_bound':bound.tolist(),'seconds':time.perf_counter()-started})
        job.event('readout_layer_complete',k=k,**reports[-1]);del pool,gram,cross,layer_data,energy,metric,delta,oldw,oldb,actual,values,mapped
        if b.device.type=='mps':torch.mps.empty_cache()
    c.require(key_hash(module,torch)==keys_before,'CacheBridge must keep all key maps fixed')
    return reports,keys_before

def main():
    with Job() as job:
        fitted=c.load(job.cfg['fit_summary']['path']);parent=c.load(job.cfg['fit_receipt']['path'])
        c.require(fitted['status']==parent['status']=='complete' and parent['exit_code']==0 and
            parent['summary_sha256']==job.cfg['fit_summary']['sha256'] and fitted['layer_maps']==job.cfg['layer_maps'],
            'Compact mapper/constraint producer is not terminally accepted')
        import torch
        from cis6200_llm_research.handoff import models as h
        a,b,_=job.load_models();panel=choose_panel(job.data['train'])
        # No gold IDs/answer fields are given to readout calibration.
        panel_file=c.C/'calibration/BRIDGE-PANEL.json'
        c.write(c.path(panel_file),{'seed':62003031,'documents':panel,'question_count':96,'source':'guardedtrainonly'})
        maps=c.load(job.cfg['layer_maps']['path']);outputs={};reports={}
        c.require(maps['methods']==fitted['methods'],'Bridge map descriptors differ from accepted fit')
        with torch.no_grad():
            for k in (2,8):
                module=load_mapper(job,maps['methods'][f'compact{k}'],torch)
                report,keys=calibrate(job,module,k,a,b,panel,maps['layers'],h,torch)
                outputs[f'cachebridge{k}']=save_mapper(job,f'cachebridge{k}',module,'affine',module.spec,torch,
                                  extra={'readout_calibrated':True,'keys_unchanged_sha256':keys,'panel':c.ref(panel_file),'source':job.cfg['layer_maps']})
                reports[str(k)]=report;del module;torch.mps.empty_cache()
        job.finish(methods=outputs,calibration_reports=reports,training_updates=0,articles=24,queries=96,
                   method='fixedK,layerorderedstudent-queryreadouts,1percentconstrainedVcorrection',panel=c.ref(panel_file))

if __name__=='__main__':main()
