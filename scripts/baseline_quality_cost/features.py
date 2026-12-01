"""Once-only exact-FP32 sampled training features on declared external storage."""
from pathlib import Path
import hashlib,json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.runtime import Job

def main():
    with Job() as job:
        import torch
        from baseline_quality_cost import mechanisms as m
        a,b,tokenizer=job.load_models();unique={r['document_id']:r for r in job.data['train']}
        c.require(len(unique)==256,'Expected complete256trainingdocuments')
        c.require(all(r['prefix_ids']==unique[r['document_id']]['prefix_ids'] and r['context_text']==unique[r['document_id']]['context_text']
                      for r in job.data['train']),'Questions within a document disagree on the document prefix')
        records=[];total=0
        for number,doc in enumerate(sorted(unique),1):
            job.check();row=unique[doc];positions=m.body_positions(row,tokenizer,512);begun=time.perf_counter()
            sf=m.capture_prefix(a,row['prefix_ids'],positions,cpu=True)
            tf=m.capture_prefix(b,row['prefix_ids'],positions,cpu=True)
            fields={}
            for role,features in [('source',sf),('target',tf)]:
                fields[role]={key:torch.stack([f[key][0] for f in features]).contiguous() for key in ('raw_k','key','value')}
                c.require(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in fields[role].values()),'Invalid sampledfeaturetensors')
            payload={'schema':1,'document_id':doc,'positions':positions,'source':fields['source'],'target':fields['target']}
            artifact=job.store.save('features/'+doc+'.pt',payload,torch)
            # Verify actual stored bytes once on readback. Later fitting checks frozen metadata/manifest.
            stored=job.store.load(artifact,torch,deep=True)
            for role in ('source','target'):
                for key in ('raw_k','key','value'):
                    c.require(torch.equal(stored[role][key],fields[role][key]),'Sampled feature readback mismatch')
            rec={'document_id':doc,'positions':positions,'prefix_tokens':len(row['prefix_ids']),
                 'prefix_ids_sha256':hashlib.sha256(json.dumps(row['prefix_ids']).encode()).hexdigest(),
                 'artifact':artifact,'seconds':time.perf_counter()-begun}
            records.append(rec);total+=len(positions);c.write(job.attempt/'feature-records.json',{'records':records})
            job.event('feature_saved',documents=number,of=256,document_id=doc,positions=total,bytes_saved=sum(x['artifact']['bytes'] for x in records),seconds=rec['seconds'])
            del sf,tf,fields,payload,stored;torch.mps.empty_cache()
        job.finish(documents=256,positions=total,records=records,external_storage=c.ref(c.C/'control/RESOURCES.json'),
                   purpose='sampledtrainingfeaturesonly; nofullarticlecachearchive; nofit/QAselection',training_updates=0)

if __name__=='__main__':main()
