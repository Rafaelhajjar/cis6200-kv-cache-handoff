"""Explicit bounded resource and full-model gates; no selected mapper fitting."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--mode',choices=['cpu-resource','native-capture','gradient'],required=True)
    p.add_argument('--execute',action='store_true');p.add_argument('--approval-sha256');a=p.parse_args()
    config_bytes=c.path(a.config).read_bytes();cfg=json.loads(config_bytes);digest=hashlib.sha256(config_bytes).hexdigest()
    c.require(c.sha(c.path(a.config))==digest,'Pilot config changed before validation')
    for name,value in cfg['code_pins'].items():c.require(c.sha(c.path(name))==value,'Pilot code changed: '+name)
    data,guard,modelcfg=c.inputs()
    if not a.execute:print(json.dumps({'status':'validated_unrun','config_sha256':digest,'mode':a.mode}));return
    c.require(a.approval_sha256==digest,'Reviewed pilot digest required')
    lock=c.path('results/handoff/.compute.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    attempt=c.path(c.C/'pilots'/a.mode);attempt.mkdir(parents=True,exist_ok=False)
    for name in cfg['code_pins']:
        target=attempt/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(c.path(name),target)
    shutil.copy2(c.path(a.config),attempt/'config.json')
    limits=c.Limits(cfg['max_wall_seconds']);limits.check();models_loaded=[];before=None;torch=None
    def event(stage,**kw):
        x={'utc':c.utc(),'stage':stage,'pid':os.getpid(),**kw}
        with (attempt/'events.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
        print(json.dumps(x),flush=True)
    def interrupted(signum,frame):raise InterruptedError('Pilot signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted);signal.signal(signal.SIGALRM,interrupted)
    signal.setitimer(signal.ITIMER_REAL,cfg['max_wall_seconds'])
    try:
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
        sys.path.insert(0,str(c.ROOT/'src'));import torch
        from baseline_quality_cost import mechanisms as m
        from cis6200_llm_research.handoff import models as h,baselines
        import legacy_bounded_loader as loader
        import run_legacy_same135_v2 as legacy
        torch.set_num_threads(4)
        if a.mode=='cpu-resource':
            # Synthetic SPD solve is a scaling/memory probe, never a fitted method.
            measurements=[]
            for n in (2048,8192):
                limits.check();torch.manual_seed(3);start=time.perf_counter()
                u=torch.randn(n,16,dtype=torch.float64)*.01
                g=u@u.T;g.diagonal().add_(1.)
                rhs=torch.randn(n,1024,dtype=torch.float64)
                formed=time.perf_counter();result=torch.linalg.solve(g,rhs);ended=time.perf_counter()
                relative=float((g@result-rhs).norm()/rhs.norm())
                c.require(relative<1e-10,'CPU solver pilot numerical failure')
                rec={'width':n,'formation_seconds':formed-start,'solve_seconds':ended-formed,
                     'relative_residual':relative,'gram_bytes':g.numel()*8,'kind':'synthetic_resource_probe_not_method_fit'}
                measurements.append(rec);event('cpu_solve',**rec);del u,g,rhs,result
            result={'status':'resource_pilot_complete','measurements':measurements,'training_updates':0}
        else:
            legacy.validate_config(modelcfg)
            c.require(torch.backends.mps.is_available(),'MPS required')
            event('loading_models')
            models_loaded=[loader.load_frozen_model(c.path(modelcfg['model_directories'][role]),h,torch) for role in ('source','target')]
            source,target=models_loaded
            before=c.original.verify_initial_model_hashes(modelcfg,models_loaded,torch)
            tokenizer=h.AutoTokenizer.from_pretrained(c.path(modelcfg['model_directories']['target']),local_files_only=True,trust_remote_code=False)
            native=c.load(modelcfg['native_b_generation']['path'])
            with torch.inference_mode():gate=legacy.native_gate(modelcfg,data['dev'],native,target,tokenizer,h,limits)
            c.write(attempt/'native-parity.json',gate);event('native_gate_passed',cases=len(gate['cases']))
            if a.mode=='native-capture':
                unique={r['document_id']:r for r in data['train']};records=[]
                for row in [unique[k] for k in sorted(unique)[:4]]:
                    limits.check();positions=m.body_positions(row,tokenizer);t=time.perf_counter()
                    sf=m.capture_prefix(source,row['prefix_ids'],positions,cpu=True)
                    tf=m.capture_prefix(target,row['prefix_ids'],positions,cpu=True)
                    elapsed=time.perf_counter()-t
                    # Subsampled capture must equal the same positions in the ordinary cache.
                    with torch.no_grad():ordinary=h.prefill(target,row['prefix_ids'])
                    phases=h.rope_phases(target,len(row['prefix_ids']))
                    selected_phases=tuple(x[:,:,positions,:] for x in phases)
                    error=0.
                    for i,(k,v) in enumerate(ordinary):
                        rebuilt=h.rotate(tf[i]['key'].to(target.device),selected_phases)
                        error=max(error,float((rebuilt-k[:,:,positions]).abs().max().cpu()),
                                  float((tf[i]['value']-v[:,:,positions].cpu()).abs().max()))
                    c.require(error<2e-5,'Raw/postnorm capture does not reconstruct ordinary target cache')
                    records.append({'document_id':row['document_id'],'positions':len(positions),'seconds':elapsed,
                                    'max_cache_difference':error,'feature_bytes':sum(t.numel()*t.element_size() for f in sf+tf for t in f.values())})
                    event('capture_passed',**records[-1]);del sf,tf,ordinary;torch.mps.empty_cache()
                result={'status':'native_capture_gate_complete','records':records,'training_updates':0}
            else:
                row=data['train'][0];records=[]
                for name in ('kv_lingo','dense_qa','cachelink'):
                    limits.check();raw=name=='kv_lingo';prefix,suffix=m.boundary(row,raw)
                    with torch.no_grad():
                        if raw:
                            features=m.capture_prefix(source,prefix,cpu=False);cache=m.as_raw(features);del features
                        else:cache=h.prefill(source,prefix)
                        teacher=h.prefill(target,row['prefix_ids'])
                        probs=m.continue_tokens(target,row['suffix_ids']+row['gold_ids'][:-1],teacher,keep=len(row['gold_ids'])).logits.float().softmax(-1)
                        del teacher
                    with torch.device('mps'):
                        if raw:mapper=m.HeadwiseKV()
                        else:
                            supports=[[i] for i in range(28)] if name=='dense_qa' else [[(i+j)%28 for j in range(8)] for i in range(28)]
                            base=baselines.AffineMap(8,128,supports,'dense')
                            with torch.no_grad():
                                for w in base.weights:w[0,:1024,:].copy_(torch.eye(1024,device='mps'))
                            mapper=base if name=='dense_qa' else m.CacheLinkQA(base)
                    mapper.eval();params=[p for p in mapper.parameters() if p.requires_grad]
                    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0,foreach=False)
                    torch.mps.synchronize();begun=time.perf_counter()
                    loss,ce,kl=m.objective(mapper,source,target,row,cache,probs,kl_only=raw)
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    c.require(torch.isfinite(norm) and float(norm.cpu())>0,'Missing/nonfinite pilot mapper gradient')
                    optimizer.step()
                    c.require(all(bool(torch.isfinite(p).all()) for p in params),'Nonfinite post-step pilot parameters')
                    torch.mps.synchronize();seconds=time.perf_counter()-begun
                    c.require(torch.isfinite(loss),'Nonfinite pilot loss')
                    records.append({'method':name,'seconds':seconds,'loss':float(loss.detach().cpu()),'ce':float(ce.detach().cpu()),
                                    'kl':float(kl.detach().cpu()),'gradient_norm':float(norm.cpu()),
                                    'parameters':sum(p.numel() for p in mapper.parameters()),'trainable_parameters':sum(p.numel() for p in params),
                                    'throwaway_steps':1,'weights_selected_or_reused':False})
                    event('gradient_passed',**records[-1]);del loss,ce,kl,cache,probs,optimizer,params,mapper
                    if not raw:del base
                    torch.mps.empty_cache()
                result={'status':'gradient_resource_gate_complete','records':records,'training_updates':0,'discarded_mechanical_updates':3}
            after=[c.original.state_hash(model,torch) for model in models_loaded]
            c.require(before==after,'Frozen model state changed')
            for name,value in modelcfg['model_files'].items():c.require(c.sha(c.path(name))==value,'Physical model file changed')
            result.update(models_unchanged=True,model_parameter_buffer_hashes=after,native_gate_passed=True)
        for name,value in cfg['code_pins'].items():c.require(c.sha(c.path(name))==value,'Pilot code changed during run')
        c.require(c.sha(c.path(a.config))==digest,'Pilot config changed during run')
        result.update(config_sha256=digest,elapsed_seconds=time.monotonic()-limits.started,sealed_test_opened=False)
        limits.check();c.write(attempt/'summary.json',result);event('complete',**result)
    except BaseException as error:
        failure={'status':'failed','exception':repr(error),'elapsed_seconds':time.monotonic()-limits.started,'no_selected_checkpoint':True}
        if before is not None:
            try:failure['models_unchanged']=before==[c.original.state_hash(model,torch) for model in models_loaded]
            except BaseException as e:failure['verification_error']=repr(e)
        c.write(attempt/'FAILED.json',failure);event('failed',**failure);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0);lock.close()

if __name__=='__main__':main()
