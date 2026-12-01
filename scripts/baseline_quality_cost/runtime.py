"""Bounded study job ownership, source/config integrity and frozen-model proof."""
import argparse
from datetime import datetime,timezone
import fcntl,hashlib,json,os,shutil,signal,time
from baseline_quality_cost import common as c
from baseline_quality_cost.storage import ArtifactStore

class Job:
    def __init__(self):
        p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--execute',action='store_true');p.add_argument('--approval-sha256')
        a=p.parse_args();self.config_path=c.path(a.config);blob=self.config_path.read_bytes()
        self.digest=hashlib.sha256(blob).hexdigest();self.cfg=json.loads(blob)
        expected={'model_config':str(c.MODEL_CONFIG),'guard':str(c.D/'data/TRAINER-GUARD.json'),
                  'train':str(c.D/'data/train.jsonl'),'dev':str(c.D/'data/dev.jsonl')}
        c.require(all(self.cfg['input_pins'][key]['path']==name for key,name in expected.items()),'Unexpected guarded input identity')
        self.verify_files() # Pins are checked before reading the guard or any manifest payload.
        self.data,self.guard,self.modelcfg=c.inputs();self.models=[];self.before=None;self.torch=None
        self.resources=c.load(self.cfg['resources']['path']);c.require(c.sha(c.path(self.cfg['resources']['path']))==self.cfg['resources']['sha256'],'Resource manifest changed')
        self.store=ArtifactStore(self.resources['external_artifacts'])
        self.verify_files()
        if not a.execute:print(json.dumps({'status':'validated_unrun','job':self.cfg['job'],'config_sha256':self.digest}));raise SystemExit(0)
        c.require(a.approval_sha256==self.digest,'Reviewed exact job configuration digest required')
        self.lock=c.path('results/handoff/.compute.lock').open('a');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.attempt=c.path(c.C/'jobs'/self.cfg['job']/self.cfg['attempt']);self.attempt.mkdir(parents=True,exist_ok=False)
        shutil.copy2(self.config_path,self.attempt/'config.json')
        for name in self.cfg['code_pins']:
            target=self.attempt/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(c.path(name),target)
        remaining=datetime.fromisoformat(self.resources['deadline_utc']).timestamp()-time.time()-30
        seconds=min(self.cfg['wall_seconds'],remaining);c.require(seconds>0,'Campaign deadline exhausted')
        self.limits=c.Limits(seconds,self.resources['internal_campaign_cap_bytes'])
        self.started=time.monotonic();self.done=False
    def verify_files(self):
        c.require(c.sha(self.config_path)==self.digest,'Job config changed')
        for name,value in self.cfg['code_pins'].items():c.require(c.sha(c.path(name))==value,'Job source changed: '+name)
        def refs(value):
            if isinstance(value,dict):
                if set(value)=={'path','sha256'}:
                    c.require(c.sha(c.path(value['path']))==value['sha256'],'Pinned job reference changed: '+value['path'])
                else:
                    for item in value.values():refs(item)
            elif isinstance(value,list):
                for item in value:refs(item)
        refs(self.cfg)
    def event(self,stage,**values):
        rec={'utc':c.utc(),'stage':stage,'pid':os.getpid(),'job':self.cfg['job'],**values}
        with (self.attempt/'events.jsonl').open('a') as f:f.write(json.dumps(rec,allow_nan=False)+'\n')
        c.write(self.attempt/'status.json',rec);print(json.dumps(rec,allow_nan=False),flush=True)
    def check(self):self.limits.check();self.store.check()
    def __enter__(self):
        def interrupted(sig,frame):raise InterruptedError('Job signal '+str(sig))
        self.handlers={s:signal.signal(s,interrupted) for s in (signal.SIGINT,signal.SIGTERM,signal.SIGALRM)}
        signal.setitimer(signal.ITIMER_REAL,self.limits.seconds);self.check();self.event('started',config_sha256=self.digest)
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false';return self
    def load_models(self):
        import sys
        sys.path.insert(0,str(c.ROOT/'src'))
        import torch,legacy_bounded_loader as loader
        from cis6200_llm_research.handoff import models as h
        import run_legacy_same135_v2 as legacy
        self.torch=torch;torch.set_num_threads(4);legacy.validate_config(self.modelcfg)
        self.event('loading_models')
        self.models=[loader.load_frozen_model(c.path(self.modelcfg['model_directories'][role]),h,torch) for role in ('source','target')]
        self.before=c.original.verify_initial_model_hashes(self.modelcfg,self.models,torch)
        self.tokenizer=h.AutoTokenizer.from_pretrained(c.path(self.modelcfg['model_directories']['target']),local_files_only=True,trust_remote_code=False)
        with torch.inference_mode():
            gate=legacy.native_gate(self.modelcfg,self.data['dev'],c.load(self.modelcfg['native_b_generation']['path']),self.models[1],self.tokenizer,h,self.limits)
        c.write(self.attempt/'native-parity.json',gate);self.event('native_gate_passed',cases=len(gate['cases']))
        return (*self.models,self.tokenizer)
    def proof(self):
        self.verify_files();out={'code_config_unchanged':True,'input_pins_unchanged':True,
                                'input_pins':self.cfg['input_pins'],'sealed_test_opened':False}
        if self.models:
            after=[c.original.state_hash(x,self.torch) for x in self.models]
            c.require(after==self.before,'Frozen model parameters/buffers changed')
            for name,value in self.modelcfg['model_files'].items():c.require(c.sha(c.path(name))==value,'Physical model file changed: '+name)
            out.update(models_unchanged=True,model_parameter_buffer_hashes=after,physical_model_files_unchanged=True)
        return out
    def finish(self,**result):
        proof=self.proof();self.check();result.update(status='complete',job=self.cfg['job'],config_sha256=self.digest,
              elapsed_seconds=time.monotonic()-self.started,**proof)
        c.write(self.attempt/'summary.json',result);self.done=True;self.event('complete',**result);return result
    def __exit__(self,typ,error,tb):
        try:
            if error is not None:
                failure={'status':'failed','exception':repr(error),'elapsed_seconds':time.monotonic()-self.started}
                try:failure['frozen_verification']=self.proof()
                except BaseException as check:failure['verification_error']=repr(check)
                c.write(self.attempt/'FAILED.json',failure)
                if (self.attempt/'summary.json').exists():(self.attempt/'summary.json').rename(self.attempt/'UNACCEPTED-summary.json')
                self.event('failed',**failure)
            else:c.require(self.done,'Job exited without complete acceptance')
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            for sig,handler in self.handlers.items():signal.signal(sig,handler)
            self.lock.close()

