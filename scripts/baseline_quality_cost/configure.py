"""Create one immutable, exact-upstream job configuration; never launches work."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_load

def accepted(job,attempt='v1'):
    summary=c.C/'jobs'/job/attempt/'summary.json';receipt=c.C/'control/jobs'/f'{job}--{attempt}.json'
    body,parent=c.load(summary),c.load(receipt)
    c.require(body['status']==parent['status']=='complete' and parent['exit_code']==0 and
        parent['summary_sha256']==c.sha(c.path(summary)) and parent['config_sha256']==body['config_sha256'] and
        not(c.path(summary).parent/'FAILED.json').exists(),'Upstream job lacks terminal acceptance: '+job)
    return body,c.ref(summary),c.ref(receipt)

def producer(reference):
    desc=c.load(reference['path']);matches=[]
    for path in c.path(c.C/'jobs').glob('*/*/config.json'):
        if c.sha(path)==desc['producer_config_sha256']:matches.append(internal_load(path))
    c.require(len(matches)==1,'Mapper producer config is missing/ambiguous');cfg=matches[0]
    body,summary,receipt=accepted(cfg['job'],cfg['attempt'])
    c.require(reference in list(body.get('methods',{}).values())+body.get('checkpoints',[]),'Mapper absent from producer outputs')
    return desc,summary,receipt

def base():
    cfg=c.load(c.C/'control/FEATURES-CONFIG.json')
    for key in ('max_body_positions','capture_chunk_size'):cfg.pop(key,None)
    cfg.update(resources=c.ref(c.C/'control/RESOURCES-V2.json'),methods=c.ref(c.P/'METHODS-V2.json'),
        qa_registration=c.ref(c.C/'control/QA-REGISTRATION.json'),training_catalog=c.ref(c.C/'control/TRAINING-CATALOG.json'))
    return cfg

def add_codes(cfg,names):
    for name in names:
        value=name if '/' in name else 'scripts/baseline_quality_cost/'+name
        cfg['code_pins'][value]=c.sha(c.path(value))

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['bridge','train','generate','cost','native-b-only'])
    p.add_argument('--name');p.add_argument('--checkpoint');p.add_argument('--participants');p.add_argument('--label',default='firstseed')
    p.add_argument('--cost-part',type=int,choices=[0,1],default=0)
    args=p.parse_args();cfg=base();cfg['attempt']='v1'
    extras=['artifacts.py','training_adapters.py','observed_job.py','locations.py']
    if args.action=='bridge':
        body,summary,receipt=accepted('fit-shared')
        cfg.update(job='bridge',entrypoint='scripts/baseline_quality_cost/bridge.py',wall_seconds=21600,
            fit_summary=summary,fit_receipt=receipt,layer_maps=body['layer_maps'])
        extras+=['bridge.py']
    elif args.action=='train':
        catalog=c.load(cfg['training_catalog']['path'])['entries'];matches=[r for r in catalog if r['checkpoint_name']==args.name]
        c.require(len(matches)==1,'Training name is not catalogued');recipe=matches[0]
        accepted('bridge') # Enforce the approved calibration-before-gradient order.
        cfg.update({k:recipe[k] for k in ('family','seed','phase','learning_rate','checkpoint_name','phase_steps')})
        cfg.update(job='train-'+recipe['checkpoint_name'],entrypoint='scripts/baseline_quality_cost/train.py',wall_seconds=7200)
        if recipe['seed']!=62002911:
            freeze=c.C/'selections'/f'{recipe["family"]}.json';selection=c.load(freeze)
            c.require(selection['status']=='frozen_before_replication','Replica selection not frozen')
            cfg['family_selection']=c.ref(freeze)
            if recipe['phase']=='main':
                c.require(selection['cumulative_step']>240 and recipe['learning_rate']==selection['learning_rate'],
                          'Replica main recipe/horizon was not selected')
                cfg['phase_steps']=selection['cumulative_step']-240
            else:c.require(selection['cumulative_step']>=240,'Zero-update winner requires no trained warmup replica')
        if recipe['phase']=='warmup':
            body,summary,receipt=accepted('fit-shared' if recipe['family']=='cachelink' else 'initialize')
            initial=body['methods']['cfm8' if recipe['family']=='cachelink' else recipe['family']]
        else:
            body,summary,receipt=accepted('train-'+recipe['warmup_name'])
            initial=next(ref for ref in body['checkpoints'] if c.load(ref['path'])['step']==240)
            if recipe.get('recipe')=='b' and recipe['seed']==62002911:
                for family in ('kv_lingo','dense_qa','cachelink'):accepted(f'train-{family}-s62002911-a')
        cfg.update(initial=initial,initializer_summary=summary,initializer_receipt=receipt)
        maintenance=c.C/'control/TRAINING-MEMORY-MAINTENANCE.json'
        if c.path(maintenance).exists():cfg['training_memory_maintenance']=c.ref(maintenance)
        if recipe['family']=='cachelink':
            _,summary,receipt=accepted('resource-long','v2');cfg.update(long_gate_summary=summary,long_gate_receipt=receipt)
        extras+=['train.py','learning.py']
    elif args.action=='generate':
        c.require(args.checkpoint,'Checkpoint descriptor required');reference=c.ref(args.checkpoint)
        desc,summary,receipt=producer(reference);name=desc['name']
        if name.startswith('initial-cfm'):trial=name.removeprefix('initial-');method='cfm'
        elif name.startswith('cachebridge'):trial=name;method='cachebridge'
        else:trial=name;method=desc['extra']['family']
        cfg.update(job=f'generate-{trial}-step{desc["step"]}',entrypoint='scripts/baseline_quality_cost/generate.py',wall_seconds=7200,
            checkpoint=reference,producer_summary=summary,producer_receipt=receipt,trial_id=trial,method=method,step=desc['step'])
        extras+=['generate.py','serving.py','provenance.py','test_serving.py','test_provenance.py']
    else:
        c.require(args.label and all(v.isalnum() or v=='-' for v in args.label),'Invalid cost job label')
        cfg.update(job=('native-b-only-' if args.action=='native-b-only' else 'cost-')+args.label,
            entrypoint='scripts/baseline_quality_cost/'+('native_b_only.py' if args.action=='native-b-only' else 'cost.py'),
            wall_seconds=7200 if args.action=='native-b-only' else 14400,cost_panel=c.ref(c.C/'control/COST-PANEL.json'),
            cost_protocol=c.ref(c.C/'control/COST-PROTOCOL-V3.json'))
        c.require(args.participants,'Frozen participant manifest required');cfg['participant_manifest']=c.ref(args.participants)
        participants=c.load(args.participants)['participants']
        if args.action=='native-b-only':cfg['participant']=next(row for row in participants if row['mode']=='native_B')
        else:
            cfg['participants']=participants
            cfg['block_indices']=(list(range(0,32))+list(range(64,96))) if args.cost_part==0 else (list(range(32,64))+list(range(96,128)))
        extras+=['cost.py','cost_work.py','native_b_only.py','serving.py','provenance.py','test_cost_work.py']
        # Pin the actual existing direct reader and all transitive lazy helper
        # code; no archived materialized surrogate may replace this path.
        original=c.load(c.D/'control/lazy-config.json')
        for name,digest in original['code_pins'].items():
            c.require(c.sha(c.path(name))==digest,'Existing direct-reader source drift: '+name);cfg['code_pins'][name]=digest
    add_codes(cfg,extras)
    destination=c.C/'control'/f'{cfg["job"]}--{cfg["attempt"]}.json'
    c.require(not c.path(destination).exists(),'Immutable job config exists');c.write(c.path(destination),cfg)
    print(json.dumps(c.ref(destination)))

if __name__=='__main__':main()
