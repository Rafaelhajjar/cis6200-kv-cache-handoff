"""Frozen serving participants constructed solely from accepted dev generations."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_ref,internal_load
from baseline_quality_cost.quality_proof import accepted_generation
from baseline_quality_cost.provenance import accepted_mapper
FAMILIES=('kv_lingo','dense_qa','cachelink')
SEEDS=(62002911,62003012,62003013)

def find_generation(trial,step):
    matches=[]
    for path in c.path(c.C/'jobs').glob('generate-*/*/generation.json'):
        value=internal_load(path)
        if value['trial_id']==trial and value['step']==step:
            cfg=internal_load(path.parent/'config.json')
            parent=c.C/'control/jobs'/f'{cfg["job"]}--{cfg["attempt"]}.json'
            if not c.path(parent).exists() or c.load(parent)['status']!='complete':continue
            reference=internal_ref(path);accepted_generation(reference);matches.append(reference)
    c.require(len(matches)==1,'Accepted generation missing/ambiguous: '+trial+'@'+str(step))
    accepted_generation(matches[0]);return matches[0]

def member(reference):
    generation,proof=accepted_generation(reference)
    key=generation['trial_id']+'@'+str(generation['step'])
    method=generation['method']
    mode='lazy' if method in ('lazy_kd','lazy_gold') else method if method in ('native_A','native_B') else 'mapper'
    spec={'id':key,'mode':mode,'method':method,'trial_id':generation['trial_id'],'step':generation['step'],
        'checkpoint':generation['checkpoint'],'generation':reference}
    if mode=='mapper':
        file=c.path(reference['path']);cfg=internal_load(file.parent/'config.json')
        spec.update(producer_summary=cfg['producer_summary'],producer_receipt=cfg['producer_receipt'],
            generation_parent=proof['parent'])
        for key in ('producer_summary','producer_receipt'):
            ref=spec[key];c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Serving producer reference changed')
        descriptor=accepted_mapper(SimpleNamespace(cfg=spec),spec['checkpoint'])
        spec['seed']=descriptor.get('extra',{}).get('seed')
    return spec

def selected_generation(selection,seed):
    family=selection['family'];step=selection['cumulative_step']
    if seed==SEEDS[0] or step==0:
        reference=find_generation(selection['trial_id'],step)
    else:
        phase='warm' if step==240 else selection['selected_recipe']['recipe']
        reference=find_generation(f'{family}-s{seed}-{phase}',step)
    manifest,_=accepted_generation(reference);spec=member(reference)
    c.require(manifest['method']==family and manifest['step']==step and spec['seed']==seed,
              'Selected generation family/step/seed mismatch')
    if seed==SEEDS[0]:c.require(manifest['checkpoint']==selection['checkpoint'],'Selected checkpoint differs from frozen family winner')
    descriptor=c.load(spec['checkpoint']['path']);parent=c.load(spec['producer_receipt']['path'])
    cfg=c.load(c.C/'jobs'/parent['job']/parent['attempt']/'config.json')
    c.require(c.sha(c.path(c.C/'jobs'/parent['job']/parent['attempt']/'config.json'))==descriptor['producer_config_sha256'] and
        cfg['entrypoint']=='scripts/baseline_quality_cost/train.py' and cfg['family']==family and cfg['seed']==seed,
        'Selected checkpoint training producer mismatch')
    phase='warmup' if step<=240 else 'main'
    c.require(cfg['phase']==phase and descriptor['extra']['phase']==phase and
        cfg['phase_steps']==(240 if phase=='warmup' else 720 if seed==SEEDS[0] else step-240),
        'Selected checkpoint phase/horizon differs from frozen recipe')
    if step>0:c.require(cfg['learning_rate']==selection['learning_rate'],'Selected checkpoint learning rate mismatch')
    if seed!=SEEDS[0]:c.require(cfg['family_selection']==c.ref(c.C/'selections'/f'{family}.json'),'Replica uses another family freeze')
    return reference

def expected_participants(stage):
    from baseline_quality_cost.final_test_freeze import core
    c.require(c.load(c.C/'control/CORE-IDENTITY.json')==core(),'Participant inputs differ from frozen core identity')
    screen=c.ref(c.C/'selections/SCREEN-FREEZE.json')
    c.require(c.load(screen['path'])['status']=='firstseed_screen_frozen','Screen not frozen')
    selections={family:c.load(c.C/'selections'/f'{family}.json') for family in FAMILIES+('cfm','cachebridge')}
    screen_value=c.load(screen['path'])
    c.require(screen_value['families']==[c.ref(c.C/'selections'/f'{family}.json') for family in selections],
              'Family selection files differ from exact screen freeze')
    for family,value in selections.items():
        c.require(value['status']=='frozen_before_replication' and value['family']==family and value['analysis']==screen_value['analysis'],
                  'Family selection changed')
        manifest,_=accepted_generation(find_generation(value['trial_id'],value['cumulative_step']))
        c.require(manifest['checkpoint']==value['checkpoint'] and manifest['method']==family,'Frozen family checkpoint changed')
    refs=[];deterministic=[]
    if stage=='firstseed':
        refs += [selected_generation(selections[f],SEEDS[0]) for f in FAMILIES]
        refs += [find_generation(name,0) for name in ('cfm2','cfm8','cachebridge2','cachebridge8')]
        fixed=('lazy_kd','lazy_gold','native_A','native_B')
    elif stage=='replicas':
        for family in FAMILIES:
            for seed in SEEDS[1:]:
                if selections[family]['cumulative_step']==0:deterministic.append({'family':family,'seed':seed,'same_as_firstseed':True})
                else:refs.append(selected_generation(selections[family],seed))
        fixed=('lazy_kd','native_B')
    else:
        for family in FAMILIES:
            for seed in SEEDS:
                if seed!=SEEDS[0] and selections[family]['cumulative_step']==0:
                    deterministic.append({'family':family,'seed':seed,'same_as_firstseed':True})
                else:refs.append(selected_generation(selections[family],seed))
        refs += [find_generation(selections[f]['trial_id'],0) for f in ('cfm','cachebridge')]
        fixed=('lazy_kd','lazy_gold','native_A','native_B')
    originals=c.load(c.C/'control/FIXED-GENERATIONS.json')['generations']
    refs += [originals[key] for key in fixed]
    participants=[member(r) for r in refs]
    c.require(len({p['id'] for p in participants})==len(participants),'Duplicate participant')
    return participants,deterministic,screen,{f:c.ref(c.C/'selections'/f'{f}.json') for f in selections}

def build(stage,out):
    participants,deterministic,screen,selections=expected_participants(stage)
    value={'schema_version':1,'status':'participants_frozen','stage':stage,'created_at':c.utc(),
        'core_identity':c.ref(c.C/'control/CORE-IDENTITY.json'),
        'screen_freeze':screen,'family_selections':selections,
        'participants':participants,'deterministic_zero_update_replica_references':deterministic,
        'seed_policy':'All frozen selected seeds; no best-seed selection; deterministic initializers not independent trained replicas',
        'lazy_retrained':False,'sealed_test_opened':False}
    c.require(not c.path(out).exists(),'Participant manifest is immutable')
    c.write(c.path(out),value);return c.ref(out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['firstseed','replicas','final-test'],required=True)
    p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(build(a.stage,a.out)))
if __name__=='__main__':main()

