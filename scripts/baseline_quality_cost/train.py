"""Bounded paired-data QA phases; checkpoint selection happens outside training."""
from pathlib import Path
import sys,time,random,gc
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.observed_job import Job
from baseline_quality_cost.artifacts import load_mapper,save_mapper
from baseline_quality_cost.locations import internal_load

def accepted_initial(job,initial,family,phase,seed):
    cfg=job.cfg;summary=c.load(cfg['initializer_summary']['path']);receipt=c.load(cfg['initializer_receipt']['path'])
    c.require(summary['status']=='complete' and receipt['status']=='complete' and receipt['exit_code']==0,
              'Initializer parent/child not terminally accepted')
    c.require(receipt['summary_sha256']==cfg['initializer_summary']['sha256'] and
              receipt['config_sha256']==summary['config_sha256']==initial['producer_config_sha256'],
              'Initializer production provenance mismatch')
    if phase=='warmup':
        expected={'kv_lingo':'kv_lingo','dense_qa':'dense_qa','cachelink':'cfm8'}[family]
        c.require(summary['methods'][expected]==cfg['initial'] and initial['step']==0,'Wrong fitted family initializer')
    else:
        c.require(summary['family']==family and summary['seed']==seed and summary['phase']=='warmup' and
                  summary['selected_training_updates']==240 and cfg['initial'] in summary['checkpoints'],
                  'Main phase warmup family/seed/phase mismatch')
        c.require(initial['step']==240 and initial['extra']['family']==family and initial['extra']['seed']==seed and
                  initial['extra']['phase']=='warmup','Wrong warmup weight lineage')
    if family=='cachelink':
        gate=c.load(cfg['long_gate_summary']['path']);parent=c.load(cfg['long_gate_receipt']['path'])
        c.require(gate['status']=='complete' and gate['models_unchanged'] and not gate['weights_selected_or_reused'] and
                  parent['status']=='complete' and parent['exit_code']==0 and
                  parent['summary_sha256']==cfg['long_gate_summary']['sha256'],'CacheLink maximum-context gate not accepted')

def frozen_recipe(job):
    c.require(not c.path(c.C/'control/FINAL-TEST-RELEASE.json').exists(),'Training is forbidden after final-test release')
    cfg=job.cfg;catalog=c.load(cfg['training_catalog']['path'])['entries']
    if cfg['family']=='cachelink':
        maintenance=cfg.get('training_memory_maintenance')
        c.require(maintenance==c.ref(c.C/'control/TRAINING-MEMORY-MAINTENANCE.json'),'CacheLink requires its reviewed boundary-memory policy')
        record=c.load(maintenance['path'])
        c.require(record['status']=='prospective_mechanical_training_maintenance' and
            record['new_training_source']==c.ref('scripts/baseline_quality_cost/train.py'),'Training memory-maintenance source changed')
    matches=[r for r in catalog if r['checkpoint_name']==cfg['checkpoint_name']]
    c.require(len(matches)==1,'Unregistered gradient trajectory')
    recipe=matches[0]
    c.require(all(recipe[k]==cfg[k] for k in ('family','seed','phase','learning_rate')),'Training recipe differs from frozen catalog')
    if cfg['seed']==62002911:c.require(cfg['phase_steps']==recipe['phase_steps'],'Firstseed horizon differs from frozen screen')
    else:
        frozen=c.load(cfg['family_selection']['path'])
        c.require(frozen['family']==cfg['family'] and frozen['status']=='frozen_before_replication' and
                  cfg['seed'] in frozen['replica_seeds'],'Replica lacks its frozen family winner')
        if cfg['phase']=='warmup':c.require(frozen['cumulative_step']>=240 and cfg['phase_steps']==240,'Replica warmup exceeds frozen horizon')
        else:c.require(cfg['learning_rate']==frozen['learning_rate'] and cfg['phase_steps']==frozen['cumulative_step']-240,
                       'Replica changed frozen winning LR/horizon')
    prior_updates=0;main_trajectories=set()
    for path in c.path(c.C/'jobs').glob('*/*/config.json'):
        prior=internal_load(path)
        if prior.get('entrypoint')!='scripts/baseline_quality_cost/train.py':continue
        if prior['phase']=='main':main_trajectories.add(prior['checkpoint_name'])
        if path.parent==job.attempt:continue
        observed=0;events=path.parent/'events.jsonl'
        if events.exists():
            for line in events.read_text().splitlines():
                row=__import__('json').loads(line)
                if row['stage']=='optimizer_step':observed=max(observed,row['phase_step'])
        boundary=path.parent/'interruption-boundary.json';summary=path.parent/'summary.json'
        if summary.exists():observed=max(observed,internal_load(summary).get('selected_training_updates',0))
        elif boundary.exists():
            stopped=internal_load(boundary);observed=max(observed,stopped['completed_steps'])+(0 if stopped['at_optimizer_boundary'] else 1)
        else:
            # An abruptly killed child may have updated just before its next
            # event. Reserve one uncertain in-flight update conservatively.
            observed+=1
        prior_updates+=observed
    c.require(len(main_trajectories)<=12 and prior_updates+cfg['phase_steps']<=11520,'Global gradient budget exceeded')
    return prior_updates

def main():
    with Job() as job:
        cfg=job.cfg;family,phase,seed=cfg['family'],cfg['phase'],cfg['seed']
        c.require(family in ('kv_lingo','dense_qa','cachelink') and phase in ('warmup','main'),'Unknown phase/family')
        prior_updates=frozen_recipe(job);initial=c.load(cfg['initial']['path']);accepted_initial(job,initial,family,phase,seed)
        a,b,tokenizer=job.load_models();import torch
        from baseline_quality_cost.learning import TensorLRU,prepare,phase_lr,enable_mapper,step
        from baseline_quality_cost.training_adapters import CheckpointedCacheLinkQA
        random.seed(seed);torch.manual_seed(seed);torch.mps.manual_seed(seed)
        mapper=load_mapper(job,cfg['initial'],torch,training_checkpointing=True)
        base_reference=initial['base']
        if family=='cachelink' and phase=='warmup':
            # The common fitted CFM8 initializer is shared; residual heads start zero.
            c.require(initial['kind']=='affine','CacheLink warmup requires its frozen fitted CFM8 base')
            base_reference=cfg['initial']
            with torch.device('mps'):mapper=CheckpointedCacheLinkQA(mapper,256,512)
        c.require((family=='kv_lingo')==(getattr(mapper,'representation',None)=='raw'),'Wrong source representation')
        params=enable_mapper(mapper,family);optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=0,foreach=False)
        schedules=c.load(cfg['schedules']['path'])['seeds'][str(seed)]
        ids=schedules[phase];c.require(len(ids)==(240 if phase=='warmup' else 720),'Wrong phase exposure count')
        horizon=cfg['phase_steps'];c.require(horizon in ((240,) if phase=='warmup' else (360,720)),'Invalid frozen phase horizon')
        index={r['example_id']:r for r in job.data['train']}
        source_lru,teacher_lru=TensorLRU(),TensorLRU();checkpoints=[];cumulative=0 if phase=='warmup' else 240
        c.require(phase=='warmup' or initial['step']==240,'Main phase must start exactly at warmup240')
        spec=mapper.spec if family!='cachelink' else {'stem_width':256,'fusion_width':512}
        kind='headwise' if family=='kv_lingo' else ('cachelink' if family=='cachelink' else 'affine')
        name=cfg['checkpoint_name']
        if phase=='warmup':
            checkpoints.append(save_mapper(job,name,mapper,kind,spec,torch,0,base_reference,
                {'family':family,'seed':seed,'phase':phase,'selected_updates':0}))
        completed=0;at_boundary=True;exposure=0;phase_started=time.monotonic();accounting={}
        try:
            for number,example_id in enumerate(ids[:horizon],1):
                job.check();row=index[example_id];started=time.perf_counter()
                native_teacher=family=='kv_lingo' or phase=='main'
                meter={};cache,probs=prepare(a,b,row,family=='kv_lingo',native_teacher,source_lru,teacher_lru,meter)
                for key,value in meter.items():accounting[key]=accounting.get(key,0)+value
                lr=phase_lr(cfg['learning_rate'],number,len(ids),family=='kv_lingo')
                for group in optimizer.param_groups:group['lr']=lr
                at_boundary=False
                values=step(mapper,a,b,row,cache,probs,optimizer,params,family=='kv_lingo',.1 if phase=='main' else 0.)
                completed=number;at_boundary=True;exposure+=len(row['gold_ids']);del cache,probs
                memory={}
                if family=='cachelink':
                    maintenance_started=time.perf_counter();torch.mps.synchronize()
                    memory.update(mps_current_before_maintenance_bytes=torch.mps.current_allocated_memory(),
                        mps_driver_before_maintenance_bytes=torch.mps.driver_allocated_memory())
                    memory['python_unreachable_objects_collected']=gc.collect();torch.mps.empty_cache()
                    memory.update(mps_current_after_maintenance_bytes=torch.mps.current_allocated_memory(),
                        mps_driver_after_maintenance_bytes=torch.mps.driver_allocated_memory(),
                        cache_maintenance_seconds=time.perf_counter()-maintenance_started,
                        memory_scope='Current/driver stage snapshots; driver includes pools and MPSGraph allocations; not an allocator peak')
                job.event('optimizer_step',phase=phase,phase_step=number,cumulative_step=cumulative+number,
                    example_id=example_id,document_id=row['document_id'],learning_rate=lr,seconds=time.perf_counter()-started,**meter,**values,**memory)
                if number in ((240,) if phase=='warmup' else (360,720)):
                    actual=cumulative+number
                    reference=save_mapper(job,name,mapper,kind,spec,torch,actual,base_reference,
                        {'family':family,'seed':seed,'phase':phase,'scored_positions_this_phase':exposure,
                         'warmup':None if phase=='warmup' else cfg['initial']})
                    checkpoints.append(reference)
                    if phase=='main':
                        artifact=job.store.save(f'optimizer/{name}/step-{actual:06d}.pt',
                            {'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state(),
                             'phase_step':number,'cumulative_step':actual,'seed':seed,'checkpoint':reference,
                             'schedule_sha256':cfg['schedules']['sha256'],'producer_config_sha256':job.digest},torch)
                        job.store.verify(artifact,deep=True)
                        c.write(job.attempt/f'optimizer-{actual:06d}.json',artifact)
                    c.write(job.attempt/'checkpoint-records.json',{'checkpoints':checkpoints})
                    job.event('checkpoint_saved',cumulative_step=actual,descriptor=reference)
        except BaseException as error:
            # Do not serialize uncertain in-flight updates as resumable states.
            c.write(job.attempt/'interruption-boundary.json',{'completed_steps':completed,'at_optimizer_boundary':at_boundary,
                     'last_valid_checkpoints':checkpoints,'exception':repr(error),'resume_requires_new_pinned_attempt':True})
            if at_boundary and completed:
                artifact=job.store.save(f'interrupted/{name}/{cfg["attempt"]}.pt',
                    {'mapper':mapper.state_dict(),'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),
                     'mps_rng':torch.mps.get_rng_state(),'phase_step':completed,'seed':seed,'producer_config_sha256':job.digest},torch)
                c.write(job.attempt/'interrupted-state.json',artifact)
            raise
        torch.mps.synchronize();job.finish(family=family,phase=phase,seed=seed,checkpoints=checkpoints,
            selected_training_updates=completed,scored_positions=exposure,optimizer_reset_at_phase_boundary=True,
            training_seconds=time.monotonic()-phase_started,initial=cfg['initial'],selection_performed=False,
            work_accounting=accounting,optimizer_schedule_horizon=len(ids),executed_phase_horizon=horizon,
            training_memory_maintenance=cfg.get('training_memory_maintenance'),
            prior_campaign_conservative_optimizer_update_charge=prior_updates)

if __name__=='__main__':main()
