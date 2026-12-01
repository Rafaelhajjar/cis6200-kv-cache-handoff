"""Require terminal producer acceptance for mapper weights before serving."""
from baseline_quality_cost import common as c

def accepted_mapper(job,reference):
    cfg=job.cfg;descriptor=c.load(reference['path'])
    summary=c.load(cfg['producer_summary']['path']);receipt=c.load(cfg['producer_receipt']['path'])
    c.require(summary['status']=='complete' and receipt['status']=='complete' and receipt['exit_code']==0,
              'Mapper producer is not terminally accepted')
    c.require(receipt['summary_sha256']==cfg['producer_summary']['sha256'] and
              receipt['config_sha256']==summary['config_sha256']==descriptor['producer_config_sha256'],
              'Mapper producer provenance mismatch')
    references=list(summary.get('methods',{}).values())+summary.get('checkpoints',[])
    c.require(reference in references,'Mapper is absent from accepted producer outputs')
    return descriptor

def registered_generation(job,descriptor):
    cfg=job.cfg;registration=c.load(cfg['qa_registration']['path']);catalog=c.load(cfg['training_catalog']['path'])['entries']
    points=[p for p in registration['eligible_checkpoints'] if p['trial_id']==cfg['trial_id'] and
            p['method']==cfg['method'] and p['step']==cfg['step']]
    c.require(len(points)==1 and descriptor['step']==cfg['step'],'Unregistered QA checkpoint identity')
    if cfg['method'] in ('kv_lingo','dense_qa','cachelink'):
        recipes=[r for r in catalog if r['checkpoint_name']==cfg['trial_id']]
        c.require(len(recipes)==1 and descriptor['name']==cfg['trial_id'],'QA trial label differs from saved checkpoint')
        recipe=recipes[0];extra=descriptor['extra']
        c.require(recipe['family']==cfg['method'] and all(extra[k]==recipe[k] for k in ('family','seed','phase')),
                  'QA checkpoint family/seed/phase differs from frozen recipe')
        c.require(cfg['step'] in ((0,240) if recipe['phase']=='warmup' else (600,960)),'QA phase/step mismatch')
    else:
        expected={'cfm2':('cfm','initial-cfm2'),'cfm8':('cfm','initial-cfm8'),
                  'cachebridge2':('cachebridge','cachebridge2'),'cachebridge8':('cachebridge','cachebridge8')}
        c.require(cfg['trial_id'] in expected and (cfg['method'],descriptor['name'])==expected[cfg['trial_id']] and cfg['step']==0,
                  'Calibration QA label differs from declared method/checkpoint')
