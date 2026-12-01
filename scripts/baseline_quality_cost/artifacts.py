"""Immutable mapper descriptors and verified sampled-feature inputs."""
import hashlib,json
from baseline_quality_cost import common as c

def feature_inputs(job):
    spec=job.cfg['features'];summary=c.load(spec['path'])
    c.require(summary['status']=='complete' and summary['models_unchanged'] and summary['input_pins_unchanged'],
              'Features lack completed frozen-model/input proof')
    c.require(summary['model_parameter_buffer_hashes']==list(c.original.FROZEN_MODEL_STATE_HASHES),'Wrong feature model states')
    receipt=c.load(c.C/'control/jobs/features--v1.json')
    c.require(receipt['status']=='complete' and receipt['exit_code']==0 and receipt['summary_sha256']==spec['sha256'],
              'Features lack terminal parent acceptance')
    rows={r['document_id']:r for r in job.data['train']};records=summary['records']
    c.require(len(records)==len(rows)==256 and {r['document_id'] for r in records}==set(rows),'Wrong feature document population')
    for record in records:
        ids=rows[record['document_id']]['prefix_ids'];expected=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        c.require(record['prefix_ids_sha256']==expected,'Feature document-token identity changed')
        job.store.verify(record['artifact'])
    return records

def read_features(job,record,torch):
    value=job.store.load(record['artifact'],torch)
    c.require(value['schema']==1 and value['document_id']==record['document_id'] and value['positions']==record['positions'],
              'Feature payload case/position identity mismatch')
    n=len(record['positions'])
    for role in ('source','target'):
        c.require(set(value[role])=={'raw_k','key','value'},'Unexpected feature fields')
        c.require(all(t.shape==(28,8,n,128) and t.dtype==torch.float32 for t in value[role].values()),'Wrong feature tensor layout/dtype')
    return value

def save_mapper(job,name,module,kind,spec,torch,step=0,base=None,extra=None):
    c.require(all(bool(torch.isfinite(p).all()) for p in module.parameters()),'Nonfinite mapper state')
    state={k:v.detach() for k,v in module.state_dict().items() if not(base is not None and k.startswith('base.'))}
    payload={'schema':1,'kind':kind,'spec':spec,'state_dict':state,'step':step,'name':name}
    if base is not None:payload['base']=base
    artifact=job.store.save(f'checkpoints/{name}/step-{step:06d}.pt',payload,torch)
    # Verify bytes on first read; CPU/MPS tensor identity is separately hashed.
    job.store.verify(artifact,deep=True)
    descriptor={'schema':1,'kind':kind,'spec':spec,'name':name,'step':step,'weights':artifact,
                'mapper_parameter_buffer_sha256':c.original.state_hash(module,torch),'base':base,
                'producer_config_sha256':job.digest,'extra':extra or {}}
    destination=c.C/'checkpoints'/name/f'step-{step:06d}.json'
    c.require(not c.path(destination).exists(),'Immutable mapper descriptor exists')
    c.write(c.path(destination),descriptor)
    return c.ref(destination)

def load_mapper(job,reference,torch,device='mps',training_checkpointing=False):
    c.require(c.sha(c.path(reference['path']))==reference['sha256'],'Mapper descriptor changed')
    desc=c.load(reference['path']);payload=job.store.load(desc['weights'],torch,deep=True)
    c.require(payload['schema']==1 and all(payload[k]==desc[k] for k in ('kind','spec','step','name')),'Checkpoint descriptor/payload mismatch')
    import legacy_bounded_loader as loader
    from cis6200_llm_research.handoff import baselines
    from baseline_quality_cost import mechanisms as m
    if desc['kind']=='headwise':
        spec=desc['spec']
        with torch.device('meta'):module=m.HeadwiseKV(spec['layers'],spec['heads'],spec['dim'])
        module.load_state_dict(payload['state_dict'],strict=True,assign=True)
    elif desc['kind']=='affine':
        with torch.device('meta'):module=baselines.AffineMap(**desc['spec'])
        module.load_state_dict(payload['state_dict'],strict=True,assign=True)
    elif desc['kind']=='cachelink':
        base=load_mapper(job,desc['base'],torch,device='cpu')
        if training_checkpointing:
            from baseline_quality_cost.training_adapters import CheckpointedCacheLinkQA
            cls=CheckpointedCacheLinkQA
        else:cls=m.CacheLinkQA
        with torch.device('meta'):module=cls(base,desc['spec']['stem_width'],desc['spec']['fusion_width'])
        loaded=module.load_state_dict(payload['state_dict'],strict=False,assign=True)
        c.require(not loaded.unexpected_keys and set(loaded.missing_keys)=={'base.'+k for k in base.state_dict()},'Incomplete CacheLink residual state')
    else:raise ValueError('Unknown mapper kind')
    del payload
    module.eval().requires_grad_(False)
    c.require(c.original.state_hash(module,torch)==desc['mapper_parameter_buffer_sha256'],'Logical mapper state does not match descriptor')
    if device!='cpu':loader.move_registered_tensors(module,torch,device)
    return module

