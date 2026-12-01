"""Adapter budgets from meta tensors; native serialized shapes from headers only."""
from pathlib import Path
import argparse,json,math,os,struct,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    c.require(not c.path(args.out).exists(),'Parameter budget record is immutable')
    os.environ['HF_HUB_OFFLINE']='1';sys.path.insert(0,str(c.ROOT/'src'))
    import torch
    from transformers import AutoConfig
    from cis6200_llm_research.handoff import baselines
    from baseline_quality_cost.mechanisms import HeadwiseKV,CacheLinkQA
    from run_no_distillation_comparison import make_module
    cfg=c.load(c.MODEL_CONFIG)
    modelcfg={role:AutoConfig.from_pretrained(c.path(path),local_files_only=True,trust_remote_code=False)
        for role,path in cfg['model_directories'].items()}
    sources={
        'headwise_KL':c.C/'checkpoints/initial-kv_lingo/step-000000.json',
        'dense_QA':c.C/'checkpoints/initial-dense_qa/step-000000.json',
        'CFM2':c.C/'checkpoints/initial-cfm2/step-000000.json',
        'CFM8':c.C/'checkpoints/initial-cfm8/step-000000.json',
        'CacheBridge2':c.C/'checkpoints/cachebridge2/step-000000.json',
        'CacheBridge8':c.C/'checkpoints/cachebridge8/step-000000.json',
        'CacheLink_QA':c.C/'checkpoints/cachelink-s62002911-warm/step-000240.json'}
    # Resolve initializer names from accepted production summaries instead of guessing paths.
    init=c.load(c.C/'jobs/initialize/v1/summary.json')['methods']
    sources['headwise_KL']=Path(init['kv_lingo']['path']);sources['dense_QA']=Path(init['dense_qa']['path'])
    def meta(reference):
        desc=c.load(reference['path']);kind=desc['kind'];spec=desc['spec']
        with torch.device('meta'):
            if kind=='headwise':module=HeadwiseKV(spec['layers'],spec['heads'],spec['dim'])
            elif kind=='affine':module=baselines.AffineMap(**spec)
            elif kind=='cachelink':module=CacheLinkQA(meta(desc['base']),spec['stem_width'],spec['fusion_width'])
            else:raise ValueError(kind)
        return module
    rows=[]
    for name,path in sources.items():
        ref=c.ref(path);module=meta(ref);base=module.base if isinstance(module,CacheLinkQA) else None
        count=sum(x.numel() for x in module.parameters());base_count=0 if base is None else sum(x.numel() for x in base.parameters())
        rows.append({'method':name,'checkpoint_descriptor':ref,'parameter_elements':count,'frozen_fitted_base_parameter_elements':base_count,
            'non_base_interface_parameter_elements':count-base_count,'parameter_storage_bytes':sum(x.numel()*x.element_size() for x in module.parameters()),
            'registered_buffer_bytes':sum(x.numel()*x.element_size() for x in module.buffers()),'constructed_device':'meta','actual_weight_payload_read':False})
        del module,base
    with torch.device('meta'):lazy=make_module('routed_lazy_mse',modelcfg['source'],modelcfg['target'])
    rows.append({'method':'fixed_lazy_architecture','parameter_elements':sum(x.numel() for x in lazy.parameters()),
        'parameter_storage_bytes':sum(x.numel()*x.element_size() for x in lazy.parameters()),
        'registered_buffer_bytes':sum(x.numel()*x.element_size() for x in lazy.buffers()),'constructed_device':'meta','actual_weight_payload_read':False})
    native=[]
    for role,directory in cfg['model_directories'].items():
        count=0;files=[]
        for path in sorted(c.path(directory).glob('*.safetensors')):
            with path.open('rb') as stream:
                size=struct.unpack('<Q',stream.read(8))[0];c.require(size<16*1024**2,'Oversized safetensors header')
                header=json.loads(stream.read(size))
            count+=sum(math.prod(t['shape']) for key,t in header.items() if key!='__metadata__')
            files.append(str(path.relative_to(c.ROOT)))
        native.append({'role':role,'serialized_tensor_elements':count,'files':files,
            'scope':'Safetensors shape headers only; every serialized tensor slot counted, including separately stored embedding/lm_head copies; not unique runtime parameter storage; runtime buffers separate'})
    value={'status':'metadata_parameter_budgets','adapters':rows,'native_serialized_weights':native,'model_config':c.ref(c.MODEL_CONFIG),
        'code':c.ref('scripts/baseline_quality_cost/parameter_budgets.py'),'language_models_loaded':False,'model_forwards':0,'MPS_operations':0,
        'interpretation':'Closed-form coefficients count as fitted parameters, not SGD updates. CacheLink base frozen during SGD; buffers and full process memory remain separate.'}
    c.write(c.path(args.out),value);print(json.dumps({'adapters':[{k:r.get(k) for k in ('method','parameter_elements','frozen_fitted_base_parameter_elements','parameter_storage_bytes')} for r in rows],'native':native}))

if __name__=='__main__':main()

