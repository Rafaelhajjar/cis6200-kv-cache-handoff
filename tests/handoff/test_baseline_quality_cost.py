import sys
from pathlib import Path
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
from baseline_quality_cost import mechanisms as m
from baseline_quality_cost.statistics import RidgeMoments,HeadLayerMoments
from cis6200_llm_research.handoff import baselines,models

def tiny():
    torch.manual_seed(19)
    cfg=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
                   num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=256)
    return Qwen3ForCausalLM(cfg).eval().requires_grad_(False)

@pytest.mark.parametrize('raw',[False,True])
def test_holdback_preserves_exact_input_once(raw):
    row={'prefix_ids':[1,2,3,4],'suffix_ids':[5,6]}
    prefix,suffix=m.boundary(row,raw)
    assert prefix+suffix==[1,2,3,4,5,6]
    assert prefix==([1,2,3] if raw else [1,2,3,4])

def test_capture_identity_target_normalization_and_rope():
    b=tiny();ids=[4,5,6,7,8,9]
    before={k:v.clone() for k,v in b.state_dict().items()}
    features=m.capture_prefix(b,ids,cpu=True,chunk_size=3)
    raw=m.as_raw(features);mapper=m.HeadwiseKV(2,2,8).eval()
    projected=mapper(raw,b,b)
    with torch.no_grad():native=models.prefill(b,ids)
    for expected,actual in zip(native,projected):
        for x,y in zip(expected,actual):torch.testing.assert_close(x,y,atol=3e-7,rtol=3e-6)
    assert all(torch.equal(before[k],v) for k,v in b.state_dict().items())
    assert all(not module._forward_hooks for module in b.modules())

def test_selected_capture_matches_full_and_restores_hooks_on_exception():
    b=tiny();ids=[4,5,6,7,8,9,10]
    all_features=m.capture_prefix(b,ids,chunk_size=3)
    selected=m.capture_prefix(b,ids,selected=[1,3,6],chunk_size=3)
    for full,part in zip(all_features,selected):
        for key in full:torch.testing.assert_close(part[key],full[key][:,:,[1,3,6],:])
    with pytest.raises(RuntimeError):
        with m.projection_capture(b):raise RuntimeError('fixture')
    assert all(not module._forward_hooks for module in b.modules())

def test_readonly_mount_prefix_not_mutated_and_logits_match_legacy_clone():
    b=tiny()
    with torch.no_grad():
        prefix=models.prefill(b,[4,5,6]);saved=tuple(tuple(t.clone() for t in pair) for pair in prefix)
        mounted=m.readonly_mount(prefix)
        for layer,pair in zip(mounted.layers,prefix):
            assert layer.keys.data_ptr()==pair[0].data_ptr()
            assert layer.values.data_ptr()==pair[1].data_ptr()
        expected=models.continue_logits(b,[8,9],prefix).logits
        actual=m.continue_tokens(b,[8,9],prefix).logits
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert all(torch.equal(t,s) for pair,other in zip(prefix,saved) for t,s in zip(pair,other))

@pytest.mark.parametrize('kl_only',[False,True])
def test_loss_alignment_gradient_and_frozen_receiver(kl_only):
    b=tiny();a=b;mapper=m.HeadwiseKV(2,2,8)
    row={'prefix_ids':[4,5,6,7],'suffix_ids':[8,9],'gold_ids':[10,11,12]}
    raw=m.as_raw(m.capture_prefix(a,row['prefix_ids'][:-1],chunk_size=2))
    with torch.no_grad():
        native=models.prefill(b,row['prefix_ids'])
        teacher=m.continue_tokens(b,row['suffix_ids']+row['gold_ids'][:-1],native,keep=3).logits.softmax(-1)
    # Perturb V: uniform K scaling would be mostly erased by target RMSNorm.
    with torch.no_grad():mapper.weights[1][0,0,0].add_(2.)
    loss,ce,kl=m.objective(mapper,a,b,row,raw,teacher,kl_only=kl_only)
    suffix=row['prefix_ids'][-1:]+row['suffix_ids']
    direct=m.continue_tokens(b,suffix+row['gold_ids'][:-1],mapper(raw,a,b),keep=3).logits
    manual_kl=(teacher*(teacher.log()-direct.log_softmax(-1))).sum(-1).mean()
    manual_ce=torch.nn.functional.cross_entropy(direct.reshape(-1,128),torch.tensor(row['gold_ids']))
    torch.testing.assert_close(ce,manual_ce);torch.testing.assert_close(kl,manual_kl,atol=2e-7,rtol=1e-3)
    torch.testing.assert_close(loss,manual_kl if kl_only else manual_ce+.1*manual_kl,atol=2e-7,rtol=1e-3)
    loss.backward()
    assert torch.isfinite(loss) and ce>0 and kl>1e-5
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in mapper.parameters())
    assert all(p.grad is None and not p.requires_grad for p in b.parameters())

@pytest.mark.parametrize('centered',[False,True])
def test_streamed_ridge_matches_direct_and_diagnostic_sse(centered):
    torch.manual_seed(2);x=torch.randn(2,31,5,dtype=torch.float64);y=torch.randn(2,31,3,dtype=torch.float64)
    moments=RidgeMoments(2,5,3,centered)
    for sl in [slice(0,7),slice(7,19),slice(19,None)]:moments.add(x[:,sl],y[:,sl])
    w,b,diag=moments.solve(.01)
    if centered:expected,eb=baselines.affine_fit(x,y,.01)
    else:
        expected=torch.linalg.solve(x.transpose(1,2)@x+.01*torch.eye(5,dtype=torch.float64),x.transpose(1,2)@y);eb=torch.zeros_like(b)
    torch.testing.assert_close(w,expected,atol=1e-12,rtol=1e-11);torch.testing.assert_close(b,eb,atol=1e-12,rtol=1e-11)
    actual=(x@w+b-y).square().sum((1,2))
    torch.testing.assert_close(torch.tensor(diag['sse'],dtype=torch.float64),actual,atol=1e-11,rtol=1e-11)

def test_bias_free_pseudoinverse_rank_deficiency():
    x=torch.randn(2,17,4,dtype=torch.float64);x[:,:,3]=x[:,:,0]+x[:,:,1];y=torch.randn(2,17,3,dtype=torch.float64)
    moments=RidgeMoments(2,4,3,False);moments.add(x,y);w,b,_=moments.solve(pseudoinverse=True)
    expected=torch.linalg.pinv(x,rtol=1e-4)@y
    torch.testing.assert_close(w,expected,atol=1e-10,rtol=1e-9);assert b.count_nonzero()==0

def test_streamed_layer_r2_matches_existing_paired_probe():
    torch.manual_seed(2);source=[torch.randn(2,23,4) for _ in range(3)]
    target=[source[j]*.7+torch.randn_like(source[j])*.2 for j in (1,2,0)]
    stats=HeadLayerMoments(3,2,4)
    for sl in (slice(0,11),slice(11,None)):stats.add([x[:,sl] for x in source],[y[:,sl] for y in target])
    _,diagnostic=baselines.select_layers([(s,s) for s in source],[(t,t) for t in target],1)
    expected=torch.tensor(diagnostic['component_r2'][0],dtype=torch.float64).permute(0,2,1)
    torch.testing.assert_close(stats.scores(),expected,atol=1e-10,rtol=1e-10)

def test_cachelink_shared_base_has_exact_legacy_function_and_grad_flags():
    base=baselines.AffineMap(2,8,[[0],[1]],'dense')
    for p in base.parameters():p.data.normal_()
    torch.manual_seed(4);expected=baselines.CacheLink(base,12,16)
    torch.manual_seed(4);actual=m.CacheLinkQA(base,12,16)
    assert actual.base is base
    assert all(not p.requires_grad for p in actual.base.parameters())
    for key,value in expected.state_dict().items():torch.testing.assert_close(value,actual.state_dict()[key],rtol=0,atol=0)

def test_external_artifact_store_hash_safe_load_and_namespace(tmp_path):
    import os,json
    from baseline_quality_cost.storage import ArtifactStore
    root=tmp_path/'owned';root.mkdir();(root/'OWNER.json').write_text(json.dumps({'token':'fixture','campaign':'fixture'}))
    store=ArtifactStore({'root':str(root),'mount':str(tmp_path),'mount_device':os.stat(tmp_path).st_dev,
                         'token':'fixture','campaign':'fixture','reserve_bytes':0})
    tensor=torch.randn(2,3);ref=store.save('features/x.pt',{'x':tensor},torch)
    torch.testing.assert_close(store.load(ref,torch,deep=True)['x'],tensor)
    with pytest.raises(ValueError):store.path('../elsewhere')
    with pytest.raises(ValueError):store.save('features/x.pt',{'x':tensor},torch)
    (root/'escape').symlink_to(tmp_path/'outside')
    with pytest.raises(ValueError):store.path('escape/data.pt')

def test_hash_writer_refuses_before_crossing_cap(tmp_path):
    from baseline_quality_cost.storage import HashWriter
    p=tmp_path/'partial'
    with p.open('wb') as f:
        w=HashWriter(f,10);assert w.write(b'12345678')==8
        with pytest.raises(ValueError):w.write(b'abc')
    assert p.read_bytes()==b'12345678'

def test_input_pins_checked_before_guarded_payload_reader(tmp_path,monkeypatch):
    import json,hashlib
    from baseline_quality_cost import common as c
    from baseline_quality_cost.runtime import Job
    monkeypatch.setattr(c,'ROOT',tmp_path)
    specs={'model_config':str(c.MODEL_CONFIG),'guard':str(c.D/'data/TRAINER-GUARD.json'),
           'train':str(c.D/'data/train.jsonl'),'dev':str(c.D/'data/dev.jsonl')}
    refs={}
    for key,name in specs.items():
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
        refs[key]={'path':name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    cfg=tmp_path/'job.json';cfg.write_text(json.dumps({'input_pins':refs,'code_pins':{}}))
    (tmp_path/specs['guard']).write_text('CHANGED')
    called=[]
    def forbidden():called.append(True);raise AssertionError('Payload reader called too early')
    monkeypatch.setattr(c,'inputs',forbidden);monkeypatch.setattr(sys,'argv',['job','--config','job.json'])
    with pytest.raises(ValueError,match='Pinned job reference changed'):Job()
    assert not called

@pytest.mark.parametrize('dense',[False,True])
def test_multilayer_feature_order_matches_existing_mapper(dense):
    from baseline_quality_cost.fit_multilayer import feature_matrix
    source=torch.randn(4,2,13,8);support=[3,1]
    expected=baselines.head_features([(x,x) for x in source],support,0,dense)
    torch.testing.assert_close(feature_matrix(source,support,dense),expected,rtol=0,atol=0)

def test_bridge_metric_uses_actual_fp32_fit_and_full_source_energy():
    from baseline_quality_cost.fit_multilayer import source_metric_and_energy
    x=torch.randn(2,17,3,dtype=torch.float64);y=torch.randn(2,17,4,dtype=torch.float64)
    mom=RidgeMoments(2,3,4);mom.add(x,y);w,b,_=mom.solve();w,b=w.float(),b.float()
    out=source_metric_and_energy(mom,w,b,torch);aug=torch.cat([x,torch.ones(2,17,1,dtype=torch.float64)],-1)
    expected=aug.transpose(1,2)@aug/17+1e-4*torch.eye(4,dtype=torch.float64)
    energy=(x@w.double()+b.double()-y).square().sum(-1).mean(-1)
    torch.testing.assert_close(out['metric'],expected,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(out['residual_energy'],energy,rtol=1e-11,atol=1e-11)

@pytest.mark.parametrize('kind',['headwise','affine','cachelink'])
def test_mapper_descriptor_safe_roundtrip_with_shared_base(tmp_path,monkeypatch,kind):
    import os,json
    from types import SimpleNamespace
    from baseline_quality_cost import common as c
    from baseline_quality_cost.storage import ArtifactStore
    from baseline_quality_cost.artifacts import save_mapper,load_mapper
    monkeypatch.setattr(c,'ROOT',tmp_path);mount=tmp_path/'volume';mount.mkdir();root=mount/'owned';root.mkdir()
    (root/'OWNER.json').write_text(json.dumps({'token':'fixture','campaign':'fixture'}))
    store=ArtifactStore({'root':str(root),'mount':str(mount),'mount_device':os.stat(mount).st_dev,
                         'token':'fixture','campaign':'fixture','reserve_bytes':0})
    job=SimpleNamespace(store=store,digest='fixture')
    base_ref=None
    if kind=='headwise':module=m.HeadwiseKV(2,2,8)
    else:
        base=baselines.AffineMap(2,8,[[0],[1]],'dense')
        for p in base.parameters():p.data.normal_()
        if kind=='cachelink':
            base_ref=save_mapper(job,'base',base,'affine',base.spec,torch)
            module=m.CacheLinkQA(base,12,16)
        else:module=base
    ref=save_mapper(job,'candidate',module,kind,module.spec,torch,base=base_ref)
    restored=load_mapper(job,ref,torch,device='cpu')
    assert all(not p.requires_grad for p in restored.parameters())
    for key,value in module.state_dict().items():torch.testing.assert_close(restored.state_dict()[key],value,rtol=0,atol=0)

def test_streamed_bridge_matches_native_layer_ordered_calibration():
    import copy
    from types import SimpleNamespace
    from baseline_quality_cost.bridge import calibrate
    a=tiny();b=tiny()
    with torch.no_grad():b.model.layers[0].self_attn.v_proj.weight.mul_(.85)
    prefix=[4,5,6,7,8,9,10,11];query=[24,25,26]
    with torch.no_grad():
        sa=models.prefill(a,prefix);tb=models.prefill(b,prefix)
        sc=[tuple(t[0].cpu() for t in pair) for pair in baselines.content_cache(sa,a)]
        tc=[tuple(t[0].cpu() for t in pair) for pair in baselines.content_cache(tb,b)]
        initial=baselines.AffineMap(2,8,[[0],[1]],'headwise')
        baselines.fit_map(initial,sc,tc)
        expected=copy.deepcopy(initial);actual=copy.deepcopy(initial)
        constraints=[]
        for layer in range(2):
            x=initial.features(sc,layer,1).double();aug=torch.cat([x,torch.ones(2,len(prefix),1,dtype=torch.float64)],-1)
            metric=aug.transpose(1,2)@aug/len(prefix)+1e-4*torch.eye(9,dtype=torch.float64)
            prediction=x@initial.weights[2*layer+1].double()+initial.biases[2*layer+1].double()
            energy=(prediction-tc[layer][1].double()).square().sum(-1).mean(-1)
            constraints.append({'target_layer':layer,'bridge_constraints':{'compact1':{'metric':metric,'residual_energy':energy}}})
        store=SimpleNamespace(load=lambda ref,torch:constraints[ref['layer']])
        job=SimpleNamespace(check=lambda:None,event=lambda *args,**kwargs:None,store=store)
        records=[{'artifact':{'layer':layer}} for layer in range(2)]
        panel=[{'document_id':'fixture','prefix_ids':prefix,'queries':[{'example_id':'fixture-q','suffix_ids':query}]}]
        calibrate(job,actual,1,a,b,panel,records,models,torch)
        baselines.calibrate_readouts(expected,b,[{'source':sc,'native':tc,'query_ids':query}],sc,tc)
    for key,value in actual.state_dict().items():torch.testing.assert_close(value,expected.state_dict()[key],rtol=2e-5,atol=2e-6)

def test_cachelink_recomputation_preserves_logits_loss_and_all_gradients():
    import copy
    from baseline_quality_cost.training_adapters import CheckpointedCacheLinkQA
    b=tiny();row={'prefix_ids':[4,5,6,7,8],'suffix_ids':[20,21],'gold_ids':[30,31,32]}
    with torch.no_grad():cache=models.prefill(b,row['prefix_ids'])
    base=baselines.AffineMap(2,8,[[0,1],[0,1]],'dense')
    for p in base.parameters():p.data.normal_(std=.1)
    first=m.CacheLinkQA(base,12,16)
    # Nonzero residual heads exercise stem/fusion gradients as well as heads.
    for group in (first.heads_k,first.heads_v):
        for layer in group:layer.weight.data.normal_(std=.03)
    second=CheckpointedCacheLinkQA(copy.deepcopy(base),12,16);second.load_state_dict(first.state_dict())
    losses=[]
    for module in (first,second):
        loss,_,_=m.objective(module,b,b,row,cache);loss.backward();losses.append(loss.detach())
    torch.testing.assert_close(losses[0],losses[1],rtol=0,atol=0)
    for (name,p),(other,q) in zip(first.named_parameters(),second.named_parameters()):
        assert name==other
        if name.startswith('base.'):assert p.grad is None and q.grad is None
        else:
            assert p.grad is not None and q.grad is not None
            torch.testing.assert_close(p.grad,q.grad,rtol=1e-5,atol=1e-7)

