"""CPU-only parameter/route structure audit; never loads an LM or source cache.

Dense blocks are joint-regression contributions, lazy experts are whole-head
predictors: matching source-head labels does not imply matching transformations.
No matrix norm rank is treated as optimal routing or task importance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def compact(values):
    values=[float(x) for x in values if x is not None]
    if not values:return dict(n=0,mean=None,median=None,min=None,max=None)
    x=torch.tensor(values,dtype=torch.float64)
    return dict(n=len(values),mean=float(x.mean()),median=float(x.median()),min=float(x.min()),max=float(x.max()))


def matrix_comparison(reference,candidate,vector_dims=2):
    if reference.shape!=candidate.shape:raise ValueError('Compared tensor shapes differ')
    width=1
    for n in reference.shape[-vector_dims:]:width*=n
    a,b=reference.double().reshape(-1,width),candidate.double().reshape(-1,width)
    an,bn=a.norm(dim=-1),b.norm(dim=-1)
    valid=(an>1e-20)&(bn>1e-20)
    ratio_valid=an>1e-20
    return dict(matrix_count=len(a),undefined_cosine=int((~valid).sum()),
        cosine=compact(((a[valid]*b[valid]).sum(-1)/(an[valid]*bn[valid])).tolist()),
        candidate_over_reference_frobenius_norm=compact((bn[ratio_valid]/an[ratio_valid]).tolist()),
        relative_squared_difference=compact(((a[ratio_valid]-b[ratio_valid]).square().sum(-1)/an[ratio_valid].square()).tolist()))


def dense_state(state):
    if state and all(k.startswith('mapper.') for k in state):
        return {k[len('mapper.'):]:v for k,v in state.items()}
    if not state or any(not (k.startswith('weights.') or k.startswith('biases.')) for k in state):
        raise ValueError('Expected raw dense AffineMap or mapper.* state')
    return state


def dense_blocks(state,layer,kind,heads,source_dim,target_dim):
    w=state[f'weights.{2*layer+kind}']
    if w.ndim!=3 or w.shape[0]!=1 or w.shape[-1]!=heads*target_dim or w.shape[1]%source_dim:
        raise ValueError('Dense weight geometry differs from lazy map boundary')
    source_heads=w.shape[1]//source_dim
    return w[0].reshape(source_heads,source_dim,heads,target_dim).permute(2,0,1,3)


def check_geometry(dense,lazy):
    shape=lazy['key_maps'].shape
    if len(shape)!=5 or lazy['value_maps'].shape!=shape:raise ValueError('Expected lazy K/V map tensors')
    layers,heads,experts,ds,dt=shape
    if lazy['expert_source_heads'].shape!=(layers,heads,experts):raise ValueError('Candidate geometry mismatch')
    if not torch.equal(lazy['source_layer_ids'].cpu(),torch.arange(layers)):
        raise ValueError('This audit requires same-index source layers; dense recipe must be verified separately')
    source_heads=dense_blocks(dense,0,0,heads,ds,dt).shape[1]
    candidates=lazy['expert_source_heads'].long()
    if candidates.min()<0 or candidates.max()>=source_heads:raise ValueError('Candidate source head outside dense source geometry')
    if len(dense)!=4*layers:raise ValueError('Expected exactly dense K/V weight+bias tensors per layer')
    for layer in range(layers):
        for kind in (0,1):
            if dense_blocks(dense,layer,kind,heads,ds,dt).shape[1]!=source_heads:
                raise ValueError('Dense source geometry differs between layers')
    return layers,heads,experts,ds,dt,source_heads


def compare_stage(dense,lazy):
    dense=dense_state(dense)
    layers,h,e,ds,dt,hs=check_geometry(dense,lazy)
    by_kind={}
    profiles={}
    for kind,name in enumerate(('key','value')):
        layer_records=[]
        dense_profiles=[]
        for layer in range(layers):
            blocks=dense_blocks(dense,layer,kind,h,ds,dt)
            candidates=lazy['expert_source_heads'][layer].long()
            selected=blocks[torch.arange(h)[:,None],candidates]
            experts=lazy[name+'_maps'][layer]
            norms=blocks.double().square().sum((-1,-2))
            profile=norms/norms.sum(-1,keepdim=True).clamp_min(1e-30)
            dense_profiles.append(profile)
            top=norms.argmax(-1)
            largest_available=(top[:,None]==candidates).any(-1).float()
            layer_records.append(dict(layer=layer,
                corresponding_source_block_vs_expert=matrix_comparison(selected,experts),
                largest_dense_block_norm_source_is_candidate_fraction=float(largest_available.mean()),
                dense_source_block_squared_norm_share=profile.tolist(),
                dense_bias_frobenius_norm=float(dense[f'biases.{2*layer+kind}'].double().norm()),
                lazy_expert_bias_norm=compact(lazy[name+'_bias'][layer].double().norm(dim=-1).flatten().tolist())))
        by_kind[name]=dict(layers=layer_records,
            mean_corresponding_block_cosine=compact(r['corresponding_source_block_vs_expert']['cosine']['mean'] for r in layer_records),
            mean_candidate_availability=compact(r['largest_dense_block_norm_source_is_candidate_fraction'] for r in layer_records))
        profiles[name]=torch.stack(dense_profiles)
    key,value=profiles['key'],profiles['value']
    denom=key.norm(dim=-1)*value.norm(dim=-1)
    valid=denom>1e-20
    return dict(geometry=dict(layers=layers,target_heads=h,source_heads=hs,experts=e,source_dim=ds,target_dim=dt),
        parameter_alignment=by_kind,
        dense_key_vs_value_source_norm_profile_cosine=compact(((key*value).sum(-1)[valid]/denom[valid]).tolist()),
        dense_key_value_largest_norm_source_agreement=float((key.argmax(-1)==value.argmax(-1)).float().mean()),
        parameter_scope='Raw coefficients only; source norm profiles are not semantic head importance, attention or optimal routes')


def within_method(initial_dense,final_dense,initial_lazy,final_lazy):
    initial_dense,final_dense=dense_state(initial_dense),dense_state(final_dense)
    shape=check_geometry(initial_dense,initial_lazy)
    if check_geometry(final_dense,final_lazy)!=shape:raise ValueError('Initial/final geometry changed')
    if not torch.equal(initial_lazy['expert_source_heads'],final_lazy['expert_source_heads']):
        raise ValueError('Architectural candidates changed between checkpoints')
    layers,h,e,ds,dt,hs=shape
    result={}
    for kind,name in enumerate(('key','value')):
        profile_before=[];profile_after=[]
        for layer in range(layers):
            for source,destination in [(initial_dense,profile_before),(final_dense,profile_after)]:
                norm=dense_blocks(source,layer,kind,h,ds,dt).double().square().sum((-1,-2))
                destination.append(norm/norm.sum(-1,keepdim=True).clamp_min(1e-30))
        pa,pb=torch.stack(profile_before),torch.stack(profile_after)
        result[name]=dict(dense_source_norm_profile_change=dict(
                mean_L1_distance=float((pa-pb).abs().sum(-1).mean()),
                largest_norm_source_unchanged_fraction=float((pa.argmax(-1)==pb.argmax(-1)).float().mean())),
            dense_blocks=[dict(layer=l,**matrix_comparison(
            dense_blocks(initial_dense,l,kind,h,ds,dt),dense_blocks(final_dense,l,kind,h,ds,dt))) for l in range(layers)],
            lazy_experts=matrix_comparison(initial_lazy[name+'_maps'],final_lazy[name+'_maps']),
            lazy_biases=matrix_comparison(initial_lazy[name+'_bias'],final_lazy[name+'_bias'],1))
    result['router_parameters']=dict(weights=matrix_comparison(initial_lazy['router_weight'],final_lazy['router_weight'],1),
        biases=matrix_comparison(initial_lazy['router_bias'],final_lazy['router_bias'],1),
        note='Parameter changes are not observed route changes; routes require identical saved source cases')
    return result


def route_overlap(initial_capture,final_capture,initial_heads,final_heads):
    """Compare selected source IDs on identical saved inputs, not expert IDs."""
    a,b=initial_capture['row'],final_capture['row']
    if a['example_id']!=b['example_id'] or a['prefix_ids']!=b['prefix_ids']:
        raise ValueError('Route overlap requires the identical example and prefix IDs')
    ar,br=initial_capture.get('routes'),final_capture.get('routes')
    if ar is None or br is None or len(ar)!=len(br) or len(ar)!=len(initial_heads):
        raise ValueError('Need corresponding saved lazy routes at every layer')
    evidence=initial_capture.get('evidence_positions',a.get('evidence_positions',[]))
    other=final_capture.get('evidence_positions',b.get('evidence_positions',[]))
    if evidence!=other:raise ValueError('Evidence alignment changed across route comparisons')
    layers=[]
    for layer,(x,y) in enumerate(zip(ar,br)):
        if x.shape!=y.shape or x.shape[-1]!=len(a['prefix_ids']):raise ValueError('Route axes mismatch')
        if x.min()<0 or y.min()<0 or x.max()>=initial_heads.shape[-1] or y.max()>=final_heads.shape[-1]:
            raise ValueError('Route index outside candidate geometry')
        si=torch.gather(initial_heads[layer][None].expand(x.shape[0],-1,-1),2,x.long())
        sf=torch.gather(final_heads[layer][None].expand(y.shape[0],-1,-1),2,y.long())
        agree=si==sf
        layers.append(dict(layer=layer,source_head_agreement=float(agree.float().mean()),
            evidence_source_head_agreement=float(agree[...,evidence].float().mean()) if evidence else None))
    return dict(example_id=a['example_id'],evidence_positions=evidence,layers=layers,
        overall_source_head_agreement=compact(r['source_head_agreement'] for r in layers),
        note='Same source-head identity across lazy checkpoints; no dense discrete route exists, and agreement is not routing accuracy')


def capture_checkpoint_sha(path,payload):
    """Bind a replay route artifact to the exact weight file, not a nearby arm."""
    if isinstance(payload.get('checkpoint_sha256'),str):return payload['checkpoint_sha256']
    selector=payload.get('record',{}).get('checkpoint')
    for parent in Path(path).parents:
        identity=parent/'identity.json'
        if not identity.is_file():continue
        data=json.loads(identity.read_text())
        hashes=data.get('checkpoint_sha256')
        if data.get('mode')=='evolution' and isinstance(hashes,dict) and selector in hashes:
            return hashes[selector]
    raise ValueError('Route capture lacks exact checkpoint provenance; use linked evolution captures')


def load(path):
    try:return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    except RuntimeError:return torch.load(path,map_location='cpu',weights_only=True)


def main():
    parser=argparse.ArgumentParser()
    for method in ('dense','lazy'):
        for stage in ('initial','final'):parser.add_argument('--'+method+'-'+stage,required=True)
    parser.add_argument('--route-initial')
    parser.add_argument('--route-final')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if bool(args.route_initial)!=bool(args.route_final):raise ValueError('Supply both route captures')
    torch.set_num_threads(2)
    paths={method+'_'+stage:Path(getattr(args,method+'_'+stage)) for method in ('dense','lazy') for stage in ('initial','final')}
    payloads={name:load(path) for name,path in paths.items()}
    states={name:value['state'] if 'state' in value else value for name,value in payloads.items()}
    final_payloads=[payloads['dense_final'],payloads['lazy_final']]
    meta=[p.get('identity') for p in final_payloads]
    metadata_verified=all(isinstance(m,dict) and 'config' in m and 'manifest_sha256' in m for m in meta)
    if metadata_verified and (meta[0]['config']!=meta[1]['config'] or meta[0]['manifest_sha256']!=meta[1]['manifest_sha256'] or
                              final_payloads[0].get('step')!=final_payloads[1].get('step')):
        raise ValueError('Final QA training data/config/update counts differ; this is not a matched-supervision pair')
    result=dict(checkpoint_steps={name:value.get('step') for name,value in payloads.items()},
        matched_final_training_metadata_verified=metadata_verified,
        scope='CPU saved-checkpoint parameter audit; no LM forward, source-cache read, fitting, top-k model or final holdout',
        initial=compare_stage(states['dense_initial'],states['lazy_initial']),
        final=compare_stage(states['dense_final'],states['lazy_final']),
        changes=within_method(states['dense_initial'],states['dense_final'],states['lazy_initial'],states['lazy_final']),
        routes=None,
        limits=['Corresponding dense blocks and lazy experts have different regression/functional roles.',
            'Coefficients operate on correlated inputs; low cosine is not lost-information evidence.',
            'Dense head terms can cancel; largest matrix norm is not a best head or optimal routing.',
            'K and V share lazy routing but dense may mix different source heads.',
            'Actual query-dependent score/value contributions are not computed by this parameter-only audit.',
            'Native answer quality and causal value/key bottlenecks require separate functional diagnostics.'])
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        return h.hexdigest()
    if args.route_initial:
        captures=[load(args.route_initial),load(args.route_final)]
        if any(x.get('source_cache') is not None for x in captures):
            raise ValueError('Use route-only or long captures without source cache; this tool does not inspect source caches')
        for route_path,capture_payload,weight_path in zip([args.route_initial,args.route_final],captures,
                [paths['lazy_initial'],paths['lazy_final']]):
            if capture_checkpoint_sha(route_path,capture_payload)!=digest(weight_path):
                raise ValueError('Route capture comes from a different lazy checkpoint')
        result['routes']=route_overlap(*captures,states['lazy_initial']['expert_source_heads'],states['lazy_final']['expert_source_heads'])
        paths.update(route_initial=Path(args.route_initial),route_final=Path(args.route_final))
        result['scope']='CPU saved-checkpoint/route audit; no LM forward, source-cache read, fitting or top-k model'
    result['input_sha256']={name:digest(path) for name,path in paths.items()}
    result['code_sha256']=digest(Path(__file__))
    output=Path(args.output);text=json.dumps(result,indent=2,allow_nan=False)+'\n'
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() and output.read_text()!=text:raise FileExistsError('Refusing to overwrite changed structure audit')
    output.write_text(text)
    print(json.dumps(dict(output=str(output),geometry=result['final']['geometry'],routes_available=result['routes'] is not None)),flush=True)


if __name__=='__main__':main()
