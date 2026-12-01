"""CPU tensor-only structure comparisons, no LMs or source caches."""
from pathlib import Path
import copy,json,sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from autoresearch_structure import (
    matrix_comparison,dense_state,dense_blocks,compare_stage,within_method,route_overlap,main,capture_checkpoint_sha,
)


def states():
    layers,h,e,hs,ds,dt=2,2,2,3,2,2
    heads=torch.tensor([[[0,2],[1,0]]]*layers)
    lazy=dict(expert_source_heads=heads,source_layer_ids=torch.arange(layers),
        key_maps=torch.empty(layers,h,e,ds,dt),value_maps=torch.empty(layers,h,e,ds,dt),
        key_bias=torch.zeros(layers,h,e,dt),value_bias=torch.zeros(layers,h,e,dt),
        router_weight=torch.zeros(layers,h,e,ds*2),router_bias=torch.zeros(layers,h,e))
    dense={}
    for l in range(layers):
        for kind,name in enumerate(('key','value')):
            blocks=torch.stack([torch.eye(ds)*(s+1)*(kind+1) for s in range(hs)])[None].expand(h,-1,-1,-1).clone()
            dense[f'weights.{2*l+kind}']=blocks.permute(1,2,0,3).reshape(1,hs*ds,h*dt)
            dense[f'biases.{2*l+kind}']=torch.zeros(1,1,h*dt)
            lazy[name+'_maps'][l]=blocks[torch.arange(h)[:,None],heads[l]]
    return dense,lazy


def test_dense_block_layout_and_corresponding_experts_recover_exact_alignment():
    dense,lazy=states()
    result=compare_stage({'mapper.'+k:v for k,v in dense.items()},lazy)
    for name in ('key','value'):
        assert result['parameter_alignment'][name]['mean_corresponding_block_cosine']['mean']==pytest.approx(1.)
        assert result['parameter_alignment'][name]['mean_candidate_availability']['mean']==.5
    assert result['dense_key_value_largest_norm_source_agreement']==1.
    assert dense_blocks(dense,0,0,2,2,2).shape==(2,3,2,2)


def test_key_value_differences_and_initial_final_changes_are_distinct():
    dense,lazy=states();changed=copy.deepcopy(lazy)
    changed['value_maps'].neg_()
    result=compare_stage(dense,changed)
    assert result['parameter_alignment']['key']['mean_corresponding_block_cosine']['mean']==pytest.approx(1.)
    assert result['parameter_alignment']['value']['mean_corresponding_block_cosine']['mean']==pytest.approx(-1.)
    delta=within_method(dense,dense,lazy,changed)
    assert delta['key']['lazy_experts']['relative_squared_difference']['mean']==0.
    assert delta['value']['lazy_experts']['relative_squared_difference']['mean']==pytest.approx(4.)
    assert delta['value']['dense_source_norm_profile_change']['mean_L1_distance']==0.
    assert delta['router_parameters']['biases']['cosine']['n']==0
    assert matrix_comparison(torch.zeros(2,3),torch.zeros(2,3),1)['undefined_cosine']==2


def test_route_overlap_compares_source_identity_even_when_expert_indices_permute():
    dense,lazy=states();heads=lazy['expert_source_heads']
    routes=(torch.tensor([[[0,1,0],[1,0,1]]]),)*2
    row=dict(example_id='same',prefix_ids=[1,2,3])
    initial=dict(row=row,routes=routes,evidence_positions=[1],source_cache=None)
    final=dict(row=row,routes=tuple(1-r for r in routes),evidence_positions=[1],source_cache=None)
    result=route_overlap(initial,final,heads,heads.flip(-1))
    assert result['overall_source_head_agreement']['mean']==1.
    assert result['layers'][0]['evidence_source_head_agreement']==1.
    absent=dict(initial,evidence_positions=[])
    assert route_overlap(absent,absent,heads,heads)['layers'][0]['evidence_source_head_agreement'] is None
    with pytest.raises(ValueError,match='identical'):
        route_overlap(initial,dict(final,row=dict(example_id='different',prefix_ids=[1,2,3])),heads,heads)


def test_wrong_source_layer_or_geometry_is_rejected():
    dense,lazy=states();lazy['source_layer_ids']=torch.tensor([1,0])
    with pytest.raises(ValueError,match='same-index'):compare_stage(dense,lazy)
    with pytest.raises(ValueError):dense_state({'key_maps':torch.ones(1)})


def test_cli_saved_tensors_pins_inputs_and_checks_matched_final_metadata(tmp_path,monkeypatch):
    dense,lazy=states()
    config=dict(seed=28,training=dict(steps=2))
    paths={}
    for method,state in [('dense',dense),('lazy',lazy)]:
        for stage,step in [('initial',0),('final',2)]:
            path=tmp_path/f'{method}-{stage}.pt'
            wrapped={'mapper.'+k:v for k,v in state.items()} if method=='dense' else state
            torch.save(dict(state=wrapped,step=step,identity=dict(config=config,manifest_sha256='same')),path)
            paths[method+'_'+stage]=path
    output=tmp_path/'report.json'
    argv=['audit']
    for key,path in paths.items():argv+=['--'+key.replace('_','-'),str(path)]
    monkeypatch.setattr(sys,'argv',argv+['--output',str(output)])
    main()
    report=json.loads(output.read_text())
    assert report['matched_final_training_metadata_verified'] and len(report['input_sha256'])==4
    assert report['routes'] is None
    main() # identical report is idempotent
    torch.save(dict(state=lazy,step=3,identity=dict(config=config,manifest_sha256='same')),paths['lazy_final'])
    with pytest.raises(ValueError,match='matched-supervision'):main()


def test_route_capture_provenance_requires_exact_linked_checkpoint(tmp_path):
    diagnostic=tmp_path/'diagnostics'
    capture=diagnostic/'captures/0/case/attempt/checkpoint-replay/states.pt'
    capture.parent.mkdir(parents=True)
    (diagnostic/'identity.json').write_text(json.dumps(dict(mode='evolution',checkpoint_sha256={'0':'exact'})))
    assert capture_checkpoint_sha(capture,dict(record=dict(checkpoint='0')))=='exact'
    assert capture_checkpoint_sha(capture,dict(checkpoint_sha256='compact'))=='compact'
    with pytest.raises(ValueError,match='provenance'):
        capture_checkpoint_sha(capture,dict(record=dict(checkpoint='720')))
