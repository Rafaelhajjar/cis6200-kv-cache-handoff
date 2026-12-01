"""CPU bookkeeping tests; this file never loads pretrained language models."""
from pathlib import Path
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from autoresearch_benchmark import (
    select_rows,dense_checkpoint_state,retained_account,storage_map,
    generation_metrics,checkpoint_path,summary,validate_record,generation_eos_ids,
)


def test_select_documents_keeps_paired_lengths_and_all_questions():
    rows = [dict(example_id=f'{doc}-{n}',document_id=doc,split=split,length_variant=n)
        for doc,split in [('b','validation'),('a','validation'),('z','final_holdout')]
        for n in [256,2048,4096]]
    chosen = select_rows(rows,'validation',1)
    assert {r['document_id'] for r in chosen} == {'a'}
    assert {r['length_variant'] for r in chosen} == {256,2048,4096}
    assert len(select_rows(rows,'validation',0)) == 6
    with pytest.raises(ValueError,match='development'):
        select_rows(rows,'final_holdout',0)
    with pytest.raises(ValueError,match='Duplicate'):
        select_rows(rows+rows[:1],'validation',0)


def test_dense_wrapper_keys_are_strictly_stripped():
    x = torch.randn(1)
    value = dense_checkpoint_state({'mapper.weights.0':x,'mapper.biases.0':x})
    assert set(value) == {'weights.0','biases.0'} and value['weights.0'] is x
    with pytest.raises(ValueError,match='mapper'):
        dense_checkpoint_state({'key_maps':x})


def test_storage_accounting_deduplicates_aliases_and_counts_packed_source_copies():
    source = torch.ones(2,3)
    packed = source.clone()
    route = torch.zeros(2,dtype=torch.int16)
    assert sum(storage_map([source,source[:1],source.detach()]).values()) == 24
    lazy = retained_account(source,(source,packed,route),2,2,8,4,3,4)
    assert lazy['source_A_prefix_bytes'] == 24
    assert lazy['deployment_prefix_storage_bytes'] == 52
    assert lazy['deployment_incremental_prefix_bytes'] == 28
    assert lazy['total_prefix_bytes_if_A_retained'] == 52
    # 3 suffix tokens plus 3 generated tokens consumed; last output isn't fed.
    assert lazy['logical_B_native_tail_bytes_after_generation'] == 2*2*2*8*4*6
    dense = retained_account(source,packed,2,2,8,4,3,1)
    assert dense['total_prefix_bytes_if_A_retained'] == 48
    assert dense['deployment_incremental_prefix_bytes'] == 24
    assert dense['deployable_logical_cache_bytes_if_A_released'] == 24+2*2*2*8*4*3


def test_transition_cost_uses_generated_minus_one_and_handles_first_eos():
    timing = dict(query_first_token_seconds=.1,generation_seconds=.7)
    value = generation_metrics([1,2,3,4],timing)
    assert value['decode_transitions'] == 3
    assert value['decode_transition_seconds'] == pytest.approx(.2)
    assert generation_metrics([2],timing)['decode_transition_seconds'] is None


def test_checkpoint_resolution_and_summary_determinism():
    folder = Path('/tmp/campaign')
    assert checkpoint_path(folder,'final') == folder/'final.pt'
    assert checkpoint_path(folder,'120') == folder/'checkpoints/step-000120.pt'
    with pytest.raises(ValueError,match='Checkpoint'):
        checkpoint_path(folder,'latest')
    base = dict(method='lazy_mixed',length_variant=4096,example_id='x',token_ids=[1,2],
        generated_tokens=2,query_first_token_seconds=.1,generation_seconds=.3,
        decode_transition_seconds=.2,preparation_seconds=.5)
    value = summary([base,dict(base)])
    assert value[0]['examples'] == 1 and value[0]['repetitions'] == 2
    assert value[0]['tokens_deterministic']
    assert value[0]['median_seconds']['preparation_seconds'] == .5
    assert not summary([base,dict(base,token_ids=[3,4])])[0]['tokens_deterministic']


@pytest.mark.parametrize('arm',['dense_mixed','lazy_mixed'])
@pytest.mark.parametrize('timing_mode',['free','gold-replay'])
def test_cli_tiny_cpu_models_with_mocked_local_loader(tmp_path,monkeypatch,arm,timing_mode):
    """Exercise the full CLI without pretrained files, MPS, or real run writes."""
    import json
    import autoresearch_benchmark as implementation
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from run_no_distillation_comparison import make_module
    from cis6200_llm_research.handoff.models import freeze
    cfg = Qwen3Config(vocab_size=43,hidden_size=32,intermediate_size=48,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=4,head_dim=8,
        eos_token_id=2)
    cfg._attn_implementation='sdpa'
    import cis6200_llm_research.handoff.architecture_routed_lazy as routed
    monkeypatch.setattr(routed,'lazy_affine_attention',routed.lazy_affine_attention)
    torch.manual_seed(28)
    models = [freeze(Qwen3ForCausalLM(cfg)) for _ in range(2)]
    class TinyTokenizer:
        eos_token_id=2
        def decode(self,tokens,skip_special_tokens=True):
            return ' '.join(map(str,tokens))
    monkeypatch.setattr(implementation,'ROOT',tmp_path)
    monkeypatch.setattr(implementation,'BASE',tmp_path/'unused-model-paths')
    paths = [
        'scripts/autoresearch_benchmark.py','scripts/run_no_distillation_comparison.py',
        'scripts/no_distillation_chunked_reader.py','scripts/no_distillation_batched_reader.py',
        'scripts/autoresearch_dense_reader.py','scripts/autoresearch_fixed_replay.py','src/cis6200_llm_research/handoff/models.py',
        'src/cis6200_llm_research/handoff/architecture_routed_lazy.py',
        'src/cis6200_llm_research/handoff/baselines.py']
    for name in paths:
        target=tmp_path/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text('# CPU test fixture dependency, never executed\n')
    monkeypatch.setattr(implementation,'__file__',str(tmp_path/paths[0]))
    monkeypatch.setattr(implementation.AutoModelForCausalLM,'from_pretrained',
        lambda path,**kwargs:models[0 if Path(path).name=='source' else 1])
    monkeypatch.setattr(implementation.AutoTokenizer,'from_pretrained',lambda *a,**kw:TinyTokenizer())
    (tmp_path/'results/handoff').mkdir(parents=True)
    manifest=tmp_path/'data.jsonl'
    row=dict(example_id='test-256',document_id='test',split='validation',length_variant=256,
        answerable=True,prefix_ids=[1,3,4,5],suffix_ids=[6,7],gold_ids=[8,9,2],answers=['8'])
    manifest.write_text(json.dumps(row)+'\n')
    config=dict(root='results/test',device='cpu',synthetic_manifest='data.jsonl',
        natural_manifest='data.jsonl',evaluation=dict(max_new_tokens=2))
    config_path=tmp_path/'config.json'
    config_path.write_text(json.dumps(config))
    training_identity=dict(config=config,manifest_sha256=implementation.sha(manifest))
    campaign=tmp_path/config['root']/'campaigns'/(arm+'-v1')
    campaign.mkdir(parents=True)
    (campaign/'identity.json').write_text(json.dumps(training_identity))
    if arm.startswith('dense'):
        mapper=make_module('dense_mse',cfg,cfg)
        with torch.no_grad():
            for weight in mapper.weights:
                weight.copy_(torch.eye(32)[None])
        state={'mapper.'+k:v for k,v in mapper.state_dict().items()}
    else:
        state=make_module('routed_lazy_mse',cfg,cfg).state_dict()
    torch.save(dict(identity=training_identity,step=12,state=state),campaign/'final.pt')
    monkeypatch.setattr(sys,'argv',['benchmark','--config',str(config_path),'--arm',arm,
        '--max-documents','1','--timing-mode',timing_mode])
    implementation.main()
    workload='t2' if timing_mode=='free' else 'gold-replay'
    folder=campaign/f'benchmark-validation-final-d1-{workload}'
    value=json.loads((folder/'summary.json').read_text())
    assert value['status']=='complete' and value['count']==4
    assert value['verification']['models_unchanged'] and value['verification']['adapter_unchanged']
    assert value['total_model_FLOPs'] is None
    condition=json.loads(next((folder/'records').glob('*.json')).read_text())['conditions'][0]
    assert len(condition['modelled_amortization'])==5
    if timing_mode=='gold-replay':
        assert condition['token_ids']==row['gold_ids'] and condition['prediction'] is None
        assert condition['em'] is None and condition['f1'] is None and condition['terminated_with_eos'] is None
        assert condition['decode_transitions']==2
        assert condition['consumed_suffix_and_forced_tokens']==4
    assert {r['method'] for r in value['results']}=={arm,'native_B_full_reread'}
    if arm.startswith('dense'):
        assert value['parity']['exact_generated_tokens_equal']
    # Resume reads identity-bound records and never duplicates measurements.
    implementation.main()
    assert len(list((folder/'records').glob('*.json')))==2
    # Regression: identity-valid but empty conditions cannot produce vacuous success.
    marker=next((folder/'records').glob('*.json'))
    corrupt=json.loads(marker.read_text());corrupt['conditions']=[]
    marker.write_text(json.dumps(corrupt))
    with pytest.raises(ValueError,match='expected condition'):
        implementation.main()


def test_resume_rejects_empty_wrong_condition_case_and_truncated_metrics():
    import copy
    row=dict(example_id='x',document_id='doc',length_variant=256)
    memory={k:0 for k in ['source_A_prefix_bytes','deployment_prefix_storage_bytes',
        'deployment_incremental_prefix_bytes','total_prefix_bytes_if_A_retained',
        'logical_B_native_tail_bytes_after_generation','total_logical_cache_bytes_if_A_retained',
        'deployable_logical_cache_bytes_if_A_released']}
    condition=dict(method='lazy_mixed',**row,repetition=0,token_ids=[1,2],prediction='1 2',
        generated_tokens=2,decode_transitions=1,source_A_prefill_seconds=.1,
        generation_eos_token_ids=[2,3],gold_eos_token_id=2,terminated_with_eos=True,
        compile_seconds=.1,packing_seconds=.1,materialization_seconds=0.,preparation_seconds=.2,
        query_first_token_seconds=.1,generation_seconds=.2,decode_transition_seconds=.1,
        answer_seconds_from_existing_A_cache=.4,end_to_end_seconds_including_A_prefill=.5,
        memory=memory,em=0.,f1=0.)
    from autoresearch_fixed_replay import modelled_amortization
    condition['modelled_amortization']=modelled_amortization(.2,.2,.1,[1])
    valid=dict(identity_sha256='id',conditions=[condition])
    validate_record(valid,'id',row,0,['lazy_mixed'])
    secondary=copy.deepcopy(valid);secondary['conditions'][0]['token_ids']=[1,3]
    validate_record(secondary,'id',row,0,['lazy_mixed'])
    secondary['conditions'][0]['terminated_with_eos']=False
    with pytest.raises(ValueError,match='EOS set'):
        validate_record(secondary,'id',row,0,['lazy_mixed'])
    wrong_mode=copy.deepcopy(valid);wrong_mode['conditions'][0]['timing_mode']='gold-replay'
    with pytest.raises(ValueError,match='timing mode'):
        validate_record(wrong_mode,'id',row,0,['lazy_mixed'])
    corrupt=[]
    empty=copy.deepcopy(valid);empty['conditions']=[];corrupt.append(empty)
    wrong_method=copy.deepcopy(valid);wrong_method['conditions'][0]['method']='dense_mixed';corrupt.append(wrong_method)
    wrong_case=copy.deepcopy(valid);wrong_case['conditions'][0]['example_id']='other';corrupt.append(wrong_case)
    wrong_rep=copy.deepcopy(valid);wrong_rep['conditions'][0]['repetition']=1;corrupt.append(wrong_rep)
    missing=copy.deepcopy(valid);del missing['conditions'][0]['generation_seconds'];corrupt.append(missing)
    for value in corrupt:
        with pytest.raises(ValueError):validate_record(value,'id',row,0,['lazy_mixed'])


def test_generation_termination_uses_full_eos_set():
    from types import SimpleNamespace
    model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[151645,151643]))
    assert generation_eos_ids(model)==[151643,151645]
    assert 151643 in generation_eos_ids(model)
