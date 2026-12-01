"""Tiny CPU diagnostics tests; no pretrained models or accelerator use."""
from pathlib import Path
import json
import sys
import pytest
import torch
from torch.nn import functional as F
from transformers import Qwen3Config,Qwen3ForCausalLM
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from autoresearch_diagnostics import (
    parse_steps,choose_rows,assemble_swap,selected_gold_metrics,reference_metrics,
    resolve_checkpoint,completed_record,state_artifacts,SWAPS,alignment_metadata,validate_record,generation_eos_ids,parse_ids,capture_selected,
)
from cis6200_llm_research.handoff.models import freeze,prefill,continue_logits


def test_swap_cache_components_are_correct_independent_clones():
    native=tuple((torch.full((1,2,3,4),float(i+1)),torch.full((1,2,3,4),float(i+10))) for i in range(2))
    learned=tuple((k+100,v+100) for k,v in native)
    for _,ko,vo in SWAPS:
        result=assemble_swap(native,learned,ko,vo)
        expected_k=native if ko=='native' else learned
        expected_v=native if vo=='native' else learned
        for i,(k,v) in enumerate(result):
            torch.testing.assert_close(k,expected_k[i][0])
            torch.testing.assert_close(v,expected_v[i][1])
            assert k.data_ptr()!=expected_k[i][0].data_ptr()
            assert v.data_ptr()!=expected_v[i][1].data_ptr()
        result[0][0].zero_()
        assert native[0][0].sum()>0 and learned[0][0].sum()>0
    with pytest.raises(ValueError,match='layer counts'):
        assemble_swap(native,learned[:1],'native','learned')
    with pytest.raises(ValueError,match='origin'):
        assemble_swap(native,learned,'oracle','learned')


def test_tiny_qwen_native_swap_reproduces_native_and_metrics_include_eos():
    torch.manual_seed(28)
    cfg=Qwen3Config(vocab_size=23,hidden_size=24,intermediate_size=32,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=6,eos_token_id=2)
    cfg._attn_implementation='sdpa'
    b=freeze(Qwen3ForCausalLM(cfg))
    with torch.no_grad():
        native=prefill(b,[1,3,4,5])
        learned=tuple((k*1.3+.01,v*.7-.02) for k,v in native)
        suffix=[6,7]
        original=continue_logits(b,suffix,native).logits
        for _,ko,vo in SWAPS:
            swapped=assemble_swap(native,learned,ko,vo)
            actual=continue_logits(b,suffix,swapped).logits
            assert torch.isfinite(actual).all()
            if ko==vo=='native':
                torch.testing.assert_close(actual,original,atol=0,rtol=0)
        row=dict(suffix_ids=suffix,gold_ids=[8,9,2])
        metrics=reference_metrics(b,row,native,2)
        logits=continue_logits(b,suffix+[8,9],native).logits[:,len(suffix)-1:]
        expected=F.cross_entropy(logits.reshape(-1,23),torch.tensor([8,9,2]))
        assert metrics['reference_answer_ce']==pytest.approx(float(expected),rel=1e-6)
        assert metrics['eos_probability_after_gold']==pytest.approx(float(logits[0,-1].softmax(-1)[2]))
        assert len(metrics['gold_token_nll'])==3
        assert all(p.grad is None for p in b.parameters())


def test_steps_and_checkpoint_parsing():
    assert parse_steps('720,0,120')==[0,120,720]
    for value in ('','1,1','-1,2','a,3','0,'):
        with pytest.raises(ValueError):parse_steps(value)
    root=Path('/tmp/campaign')
    assert resolve_checkpoint(root,'best')==root/'best.pt'
    assert resolve_checkpoint(root,'0')==root/'checkpoints/step-000000.pt'
    with pytest.raises(ValueError):resolve_checkpoint(root,'latest')


def test_case_selection_diversifies_fact_fraction_and_preserves_all_lengths():
    rows=[dict(example_id=f'{doc}-{n}',document_id=doc,split='validation',answerable=True,
        length_variant=n,evidence_position=fraction)
        for doc,fraction in [('a',.1),('b',.1),('c',.5),('d',.9)] for n in (256,2048,4096)]
    result=choose_rows(rows,'validation',3)
    assert {r['document_id'] for r in result}=={'a','c','d'}
    assert len(result)==9
    assert [r['length_variant'] for r in result[:3]]==[256,2048,4096]
    replay=choose_rows(rows,'validation',1,diversify=False)
    assert {r['document_id'] for r in replay}=={'a'} and len(replay)==3
    with pytest.raises(ValueError):choose_rows(rows,'test',1)
    with pytest.raises(ValueError):choose_rows(rows,'validation',0)


def test_natural_selection_keeps_all_questions_without_synthetic_fraction():
    rows=[dict(example_id=f'{doc}-{i}',document_id=doc,split='validation',answerable=True,
        length_variant='natural') for doc in ('b','a','c') for i in range(3)]
    assert len(choose_rows(rows,'validation',2))==6
    assert {r['document_id'] for r in choose_rows(rows,'validation',2)}=={'a','b'}


def test_completed_capture_verifies_schema_identity_and_required_artifacts(tmp_path):
    row=dict(example_id='x',document_id='d',length_variant=256,gold_ids=[1,2])
    for name in ['checkpoint-replay/states.pt','checkpoint-replay/metrics.json','evidence-alignment.json']:
        artifact=tmp_path/name
        artifact.parent.mkdir(parents=True,exist_ok=True)
        artifact.write_bytes(b'tiny CPU fixture')
    record=dict(identity_sha256='id',mode='evolution',example_id='x',document_id='d',length_variant=256,
        checkpoint='0',step=0,capture_requested=True,artifacts=state_artifacts(tmp_path),
        generation_eos_token_ids=[2,3],gold_eos_token_id=2,
        token_ids=[1,2],prediction='1',terminated_with_eos=True,reference_answer_ce=1.,first_answer_ce=1.,
        eos_probability_after_gold=.5,em=1.,f1=1.,gold_token_nll=[1.,1.],first_token_top10=[dict(token_id=1,probability=.5)],
        **alignment_metadata(row))
    marker=tmp_path/'record.json'
    marker.write_text(json.dumps(record))
    expected=dict(mode='evolution',row=row,checkpoint='0',step=0,require_artifacts=True)
    assert completed_record(marker,'id',**expected)['identity_sha256']=='id'
    validate_record(dict(record,token_ids=[1,3]),'id',**expected)
    with pytest.raises(ValueError,match='EOS set'):
        validate_record(dict(record,token_ids=[1,3],terminated_with_eos=False),'id',**expected)
    with pytest.raises(ValueError,match='another identity'):
        completed_record(marker,'changed',**expected)
    for corrupt in [dict(identity_sha256='id',artifacts=[]),dict(record,artifacts=[]),
                    dict(record,token_ids=[]),dict(record,example_id='other')]:
        with pytest.raises(ValueError):validate_record(corrupt,'id',**expected)
    (tmp_path/'checkpoint-replay/states.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='missing or changed'):
        completed_record(marker,'id',**expected)


def test_selected_gold_metrics_refuses_missing_eos_and_preserves_first_probability():
    logits=torch.tensor([[[2.,0.,-1.],[0.,0.,3.]]])
    value=selected_gold_metrics(logits,[0,2],2)
    assert value['first_answer_ce']==pytest.approx(float(-logits[0,0].log_softmax(-1)[0]))
    assert value['first_token_top10'][0]['token_id']==0
    with pytest.raises(ValueError,match='EOS'):
        selected_gold_metrics(logits,[0,1],2)


@pytest.mark.parametrize('mode',['swaps','evolution'])
@pytest.mark.parametrize('explicit_panel',[False,True])
def test_cli_tiny_cpu_checkpoint_replay_and_capture_with_mocked_loader(tmp_path,monkeypatch,mode,explicit_panel):
    """Real tiny CPU forwards/captures, fake local loader; no pretrained reads."""
    import autoresearch_diagnostics as implementation
    from autoresearch_dense_reader import DenseQABridge
    from run_no_distillation_comparison import make_module
    cfg=Qwen3Config(vocab_size=23,hidden_size=32,intermediate_size=48,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,eos_token_id=2)
    cfg._attn_implementation='sdpa'
    torch.manual_seed(28)
    models=[freeze(Qwen3ForCausalLM(cfg)) for _ in range(2)]
    class TinyTokenizer:
        eos_token_id=2
        def decode(self,tokens,skip_special_tokens=True):return ' '.join(map(str,tokens))
    class Reader:
        def clear(self):pass
    def build_bridge(arm,a,b,config):
        mapper=make_module('dense_mse',cfg,cfg)
        bridge=DenseQABridge(mapper,cfg,cfg)
        return bridge,Reader(),None
    monkeypatch.setattr(implementation,'ROOT',tmp_path)
    monkeypatch.setattr(implementation,'BASE',tmp_path/'unused-model-paths')
    monkeypatch.setattr(implementation,'make_bridge',build_bridge)
    monkeypatch.setattr(implementation.AutoModelForCausalLM,'from_pretrained',
        lambda path,**kw:models[0 if Path(path).name=='source' else 1])
    monkeypatch.setattr(implementation.AutoTokenizer,'from_pretrained',lambda *a,**kw:TinyTokenizer())
    paths=['scripts/autoresearch_diagnostics.py','scripts/run_autoresearch_qa.py',
        'scripts/capture_reader_failures.py','scripts/autoresearch_dense_reader.py','scripts/autoresearch_evidence.py',
        'scripts/qa_lazy_reader.py','scripts/no_distillation_chunked_reader.py',
        'scripts/no_distillation_batched_reader.py','scripts/run_no_distillation_comparison.py',
        'scripts/run_lazy_qa_gate.py','src/cis6200_llm_research/handoff/models.py',
        'src/cis6200_llm_research/handoff/architecture_routed_lazy.py']
    for name in paths:
        target=tmp_path/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text('# CPU test fixture dependency; not executed\n')
    monkeypatch.setattr(implementation,'__file__',str(tmp_path/paths[0]))
    (tmp_path/'results/handoff').mkdir(parents=True)
    manifest=tmp_path/'data.jsonl'
    row=dict(example_id='tiny-256',document_id='tiny',split='validation',answerable=True,
        length_variant=256,prefix_ids=[1,3,4,5],suffix_ids=[6,7],gold_ids=[8,2],
        answers=['8'],evidence_position=.1,evidence_positions=[1,2])
    fixture_rows=([dict(row,example_id=f'tiny-{n}',length_variant=n) for n in (256,2048,4096)]
                  if explicit_panel else [row])
    manifest_text=''.join(json.dumps(r)+'\n' for r in fixture_rows)
    manifest.write_text(manifest_text)
    config=dict(root='results/test',synthetic_manifest='data.jsonl',natural_manifest='data.jsonl',device='cpu')
    config_path=tmp_path/'config.json'
    config_path.write_text(json.dumps(config))
    campaign=tmp_path/config['root']/'campaigns/dense_mixed-v1'
    campaign.mkdir(parents=True)
    identity=dict(config=config,manifest_sha256=implementation.sha(manifest))
    (campaign/'identity.json').write_text(json.dumps(identity))
    bridge,_,_=build_bridge(None,*models,None)
    with torch.no_grad():
        for weight in bridge.mapper.weights:weight.copy_(torch.eye(16)[None])
    state=bridge.state_dict()
    for step in (0,12):
        path=campaign/'checkpoints'/f'step-{step:06d}.pt'
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(identity=identity,step=step,state=state),path)
    torch.save(dict(identity=identity,step=12,state=state),campaign/'final.pt')
    arguments=['diagnostics','--config',str(config_path),'--mode',mode,
        '--arm','dense_mixed','--max-documents','1','--steps','0,12','--max-new-tokens','2']
    if explicit_panel:
        arguments+=['--document-ids','tiny','--max-documents','0','--capture-example-ids','tiny-4096']
    monkeypatch.setattr(sys,'argv',arguments)
    implementation.main()
    name='final' if mode=='swaps' else '0-12'
    output=(next(campaign.glob(f'diagnostics-{mode}-validation-{name}-selected-*-v1'))
            if explicit_panel else campaign/f'diagnostics-{mode}-validation-{name}-d1-v1')
    value=json.loads((output/'summary.json').read_text())
    assert manifest.read_text()==manifest_text
    selected=json.loads((output/'selected-examples.json').read_text())[0]
    assert selected['prefix_ids']==row['prefix_ids'] and selected['suffix_ids']==row['suffix_ids']
    assert 'evidence_alignment' not in selected
    assert (output/'evidence-alignment.json').exists()
    assert value['status']=='complete' and value['verification']['models_unchanged']
    assert value['records']==len(fixture_rows)*(1 if mode=='swaps' else 2)
    if explicit_panel:
        assert 'outcome-selected' in value['labels']['case_selection']
    markers=list((output/'records').rglob('*.json'))
    for marker in markers:
        record=json.loads(marker.read_text())
        if explicit_panel:
            assert record['capture_requested']==record['example_id'].endswith('4096')
        assert bool(record['artifacts'])==record['capture_requested']
        if mode=='swaps':
            assert len(record['conditions'])==4
            assert sum(c['oracle_intervention'] for c in record['conditions'])==2
            assert all('reference_answer_ce' in c for c in record['conditions'])
        else:
            assert 'checkpoint replay' in record['scope']
    # Complete markers are reused; no second attempt dirs/capture overwrite.
    before={str(p):implementation.sha(p) for p in (output/'captures').rglob('*') if p.is_file()}
    implementation.main()
    after={str(p):implementation.sha(p) for p in (output/'captures').rglob('*') if p.is_file()}
    assert before==after
    marker=next(p for p in markers if json.loads(p.read_text())['capture_requested'])
    corrupt=json.loads(marker.read_text());corrupt['artifacts']=[]
    marker.write_text(json.dumps(corrupt))
    with pytest.raises(ValueError,match='required capture artifacts'):
        implementation.main()


def test_missing_natural_evidence_alignment_is_explicitly_unavailable():
    value=alignment_metadata(dict(length_variant='natural'))
    assert value['evidence_alignment_status']=='unavailable'
    assert 'must not be interpreted' in value['interpretation']
    assert alignment_metadata(dict(evidence_positions=[3,4]))['evidence_alignment_status']=='available'


def test_multiple_generation_eos_ids_leave_gold_eos_diagnostics_separate():
    from types import SimpleNamespace
    model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2,3]))
    assert generation_eos_ids(model)==[2,3]
    metrics=selected_gold_metrics(torch.randn(1,2,5),[1,2],2)
    assert 'eos_probability_after_gold' in metrics
    # A distinct generation terminator still counts as successful termination.
    assert 3 in generation_eos_ids(model)


def test_explicit_documents_override_limits_and_preserve_all_paired_rows():
    rows=[dict(example_id=f'{doc}-{n}',document_id=doc,split=split,answerable=answerable,
        length_variant=n,evidence_position=.1) for doc,split,answerable in
        [('a','validation',True),('b','validation',True),('c','train',True),('d','validation',False)]
        for n in (256,2048,4096)]
    selected=choose_rows(rows,'validation',0,document_ids=['b','a'])
    assert [r['document_id'] for r in selected]==['b']*3+['a']*3
    assert {r['length_variant'] for r in selected}=={256,2048,4096}
    for ids in (['c'],['d'],['missing'],['a','a']):
        with pytest.raises(ValueError):choose_rows(rows,'validation',1,document_ids=ids)


def test_explicit_capture_ids_target_late_failure_and_defaults_stay_same():
    rows=[dict(example_id=f'x-{n}') for n in (256,2048,4096)]
    assert [capture_selected(r,i,'swaps',1) for i,r in enumerate(rows)]==[True,False,False]
    assert [capture_selected(r,i,'evolution',1) for i,r in enumerate(rows)]==[True,True,True]
    assert [capture_selected(r,i,'swaps',1,['x-4096']) for i,r in enumerate(rows)]==[False,False,True]
    assert [capture_selected(r,i,'evolution',1,['x-4096']) for i,r in enumerate(rows)]==[False,False,True]
    assert parse_ids(' x-1, x-2 ')==['x-1','x-2'] and parse_ids(None) is None
    for text in ('','x,','x,x'):
        with pytest.raises(ValueError):parse_ids(text)
