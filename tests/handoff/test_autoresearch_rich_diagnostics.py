"""Tiny CPU tensor/tokenizer fixtures only; no LM allocation or model forward."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import autoresearch_rich_capture as rich
import autoresearch_rich_diagnostics as implementation


def rows():
    return [dict(example_id=eid,document_id=eid.split('-')[0],length_variant='natural',
        prefix_ids=list(map(ord,'prefix doc correct distractor')),context_text='doc correct distractor',
        suffix_ids=[1,2],gold_ids=[3,4,2],answers=['correct']) for eid in rich.CAPTURE_IDS]


def args(**changes):
    values=dict(mode='swaps',arm='lazy_natural',split='validation',checkpoint='final',
        max_new_tokens=64,capture_cases=0,quota_gib=3,capture_example_ids=','.join(rich.CAPTURE_IDS),document_ids=','.join(rich.DOCUMENT_IDS))
    values.update(changes);return SimpleNamespace(**values)


@pytest.mark.parametrize('changes',[dict(mode='evolution'),dict(arm='lazy_mixed'),dict(split='diagnostic'),
    dict(checkpoint='720'),dict(max_new_tokens=8),dict(capture_cases=1),dict(quota_gib=3.1),dict(quota_gib=0),
    dict(capture_example_ids='zxguquid-q4'),dict(capture_example_ids='zxguquid-q4,zxguquid-q4'),
    dict(document_ids='zxguquid'),dict(document_ids='zxguquid,other')])
def test_capture_request_rejects_scope_or_budget_expansion(changes):
    with pytest.raises(ValueError):rich.validate_request(args(**changes),rows())


def test_capture_request_exact_two_and_actual_prefix_gold_limits():
    assert set(rich.validate_request(args(),rows()))==set(rich.CAPTURE_IDS)
    for key,value in [('prefix_ids',list(range(1537))),('gold_ids',list(range(25)))]:
        rr=rows();rr[0][key]=value
        with pytest.raises(ValueError,match='bound'):rich.validate_request(args(),rr)
    rr=rows();rr[0]['length_variant']=256
    with pytest.raises(ValueError,match='length'):rich.validate_request(args(),rr)


class CharacterTokenizer:
    eos_token_id=151645
    def decode(self,ids,**kwargs):return ''.join(chr(i) for i in ids)
    def __call__(self,text,**kwargs):return dict(input_ids=list(map(ord,text)),offset_mapping=[(i,i+1) for i in range(len(text))])


def annotation_file(tmp_path):
    tok=CharacterTokenizer();rr=rows();entries=[]
    for r in rr:
        spans={name:rich.align_evidence(tok,{**r,'support_annotation':literal,'answers':[]})
               for name,literal in [('correct','correct'),('distractor','distractor')]}
        entries.append(dict(example_id=r['example_id'],document_id=r['document_id'],prefix_tokens=len(r['prefix_ids']),exact_descriptive_span_alignments=spans))
    path=tmp_path/'annotations.json';path.write_text(json.dumps(dict(manifest_sha256='manifest',records=entries)))
    return tok,rr,path


def test_named_span_validation_respects_actual_prefix_offsets_and_preserves_rows(tmp_path):
    tok,rr,path=annotation_file(tmp_path);before=deepcopy(rr)
    result=rich.validate_annotations(tok,rr,path,'manifest')
    assert rr==before and set(result)==set(rich.CAPTURE_IDS)
    assert all(a['annotation_file_sha256']==hashlib.sha256(path.read_bytes()).hexdigest() for a in result.values())
    corrupt=json.loads(path.read_text());corrupt['records'][0]['exact_descriptive_span_alignments']['correct']['token_indices'][0]+=1
    path.write_text(json.dumps(corrupt))
    with pytest.raises(ValueError,match='tokenizer validation'):rich.validate_annotations(tok,rr,path,'manifest')


def test_named_span_manifest_and_row_identity_must_match(tmp_path):
    tok,rr,path=annotation_file(tmp_path)
    with pytest.raises(ValueError,match='manifest'):rich.validate_annotations(tok,rr,path,'other')
    changed=deepcopy(rr);changed[0]['prefix_ids']=[99]+changed[0]['prefix_ids']
    with pytest.raises(ValueError,match='prefix'):rich.validate_annotations(tok,changed,path,'manifest')


def test_quota_prevents_write_and_counts_actual_retained_bytes(tmp_path):
    quota=rich.Quota(tmp_path,32*1024**2)
    value={'x':torch.ones(4)}
    quota.save(tmp_path/'data.pt',value)
    assert quota.check()==(tmp_path/'data.pt').stat().st_size
    with pytest.raises(RuntimeError,match='quota'):quota.save(tmp_path/'too-large.pt',{'x':torch.empty(5_000_000)})
    assert not (tmp_path/'too-large.pt').exists()
    with pytest.raises(ValueError):rich.Quota(tmp_path,rich.MAX_QUOTA+1)


def test_storage_count_deduplicates_tensor_aliases():
    tensor=torch.ones(8)
    assert rich.tensor_storage_bytes([tensor,tensor[:2]])==32


def test_prefix_caches_retained_once_and_corruption_rejected(tmp_path):
    quota=rich.Quota(tmp_path,32*1024**2);r=rows()[0]
    source=((torch.ones(1,1,3,2),torch.ones(1,1,3,2)*2),)
    native=((torch.ones(1,1,3,2)*3,torch.ones(1,1,3,2)*4),)
    path=tmp_path/'prefix-caches'/'case.pt'
    first=rich.save_prefix_caches(path,source,native,r,'identity',quota)
    size=quota.check();second=rich.save_prefix_caches(path,source,native,r,'identity',quota)
    assert first==second and quota.check()==size and len(list(path.parent.glob('*.pt')))==1
    saved=torch.load(path,weights_only=True)
    assert set(saved)=={'metadata','source_A_prefix_KV','native_B_prefix_KV'}
    source[0][0].zero_()
    assert saved['source_A_prefix_KV'][0][0].sum()>0
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='changed'):rich.save_prefix_caches(path,source,native,r,'identity',quota)


def test_primary_generation_join_requires_both_exact_tokens_and_text():
    ref=dict(prediction='Business Finland',token_ids=[1,2,3])
    rich.assert_reference_generation(dict(ref),ref)
    for changed in [dict(ref,token_ids=[1,4,3]),dict(ref,prediction='Stockholm')]:
        with pytest.raises(RuntimeError,match='original failure path'):rich.assert_reference_generation(changed,ref)


def fixture_capture(monkeypatch,drift=0):
    calls=[]
    def capture(model,ids,cache,selected,evidence,full):
        calls.append(dict(ids=list(ids),selected=list(selected),full=full))
        n=cache[0][0].shape[-2];w=torch.full((1,2,len(selected),n+len(ids)),1/(n+len(ids)))
        layers=[dict(attention_weights=w.clone(),evidence_mass=torch.zeros(1,2,len(selected)),
            residual_output=torch.ones(1,len(selected),4),query=torch.ones(1,2,len(selected),2)) for _ in range(2)]
        return torch.zeros(1,len(ids),7),layers
    monkeypatch.setattr(rich,'capture',capture)
    class Bridge:
        def eval(self):return self
        def compile(self,source,a,b,prefix):return SimpleNamespace(source_cache=source)
        def materialize(self,state):return state.source_cache
        def continue_logits(self,b,probe,state):return torch.zeros(1,len(probe),7)+drift,state
    return Bridge(),calls


def test_rich_states_full_generated_horizon_full_weights_parity_and_no_prefix_duplication(tmp_path,monkeypatch):
    bridge,calls=fixture_capture(monkeypatch)
    r=rows()[0];r['prefix_ids']=[1,2,3];r['evidence_positions']=[]
    source=tuple((torch.ones(1,1,3,2),torch.ones(1,1,3,2)) for _ in range(2))
    tokens=[4]*13+[5,6,2]
    record=dict(token_ids=tokens)
    annotation=dict(prefix_tokens=3,named_spans={'correct':{'token_indices':[0]},'distractor':{'token_indices':[1]}})
    quota=rich.Quota(tmp_path,64*1024**2)
    rich.capture_states_rich(tmp_path/'states',bridge,None,None,None,r,record,source,source,
        {'path':'only-prefix-copy.pt','sha256':'pinned'},annotation,quota)
    assert len(calls)==3 and all(c['full'] for c in calls)
    assert calls[-1]['ids']==r['suffix_ids']+tokens[:-1]
    assert len(calls[-1]['selected'])==len(tokens)==16 and calls[-1]['selected'][-1]==len(calls[-1]['ids'])-1
    saved=torch.load(tmp_path/'states/states.pt',weights_only=True)
    assert saved['source_cache'] is None and saved['native_prefix_cache'] is None
    assert saved['prefix_cache_reference']['path']=='only-prefix-copy.pt'
    assert saved['generated_selected_query_indices']==calls[-1]['selected']
    assert saved['parity']['max_abs']==0 and saved['parity']['mean_kl']==0
    metrics=json.loads((tmp_path/'states/named-span-metrics.json').read_text())
    assert len(metrics['generated_mapped'][0]['named_span_attention_mass']['correct']['per_query_mean_heads'])==16
    assert saved['row']['length_variant']=='natural'


def test_rich_capture_keeps_parent_parity_rejection(tmp_path,monkeypatch):
    bridge,_=fixture_capture(monkeypatch,drift=.1)
    r=rows()[0];source=((torch.ones(1,1,3,2),torch.ones(1,1,3,2)),)*2
    with pytest.raises(RuntimeError,match='Materialization parity failed'):
        rich.capture_states_rich(tmp_path,bridge,None,None,None,r,{'token_ids':[1,2]},source,source,{},
            {'prefix_tokens':3,'named_spans':{}},rich.Quota(tmp_path,32*1024**2))


def test_span_mass_uses_full_weights_including_positions_outside_top16():
    w=torch.full((1,2,3,20),.05)
    values=rich.span_metrics([dict(attention_weights=w)],dict(prefix_tokens=20,named_spans={'fact':dict(token_indices=[18,19])}))
    assert values[0]['named_span_attention_mass']['fact']['per_query_mean_heads']==pytest.approx([.1]*3)
    with pytest.raises(ValueError,match='full attention'):rich.span_metrics([{}],{'named_spans':{}})


def test_parent_swap_scoring_and_inference_expressions_remain_identical():
    root=Path(__file__).resolve().parents[2]
    parent=ast.parse((root/'scripts/autoresearch_diagnostics.py').read_text())
    new=ast.parse((root/'scripts/autoresearch_rich_diagnostics.py').read_text())
    for name in ['assemble_swap','selected_gold_metrics','reference_metrics','generation_eos_ids','alignment_metadata','choose_rows']:
        a=next(n for n in parent.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
        b=next(n for n in new.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
        assert ast.dump(a)==ast.dump(b),name
    def calls(tree,name):return [ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==name]
    assert calls(parent,'native_generate')==calls(new,'native_generate')
    assert calls(parent,'reference_metrics')==calls(new,'reference_metrics')


def test_rich_resume_empty_or_changed_reference_rejected(tmp_path):
    r=dict(rows()[0],evidence_positions=[],evidence_alignment={})
    with pytest.raises(ValueError):implementation.validate_record({'identity_sha256':'id','artifacts':[]},'id',
        mode='swaps',row=r,checkpoint='final',step=720,require_artifacts=True,annotation_sha='ann')


def test_versioned_main_end_to_end_saved_tensor_fixtures_and_strict_resume(tmp_path,monkeypatch):
    """Execute all orchestration with tensor stubs, never a language model."""
    root=tmp_path;base=root/'models-base';rr=rows()
    for i,r in enumerate(rr):
        r.update(split='validation',answerable=True,question='question',support_annotation='correct',suffix_ids=[10+i],gold_ids=[3,4,151645],answers=['correct'])
    config=dict(root='results/test',natural_manifest='data.jsonl',device='cpu')
    manifest=root/'data.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in rr))
    cp=root/'config.json';cp.write_text(json.dumps(config))
    campaign=root/'results/test/campaigns/lazy_natural-v1';campaign.mkdir(parents=True)
    identity=dict(config=config,manifest_sha256=implementation.sha(manifest))
    (campaign/'identity.json').write_text(json.dumps(identity))
    torch.save(dict(identity=identity,step=720,state={}),campaign/'final.pt')
    (root/'results/handoff').mkdir(parents=True)
    references={}
    for i,r in enumerate(rr):
        path=campaign/(r['example_id']+'.json');value=dict(prediction='correct',token_ids=[3+i,4,151645])
        path.write_text(json.dumps(value));references[r['example_id']]={**value,'path':str(path.relative_to(root)),'sha256':implementation.sha(path)}
    tok=CharacterTokenizer();ann=root/'annotations.json';entries=[]
    for r in rr:
        expected=rich.align_evidence(tok,{**r,'support_annotation':'correct','answers':[]})
        entries.append(dict(example_id=r['example_id'],document_id=r['document_id'],prefix_tokens=len(r['prefix_ids']),exact_descriptive_span_alignments={'correct':expected}))
    ann.write_text(json.dumps(dict(manifest_sha256=implementation.sha(manifest),records=entries)))
    modelcfg=dict(num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=2,hidden_size=4,vocab_size=8)
    for role in ('source','target'):
        path=base/'input-snapshot/models'/role;path.mkdir(parents=True);(path/'config.json').write_text(json.dumps(modelcfg))
    code=['scripts/autoresearch_rich_diagnostics.py','scripts/run_autoresearch_qa.py','scripts/capture_reader_failures.py',
        'scripts/autoresearch_dense_reader.py','scripts/autoresearch_evidence.py','scripts/qa_lazy_reader.py',
        'scripts/no_distillation_chunked_reader.py','scripts/no_distillation_batched_reader.py','scripts/run_no_distillation_comparison.py',
        'scripts/run_lazy_qa_gate.py','src/cis6200_llm_research/handoff/models.py',
        'src/cis6200_llm_research/handoff/architecture_routed_lazy.py','scripts/autoresearch_rich_capture.py',
        'scripts/autoresearch_diagnostics.py','scripts/autoresearch_wrong_document.py']
    for name in code:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# tensor-only fixture; not executed\n')
    monkeypatch.setattr(implementation,'ROOT',root);monkeypatch.setattr(implementation,'BASE',base)
    monkeypatch.setattr(implementation,'__file__',str(root/code[0]))
    monkeypatch.setattr(implementation,'select_rows',lambda value:value)
    monkeypatch.setattr(implementation,'load_reference',lambda *a,**kw:(identity,campaign/'final.pt',references,{},dict(label='final',selected_step=720,training_completed_step=720)))
    monkeypatch.setattr(implementation,'prompt',lambda tok,context,question:(next(r for r in rr if r['context_text']==context)['prefix_ids'],[10]))
    # Give the second question a distinguishable context while retaining literal offsets.
    rr[1]['context_text']='doc correct distractor';rr[1]['suffix_ids']=[10]
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rr))
    identity['manifest_sha256']=implementation.sha(manifest);(campaign/'identity.json').write_text(json.dumps(identity));torch.save(dict(identity=identity,step=720,state={}),campaign/'final.pt')
    annvalue=json.loads(ann.read_text());annvalue['manifest_sha256']=implementation.sha(manifest);ann.write_text(json.dumps(annvalue))
    class Model:
        def __init__(self,role):self.role=role;self.device=SimpleNamespace(type='cpu');self.generation_config=SimpleNamespace(eos_token_id=[151645,151643])
        def to(self,device):return self
    models={role:Model(role) for role in ('source','target')}
    monkeypatch.setattr(implementation.AutoModelForCausalLM,'from_pretrained',lambda path,**kw:models[Path(path).name])
    monkeypatch.setattr(implementation.AutoTokenizer,'from_pretrained',lambda *a,**kw:tok)
    monkeypatch.setattr(implementation,'freeze',lambda model:model)
    monkeypatch.setattr(implementation,'parameter_hash',lambda value:implementation.MODEL_HASHES[value.role] if hasattr(value,'role') else 'adapter')
    bridge,calls=fixture_capture(monkeypatch)
    bridge.load_state_dict=lambda state:None
    bridge.requires_grad_=lambda flag:bridge
    class Reader:
        def clear(self):pass
    monkeypatch.setattr(implementation,'make_bridge',lambda *a:(bridge,Reader(),None))
    monkeypatch.setattr(implementation,'prefill',lambda model,ids:tuple((torch.ones(1,1,len(ids),2),torch.ones(1,1,len(ids),2)) for _ in range(2)))
    monkeypatch.setattr(implementation,'capture',rich.capture)
    monkeypatch.setattr(implementation,'reference_metrics',lambda model,row,cache,eos:dict(reference_answer_ce=1.,first_answer_ce=1.,eos_probability_after_gold=.5,gold_token_nll=[1.]*len(row['gold_ids']),first_token_top10=[{'token_id':3,'probability':.5}]))
    # The main test uses the same pinned continuation for both questions.
    for r in rr:
        references[r['example_id']]['token_ids']=[3,4,151645]
        path=root/references[r['example_id']]['path'];path.write_text(json.dumps(dict(prediction='correct',token_ids=[3,4,151645])))
        references[r['example_id']]['sha256']=implementation.sha(path)
    monkeypatch.setattr(implementation,'native_generate',lambda *a:('correct',[3,4,151645],None,{}))
    argv=['rich','--config',str(cp),'--mode','swaps','--arm','lazy_natural','--document-ids',','.join(rich.DOCUMENT_IDS),
        '--capture-example-ids',','.join(rich.CAPTURE_IDS),'--annotations',str(ann),'--diagnostic-tag','tensor-fixture']
    monkeypatch.setattr(sys,'argv',argv)
    implementation.main()
    output=next(campaign.glob('diagnostics-rich-*'))
    summary=json.loads((output/'summary.json').read_text());storage=json.loads((output/'storage.json').read_text())
    assert summary['status']=='complete' and summary['records']==2
    assert all(summary['verification'][key] for key in ('models_unchanged','adapters_unchanged','pinned_inputs_unchanged','code_unchanged'))
    assert len(list((output/'prefix-caches').rglob('*.pt')))==2
    assert storage['actual_retained_bytes']==rich.disk_bytes(output)
    markers=list((output/'records').rglob('*.json'));assert len(markers)==2
    for path in markers:
        value=json.loads(path.read_text());assert value['primary_generation_exact_match']
        assert len(value['conditions'])==4 and len(value['artifacts'])>=8
    before={str(p):implementation.sha(p) for p in (output/'captures').rglob('*') if p.is_file()}
    implementation.main()
    after={str(p):implementation.sha(p) for p in (output/'captures').rglob('*') if p.is_file()}
    assert before==after
    bad=json.loads(markers[0].read_text());bad['named_annotations_sha256']='wrong';markers[0].write_text(json.dumps(bad))
    monkeypatch.setattr(implementation.AutoModelForCausalLM,'from_pretrained',lambda *a,**kw:pytest.fail('Corrupt resume allocated an LM'))
    with pytest.raises(ValueError,match='identity metadata'):implementation.main()
    monkeypatch.setattr(sys,'argv',argv+['--preflight-only'])
    implementation.main() # same allocator prohibition: saved/tokenizer preflight only
    monkeypatch.setattr(implementation.AutoModelForCausalLM,'from_pretrained',lambda path,**kw:models[Path(path).name])
    bad_argv=list(argv);bad_argv[-1]='different-primary'
    monkeypatch.setattr(sys,'argv',bad_argv)
    monkeypatch.setattr(implementation,'native_generate',lambda *a:('wrong path',[5,6,151645],None,{}))
    with pytest.raises(RuntimeError,match='original failure path'):implementation.main()
    wrong_output=next(campaign.glob('diagnostics-rich-*different-primary'))
    assert not list((wrong_output/'prefix-caches').glob('**/*.pt'))
