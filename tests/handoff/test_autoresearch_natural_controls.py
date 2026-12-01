"""No pretrained files, accelerators or language-model forwards in these tests."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import autoresearch_natural_controls as controls


class Tokenizer:
    def encode(self,text,**kwargs):return list(text.encode())
    def decode(self,ids,**kwargs):return bytes(ids).decode()
    def apply_chat_template(self,messages,add_generation_prompt=False,**kwargs):
        text=''.join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
        return self.encode(text+('<assistant>\n' if add_generation_prompt else ''))


def row():
    return dict(example_id='safe-q1',document_id='safe',split='validation',answerable=True,
                length_variant='natural',context_text='SECRET_DOCUMENT The answer is Paris.',
                question='Which city?',answers=['Paris'],prefix_ids=[90,91],suffix_ids=[92,93])


def test_no_context_reconstructs_system_question_only_not_document_suffix():
    value=row();ids=controls.no_context_suffix(Tokenizer(),value)
    text=Tokenizer().decode(ids)
    assert 'Answer the question using the document.' in text
    assert 'Question:\nWhich city?' in text
    assert 'SECRET_DOCUMENT' not in text and 'Document:\n' not in text
    assert ids!=value['suffix_ids']
    assert ids==controls.prompt(Tokenizer(),None,value['question'])[1]


def test_selection_is_answerable_validation_only():
    value=row()
    selected=controls.select_rows([value,dict(value,example_id='train',split='train'),
        dict(value,example_id='test',split='test'),dict(value,example_id='na',answerable=False)])
    assert selected==[value]
    with pytest.raises(ValueError,match='unique'):
        controls.select_rows([value,value])


def record_fixture():
    value=row();noctx=controls.no_context_suffix(Tokenizer(),value)
    conditions=[]
    for method in controls.METHODS:
        conditions.append(dict(method=method,answers=['Paris'],prediction='Paris',token_ids=[151643],
            valid_termination=True,gold_eos_151645=False,cap_stop=False,em=1.,f1=1.,
            prefix_token_count=0 if method=='no_context_B' else 2,
            question_only_suffix_ids=noctx if method=='no_context_B' else None,
            cache_is_none=method=='no_context_B'))
    return value,noctx,dict(identity_sha256='id',example_id=value['example_id'],document_id=value['document_id'],conditions=conditions)


def test_resume_requires_all_conditions_canonical_noctx_and_rescores():
    value,noctx,record=record_fixture();stops={'source':{151643,151645},'target':{151643,151645}}
    assert controls.validate_record(record,value,'id',noctx,stops,64)==record
    for mutation in ['empty','cache','score','cap']:
        bad=copy.deepcopy(record)
        if mutation=='empty':bad['conditions']=[]
        elif mutation=='cache':bad['conditions'][2]['cache_is_none']=False
        elif mutation=='score':bad['conditions'][0]['f1']=0.
        else:bad['conditions'][0]['cap_stop']=True
        with pytest.raises(ValueError):controls.validate_record(bad,value,'id',noctx,stops,64)


def test_summary_keeps_native_and_noctx_distinct_and_document_weighted():
    _,_,record=record_fixture()
    summary=controls.summarize([record])
    assert set(summary)==set(controls.METHODS)
    assert summary['no_context_B']['questions']==1
    assert summary['native_B']['question_weighted']['valid_termination']==1.
    assert summary['native_B']['question_weighted']['gold_eos_151645']==0.


def test_full_cli_fake_models_proves_noctx_none_cache_and_resume_is_immutable(tmp_path,monkeypatch):
    class Model:
        def __init__(self,name):
            self.name=name;self.device=torch.device('cpu')
            self.generation_config=SimpleNamespace(eos_token_id=[151645,151643])
        def to(self,device):return self
    models={role:Model(role) for role in ['source','target']}
    monkeypatch.setattr(controls,'ROOT',tmp_path)
    monkeypatch.setattr(controls,'BASE',tmp_path/'models')
    monkeypatch.setattr(controls,'freeze',lambda m:m)
    monkeypatch.setattr(controls,'parameter_hash',lambda m:controls.EXPECTED_MODEL_HASHES[m.name])
    monkeypatch.setattr(controls.AutoModelForCausalLM,'from_pretrained',lambda path,**kw:models[Path(path).name])
    monkeypatch.setattr(controls.AutoTokenizer,'from_pretrained',lambda *a,**kw:Tokenizer())
    calls=[]
    monkeypatch.setattr(controls,'prefill',lambda model,ids:('cache',model.name,tuple(ids)))
    def generate(model,tok,suffix,cache,limit):
        calls.append((model.name,tuple(suffix),cache))
        return 'Paris',[151643],None,dict(query_first_token_seconds=.1,generation_seconds=.1)
    monkeypatch.setattr(controls,'native_generate',generate)
    (tmp_path/'results/handoff').mkdir(parents=True)
    value=row();manifest=tmp_path/'data.jsonl';manifest.write_text(json.dumps(value)+'\n')
    config=tmp_path/'config.json';config.write_text(json.dumps(dict(device='cpu',root='results/sprint',natural_manifest='data.jsonl',evaluation={'max_new_tokens':64})))
    dependencies=['scripts/autoresearch_natural_controls.py','scripts/run_no_distillation_comparison.py',
        'src/cis6200_llm_research/handoff/models.py','src/cis6200_llm_research/handoff/data.py',
        'src/cis6200_llm_research/handoff/common.py']
    for name in dependencies:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# identity fixture\n')
    monkeypatch.setattr(controls,'__file__',str(tmp_path/dependencies[0]))
    monkeypatch.setattr(sys,'argv',['controls','--config',str(config)])
    controls.main()
    assert len(calls)==3
    assert calls[0][0]=='source' and calls[0][2][1]=='source'
    assert calls[1][0]=='target' and calls[1][2][1]=='target'
    assert calls[2][0]=='target' and calls[2][2] is None
    assert tuple(controls.no_context_suffix(Tokenizer(),value))==calls[2][1]
    folder=tmp_path/'results/sprint/control-panels/natural-validation-natural-controls-v1'
    result=json.loads((folder/'summary.json').read_text())
    assert result['status']=='complete' and result['conditions']==3
    assert result['verification']['models_unchanged']
    controls.main()
    assert len(calls)==3  # All three conditions reused, no additional forward.
    marker=next((folder/'records').glob('*.json'))
    damaged=json.loads(marker.read_text());damaged['conditions']=[];marker.write_text(json.dumps(damaged))
    with pytest.raises(ValueError,match='exactly'):
        controls.main()
