"""CPU-only position-control invariants and frozen-checkpoint/evaluation guards."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import autoresearch_qa_data as original
import autoresearch_fact_position_data as data
import evaluate_autoresearch_fact_position as evaluation


class Tokenizer:
    eos_token_id=999999
    def encode(self,text,**kwargs):return [ord(x) for x in text]
    def decode(self,ids,**kwargs):return ''.join(chr(x) for x in ids)
    def __call__(self,text,**kwargs):return dict(input_ids=self.encode(text),offset_mapping=[(i,i+1) for i in range(len(text))])
    def apply_chat_template(self,messages,add_generation_prompt=False,**kwargs):
        text=''.join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
        return self.encode(text+('<assistant>\n' if add_generation_prompt else ''))


@pytest.fixture
def sources():
    return [r for r in original.build_synthetic_rows(Tokenizer(),split_counts={'validation':7},lengths=(4096,)) if r['example_id'] in data.SOURCE_IDS]


@pytest.fixture
def rows(sources):return data.build_rows(Tokenizer(),sources)


def record(row,method='lazy_mixed',tokens=None,prediction=None):
    tokens=[1,151645] if tokens is None else tokens
    prediction=row['answer'] if prediction is None else prediction
    result={k:row[k] for k in ('example_id','document_id','source_example_id','evidence_position','prefix_token_sha256','context_sha256')}
    result.update(evaluation_identity_sha256='eval',training_checkpoint_sha256='checkpoint',method=method,
                  answers=row['answers'],prediction=prediction,token_ids=tokens,
                  **evaluation.prediction_metrics(prediction,tokens,row['answer']))
    return result


def test_move_fact_only_preserves_exact_source_filler_prompt_gold_and_lengths(sources,rows):
    assert rows==data.build_rows(Tokenizer(),sources)
    assert data.validate_rows(rows)['rows']==15 and data.validate_rows(rows)['independent_families']==3
    for source in sources:
        family=[r for r in rows if r['source_example_id']==source['example_id']]
        assert {r['evidence_position'] for r in family}==set(data.FRACTIONS)
        assert len({r['context_sha256'] for r in family})==5
        assert len({r['filler_text_sha256'] for r in family})==1
        for row in family:
            assert row['question']==source['question'] and row['project']==source['project']
            assert row['gold_ids']==source['gold_ids'] and row['suffix_ids']==source['suffix_ids']
            assert row['context_token_count']==source['context_token_count']
            assert len(row['prefix_ids'])==len(source['prefix_ids'])
        anchor=next(r for r in family if r['evidence_position']==source['evidence_position'])
        assert anchor['context_text']==source['context_text'] and anchor['prefix_ids']==source['prefix_ids']


@pytest.mark.parametrize('mutation,match',[
    (lambda r:r.update(split='train'),'diagnostic'),
    (lambda r:r.update(context_token_count=r['context_token_count']+1),'token count'),
    (lambda r:r['prefix_ids'].__setitem__(0,123456),'Prefix token hash'),
    (lambda r:r.update(question='Changed question'),'question/answer'),
    (lambda r:r.update(answer='99999999'),'question/answer'),
    (lambda r:r.update(context_text=r['context_text']+' '),'context hash'),
])
def test_corrupt_position_control_is_rejected(rows,mutation,match):
    broken=copy.deepcopy(rows);mutation(broken[0])
    with pytest.raises(ValueError,match=match):data.validate_rows(broken)


def test_wrong_source_or_missing_position_is_rejected(sources,rows):
    with pytest.raises(ValueError,match='Exactly original'):data.build_rows(Tokenizer(),sources[:-1])
    broken=copy.deepcopy(sources);broken[0]['context_text']+=' '
    with pytest.raises(ValueError,match='frozen filler'):data.build_rows(Tokenizer(),broken)
    with pytest.raises(ValueError,match='Exactly15'):data.validate_rows(rows[:-1])
    broken=copy.deepcopy(rows);broken[0]['evidence_position']=.99
    with pytest.raises(ValueError,match='positions'):data.validate_rows(broken)


def test_both_valid_eos_and_strict_formatting_are_distinct(rows):
    row=rows[0]
    alternate=record(row,tokens=[1,151643],prediction=row['answer']+'.')
    evaluation.validate_record(alternate,row,'lazy_mixed','eval','checkpoint')
    assert alternate['terminated_with_eos'] and not alternate['gold_eos_151645'] and alternate['alternate_stop_151643']
    assert alternate['strict_em']==0 and alternate['em']==1 and alternate['code_present']
    capped=record(row,tokens=[1]*64,prediction='wrong')
    evaluation.validate_record(capped,row,'lazy_mixed','eval','checkpoint')
    assert capped['cap_stop'] and not capped['terminated_with_eos']
    with pytest.raises(ValueError,match='Short generation'):
        evaluation.validate_record(record(row,tokens=[1,2]),row,'lazy_mixed','eval','checkpoint')


def test_prediction_identity_decode_scores_and_interior_stop_are_checked(rows):
    row=rows[0];value=record(row)
    for identity,checkpoint in [('wrong','checkpoint'),('eval','wrong')]:
        with pytest.raises(ValueError,match='identity differs'):evaluation.validate_record(value,row,'lazy_mixed',identity,checkpoint)
    with pytest.raises(ValueError,match='decode'):evaluation.validate_record(value,row,'lazy_mixed','eval','checkpoint',lambda t:'other')
    wrong=dict(value,strict_em=0)
    with pytest.raises(ValueError,match='derived'):evaluation.validate_record(wrong,row,'lazy_mixed','eval','checkpoint')
    with pytest.raises(ValueError,match='token sequence'):
        evaluation.validate_record(record(row,tokens=[151643,151645]),row,'lazy_mixed','eval','checkpoint')


def test_resume_accepts_partial_but_summary_demands_full15_by_method(rows,tmp_path):
    method='lazy_mixed';folder=tmp_path/'predictions'/method;folder.mkdir(parents=True)
    (folder/(rows[0]['example_id']+'.json')).write_text(json.dumps(record(rows[0])))
    partial=evaluation.read_records(folder.parent,rows,[method],'eval','checkpoint')
    assert len(partial)==1
    with pytest.raises(ValueError,match='coverage'):evaluation.summarize(rows,[method],partial)
    full={(m,r['example_id']):record(r,m) for m in [method,'native_A','native_B'] for r in rows}
    summary=evaluation.summarize(rows,[method,'native_A','native_B'],full)
    assert summary['descriptive_only'] and summary['independent_families']==3
    assert summary['quality']['native_B']['all']['rows']==15
    assert all(summary['quality'][method][str(f)]['rows']==3 for f in data.FRACTIONS)
    (folder/'unexpected.json').write_text('{}')
    with pytest.raises(ValueError,match='Unexpected saved example'):evaluation.read_records(folder.parent,rows,[method],'eval','checkpoint')


def test_checkpoint_remains_original_training_identity_not_eval_override():
    config=dict(synthetic_manifest='original-training.jsonl',training={'steps':720})
    identity=dict(arm='lazy_mixed',tag='v1',config=config)
    saved=dict(identity=copy.deepcopy(identity),step=720,state={'maps':1})
    evaluation.verify_checkpoint(saved,identity,'lazy_mixed','v1',config)
    changed=copy.deepcopy(config);changed['synthetic_manifest']='new-position-evaluation.jsonl'
    with pytest.raises(ValueError,match='training arm/tag/config'):evaluation.verify_checkpoint(saved,identity,'lazy_mixed','v1',changed)
    saved['step']=120
    with pytest.raises(ValueError,match='final720'):evaluation.verify_checkpoint(saved,identity,'lazy_mixed','v1',config)


def test_eval_manifest_is_separate_and_recipe_override_is_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(evaluation,'ROOT',tmp_path)
    campaign=tmp_path/'campaign';campaign.mkdir()
    original=tmp_path/'original.jsonl';original.write_text('original training bytes')
    checkpoint=campaign/'final.pt';checkpoint.write_bytes(b'checkpoint bytes, never deserialized in test')
    manifest=tmp_path/'position.jsonl';manifest.write_text('different evaluation bytes')
    config=dict(synthetic_manifest='original.jsonl',training={'steps':720})
    identity=dict(arm='lazy_mixed',tag='v1',config=config,manifest_sha256=evaluation.file_sha(original))
    (campaign/'identity.json').write_text(json.dumps(identity));(campaign/'environment.json').write_text('{}')
    preparation=tmp_path/'preparation.json'
    prep=dict(panel_kind=data.PANEL_KIND,manifest={'sha256':evaluation.file_sha(manifest)},
              source_manifest='original.jsonl',source_manifest_sha256=evaluation.file_sha(original))
    preparation.write_text(json.dumps(prep))
    value=evaluation.build_identity(config,identity,campaign,checkpoint,manifest,preparation,['lazy_mixed'],'position-v1',[])
    assert value['training_config']==config and value['evaluation_manifest']=='position.jsonl'
    assert value['training_manifest_sha256']!=value['evaluation_manifest_sha256']
    changed=copy.deepcopy(config);changed['synthetic_manifest']='position.jsonl'
    with pytest.raises(ValueError,match='exact original training config'):
        evaluation.build_identity(changed,identity,campaign,checkpoint,manifest,preparation,['lazy_mixed'],'position-v1',[])
    manifest.write_text('changed evaluation bytes')
    with pytest.raises(ValueError,match='manifest/provenance'):
        evaluation.build_identity(config,identity,campaign,checkpoint,manifest,preparation,['lazy_mixed'],'position-v1',[])
