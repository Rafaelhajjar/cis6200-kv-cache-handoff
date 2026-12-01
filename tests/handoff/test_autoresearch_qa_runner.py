import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from run_autoresearch_qa import training_order,read_rows,group_score


def rows():
    return [dict(example_id=f'{d}-{n}',document_id=f'doc-{d}',split='train',
                 length_variant=n,gold_ids=[d,99])
            for d in range(8) for n in [256,2048,4096]]


def test_length_control_changes_only_length_exposure():
    short=training_order(rows(),'lazy_short',72,17)
    mixed=training_order(rows(),'lazy_mixed',72,17)
    assert [r['document_id'] for r in short]==[r['document_id'] for r in mixed]
    assert [r['gold_ids'] for r in short]==[r['gold_ids'] for r in mixed]
    assert all(r['length_variant']==256 for r in short)
    for d in range(8):
        values=[r['length_variant'] for r in mixed if r['document_id']==f'doc-{d}']
        assert values.count(256)==values.count(2048)==values.count(4096)==3
    assert mixed==training_order(rows(),'dense_mixed',72,17)


def test_natural_training_excludes_unanswerables_and_validation():
    data=[dict(example_id=str(i),document_id=str(i),split='train' if i<4 else 'validation',
               answerable=i!=2) for i in range(6)]
    order=training_order(data,'lazy_natural',9,4)
    assert {r['example_id'] for r in order}=={'0','1','3'}
    assert order==training_order(data,'dense_natural',9,4)


def test_split_guard_catches_latent_document_leakage(tmp_path):
    data=rows()[:2]
    data[1]['split']='validation'
    p=tmp_path/'rows.jsonl'
    p.write_text('\n'.join(json.dumps(r) for r in data))
    with pytest.raises(ValueError,match='crosses splits'):
        read_rows(p)


def test_missing_length_rejected():
    with pytest.raises(ValueError,match='all lengths'):
        training_order(rows()[1:],'lazy_mixed',9,1)


def test_quality_distinguishes_retrieval_format_and_eos():
    scores=group_score([dict(length_variant=2048,em=0,f1=.5,code_present=True,terminated_with_eos=False),
                        dict(length_variant=2048,em=1,f1=1,code_present=True,terminated_with_eos=True)])
    assert scores['2048']==dict(n=2,em=.5,f1=.75,code_presence=1,eos=.5)
