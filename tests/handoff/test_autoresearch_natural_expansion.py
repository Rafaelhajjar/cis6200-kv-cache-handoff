"""Exclusion order and complete document families matter before any training."""
import random
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from prepare_autoresearch_natural_expansion import select_families
from autoresearch_qa_data import digest


class Tokenizer:
    eos_token_id=999999
    def encode(self,text,**kwargs):
        assert 'PROTECTED_CONTEXT' not in text
        return [ord(c) for c in text]
    def decode(self,ids,**kwargs):return ''.join(chr(i) for i in ids)
    def apply_chat_template(self,messages,add_generation_prompt=False,**kwargs):
        return self.encode(''.join(m['role']+':'+m['content']+'\n' for m in messages)+('assistant:' if add_generation_prompt else ''))


def family(doc,long_answer=False):
    rows=[dict(document_id=doc,question_id=f'{doc}-q{i}',question=f'Question {i}?',
        answer='A',long_answer='support',document_topic='topic',document_path=doc+'.pdf') for i in range(5)]
    rows[-1].update(answer='UNANSWERABLE',long_answer='NA')
    if long_answer:rows[0]['answer']='This answer exceeds the limit'
    return rows


def test_metadata_and_hash_exclusion_precede_tokenization_and_qa_decode():
    indices={d:list(range(5)) for d in ['protected','alias','safea','safeb']}
    context_calls=[];qa_calls=[]
    def context(doc):
        assert doc!='protected'
        context_calls.append(doc)
        return b'PROTECTED_CONTEXT' if doc=='alias' else ('safe context '+doc).encode()
    def questions(doc):
        assert doc not in ['protected','alias']
        qa_calls.append(doc)
        return family(doc)
    rows,docs,stats=select_families(indices,context,questions,Tokenizer(),{'protected'},{digest(b'PROTECTED_CONTEXT')},count=2,seed=0)
    assert set(docs)=={'safea','safeb'} and len(rows)==8
    assert stats['source_families_excluded_by_id']==1 and stats['families_excluded_by_context_hash']==1
    assert 'protected' not in context_calls and set(qa_calls)=={'safea','safeb'}
    assert all(r['split']=='train' and r['answerable'] for r in rows)


def test_selection_is_deterministic_and_retains_all_answerable_questions():
    indices={d:list(range(5)) for d in ['a','b','c','d']}
    args=(indices,lambda d:('context '+d).encode(),family,Tokenizer(),set(),set())
    first=select_families(*args,count=2,seed=18)
    second=select_families(*args,count=2,seed=18)
    assert first==second
    rows,docs,stats=first
    assert len(docs)==2 and len(rows)==8 and stats['selected_unanswerable_questions_not_emitted']==2
    assert all(r['gold_ids'][-1]==Tokenizer.eos_token_id for r in rows)


def test_long_answer_rejects_entire_family_instead_of_silently_dropping_question():
    indices={d:list(range(5)) for d in ['long','safe']}
    rows,docs,stats=select_families(indices,lambda d:b'context',lambda d:family(d,long_answer=d=='long'),
        Tokenizer(),set(),set(),count=1,seed=0,max_gold_tokens=8)
    assert docs==['safe'] and len(rows)==4
    assert stats['families_excluded_gold_length']==1


def test_overlong_context_is_rejected_before_question_decode():
    indices={d:list(range(5)) for d in ['long','safe']}
    def questions(doc):
        assert doc!='long'
        return family(doc)
    rows,docs,stats=select_families(indices,lambda d:b'x'*100 if d=='long' else b'short',questions,
        Tokenizer(),set(),set(),count=1,seed=0,max_document_tokens=10)
    assert docs==['safe'] and stats['families_excluded_document_length']==1


def test_incomplete_family_and_insufficient_eligible_documents_are_rejected():
    with pytest.raises(ValueError,match='exactly five'):
        select_families({'a':[1]},lambda d:b'context',family,Tokenizer(),set(),set(),count=1)
    with pytest.raises(ValueError,match='Only 0'):
        select_families({'a':list(range(5))},lambda d:b'context',family,Tokenizer(),{'a'},set(),count=1)
