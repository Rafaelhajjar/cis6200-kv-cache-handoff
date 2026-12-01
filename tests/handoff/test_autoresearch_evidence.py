"""Exact character/token evidence alignment, including Unicode and boundaries."""
from pathlib import Path
import copy
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from autoresearch_evidence import align_evidence


class CharacterTokenizer:
    """Deterministic token offsets with explicit special-token boundaries."""
    special={'<S>':1,'</S>':2}
    def __call__(self,text,**kwargs):
        ids,offsets=[],[]
        i=0
        while i<len(text):
            found=next((x for x in self.special if text.startswith(x,i)),None)
            end=i+len(found) if found else i+1
            ids.append(self.special[found] if found else ord(text[i])+100)
            offsets.append((i,end));i=end
        return dict(input_ids=ids,offset_mapping=offsets)
    def decode(self,ids,**kwargs):
        special={v:k for k,v in self.special.items()}
        return ''.join(special[x] if x in special else chr(x-100) for x in ids)


def row_for(context,support=None,answers=None):
    tok=CharacterTokenizer()
    text='<S>System answer UNKNOWN.</S><S>Document:\n'+context+'</S>'
    row=dict(context_text=context,prefix_ids=tok(text)['input_ids'],support_annotation=support,
             answers=answers or [])
    return tok,row,text


def test_unicode_exact_support_span_maps_actual_prefix_tokens_without_mutation():
    tok,row,text=row_for('Naïve café 🧪 — code Ω42.','café 🧪',['Ω42'])
    before=copy.deepcopy(row)
    result=align_evidence(tok,row)
    assert result['status']=='available' and result['strategy']=='exact_support_annotation'
    span=result['spans'][0]
    assert text[span['char_start']:span['char_end']]=='café 🧪'
    assert tok.decode([row['prefix_ids'][i] for i in result['token_indices']])=='café 🧪'
    assert row==before


def test_missing_support_uses_exact_answer_and_preserves_multiple_occurrences():
    tok,row,text=row_for('The code is 42; backup code is 42.',['not in this document'],['42'])
    result=align_evidence(tok,row)
    assert result['strategy']=='exact_answer_literal' and result['exact_matches']==2
    assert result['ambiguous_multiple_matches']
    assert all(span['text']=='42' for span in result['spans'])


def test_special_token_boundary_cannot_match_annotation_outside_document():
    tok,row,text=row_for('The exact code is Ω42.',None,['Ω42'])
    result=align_evidence(tok,row)
    assert result['status']=='available'
    assert all(text[span['char_start']:span['char_end']]=='Ω42' for span in result['spans'])
    row['support_annotation']='Ω42.</S>'
    row['answers']=[]
    assert align_evidence(tok,row)['status']=='unavailable'
    # System instruction UNKNOWN is outside the exact context boundary.
    row['support_annotation']=None;row['answers']=['UNKNOWN']
    assert align_evidence(tok,row)['status']=='unavailable'


def test_exact_answer_is_not_a_fragment_of_a_different_word_or_number():
    tok,row,_=row_for('There were 1420 records and names ALPHA.','missing',['42','ALP'])
    assert align_evidence(tok,row)['status']=='unavailable'


def test_absent_literal_context_or_roundtrip_stays_unavailable():
    tok,row,_=row_for('No supporting fact here.',None,['absent'])
    assert align_evidence(tok,row)['reason']=='no_exact_support_or_answer_literal'
    row['context_text']='Different context'
    assert align_evidence(tok,row)['reason']=='exact_context_not_present_in_decoded_prefix'
    row['context_text']='No supporting fact here.'
    class Mismatch(CharacterTokenizer):
        def __call__(self,text,**kwargs):
            result=super().__call__(text,**kwargs)
            result['input_ids']=result['input_ids']+[999]
            return result
    assert align_evidence(Mismatch(),row)['reason']=='decoded_prefix_does_not_round_trip'


def test_missing_offsets_and_empty_prefix_do_not_invent_positions():
    tok,row,_=row_for('Fact exists.','Fact exists.')
    class Slow(CharacterTokenizer):
        def __call__(self,*args,**kwargs):raise NotImplementedError('no offsets')
    assert align_evidence(Slow(),row)['reason']=='tokenizer_offsets_unavailable'
    assert align_evidence(tok,dict(prefix_ids=[]))['token_indices']==[]


def test_real_local_tokenizer_unicode_and_special_boundaries():
    from transformers import AutoTokenizer
    base=Path(__file__).resolve().parents[2]/'results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target'
    if not (base/'tokenizer.json').exists():pytest.skip('Local frozen tokenizer unavailable')
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    context='A café report 🧪 says the exact label is Ω42.\n'
    text='<|im_start|>system\nAnswer briefly.<|im_end|>\n<|im_start|>user\nDocument:\n'+context+'<|im_end|>\n'
    row=dict(prefix_ids=tok.encode(text,add_special_tokens=False),context_text=context,
        support_annotation='café report 🧪',answers=['Ω42'])
    result=align_evidence(tok,row)
    assert result['status']=='available'
    assert all(0<=i<len(row['prefix_ids']) for i in result['token_indices'])
    assert result['spans'][0]['text']=='café report 🧪'
