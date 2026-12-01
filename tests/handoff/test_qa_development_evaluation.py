"""Probe selection must not alter evaluation targets or conflate F1 with truth."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from evaluate_lazy_qa_development import capture_group,gold_probe


def test_capture_groups_keep_lengths_and_overlap_labels_separate():
    assert capture_group(dict(source_name='synthetic_debug',length_variant=256),dict(em=1))=='synthetic_256_exact'
    assert capture_group(dict(source_name='synthetic_debug',length_variant=4096),dict(em=0))=='synthetic_4096_not_exact'
    assert capture_group(dict(source_name='repliqa'),dict(f1=.5))=='natural_high_overlap'
    assert capture_group(dict(source_name='repliqa'),dict(f1=.49))=='natural_low_overlap'


def test_truncated_reference_probe_does_not_invent_an_eos_target():
    class Tokenizer:
        eos_token_id=99
        def encode(self,s,add_special_tokens=False):return [int(i) for i in s.split()]
    row=dict(answers=['1 2 3 4'],suffix_ids=[8,9])
    probe,gold,truncated=gold_probe(Tokenizer(),row,2)
    assert truncated and gold==[1,2] and probe==[8,9,1]
    probe,gold,truncated=gold_probe(Tokenizer(),row,4)
    assert not truncated and gold==[1,2,3,4,99] and probe==[8,9,1,2,3,4]
