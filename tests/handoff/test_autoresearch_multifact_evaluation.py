"""Pure CPU checks for shared-prefix evaluation, coverage, scoring and resumption."""
from collections import defaultdict
import copy
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
import autoresearch_multifact_data as data
import evaluate_autoresearch_multifact as evaluation


class Tokenizer:
    eos_token_id=999999
    def encode(self,text,**kwargs):return [ord(x) for x in text]
    def decode(self,ids,**kwargs):return "".join(chr(i) for i in ids)
    def __call__(self,text,**kwargs):
        return dict(input_ids=self.encode(text),offset_mapping=[(i,i+1) for i in range(len(text))])
    def apply_chat_template(self,messages,add_generation_prompt=False,**kwargs):
        text="".join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
        return self.encode(text+("<assistant>\n" if add_generation_prompt else ""))


@pytest.fixture
def rows():return data.build_rows(Tokenizer(),families=2)


def record(row,method="lazy_mixed",prediction=None):
    prediction=row["answer"] if prediction is None else prediction
    return dict(evaluation_identity_sha256="identity",method=method,example_id=row["example_id"],
        document_id=row["document_id"],question_pair_id=row["question_pair_id"],
        length_variant=row["length_variant"],prefix_token_sha256=row["prefix_token_sha256"],
        expected_answer=row["answer"],wrong_code=row["counterfactual_wrong_code"],
        prediction=prediction,token_ids=[1,151645],terminated_with_eos=True,
        **evaluation.outcome(prediction,row["answer"],row["counterfactual_wrong_code"]))


def make_records(rows,methods=("lazy_mixed",),mode="correct"):
    records={}
    for method in methods:
        for row in rows:
            if mode=="first":
                prediction=row["all_project_codes"][row["document_fact_order"][0]]
            elif mode=="swapped":
                prediction=row["counterfactual_wrong_code"]
            else:prediction=row["answer"]
            records[(method,row["example_id"])]=record(row,method,prediction)
    return records


def test_strict_literal_code_is_separate_from_historical_normalized_em():
    result=evaluation.outcome("12345678.","12345678","87654321")
    assert result["strict_em"]==0 and result["em"]==1
    assert result["correct_code_present"] and not result["wrong_code_present"]


def test_pair_metric_rejects_question_blind_first_code_despite_half_row_em(rows):
    methods=["lazy_mixed"];records=make_records(rows,mode="first")
    pairs=evaluation.pair_records(rows,methods,records)
    assert all(p["both_strict_correct"]==0 and p["row_strict_em"]==.5 and p["answer_changes"]==0 for p in pairs)
    swapped=evaluation.pair_records(rows,methods,make_records(rows,mode="swapped"))
    assert all(p["answer_changes"]==1 and p["swapped_answers"]==1 and p["both_strict_correct"]==0 for p in swapped)


def test_coverage_is_nonvacuous_and_requires_every_method_question(rows):
    with pytest.raises(ValueError,match="coverage"):evaluation.pair_records([],[],{})
    records=make_records(rows);records.pop(next(iter(records)))
    with pytest.raises(ValueError,match="coverage"):evaluation.pair_records(rows,["lazy_mixed"],records)


def test_bootstrap_keeps_family_lengths_and_methods_paired(rows):
    methods=["lazy_mixed","native_B"];records=make_records(rows,methods)
    pairs=evaluation.pair_records(rows,methods,records)
    summary=evaluation.summarize_pairs(pairs,draws=100,seed=42)
    assert summary==evaluation.summarize_pairs(pairs,draws=100,seed=42)
    assert summary["bootstrap"]["independent_documents"]==2
    for method in methods:
        quality=summary["quality"][method]
        assert quality["all"]["prefix_pairs"]==6 and quality["all"]["question_rows"]==12
        assert quality["all"]["counts"]["both_strict_correct"]==6
        assert quality["all"]["counts"]["strict_correct_question_rows"]==12
        assert quality["all"]["metrics"]["both_strict_correct"]==dict(value=1.,ci95=[1.,1.])
        assert quality["4096"]["prefix_pairs"]==2
    with pytest.raises(ValueError,match="Unpaired"):evaluation.summarize_pairs(pairs[:-1],draws=100)


def test_record_guards_identity_derived_scores_decode_and_both_generation_eos(rows):
    row=rows[0];value=record(row)
    evaluation.validate_record(value,row,"lazy_mixed","identity",eos_ids={151645,151643})
    value["token_ids"][-1]=151643
    evaluation.validate_record(value,row,"lazy_mixed","identity",eos_ids={151645,151643})
    value["terminated_with_eos"]=False
    with pytest.raises(ValueError,match="EOS"):evaluation.validate_record(value,row,"lazy_mixed","identity",eos_ids={151645,151643})
    value=record(row);value["strict_em"]=0
    with pytest.raises(ValueError,match="recompute"):evaluation.validate_record(value,row,"lazy_mixed","identity")
    value=record(row)
    with pytest.raises(ValueError,match="decode"):evaluation.validate_record(value,row,"lazy_mixed","identity",decode=lambda tokens:"wrong")
    with pytest.raises(ValueError,match="identity"):evaluation.validate_record(value,row,"lazy_mixed","other")


def test_resume_rejects_foreign_methods_and_examples(rows,tmp_path):
    p=tmp_path/"lazy_mixed";p.mkdir();(p/(rows[0]["example_id"]+".json")).write_text(json.dumps(record(rows[0])))
    result=evaluation.read_saved_records(tmp_path,rows,["lazy_mixed"],"identity")
    assert len(result)==1
    (p/"unexpected.json").write_text("{}")
    with pytest.raises(ValueError,match="Unexpected saved example"):evaluation.read_saved_records(tmp_path,rows,["lazy_mixed"],"identity")
    (p/"unexpected.json").unlink();(tmp_path/"foreign").mkdir()
    with pytest.raises(ValueError,match="Unexpected saved method"):evaluation.read_saved_records(tmp_path,rows,["lazy_mixed"],"identity")


def test_checkpoint_step_and_campaign_identity_guards(tmp_path):
    config={"training":{"steps":720}};identity=dict(arm="lazy_mixed",tag="v1",config=config)
    value=dict(identity=identity,step=720,state={"maps":1})
    evaluation.verify_checkpoint_metadata(value,identity,"lazy_mixed","v1",config,"final")
    value["step"]=120
    evaluation.verify_checkpoint_metadata(value,identity,"lazy_mixed","v1",config,"120")
    with pytest.raises(ValueError,match="fixed update"):evaluation.verify_checkpoint_metadata(value,identity,"lazy_mixed","v1",config,"final")
    assert evaluation.checkpoint_path(tmp_path,"120")==tmp_path/"checkpoints"/"step-000120.pt"
    with pytest.raises(ValueError,match="Checkpoint must"):evaluation.checkpoint_path(tmp_path,"../final")


def test_both_questions_receive_the_same_empty_native_tail_state():
    tensor=SimpleNamespace(shape=(1,8,0,128))
    state=SimpleNamespace(tail_length=0,native_tail=((tensor,tensor),))
    seen=[]
    def generator(bridge,model,tokenizer,suffix,initial,limit):
        seen.append((id(initial),initial.tail_length,suffix))
        return "answer",[1],None,{}
    evaluation.decode_question(None,None,None,[1],state,generator)
    evaluation.decode_question(None,None,None,[2],state,generator)
    assert seen==[(id(state),0,[1]),(id(state),0,[2])]
    def mutating_generator(*args):
        args[4].tail_length=1
        return "answer",[1],None,{}
    with pytest.raises(RuntimeError,match="previous question"):
        evaluation.decode_question(None,None,None,[3],state,mutating_generator)


def test_panel_loader_requires_expected_nonzero_coverage(rows,tmp_path):
    p=tmp_path/"rows.jsonl";p.write_text("".join(json.dumps(r)+"\n" for r in rows))
    loaded,pairs=evaluation.load_panel(p,expected_examples=12)
    assert len(loaded)==12 and len(pairs)==6
    with pytest.raises(ValueError,match="Expected exactly"):evaluation.load_panel(p)

