import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

SCRIPTS=Path(__file__).resolve().parents[2]/"scripts"
sys.path.insert(0,str(SCRIPTS))
import autoresearch_wrong_document as w
FINAL_SELECTION=dict(label="final",selected_step=720,training_completed_step=720)


class Tokenizer:
    def apply_chat_template(self,messages,add_generation_prompt,**kwargs):
        text="".join(m["role"]+":"+m["content"]+"\n" for m in messages)
        if add_generation_prompt:text+="assistant:"
        return [ord(c)+1000 for c in text]

    def decode(self,ids,skip_special_tokens=True):
        return "".join({5:"red",6:"blue",151645:"",151643:""}.get(i,chr(i-1000) if i>=1000 and i not in (151645,151643) else "?") for i in ids)


def rows():
    values=[];tok=Tokenizer()
    for doc,context,answer in [("a","ALPHA red origin","red"),("b","BRAVO blue longer document","green"),("c","CHARLIE green","red")]:
        question="What is the color for "+doc+"?"
        prefix,suffix=w.prompt(tok,context,question)
        values.append(dict(example_id=doc+"-q1",document_id=doc,split="validation",answerable=True,
            length_variant="natural",context_text=context,context_sha256=hashlib.sha256(context.encode()).hexdigest(),
            prefix_ids=prefix,suffix_ids=suffix,question=question,answers=[answer],gold_ids=[5,151645]))
    return values


def cases():
    return w.prepare_cases(Tokenizer(),rows(),{"a":"b","b":"c","c":"a"})


def valid_record(case):
    return dict(identity_sha256="identity",method="lazy_natural",condition="wrong_document_cache",
        **{k:case[k] for k in ("example_id","document_id","donor_document_id","case_sha256",
            "original_context_sha256","donor_context_sha256","original_prefix_tokens","donor_prefix_tokens",
            "canonical_combined_prompt_sha256","original_gold_literal_in_donor")},
        correct_reference_sha256="reference",checkpoint_sha256="checkpoint",generation_eos_token_ids=[151645,151643],
        checkpoint_label="final",selected_checkpoint_step=720,training_completed_step=720,
        prediction="red",token_ids=[5,151645],answers=case["answers"],valid_termination=True,cap_stop=False,em=1.0,f1=1.0)


def validate(record,case):
    return w.validate_record(record,"identity","lazy_natural",case,{"sha256":"reference"},Tokenizer(),[151645,151643],64,"checkpoint",FINAL_SELECTION)


def test_seeded_donor_cycle_is_bijection_and_not_fixed():
    original=rows()
    first=w.donor_map(original,620028)
    assert first==w.donor_map(list(reversed(original)),620028)
    assert set(first)==set(first.values())=={"a","b","c"}
    assert all(k!=v for k,v in first.items())
    with pytest.raises(ValueError):w.donor_map(original[:1],1)


def test_canonical_prompt_uses_donor_content_and_original_question():
    original=rows();before=copy.deepcopy(original);prepared=cases()
    assert original==before
    for case,row in zip(prepared,original):
        donor=next(r for r in original if r["document_id"]==case["donor_document_id"])
        p,s=w.prompt(Tokenizer(),donor["context_text"],row["question"])
        assert p==case["prefix_ids"]==donor["prefix_ids"]
        assert s==case["suffix_ids"]==row["suffix_ids"]
        assert case["canonical_combined_prompt_sha256"]==w.digest(p+s)
    assert prepared[0]["prefix_token_difference"]!=0
    assert prepared[0]["original_gold_literal_in_donor"] is False
    assert prepared[1]["original_gold_literal_in_donor"] is True


def test_preparation_rejects_alias_content_bad_prefix_and_nonbijective_map():
    original=rows();bad=copy.deepcopy(original);bad[1]["prefix_ids"]=[999]
    with pytest.raises(ValueError,match="canonical"):w.prepare_cases(Tokenizer(),bad,{"a":"b","b":"c","c":"a"})
    with pytest.raises(ValueError,match="bijection"):w.prepare_cases(Tokenizer(),original,{"a":"b","b":"a","c":"a"})
    bad=copy.deepcopy(original)
    bad[1].update({k:bad[0][k] for k in ("context_text","context_sha256","prefix_ids")})
    with pytest.raises(ValueError,match="identical"):w.prepare_cases(Tokenizer(),bad,{"a":"b","b":"c","c":"a"})
    bad=copy.deepcopy(original);bad[0]["context_sha256"]="changed"
    with pytest.raises(ValueError,match="hash"):w.prepare_cases(Tokenizer(),bad,{"a":"b","b":"c","c":"a"})


def test_cohort_selection_and_split_guards():
    selected=rows()
    extra=dict(selected[0],example_id="excluded",split="test")
    assert w.select_rows(selected+[extra],3,3)==selected
    with pytest.raises(ValueError,match="exact"):w.select_rows(selected,34,8)
    with pytest.raises(ValueError,match="unique"):w.select_rows([selected[0],selected[0],selected[2]],3,2)


@pytest.mark.parametrize("change",[
    {"token_ids":[]},{"prediction":"blue"},{"f1":float("nan")},
    {"token_ids":[5]},{"token_ids":[5,151645,6]},
    {"donor_document_id":"a"},{"correct_reference_sha256":"other"},
    {"checkpoint_sha256":"other"},{"case_sha256":"other"},{"answers":["blue"]},
    {"valid_termination":False},{"original_gold_literal_in_donor":True},
    {"checkpoint_label":"best"},{"selected_checkpoint_step":120},{"training_completed_step":480},
])
def test_strict_resume_rejects_corrupt_or_mismatched_record(change):
    case=cases()[0];record=valid_record(case);validate(record,case)
    record.update(change)
    with pytest.raises(ValueError):validate(record,case)


def test_both_eos_ids_are_valid_and_cap_requires_full_length():
    case=cases()[0];record=valid_record(case)
    record["token_ids"][-1]=151643
    validate(record,case)
    record.update(token_ids=[5]*64,prediction="red"*64,valid_termination=False,cap_stop=True,
                  em=0.0,f1=0.0)
    validate(record,case)


def test_existing_records_rejects_empty_and_unexpected_files(tmp_path):
    case=cases()[0];refs={"lazy_natural":{case["example_id"]:{"sha256":"reference"}}}
    folder=tmp_path/"panel";path=folder/"records/lazy_natural"/(hashlib.sha256(case["example_id"].encode()).hexdigest()+".json")
    path.parent.mkdir(parents=True);path.write_text(json.dumps(valid_record(case)))
    result=w.read_existing_records(folder,"identity",refs,[case],Tokenizer(),[151645,151643],64,{"lazy_natural":"checkpoint"},{"lazy_natural":FINAL_SELECTION})
    assert len(result)==1
    path.write_text(json.dumps({"identity_sha256":"identity"}))
    with pytest.raises(ValueError):w.read_existing_records(folder,"identity",refs,[case],Tokenizer(),[151645,151643],64,{"lazy_natural":"checkpoint"},{"lazy_natural":FINAL_SELECTION})
    path.write_text(json.dumps(valid_record(case)));(path.parent/"unexpected.json").write_text("{}")
    with pytest.raises(ValueError,match="Unexpected"):w.read_existing_records(folder,"identity",refs,[case],Tokenizer(),[151645,151643],64,{"lazy_natural":"checkpoint"},{"lazy_natural":FINAL_SELECTION})


def test_paired_document_uncertainty_keeps_questions_together():
    correct=[dict(example_id=str(i),document_id="a" if i<3 else "b",em=1.0,f1=1.0) for i in range(4)]
    wrong=[dict(x,em=0.0,f1=0.0) for x in correct]
    result=w.summarize(correct,wrong,200)
    assert result["documents"]==2 and result["questions"]==4
    assert result["paired_difference"]["f1"]==dict(wrong_minus_correct_equal_document_mean=-1.0,paired_document_bootstrap_percentile95=[-1.0,-1.0])
    wrong[0].update(em=1.0,f1=1.0)
    result=w.summarize(correct,wrong,200)
    assert result["quality"]["wrong_document"]["question_weighted"]["f1"]==.25
    assert result["quality"]["wrong_document"]["document_weighted"]["f1"]==pytest.approx(1/6)
    with pytest.raises(ValueError):w.summarize(correct,wrong[:-1],20)
    with pytest.raises(ValueError):w.summarize([],[],20)


def make_reference(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"ROOT",tmp_path)
    campaign=tmp_path/"campaign";folder=campaign/"evaluate-validation-final";folder.mkdir(parents=True)
    identity=dict(arm="lazy_natural",config={},manifest_sha256="manifest")
    (campaign/"identity.json").write_text(json.dumps(identity))
    hashes={"source":"s","target":"t"}
    (campaign/"summary.json").write_text(json.dumps(dict(status="training_complete",step=720,models_unchanged=True,frozen_model_hashes=list(hashes.values()),best=dict(step=120,validation_ce=.4))))
    torch.save(dict(identity=identity,step=720,state={"weight":torch.ones(2)}),campaign/"final.pt")
    case=cases()[0]
    summary=dict(status="evaluation_complete",checkpoint="final",step=720,count=1,split="validation")
    (folder/"summary.json").write_text(json.dumps(summary))
    (campaign/"evaluate-summary.json").write_text(json.dumps(dict(summary,models_unchanged=True,frozen_model_hashes=list(hashes.values()))))
    (campaign/"events.jsonl").write_text(json.dumps(dict(summary,stage="evaluation_complete",models_unchanged=True,frozen_model_hashes=list(hashes.values())))+"\n")
    record=dict(example_id=case["example_id"],document_id=case["document_id"],length_variant="natural",
        prediction="red",token_ids=[5,151645],answers=["red"],em=1.0,f1=1.0)
    (folder/(case["example_id"]+".json")).write_text(json.dumps(record))
    return campaign,case,hashes


def test_correct_reference_join_requires_complete_coverage_identity_and_scores(tmp_path,monkeypatch):
    campaign,case,hashes=make_reference(tmp_path,monkeypatch)
    identity,checkpoint,refs,provenance,selection=w.load_reference(campaign,"lazy_natural",[case],Tokenizer(),[151645,151643],64,hashes)
    assert set(refs)=={case["example_id"]} and refs[case["example_id"]]["sha256"]
    assert checkpoint.name=="final.pt" and provenance
    assert selection["selected_step"]==selection["training_completed_step"]==720
    extra=campaign/"evaluate-validation-final/extra.json";extra.write_text("{}")
    with pytest.raises(ValueError,match="cohort"):w.load_reference(campaign,"lazy_natural",[case],Tokenizer(),[151645,151643],64,hashes)
    extra.unlink()
    path=campaign/"evaluate-validation-final"/(case["example_id"]+".json")
    record=json.loads(path.read_text());record["f1"]=0.0;path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match="scores"):w.load_reference(campaign,"lazy_natural",[case],Tokenizer(),[151645,151643],64,hashes)


def test_reference_join_rejects_wrong_checkpoint_update(tmp_path,monkeypatch):
    campaign,case,hashes=make_reference(tmp_path,monkeypatch)
    saved=torch.load(campaign/"final.pt",weights_only=True);saved["step"]=719;torch.save(saved,campaign/"final.pt")
    with pytest.raises(ValueError,match="update"):w.load_reference(campaign,"lazy_natural",[case],Tokenizer(),[151645,151643],64,hashes)


def test_native_reference_rejects_truncated_condition_and_identity(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"ROOT",tmp_path)
    case=cases()[0];folder=tmp_path/"controls";(folder/"records").mkdir(parents=True)
    identity=dict(manifest_sha256="manifest",selected_examples=[case["example_id"]],max_new_tokens=64)
    hashes={"source":"s","target":"t"}
    summary=dict(status="complete",questions=1,documents=1,conditions=3,identity_sha256=w.digest(identity),
        verification=dict(models_unchanged=True,before=hashes,after=hashes))
    (folder/"identity.json").write_text(json.dumps(identity));(folder/"summary.json").write_text(json.dumps(summary))
    condition=dict(prediction="red",token_ids=[5,151645],answers=["red"],em=1.0,f1=1.0,cache_is_none=False,prefix_token_count=case["original_prefix_tokens"])
    record=dict(identity_sha256=w.digest(identity),example_id=case["example_id"],document_id=case["document_id"],
        conditions=[dict(condition,method=m) for m in ["native_A","native_B","no_context_B"]])
    path=folder/"records/one.json";path.write_text(json.dumps(record))
    refs,_=w.load_native_reference(folder,[case],Tokenizer(),[151645,151643],64,"manifest",hashes)
    assert refs[case["example_id"]]["prediction"]=="red"
    record["conditions"]=[];path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match="condition"):w.load_native_reference(folder,[case],Tokenizer(),[151645,151643],64,"manifest",hashes)
    summary["conditions"]=0;(folder/"summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError,match="incomplete"):w.load_native_reference(folder,[case],Tokenizer(),[151645,151643],64,"manifest",hashes)


def test_prepare_only_and_missing_reference_never_allocate_models(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"ROOT",tmp_path);monkeypatch.setattr(w,"BASE",tmp_path/"calibration")
    for role in ["source","target"]:
        p=w.BASE/"input-snapshot/models"/role;p.mkdir(parents=True);(p/"config.json").write_text("{}")
    manifest=tmp_path/"natural.jsonl";manifest.write_text("\n".join(json.dumps(r) for r in rows()))
    config=tmp_path/"config.json";config.write_text(json.dumps(dict(natural_manifest="natural.jsonl",root="result",evaluation=dict(max_new_tokens=64))))
    monkeypatch.setattr(w.AutoTokenizer,"from_pretrained",lambda *a,**k:Tokenizer())
    monkeypatch.setattr(w,"select_rows",lambda r:r)
    def forbidden(*a,**k):raise AssertionError("Model allocation must not occur")
    monkeypatch.setattr(w.AutoModelForCausalLM,"from_pretrained",forbidden)
    output=tmp_path/"prepared.json"
    monkeypatch.setattr(sys,"argv",["wrongdoc","--config",str(config),"--prepare-only","--prepared-output",str(output)])
    w.main();assert json.loads(output.read_text())["questions"]==3
    monkeypatch.setattr(sys,"argv",["wrongdoc","--config",str(config)])
    with pytest.raises(FileNotFoundError):w.main()


def test_final_reference_survives_best_overwriting_root_latest_summary(tmp_path,monkeypatch):
    campaign,case,hashes=make_reference(tmp_path,monkeypatch)
    (campaign/"evaluate-summary.json").write_text(json.dumps(dict(status="evaluation_complete",checkpoint="best",step=120,count=1)))
    _,checkpoint,_,inputs,selection=w.load_reference(campaign,"lazy_natural",[case],Tokenizer(),[151645,151643],64,hashes,"final")
    assert checkpoint.name=="final.pt" and selection["selected_step"]==720
    assert str((campaign/"evaluate-summary.json").relative_to(tmp_path)) not in inputs
    assert str((campaign/"events.jsonl").relative_to(tmp_path)) in inputs


def add_best_reference(campaign,case,hashes,step=120):
    saved=torch.load(campaign/"final.pt",weights_only=True);saved["step"]=step;torch.save(saved,campaign/"best.pt")
    folder=campaign/"evaluate-validation-best";folder.mkdir()
    original=campaign/"evaluate-validation-final"/(case["example_id"]+".json")
    (folder/original.name).write_bytes(original.read_bytes())
    summary=dict(status="evaluation_complete",checkpoint="best",step=step,count=1,split="validation")
    (folder/"summary.json").write_text(json.dumps(summary))
    with (campaign/"events.jsonl").open("a") as f:f.write(json.dumps(dict(summary,stage="evaluation_complete",models_unchanged=True,frozen_model_hashes=list(hashes.values())))+"\n")


def test_best_uses_training_summary_selected_step_and_matching_correct_reference(tmp_path,monkeypatch):
    campaign,case,hashes=make_reference(tmp_path,monkeypatch);add_best_reference(campaign,case,hashes)
    _,checkpoint,refs,_,selection=w.load_reference(campaign,"lazy_natural",[case],Tokenizer(),[151645,151643],64,hashes,"best")
    assert checkpoint.name=="best.pt" and selection["selected_step"]==120 and selection["training_completed_step"]==720
    assert "evaluate-validation-best" in refs[case["example_id"]]["path"]
    saved=torch.load(checkpoint,weights_only=True);saved["step"]=240;torch.save(saved,checkpoint)
    with pytest.raises(ValueError,match="selection"):w.load_reference(campaign,"lazy_natural",[case],Tokenizer(),[151645,151643],64,hashes,"best")


@pytest.mark.parametrize("change",[{"checkpoint":"best"},{"step":120},{"count":0},{"models_unchanged":False},{"frozen_model_hashes":["wrong","hashes"]}])
def test_correct_reference_requires_exact_frozen_completion_event(tmp_path,monkeypatch,change):
    campaign,case,hashes=make_reference(tmp_path,monkeypatch)
    path=campaign/"events.jsonl";event=json.loads(path.read_text());event.update(change);path.write_text(json.dumps(event)+"\n")
    with pytest.raises(ValueError):w.load_reference(campaign,"lazy_natural",[case],Tokenizer(),[151645,151643],64,hashes,"final")


def test_final_best_paths_and_common_rule_allow_distinct_selected_steps():
    assert w.panel_name("final","v1")!=w.panel_name("best","v1")
    a=dict(status="training_complete",step=720,models_unchanged=True,best=dict(step=120,validation_ce=.3))
    b=dict(a,best=dict(step=360,validation_ce=.4))
    sa,sb=w.select_checkpoint(a,"best"),w.select_checkpoint(b,"best")
    assert sa["selected_step"]==120 and sb["selected_step"]==360 and sa["criterion"]==sb["criterion"]
    assert w.select_checkpoint(a,"final")["selected_step"]==720
    with pytest.raises(ValueError):w.select_checkpoint(dict(a,step=480),"best")
    with pytest.raises(ValueError):w.select_checkpoint(dict(a,best=dict(step=721,validation_ce=.2)),"best")
