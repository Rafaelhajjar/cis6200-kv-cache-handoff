"""Two questions must discriminate between different facts in one identical cache."""
from collections import Counter,defaultdict
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
import autoresearch_multifact_data as data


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
def rows():return data.build_rows(Tokenizer(),families=8)


def test_same_prefix_different_questions_require_different_first_digit_answers(rows):
    pairs=defaultdict(list)
    for row in rows:pairs[row["question_pair_id"]].append(row)
    assert len(pairs)==24
    for a,b in pairs.values():
        assert a["prefix_ids"]==b["prefix_ids"]
        assert a["suffix_ids"]!=b["suffix_ids"]
        assert a["answer"][0]!=b["answer"][0]
        assert a["answer"]==b["counterfactual_wrong_code"]
        assert b["answer"]==a["counterfactual_wrong_code"]
        assert a["gold_ids"]==Tokenizer().encode(a["answer"])+[Tokenizer.eos_token_id]


def test_generation_is_deterministic_balanced_and_within_budget(rows):
    assert rows==data.build_rows(Tokenizer(),families=8)
    report=data.validate_rows(rows)
    assert report["examples"]==48 and report["document_families"]==8
    assert report["distinct_codes"]==report["distinct_projects"]==16
    assert Counter(r["target_fact_order"] for r in rows)=={0:24,1:24}
    assert Counter(r["question_order"] for r in rows)=={0:24,1:24}
    assert Counter(r["length_variant"] for r in rows)=={256:16,2048:16,4096:16}
    assert all(r["context_token_count"]<=r["length_variant"] for r in rows)


def test_each_family_keeps_the_same_two_facts_across_lengths(rows):
    families=defaultdict(list)
    for row in rows:families[row["document_id"]].append(row)
    for group in families.values():
        assert len({tuple(sorted(r["all_project_codes"].items())) for r in group})==1
        assert Counter(r["target_project"] for r in group)=={p:3 for p in group[0]["all_project_codes"]}


def test_prior_codes_and_projects_are_excluded(rows):
    old_codes={r["answer"] for r in rows};old_projects={r["target_project"] for r in rows}
    new=data.build_rows(Tokenizer(),families=8,forbidden_codes=old_codes,forbidden_projects=old_projects)
    assert not ({r["answer"] for r in new}&old_codes)
    assert not ({r["target_project"] for r in new}&old_projects)


def test_corrupt_prefix_pair_and_wrong_answer_are_rejected(rows):
    bad=copy.deepcopy(rows);bad[0]["prefix_ids"][-1]+=1
    with pytest.raises(ValueError,match="Prefix token hash"):data.validate_rows(bad)
    bad=copy.deepcopy(rows);bad[0]["counterfactual_wrong_code"]=bad[0]["answer"]
    with pytest.raises(ValueError,match="Wrong-code labels"):data.validate_rows(bad)
    bad=copy.deepcopy(rows);bad[0]["all_project_codes"][bad[0]["target_project"]]="99999999"
    with pytest.raises(ValueError,match="Family facts"):data.validate_rows(bad)


def test_used_manifest_exclusion_and_final_test_rejection(tmp_path):
    used=tmp_path/"used.jsonl"
    used.write_text(json.dumps(dict(split="train",document_id="d",
        context_text="The access code for project MAPLE is 12345678.",answers=["12345678"]))+"\n")
    result=data.read_used_rows([used])
    assert "12345678" in result["codes"] and "MAPLE" in result["projects"]
    used.write_text(json.dumps(dict(split="test"))+"\n")
    with pytest.raises(ValueError,match="final-test"):data.read_used_rows([used])


def test_historical_training_manifest_fit_and_validation_are_both_excluded(tmp_path):
    used=tmp_path/"training.json"
    used.write_text(json.dumps({"fit":[{"answer":"12345678"}],"validation":[{"answer":"87654321"}],"fit_documents":["ignored"]}))
    result=data.read_used_rows([used])
    assert result["codes"]=={"12345678","87654321"}


def test_used_token_id_only_training_documents_are_decoded_for_exclusion(tmp_path):
    used=tmp_path/"training.json"
    used.write_text(json.dumps({"fit":[{"prefix_ids":Tokenizer().encode("project MAPLE has code 12345678")}]}))
    result=data.read_used_rows([used],Tokenizer())
    assert "12345678" in result["codes"] and "MAPLE" in result["projects"]


def test_preparation_never_overwrites_a_changed_manifest(tmp_path):
    used=tmp_path/"used.jsonl";used.write_text("{}\n")
    report=data.prepare(Tokenizer(),tmp_path/"out",[used],families=2)
    assert report["examples"]==12 and report["no_model_forward"] and report["diagnostic_only"]
    again=data.prepare(Tokenizer(),tmp_path/"out",[used],families=2)
    assert report==again
    with pytest.raises(FileExistsError,match="frozen manifest"):
        data.prepare(Tokenizer(),tmp_path/"out",[used],families=2,seed=42)


def test_unbalanced_family_count_and_missing_variant_rejected(rows):
    with pytest.raises(ValueError,match="even"):data.build_rows(Tokenizer(),families=3)
    with pytest.raises(ValueError,match="Missing length"):data.validate_rows(rows[:-1])

