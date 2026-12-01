"""Prevent one-question collapse and verify the separate supervision contract."""
import ast
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import autoresearch_twofact_training_data as data


class Tokenizer:
    eos_token_id = 999999
    def encode(self, text, **kwargs):
        return [ord(x) for x in text]
    def decode(self, ids, skip_special_tokens=False, **kwargs):
        if 999998 in ids:
            raise AssertionError("Protected holdout content was decoded")
        return "".join(chr(i) for i in ids if not skip_special_tokens or i not in (999999, 151643))
    def __call__(self, text, **kwargs):
        return dict(input_ids=self.encode(text), offset_mapping=[(i, i+1) for i in range(len(text))])
    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        text = "".join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
        return self.encode(text + ("<assistant>\n" if add_generation_prompt else ""))


@pytest.fixture(scope="module")
def rows():
    return data.build_training_rows(Tokenizer())


def test_new_families_keep_both_questions_all_lengths_and_disjoint_splits(rows):
    result = data.validate_training_rows(rows, {"train": 24, "validation": 8})
    assert result["examples"] == 192
    assert result["split_examples"] == {"train": 144, "validation": 48}
    assert result["latent_training_qa_items"] == 48
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_pair_id"]].append(row)
    assert len(groups) == 96
    for a, b in groups.values():
        assert a["prefix_ids"] == b["prefix_ids"]
        assert a["suffix_ids"] != b["suffix_ids"]
        assert a["answer"] == b["counterfactual_wrong_code"]
        assert a["gold_ids"][0] != b["gold_ids"][0]
    assert len({r["answer"] for r in rows}) == 64
    assert rows == data.build_training_rows(Tokenizer())


def test_720_schedule_preserves_all_144_qa_length_rows_and_balances_supervision(rows):
    lazy = data.training_order(rows, "lazy_mixed", 720, data.SEED)
    dense = data.training_order(list(reversed(rows)), "dense_mixed", 720, data.SEED)
    assert lazy == dense
    assert len(lazy) == 720
    assert Counter(r["length_variant"] for r in lazy) == {256: 240, 2048: 240, 4096: 240}
    assert Counter(r["target_fact_index"] for r in lazy) == {0: 360, 1: 360}
    assert len({r["example_id"] for r in lazy}) == 144
    assert set(Counter(r["example_id"] for r in lazy).values()) == {5}
    assert set(Counter(r["latent_qa_id"] for r in lazy).values()) == {15}
    assert len({(r["document_id"], r["target_fact_index"]) for r in lazy}) == 48
    assert all(r["split"] == "train" for r in lazy)
    for start in range(0, 720, 144):
        assert Counter(r["example_id"] for r in lazy[start:start+144]) == Counter({r["example_id"]: 1 for r in lazy})


def test_schedule_refuses_duplicate_missing_question_missing_length_and_partial_cycle(rows):
    with pytest.raises(ValueError, match="silent overwrite"):
        data.training_order(rows + [rows[0]], "lazy_mixed", 720, 1)
    no_question = [r for r in rows if not (r["document_id"] == rows[0]["document_id"] and r["target_fact_index"] == 1)]
    with pytest.raises(ValueError, match="both questions"):
        data.training_order(no_question, "lazy_mixed", 720, 1)
    with pytest.raises(ValueError, match="three lengths"):
        data.training_order(rows[1:], "lazy_mixed", 720, 1)
    with pytest.raises(ValueError, match="three-epoch"):
        data.training_order(rows, "lazy_mixed", 719, 1)


def test_exclusion_codes_projects_and_original_probe_ids_do_not_reappear(rows):
    old_codes = {r["answer"] for r in rows}
    old_projects = {r["target_project"] for r in rows}
    new = data.build_training_rows(Tokenizer(), seed=data.SEED+1,
                                   forbidden_codes=old_codes, forbidden_projects=old_projects)
    assert not old_codes.intersection(r["answer"] for r in new)
    assert not old_projects.intersection(r["target_project"] for r in new)
    assert not {r["document_id"] for r in rows}.intersection(r["document_id"] for r in new)


def test_gold_decoder_uses_original_prompt_and_exactly_eight_digits_plus_eos(rows):
    assert data.decoder_contract(Tokenizer(), rows)["gold_tokens"] == 9
    wrong = copy.deepcopy(rows[:1])
    wrong[0]["gold_ids"][-2] += 1
    with pytest.raises(ValueError, match="Gold decoder"):
        data.decoder_contract(Tokenizer(), wrong)
    wrong = copy.deepcopy(rows[:1])
    wrong[0]["suffix_ids"][-1] += 1
    with pytest.raises(ValueError, match="chat prompt"):
        data.decoder_contract(Tokenizer(), wrong)


def test_split_leakage_and_latent_identity_corruption_are_rejected(rows):
    bad = copy.deepcopy(rows)
    bad[0]["split"] = "validation"
    with pytest.raises(ValueError, match="leakage"):
        data.validate_training_rows(bad)
    bad = copy.deepcopy(rows)
    bad[0]["latent_qa_id"] += "-wrong"
    with pytest.raises(ValueError, match="Latent QA"):
        data.validate_training_rows(bad)


def test_reserved_final_rows_only_contribute_safe_metadata(tmp_path):
    used = tmp_path / "used.jsonl"
    used.write_text(json.dumps(dict(split="train", document_id="used", answers=["12345678"])) + "\n")
    protected = tmp_path / "synthetic.jsonl"
    protected.write_text(json.dumps(dict(split="test", document_id="protected", context_sha256="protected-sha",
        context_text="code 98765432", answers=["98765432"], prefix_ids=[999998])) + "\n")
    result = data.collect_exclusions(Tokenizer(), [used], [protected])
    assert result["protected_final_rows"] == 1
    assert "protected" in result["document_ids"] and "protected-sha" in result["context_hashes"]
    assert "12345678" in result["codes"] and "98765432" not in result["codes"]


def prediction(row, answer=None, stop=999999):
    answer = row["answer"] if answer is None else answer
    return dict(example_id=row["example_id"], document_id=row["document_id"], length_variant=row["length_variant"],
        question_pair_id=row["question_pair_id"], target_fact_index=row["target_fact_index"], answers=row["answers"],
        prediction=answer.strip(), token_ids=Tokenizer().encode(answer)+[stop],
        strict_em=float(answer.strip() == row["answer"]), code_present=row["answer"] in answer,
        wrong_code_present=row["counterfactual_wrong_code"] in answer, terminated_with_eos=True,
        **data.score(answer.strip(), row["answers"]))


def test_generation_decoder_accepts_both_eos_and_rejects_stale_text_and_scores(rows):
    row = rows[0]
    for stop in (999999, 151643):
        record = prediction(row, " " + row["answer"] + " ", stop)
        assert data.validate_prediction(record, row, Tokenizer(), {999999,151643}, 64) == record
    record = prediction(row); record["prediction"] = "stale"
    with pytest.raises(ValueError, match="decode"):
        data.validate_prediction(record, row, Tokenizer(), {999999,151643}, 64)
    record = prediction(row); record["strict_em"] = 0
    with pytest.raises(ValueError, match="metrics"):
        data.validate_prediction(record, row, Tokenizer(), {999999,151643}, 64)
    record = prediction(row); record["token_ids"][2] = 999999
    with pytest.raises(ValueError, match="stop trajectory"):
        data.validate_prediction(record, row, Tokenizer(), {999999,151643}, 64)


def test_same_answer_for_both_questions_cannot_pass_primary_pair_metric(rows):
    pair = [r for r in rows if r["question_pair_id"] == rows[0]["question_pair_id"]]
    a, b = pair
    records = [prediction(a), prediction(b, a["answer"])]
    scores = data.conditional_pair_score(records)[str(a["length_variant"])]
    assert scores["pairs"] == 1 and scores["both_strict_correct"] == 0 and scores["answer_changes"] == 0
    assert data.conditional_pair_score([prediction(a),prediction(b)])[str(a["length_variant"])]["both_strict_correct"] == 1
    with pytest.raises(ValueError, match="both target"):
        data.conditional_pair_score([records[0]])


def test_preparation_is_frozen_and_contains_same_executable_schedule(tmp_path):
    used = tmp_path / "used.jsonl"; used.write_text("{}\n")
    args = (Tokenizer(), tmp_path / "out", [used])
    report = data.prepare(*args, split_counts={"train": 2, "validation": 2})
    assert not report["training_executed"] and report["no_model_forward"]
    assert report["schedule"]["lengths"] == {"256": 20, "2048": 20, "4096": 20}
    assert report == data.prepare(*args, split_counts={"train": 2, "validation": 2})
    with pytest.raises(FileExistsError, match="frozen manifest"):
        data.prepare(*args, seed=42, split_counts={"train": 2, "validation": 2})


def functions(path):
    tree = ast.parse(path.read_text())
    return {node.name: ast.dump(node, include_attributes=False) for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))}


def test_versioned_runner_preserves_attention_loss_mse_initialization_and_cache_budget():
    parent = functions(ROOT / "scripts/run_autoresearch_qa.py")
    new = functions(ROOT / "scripts/run_autoresearch_twofact_qa.py")
    for name in ("SourceCache", "gold_objective", "validation", "gradient_groups", "make_bridge", "checkpoint_state", "capture_states"):
        assert new[name] == parent[name], name
    text = (ROOT / "scripts/run_autoresearch_twofact_qa.py").read_text()
    def clips(path):
        return [ast.dump(node,include_attributes=False) for node in ast.walk(ast.parse(path.read_text()))
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=="clip_grad_norm_"]
    assert clips(ROOT / "scripts/run_autoresearch_twofact_qa.py") == clips(ROOT / "scripts/run_autoresearch_qa.py")
    assert len(clips(ROOT / "scripts/run_autoresearch_twofact_qa.py")) == 1
    assert "conditional_pair_score(records)" in text and "validate_prediction(saved_record" in text
    assert "default='twofact-v1'" in text


def test_study_config_preserves_parent_optimizer_and_mse_init_but_has_separate_outputs():
    parent = json.loads((ROOT / "configs/handoff/autoresearch-qa-20261128.json").read_text())
    candidate = json.loads((ROOT / "configs/handoff/autoresearch-twofact-qa-20261128.json").read_text())
    assert candidate["training"] == parent["training"]
    assert candidate["seed"] == parent["seed"]
    assert candidate["initial_lazy"] == parent["initial_lazy"]
    assert candidate["initial_dense"] == parent["initial_dense"]
    assert candidate["root"] != parent["root"] and candidate["synthetic_manifest"] != parent["synthetic_manifest"]
    assert candidate["training"]["steps"] == 720
    assert candidate["training"]["cpu_cache_bytes"] == 512 * 1024**2
    assert candidate["contract"]["distillation"] is False


def test_prepared_production_schedule_matches_runner_function_and_pinned_hashes():
    import hashlib
    cfg = json.loads((ROOT / "configs/handoff/autoresearch-twofact-qa-20261128.json").read_text())
    path = ROOT / cfg["synthetic_manifest"]
    if not path.exists():
        pytest.skip("Prepared local research data is not in this checkout")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["data_identity"]["manifest_sha256"]
    data.validate_training_rows(rows, {"train":24,"validation":8})
    schedule = data.training_order(rows,"lazy_mixed",720,cfg["seed"])
    saved_path = ROOT / cfg["data_identity"]["schedule_path"]
    saved = json.loads(saved_path.read_text())
    assert hashlib.sha256(saved_path.read_bytes()).hexdigest() == cfg["data_identity"]["schedule_sha256"]
    assert [r["example_id"] for r in schedule] == [r["example_id"] for r in saved]
    assert {r["gold_ids"][-1] for r in rows} == {151645}
    assert {len(r["gold_ids"]) for r in rows} == {9}

