"""Fixture-only tests of split guards and lossless current64 reuse; no corpus reads."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import prepare_lazy_accuracy_data as data


class Tokenizer:
    eos_token_id = 999999

    def encode(self, text, **kwargs):
        assert "PROTECTED_CONTEXT" not in text
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        assert kwargs == {"tokenize": True, "enable_thinking": False}
        return self.encode("".join(m["role"] + ":" + m["content"] + "\n" for m in messages)
                           + ("assistant:" if add_generation_prompt else ""))


def answers(doc, *, long=False, all_na=False):
    rows = [{"document_id": doc, "question_id": f"{doc}-q{i}", "answer": "answer",
             "long_answer": "literal support"} for i in range(1, 6)]
    rows[-1].update(answer="UNANSWERABLE", long_answer="NA")
    if long:
        rows[0]["answer"] = "x" * 64
    if all_na:
        for row in rows:
            row.update(answer="plausible but unavailable", long_answer="NA")
    return rows


def questions(doc):
    return [dict(r, question=f"Which fact {i}?", document_topic="topic", document_path=doc + ".pdf")
            for i, r in enumerate(answers(doc))]


def candidate(doc):
    return {"document_id": doc, "context_sha256": data.sha256("context " + doc),
            "context_token_count": len("context " + doc),
            "example_ids": [f"{doc}-q{i}" for i in range(1, 5)],
            "all_source_example_ids": [f"{doc}-q{i}" for i in range(1, 6)]}


def test_historical_id_and_hash_guards_precede_tokenization_and_answer_access():
    calls = []
    def context(doc):
        assert doc != "a-protected"
        calls.append(("context", doc))
        return b"PROTECTED_CONTEXT" if doc == "b-alias" else ("context " + doc).encode()
    def load_answers(doc):
        assert doc not in {"a-protected", "b-alias"}
        calls.append(("answers", doc))
        return answers(doc)
    selected, stats = data.eligible_metadata(
        ["a-protected", "b-alias", "safe"], context, load_answers, Tokenizer(),
        {"a-protected"}, {data.sha256(b"PROTECTED_CONTEXT")})
    assert [r["document_id"] for r in selected] == ["safe"]
    assert stats["historical_id_excluded"] == stats["historical_hash_excluded"] == 1
    assert ("answers", "safe") in calls


@pytest.mark.parametrize(("answer", "support"), [("UNANSWERABLE", "support"), ("plausible", "NA"),
    ("plausible", " na "), ("NA", None), ("", None), ("UNKNOWN", None), (None, "support")])
def test_no_answer_sentinels_are_never_eligible(answer, support):
    assert not data.is_answerable(answer, support)


def test_eligibility_keeps_all_answerable_qa_and_excludes_no_answer_families():
    selected, stats = data.eligible_metadata(["allna", "safe"], lambda d: ("context " + d).encode(),
        lambda d: answers(d, all_na=d == "allna"), Tokenizer(), set(), set())
    assert len(selected) == 1 and selected[0]["example_ids"] == ["safe-q1", "safe-q2", "safe-q3", "safe-q4"]
    assert len(selected[0]["all_source_example_ids"]) == 5
    assert stats["no_answerable_qa_excluded"] == 1


def test_gold_budget_counts_eos_and_rejects_whole_family():
    selected, stats = data.eligible_metadata(["long", "safe"], lambda d: ("context " + d).encode(),
        lambda d: answers(d, long=d == "long"), Tokenizer(), set(), set())
    assert [r["document_id"] for r in selected] == ["safe"]
    assert stats["gold_budget_family_excluded"] == 1
    boundary = answers("boundary")
    boundary[0]["answer"] = "x" * 63
    selected, _ = data.eligible_metadata(["boundary"], lambda d: b"context", lambda d: boundary,
                                          Tokenizer(), set(), set())
    assert len(selected) == 1


def test_document_budget_rejects_before_answer_loading():
    def load(doc):
        assert doc != "long"
        return answers(doc)
    selected, stats = data.eligible_metadata(["long", "safe"],
        lambda d: b"x" * 2049 if d == "long" else b"context", load, Tokenizer(), set(), set())
    assert [r["document_id"] for r in selected] == ["safe"]
    assert stats["context_budget_excluded"] == 1


def test_duplicate_source_question_ids_fail_and_exact_context_aliases_deduplicate():
    duplicate = answers("a")
    duplicate[-1]["question_id"] = duplicate[0]["question_id"]
    with pytest.raises(ValueError, match="Duplicate source question"):
        data.eligible_metadata(["a"], lambda d: b"context", lambda d: duplicate, Tokenizer(), set(), set())
    selected, stats = data.eligible_metadata(["a", "b"], lambda d: b"same context", answers,
                                              Tokenizer(), set(), set())
    assert [r["document_id"] for r in selected] == ["a"]
    assert stats["exact_context_alias_excluded"] == 1


def test_partition_is_id_only_deterministic_disjoint_and_supply_limited():
    items = [candidate(f"d{i}") for i in range(10)]
    split = data.partition(items, test_count=3, dev_count=2, train_count=4)
    assert split == data.partition(list(reversed(items)), test_count=3, dev_count=2, train_count=4)
    sets = [{r["document_id"] for r in split[k]} for k in ("test", "validation", "train")]
    assert [len(s) for s in sets] == [3, 2, 4]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    with pytest.raises(ValueError, match="Insufficient eligible"):
        data.partition(items[:4], test_count=3, dev_count=2, train_count=4)
    with pytest.raises(ValueError, match="Duplicate document"):
        data.partition(items + items[:1], test_count=3, dev_count=2, train_count=4)


def test_materialization_matches_canonical_prompt_and_gold_eos():
    rows = data.materialize([candidate("safe")], "validation", lambda d: ("context " + d).encode(), questions, Tokenizer())
    assert len(rows) == 4 and all(r["split"] == "validation" for r in rows)
    assert all(r["gold_ids"] == [ord(c) for c in "answer"] + [Tokenizer.eos_token_id] for r in rows)
    # Compare the existing canonical helper, rather than a second expected string.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from cis6200_llm_research.handoff.data import prompt
    for row in rows:
        assert (row["prefix_ids"], row["suffix_ids"]) == prompt(Tokenizer(), row["context_text"], row["question"])
    altered = [candidate("safe")]
    altered[0]["context_sha256"] = "wrong"
    with pytest.raises(ValueError, match="context changed"):
        data.materialize(altered, "validation", lambda d: b"changed", questions, Tokenizer())


def test_old64_rows_are_exactly_preserved_and_token_changes_fail():
    old_train = data.materialize([candidate("old")], "train", lambda d: b"context old", questions, Tokenizer())
    old_dev = data.materialize([candidate("dev")], "validation", lambda d: b"context dev", questions, Tokenizer())
    frozen = copy.deepcopy(old_train)
    kept = data.preserve_old64(old_train + old_dev, Tokenizer(), expected_documents=1, expected_rows=4)
    assert kept == frozen and all(a is b for a, b in zip(kept, old_train))
    broken = copy.deepcopy(old_train)
    broken[0]["gold_ids"][0] += 1
    with pytest.raises(ValueError, match="tokenization changed"):
        data.preserve_old64(broken, Tokenizer(), expected_documents=1, expected_rows=4)


def test_cross_split_context_alias_and_duplicate_example_are_rejected():
    rows = data.materialize([candidate("one")], "train", lambda d: b"context one", questions, Tokenizer())
    with pytest.raises(ValueError, match="Duplicate example"):
        data.audit(rows + rows[:1])
    alias = copy.deepcopy(rows[0]); alias.update(document_id="different", example_id="different-q1", split="test")
    with pytest.raises(ValueError, match="leakage"):
        data.audit(rows + [alias])


def test_source_packet_has_exact_scorer_allowlist_and_no_references():
    rows = data.materialize([candidate("dev")], "validation", lambda d: b"context dev", questions, Tokenizer())
    packet = data.source_only_packet(list(reversed(rows)))
    assert set(packet) == {"schema_version", "split", "cases"}
    assert packet["schema_version"] == 1 and packet["split"] == "dev"
    assert [r["case_id"] for r in packet["cases"]] == sorted(r["example_id"] for r in rows)
    assert all(set(r) == {"case_id", "document_id", "source", "question"} for r in packet["cases"])
    assert all(r["source"] == "context dev" for r in packet["cases"])


def test_protected_original_direct_symlink_and_escape_paths_are_blocked(tmp_path):
    protected = tmp_path / data.PROTECTED
    protected.parent.mkdir(parents=True)
    protected.write_text("DO NOT OPEN")
    alias = tmp_path / "alias.jsonl"; alias.symlink_to(protected)
    for path in (data.PROTECTED, "alias.jsonl"):
        with pytest.raises(ValueError, match="Protected original"):
            data.safe_path(tmp_path, path)
    with pytest.raises(ValueError, match="escapes"):
        data.safe_path(tmp_path, "../elsewhere")


def test_metadata_extractor_does_not_deserialize_qa_objects(monkeypatch):
    real_loads = json.loads
    def restricted(payload, *args, **kwargs):
        assert payload.startswith('"') and "DO_NOT_DECODE" not in payload
        return real_loads(payload, *args, **kwargs)
    monkeypatch.setattr(data.json, "loads", restricted)
    row = '{"document_id":"safe","context_sha256":"abc","question":"DO_NOT_DECODE","answer":"DO_NOT_DECODE"}'
    assert data.safe_metadata(row, ("document_id", "context_sha256")) == {"document_id": {"safe"}, "context_sha256": {"abc"}}


def test_audit_source_paths_map_original_ids_without_decoding_answers(monkeypatch):
    real_loads = json.loads
    def restricted(payload, *args, **kwargs):
        assert payload.startswith('"') and "DO_NOT_DECODE" not in payload
        return real_loads(payload, *args, **kwargs)
    monkeypatch.setattr(data.json, "loads", restricted)
    text = ('{"records":[{"document_id":"doc000","source":"saved/abcdefgh-q1.json","answer":"DO_NOT_DECODE"}],'
            '"source_pins":{"other/ijklmnop-q2.json":"hash"}}')
    docs, stats = data.audit_source_path_documents(text)
    assert docs == {"abcdefgh", "ijklmnop"}
    assert stats == {"record_source_paths": 1, "source_pin_filename_keys": 1}


def test_output_refuses_overwrite_sealed_permissions_and_budget(tmp_path):
    output = tmp_path / "new"
    writer = data.OutputWriter(output, limit=1024)
    writer.write("sealed/test.jsonl", [{"document_id": "test"}], jsonl=True, sealed=True)
    assert (output / "sealed").stat().st_mode & 0o777 == 0o700
    assert (output / "sealed/test.jsonl").stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        writer.write("sealed/test.jsonl", [{"document_id": "test"}], jsonl=True, sealed=True)
    with pytest.raises(ValueError, match="96 MiB"):
        writer.write("large.json", {"payload": "x" * 1024})
    assert not (output / "large.json").exists()
    with pytest.raises(FileExistsError):
        data.OutputWriter(output)


def test_root_freeze_binds_code_protocol_readiness_and_every_input():
    record = {"builder_sha256": "builder", "input_pins": {"cached": "source"}}
    approved = {"status": "approved_for_data_preparation", "builder_sha256": "builder",
                "readiness_sha256": "ready", "protocol_sha256": "protocol", "input_pins": {"cached": "source"}}
    data.verify_freeze(approved, record, "ready", "protocol")
    for key in approved:
        invalid = copy.deepcopy(approved); invalid[key] = "changed"
        with pytest.raises(ValueError, match="Root approval freeze"):
            data.verify_freeze(invalid, record, "ready", "protocol")
