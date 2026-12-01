"""Paired exposure, split independence and holdout exclusion are experimental invariants."""
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import autoresearch_qa_data as data


class Tokenizer:
    eos_token_id = 999999

    def encode(self, text, **kwargs):
        return [ord(x) for x in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)

    def __call__(self, text, **kwargs):
        return dict(input_ids=self.encode(text), offset_mapping=[(i, i + 1) for i in range(len(text))])

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        text = "".join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
        return self.encode(text + ("<assistant>\n" if add_generation_prompt else ""))


@pytest.fixture
def rows():
    return data.build_synthetic_rows(Tokenizer(), split_counts={"train": 3, "validation": 2, "diagnostic": 1})


def test_synthetic_pairs_are_deterministic_unique_and_answer_supervised(rows):
    again = data.build_synthetic_rows(Tokenizer(), split_counts={"train": 3, "validation": 2, "diagnostic": 1})
    assert rows == again
    assert data.validate_synthetic(rows) == {"examples": 18, "documents": 6}
    for row in rows:
        assert row["answer"] in row["context_text"]
        assert row["context_text"].count(row["answer"]) == 1
        assert row["answer"] not in row["question"]
        assert row["gold_ids"] == Tokenizer().encode(row["answer"]) + [Tokenizer.eos_token_id]
        assert row["context_token_count"] <= row["length_variant"]
        assert row["evidence_positions"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["document_id"]].append(row)
    assert len({g[0]["answer"] for g in grouped.values()}) == len(grouped)
    assert {g[0]["evidence_position"] for g in grouped.values()} == {.1, .5, .9}


def test_prior_codes_are_explicitly_excluded(rows):
    forbidden = {r["answer"] for r in rows}
    new = data.build_synthetic_rows(Tokenizer(), split_counts={"train": 3, "validation": 2, "diagnostic": 1}, forbidden_codes=forbidden)
    assert not {r["answer"] for r in new} & forbidden


def test_corrupt_split_or_pair_is_rejected(rows):
    bad = copy.deepcopy(rows)
    bad[0]["split"] = "validation"
    with pytest.raises(ValueError, match="leakage"):
        data.validate_synthetic(bad)
    with pytest.raises(ValueError, match="Missing or duplicated"):
        data.validate_synthetic(rows[:-1])
    bad = copy.deepcopy(rows)
    bad[0]["answer"] = "00000000"
    with pytest.raises(ValueError, match="Unpaired field answer"):
        data.validate_synthetic(bad)


def test_schedule_matches_facts_and_updates_while_rotating_lengths(rows):
    short = data.paired_schedule(rows, "short", 3)
    mixed = data.paired_schedule(rows, "mixed", 3)
    assert [r["document_id"] for r in short] == [r["document_id"] for r in mixed]
    assert len(short) == len(mixed) == 9
    assert {r["length_variant"] for r in short} == {256}
    lengths = defaultdict(list)
    for row in mixed:
        lengths[row["document_id"]].append(row["length_variant"])
    assert all(Counter(v) == Counter(data.LENGTHS) for v in lengths.values())
    assert short == data.paired_schedule(rows, "short", 3)
    assert all("train" in r["document_id"] for r in short + mixed)


def natural_row(doc, split="dev", answerable=True):
    text = f"The document {doc} records a useful supported answer."
    return dict(example_id=doc + "-q1", document_id=doc, split=split,
                context_text=text, context_sha256=data.digest(text), source_name="repliqa",
                source_revision="pinned", question="What does it record?", answers=["useful supported answer"],
                answerable=answerable, support_annotation="useful supported answer", length_variant="natural")


def test_natural_excludes_historical_and_never_deserializes_holdout_context(tmp_path, monkeypatch):
    source_rows = [natural_row("old"), natural_row("safe1"), natural_row("safe2", answerable=False),
                   natural_row("safe3"), natural_row("SECRET-HOLDOUT", "test")]
    path = tmp_path / "source.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in source_rows))
    loads = json.loads

    def protected(value, *args, **kwargs):
        if "SECRET-HOLDOUT" in value and "context_text" in value:
            raise AssertionError("Heldout context was deserialized")
        return loads(value, *args, **kwargs)

    monkeypatch.setattr(data.json, "loads", protected)
    result, safety = data.build_natural_rows(Tokenizer(), path, [source_rows[0]], train_documents=2, validation_documents=1)
    assert {r["document_id"] for r in result} == {"safe1", "safe2", "safe3"}
    assert safety["heldout_document_ids_excluded"] == 1
    assert safety["heldout_contexts_deserialized"] == 0
    unanswerable = next(r for r in result if not r["answerable"])
    assert not unanswerable["initial_qa_eligible"] and unanswerable["answer"] == "UNKNOWN"


def test_natural_content_overlap_is_excluded_even_if_document_id_changes(tmp_path):
    original = natural_row("original")
    duplicate = dict(original, document_id="renamed", example_id="renamed-q1")
    path = tmp_path / "source.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [duplicate, natural_row("safe1"), natural_row("safe2")]))
    result, _ = data.build_natural_rows(Tokenizer(), path, [original], train_documents=1, validation_documents=1)
    assert len(result) == 2
    assert "renamed" not in {r["document_id"] for r in result}


def test_manifest_refuses_to_replace_different_frozen_data(tmp_path, rows):
    path = tmp_path / "data.jsonl"
    data.write_manifest(path, rows)
    data.write_manifest(path, rows)
    changed = copy.deepcopy(rows)
    changed[0]["question"] = "Different recipe"
    with pytest.raises(FileExistsError, match="frozen manifest"):
        data.write_manifest(path, changed)
