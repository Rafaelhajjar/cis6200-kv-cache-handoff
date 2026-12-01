"""Deterministic, document-disjoint QA data for the November 28 interface sprint.

Tokenizer-only preparation: this module never loads a language model. Historical
final-test rows are inspected for exclusion metadata only, never deserialized.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import string
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cis6200_llm_research.handoff.data import PROMPT_ID, audit, prompt

TOKENIZER_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SPLIT_COUNTS = {"train": 24, "validation": 8, "diagnostic": 16}
LENGTHS = (256, 2048, 4096)
FILLER = "This archive contains routine maintenance reports. The equipment was checked and returned to storage.\n"


def digest(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def metadata(line, keys=("document_id", "split", "context_sha256")):
    """Read only safe exclusion fields; do not deserialize holdout context/QA."""
    result = {}
    for key in keys:
        match = re.search(r'"' + re.escape(key) + r'"\s*:\s*("(?:[^"\\]|\\.)*")', line)
        if not match:
            raise ValueError(f"Missing metadata field {key}")
        result[key] = json.loads(match.group(1))
    return result


def evidence_positions(tokenizer, prefix_ids, fact):
    text = tokenizer.decode(prefix_ids, skip_special_tokens=False)
    start = text.find(fact)
    if start < 0:
        raise ValueError("Evidence missing from formatted prefix")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != prefix_ids:
        raise ValueError("Decoded prefix does not round-trip for offset alignment")
    return [i for i, (a, b) in enumerate(encoded["offset_mapping"])
            if b > start and a < start + len(fact)]


def finish_row(tokenizer, row):
    row = dict(row)
    row["context_sha256"] = digest(row["context_text"])
    row["context_token_count"] = len(tokenizer.encode(row["context_text"], add_special_tokens=False))
    row["prompt_template_id"] = PROMPT_ID
    row["tokenizer_revision"] = TOKENIZER_REVISION
    row["prefix_ids"], row["suffix_ids"] = prompt(tokenizer, row["context_text"], row["question"])
    row["answer"] = row["answers"][0]
    row["gold_ids"] = tokenizer.encode(row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if row["source_name"] == "synthetic_debug":
        row["fact"] = row["support_annotation"]
        row["evidence_positions"] = evidence_positions(tokenizer, row["prefix_ids"], row["fact"])
    return row


def build_synthetic_rows(tokenizer, seed=620028, split_counts=None, lengths=LENGTHS,
                         forbidden_codes=()):
    """Three paired lengths per independent fact, unique codes across all splits."""
    split_counts = dict(SPLIT_COUNTS if split_counts is None else split_counts)
    if any(int(n) < 1 for n in split_counts.values()) or len(set(lengths)) != len(lengths):
        raise ValueError("Positive split sizes and unique lengths required")
    used_codes = set(forbidden_codes)
    used_projects = set()
    rows = []
    for split, count in split_counts.items():
        for i in range(count):
            doc = f"autoresearch-{seed}-{split}-{i:03d}"
            rng = random.Random(doc)
            project = "".join(rng.choices(string.ascii_uppercase, k=8))
            while project in used_projects:
                project = "".join(rng.choices(string.ascii_uppercase, k=8))
            used_projects.add(project)
            code = str(rng.randrange(10000000, 100000000))
            while code in used_codes:
                code = str(rng.randrange(10000000, 100000000))
            used_codes.add(code)
            fraction = (.1, .5, .9)[i % 3]
            fact = f"The access code for project {project} is {code}.\n"
            question = f"What is the access code for project {project}?"
            for length in lengths:
                # Same construction rule as the original synthetic debug task.
                available = length - len(tokenizer.encode(fact, add_special_tokens=False)) - 8
                if available <= 0:
                    raise ValueError("Requested length cannot contain the fact")
                filler = tokenizer.encode(FILLER * (length // 10 + 1), add_special_tokens=False)[:available]
                cut = int(len(filler) * fraction)
                context = tokenizer.decode(filler[:cut]) + "\n" + fact + tokenizer.decode(filler[cut:])
                row = finish_row(tokenizer, dict(example_id=f"{doc}-{length}", document_id=doc,
                    source_name="synthetic_debug", source_revision="autoresearch_paired_v1",
                    split=split, context_text=context, question=question, answers=[code],
                    answerable=True, support_annotation=fact.strip(), length_variant=length,
                    evidence_position=fraction, construction_seed=seed, project=project,
                    distractor_document_ids=[]))
                if row["context_token_count"] > length:
                    raise ValueError("Document exceeds declared token budget")
                if context.count(code) != 1 or not row["evidence_positions"]:
                    raise ValueError("Ambiguous or unaligned synthetic evidence")
                rows.append(row)
    validate_synthetic(rows, lengths)
    return rows


def validate_synthetic(rows, lengths=LENGTHS):
    audit(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["document_id"]].append(row)
    answers = []
    for doc, group in groups.items():
        if sorted(r["length_variant"] for r in group) != sorted(lengths):
            raise ValueError(f"Missing or duplicated length variant: {doc}")
        for key in ("split", "question", "answer", "project", "evidence_position"):
            if len({r[key] for r in group}) != 1:
                raise ValueError(f"Unpaired field {key}: {doc}")
        answers.append(group[0]["answer"])
    if len(set(answers)) != len(answers):
        raise ValueError("Answer leakage between independent documents")
    return {"examples": len(rows), "documents": len(groups)}


def paired_schedule(rows, arm, epochs, seed=620028):
    """Identical shuffled document order; mixed exposure rotates over three epochs.

    This is an optional common schedule helper. Each epoch visits each train fact
    exactly once. The mixed arm starts docs at different lengths, then rotates;
    after three epochs each fact has appeared at all three lengths.
    """
    if arm not in ("short", "mixed") or epochs < 1:
        raise ValueError("Expected short/mixed and a positive epoch count")
    groups = defaultdict(dict)
    for row in rows:
        if row["split"] == "train":
            groups[row["document_id"]][row["length_variant"]] = row
    if not groups or any(set(v) != set(LENGTHS) for v in groups.values()):
        raise ValueError("Complete paired training documents required")
    docs = sorted(groups)
    schedule = []
    for epoch in range(epochs):
        order = list(docs)
        random.Random(f"{seed}:epoch:{epoch}").shuffle(order)
        for doc in order:
            length = 256 if arm == "short" else LENGTHS[(docs.index(doc) + epoch) % 3]
            row = groups[doc][length]
            schedule.append(dict(update=len(schedule), epoch=epoch,
                                 document_id=doc, example_id=row["example_id"], length_variant=length))
    return schedule


def build_natural_rows(tokenizer, source, historical, seed=620028, train_documents=14,
                       validation_documents=8):
    historical_docs = {r["document_id"] for r in historical}
    historical_hashes = {r["context_sha256"] for r in historical}
    candidates = defaultdict(list)
    heldout_docs, heldout_hashes = set(), set()
    for line in Path(source).open():
        meta = metadata(line)
        if meta["split"] == "test":
            heldout_docs.add(meta["document_id"])
            heldout_hashes.add(meta["context_sha256"])
            continue
        if meta["split"] != "dev" or meta["document_id"] in historical_docs or meta["context_sha256"] in historical_hashes:
            continue
        row = json.loads(line)  # Only allowed development documents are deserialized.
        candidates[row["document_id"]].append(row)
    docs = sorted(candidates)
    random.Random(f"{seed}:natural").shuffle(docs)
    needed = train_documents + validation_documents
    if len(docs) < needed:
        raise ValueError(f"Only {len(docs)} safe local documents, need {needed}")
    result = []
    for i, doc in enumerate(docs[:needed]):
        for original in candidates[doc]:
            row = dict(original)
            row["source_split"] = row["split"]
            row["split"] = "train" if i < train_documents else "validation"
            # Retain unanswerable source rows but mark them out of initial training.
            row["initial_qa_eligible"] = bool(row["answerable"])
            if not row["answerable"]:
                row["answers"] = ["UNKNOWN"]
            result.append(finish_row(tokenizer, row))
    audit(result)
    if ({r["document_id"] for r in result} & (historical_docs | heldout_docs) or
            {r["context_sha256"] for r in result} & (historical_hashes | heldout_hashes)):
        raise ValueError("Natural data leaked historical evaluation or final holdout")
    return result, dict(available_safe_documents=len(candidates), heldout_document_ids_excluded=len(heldout_docs),
                        heldout_contexts_deserialized=0, historical_documents_excluded=len(historical_docs),
                        initial_training_filter="answerable == true; unanswerable rows retained only")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f"Refusing to change frozen data: {path}")
    path.write_text(text)


def write_manifest(path, rows):
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f"Refusing to change frozen manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    report = dict(audit(rows), sha256=digest(text), bytes=len(text.encode()),
                  answerable=dict(Counter(str(r["answerable"]).lower() for r in rows)),
                  context_tokens=[min(r["context_token_count"] for r in rows), max(r["context_token_count"] for r in rows)])
    write_json(path.with_suffix(".manifest.json"), report)
    return report


def prepare_dataset(tokenizer, output, seed=620028, historical_path=None, natural_path=None,
                    tiny_config=None):
    output = Path(output)
    historical_path = Path(historical_path or ROOT / "results/comparisons/20261104-initial-baselines-calibration6144/evaluation-examples.jsonl")
    natural_path = Path(natural_path or ROOT / "data/processed/handoff/repliqa.jsonl")
    tiny_config = Path(tiny_config or ROOT / "configs/handoff/lazy-qa-gate-20261124.json")
    historical = [json.loads(line) for line in historical_path.open()]
    cfg = json.loads(tiny_config.read_text())["data"]
    codes = {a for r in historical for a in r["answers"]}
    codes.update(cfg["train_codes"] + cfg["swapped_codes"] + cfg["fresh_codes"])
    synthetic = build_synthetic_rows(tokenizer, seed, forbidden_codes=codes)
    natural, safety = build_natural_rows(tokenizer, natural_path, historical, seed)
    if ({r["document_id"] for r in synthetic} & {r["document_id"] for r in historical} or
            {r["context_sha256"] for r in synthetic} & {r["context_sha256"] for r in historical} or
            {r["answer"] for r in synthetic} & codes):
        raise ValueError("Synthetic data overlap with prior development/tiny QA")
    reports = {}
    for name, rows in (("synthetic", synthetic), ("natural", natural)):
        reports[name] = write_manifest(output / f"{name}.jsonl", rows)
        for split in sorted({r["split"] for r in rows}):
            reports[f"{name}_{split}"] = write_manifest(output / f"{name}-{split}.jsonl", [r for r in rows if r["split"] == split])
    for arm in ("short", "mixed"):
        write_json(output / f"schedule-{arm}-3epochs.json", paired_schedule(synthetic, arm, 3, seed))
    report = dict(schema=1, seed=seed, tokenizer_revision=TOKENIZER_REVISION,
                  prompt_template_id=PROMPT_ID, synthetic_split_documents=SPLIT_COUNTS,
                  length_variants=list(LENGTHS), independent_unit="document_id; length variants and questions are paired",
                  diagnostic_split="locked until recipe/checkpoint selection; not historical final holdout",
                  final_holdout_used=False, natural=safety, manifests=reports,
                  provenance={str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in (historical_path, natural_path, tiny_config)},
                  prior_codes_excluded=len(codes), historical_examples=len(historical),
                  training_schedule="Runner chooses update budget; helper visits same document sequence per arm, mixed length rotates every epoch",
                  no_model_forward=True)
    write_json(output / "preparation.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/autoresearch/20261128-qa-interface/data")
    parser.add_argument("--seed", type=int, default=620028)
    parser.add_argument("--tokenizer", default=str(ROOT / "results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target"))
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report = prepare_dataset(tokenizer, ROOT / args.output, args.seed)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
