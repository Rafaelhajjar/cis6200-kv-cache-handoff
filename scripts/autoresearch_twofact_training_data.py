"""CPU/tokenizer preparation for a separate two-fact QA supervision study.

This reuses the frozen diagnostic constructor, then assigns new whole families
to train/validation. It never loads a language model or edits existing inputs.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

from autoresearch_multifact_data import (
    ROOT, DEFAULT_EXCLUSIONS, build_rows, read_used_rows, validate_rows,
)
from autoresearch_qa_data import (
    LENGTHS, TOKENIZER_REVISION, digest, metadata, write_manifest, write_json,
)
from cis6200_llm_research.handoff.data import audit, prompt, score

DEFAULT_OUTPUT = "results/autoresearch/20261128-twofact-qa/data"
SPLIT_COUNTS = {"train": 24, "validation": 8}
SEED = 62002892
SCHEDULE_SEED = 620028
EOS_ID = 151645


def used_manifests(root=ROOT):
    """Previously exposed manifests; omit reserved datasets from full decoding."""
    paths = {root / p for p in DEFAULT_EXCLUSIONS}
    paths.add(root / "results/autoresearch/20261128-qa-interface/multifact-data/examples.jsonl")
    for pattern in ("*/evaluation-examples.jsonl", "*/training-examples.json"):
        paths.update((root / "results/comparisons").glob(pattern))
    return sorted(paths)


def collect_exclusions(tokenizer, paths, protected_synthetic=()):
    exclusions = read_used_rows(paths, tokenizer)
    exclusions["protected_final_rows"] = 0
    for path in protected_synthetic:
        path = Path(path)
        raw = path.read_bytes()
        count = allowed = 0
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            count += 1
            safe = metadata(line)
            exclusions["document_ids"].add(safe["document_id"])
            exclusions["context_hashes"].add(safe["context_sha256"])
            if safe["split"] == "test":
                # Metadata only: never deserialize final-test context or QA.
                exclusions["protected_final_rows"] += 1
                continue
            row = json.loads(line)
            allowed += 1
            text = "\n".join(str(row.get(k, "")) for k in ("context_text", "question", "fact"))
            for key in ("prefix_ids", "query_ids", "continuation_ids"):
                if row.get(key):
                    text += "\n" + tokenizer.decode(row[key], skip_special_tokens=False)
            exclusions["codes"].update(re.findall(r"(?<!\d)\d{8}(?!\d)", text))
            exclusions["codes"].update(a for a in row.get("answers", []) if re.fullmatch(r"\d{8}", a))
            exclusions["projects"].update(w.upper() for w in re.findall(r"\b[A-Za-z]{4,}\b", text))
        exclusions["provenance"][str(path.resolve())] = dict(
            sha256=hashlib.sha256(raw).hexdigest(), rows=count,
            decoded_nonfinal_rows=allowed, final_rows_metadata_only=count-allowed)
    return exclusions


def build_training_rows(tokenizer, seed=SEED, split_counts=None, forbidden_codes=(), forbidden_projects=()):
    counts = dict(SPLIT_COUNTS if split_counts is None else split_counts)
    if set(counts) != {"train", "validation"} or any(type(n) is not int or n < 2 or n % 2 for n in counts.values()):
        raise ValueError("Need even positive train/validation family counts")
    rows = build_rows(tokenizer, sum(counts.values()), seed,
                      forbidden_codes=forbidden_codes, forbidden_projects=forbidden_projects)
    documents = sorted({r["document_id"] for r in rows})
    split_by_doc = {doc: ("train" if i < counts["train"] else "validation") for i, doc in enumerate(documents)}
    for row in rows:
        row.update(split=split_by_doc[row["document_id"]], diagnostic_only=False,
                   source_revision="autoresearch_twofact_supervision_v1",
                   latent_qa_id=f"{row['document_id']}-q{row['target_fact_index']}",
                   task_family="question_conditional_twofact_code_retrieval")
    validate_training_rows(rows, counts)
    return rows


def validate_training_rows(rows, split_counts=None):
    """Keep both questions and disjoint whole families; never collapse a row."""
    audit(rows)
    if not rows or any(r["split"] not in ("train", "validation") for r in rows):
        raise ValueError("Only nonempty train/validation rows are allowed")
    # Reuse all structural/fact/prefix checks without changing the frozen helper.
    report = validate_rows([dict(r, split="diagnostic") for r in rows])
    families = defaultdict(set)
    for row in rows:
        families[row["split"]].add(row["document_id"])
        if row.get("diagnostic_only") is not False:
            raise ValueError("Training rows must explicitly be eligible supervision")
        expected = f"{row['document_id']}-q{row['target_fact_index']}"
        if row.get("latent_qa_id") != expected:
            raise ValueError("Latent QA identity differs from document and target fact")
        if not re.fullmatch(r"\d{8}", row["answer"]) or len(row["gold_ids"]) != 9:
            raise ValueError("Eight code tokens plus one EOS are required")
    counts = {split: len(docs) for split, docs in families.items()}
    if set(counts) != {"train", "validation"} or (split_counts is not None and counts != split_counts):
        raise ValueError("Unexpected train/validation family coverage")
    report.update(split_document_families=counts,
                  split_examples=dict(Counter(r["split"] for r in rows)),
                  latent_training_qa_items=len({r["latent_qa_id"] for r in rows if r["split"] == "train"}))
    return report


def decoder_contract(tokenizer, rows):
    """Token-level supervision and original chat-prompt parity, without an LM."""
    for row in rows:
        gold = tokenizer.encode(row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if row["gold_ids"] != gold or len(gold) != 9 or tokenizer.decode(gold[:-1], skip_special_tokens=False) != row["answer"]:
            raise ValueError("Gold decoder must reproduce exactly eight digits plus EOS")
        if (row["prefix_ids"], row["suffix_ids"]) != prompt(tokenizer, row["context_text"], row["question"]):
            raise ValueError("Original document/question chat prompt differs")
    return dict(rows=len(rows), gold_tokens=9, answer_tokens=8,
                eos_token_id=tokenizer.eos_token_id, original_prompt_verified=True)


def training_order(rows, arm, steps, seed):
    """Identical dense/lazy latent QA order; complete three-epoch length cycles."""
    if arm not in ("lazy_mixed", "dense_mixed"):
        raise ValueError("This study supports only matched lazy_mixed/dense_mixed")
    by_item = defaultdict(dict)
    for row in rows:
        if row["split"] != "train" or not row.get("answerable", True):
            continue
        key = (row["document_id"], int(row["target_fact_index"]))
        length = int(row["length_variant"])
        if length in by_item[key]:
            raise ValueError("Duplicate latent QA and length; refusing silent overwrite")
        by_item[key][length] = row
    items = sorted(by_item)
    if not items or any(set(v) != set(LENGTHS) for v in by_item.values()):
        raise ValueError("Every latent QA item needs all three lengths")
    documents = defaultdict(set)
    for doc, target in items:
        documents[doc].add(target)
    if any(targets != {0, 1} for targets in documents.values()):
        raise ValueError("Every training family must retain both questions")
    if type(steps) is not int or steps < 1 or steps % (3 * len(items)):
        raise ValueError("Update budget must cover complete three-epoch QA cycles")
    ordinal = {item: i for i, item in enumerate(items)}
    result = []
    for epoch in range(steps // len(items)):
        current = list(items)
        random.Random(seed + epoch).shuffle(current)
        for item in current:
            length = LENGTHS[(epoch + ordinal[item]) % len(LENGTHS)]
            result.append(by_item[item][length])
    return result


def schedule_summary(order):
    return dict(updates=len(order),
                lengths=dict(Counter(str(r["length_variant"]) for r in order)),
                target_fact_index=dict(Counter(str(r["target_fact_index"]) for r in order)),
                visits_per_latent_qa=dict(Counter(r["latent_qa_id"] for r in order)),
                visits_per_example=dict(Counter(r["example_id"] for r in order)))


def validate_prediction(record, row, tokenizer, stop_ids, limit):
    """Strict evaluation resume guard, including both configured EOS IDs."""
    for key in ("example_id", "document_id", "length_variant", "question_pair_id", "target_fact_index"):
        if record.get(key) != row[key]:
            raise ValueError("Prediction row identity differs: " + key)
    if record.get("answers") != row["answers"]:
        raise ValueError("Prediction references differ")
    tokens = record.get("token_ids")
    if not isinstance(tokens, list) or not tokens or len(tokens) > limit or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("Prediction generation tokens invalid")
    if any(t in stop_ids for t in tokens[:-1]) or (tokens[-1] not in stop_ids and len(tokens) != limit):
        raise ValueError("Prediction stop trajectory invalid")
    prediction = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    if record.get("prediction") != prediction:
        raise ValueError("Prediction token decode differs")
    expected = dict(score(prediction, row["answers"]),
                    strict_em=float(prediction.strip() == row["answer"]),
                    code_present=row["answer"] in prediction,
                    wrong_code_present=row["counterfactual_wrong_code"] in prediction,
                    terminated_with_eos=tokens[-1] in stop_ids)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Prediction metrics differ from saved tokens/references")
    return record


def conditional_pair_score(records):
    """Question-conditional primary outcome; all exact-prefix pairs required."""
    pairs = defaultdict(list)
    if not records:
        raise ValueError("Nonempty paired predictions required")
    for record in records:
        pairs[record["question_pair_id"]].append(record)
    grouped = defaultdict(list)
    for pair, group in pairs.items():
        if len(group) != 2 or {r["target_fact_index"] for r in group} != {0, 1}:
            raise ValueError("Each exact-prefix pair needs both target questions")
        if len({r["document_id"] for r in group}) != 1 or len({r["length_variant"] for r in group}) != 1:
            raise ValueError("Pair document/length differs")
        grouped[str(group[0]["length_variant"])].append(dict(
            both_strict_correct=all(r["strict_em"] == 1 for r in group),
            both_normalized_correct=all(r["em"] == 1 for r in group),
            answer_changes=group[0]["prediction"].strip() != group[1]["prediction"].strip(),
            both_valid_termination=all(r["terminated_with_eos"] for r in group)))
    return {length: dict(pairs=len(values), **{
        key: sum(v[key] for v in values) / len(values) for key in values[0]})
        for length, values in grouped.items()}


def prepare(tokenizer, output, paths, seed=SEED, split_counts=None, protected_synthetic=(), schedule_seed=SCHEDULE_SEED):
    output = Path(output)
    counts = dict(SPLIT_COUNTS if split_counts is None else split_counts)
    exclusions = collect_exclusions(tokenizer, paths, protected_synthetic)
    rows = build_training_rows(tokenizer, seed, counts, exclusions["codes"], exclusions["projects"])
    if {r["document_id"] for r in rows} & exclusions["document_ids"] or {r["context_sha256"] for r in rows} & exclusions["context_hashes"]:
        raise ValueError("New documents overlap exclusion metadata")
    report = validate_training_rows(rows, counts)
    report.update(decoder=decoder_contract(tokenizer, rows), seed=seed, schedule_seed=schedule_seed,
                  tokenizer_revision=TOKENIZER_REVISION, no_model_forward=True,
                  training_executed=False, final_holdout_used=False,
                  final_holdout_exclusion="Protected source test rows contribute document/context metadata only; their code/QA contents are not decoded.",
                  excluded_codes=len(exclusions["codes"]), excluded_prior_words_or_projects=len(exclusions["projects"]),
                  protected_final_rows_metadata_only=exclusions["protected_final_rows"],
                  exclusions=exclusions["provenance"], manifests={})
    for name, selected in (("examples", rows), ("train", [r for r in rows if r["split"] == "train"]),
                           ("validation", [r for r in rows if r["split"] == "validation"])):
        report["manifests"][name] = write_manifest(output / f"{name}.jsonl", selected)
    # Canonical execution schedule: same function imported by the versioned runner.
    steps = 15 * counts["train"] * 2
    order = training_order(rows, "lazy_mixed", steps, schedule_seed)
    if order != training_order(rows, "dense_mixed", steps, schedule_seed):
        raise RuntimeError("Dense/lazy schedules differ")
    schedule = [dict(step=i+1, example_id=r["example_id"], document_id=r["document_id"],
                     latent_qa_id=r["latent_qa_id"], target_fact_index=r["target_fact_index"],
                     length_variant=r["length_variant"], gold_ids=r["gold_ids"]) for i, r in enumerate(order)]
    write_json(output / "schedule-720.json", schedule)
    report["schedule"] = schedule_summary(order)
    report["schedule"]["sha256"] = digest((output / "schedule-720.json").read_bytes())
    write_json(output / "preparation.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--schedule-seed", type=int, default=SCHEDULE_SEED)
    parser.add_argument("--tokenizer", default=str(ROOT / "results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target"))
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report = prepare(tokenizer, ROOT / args.output, used_manifests(), args.seed,
                     protected_synthetic=[ROOT / "data/processed/handoff/synthetic.jsonl", ROOT / "data/processed/handoff-smoke/synthetic.jsonl"],
                     schedule_seed=args.schedule_seed)
    print(json.dumps({k: v for k, v in report.items() if k not in ("exclusions", "schedule")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
