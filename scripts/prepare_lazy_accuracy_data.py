"""CPU-only, frozen-contract preparation for lazy-accuracy-v1.

Default/readiness mode hashes cached inputs and reads spent exclusion metadata;
it does not inspect the parquet's rows. Execution needs a coordinator freeze.
The protected original handoff JSONL is never opened, including via symlinks.
No language model, network client, candidate outputs, or grading code is used.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
PROMPT_ID = "document_then_question_v1"
INSTRUCTION = "Answer the question using the document. Return only the answer, without explanation. If the document does not contain the answer, say UNKNOWN."

SOURCE_REVISION = "bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd"
SOURCE_SHA256 = "bac515a40521a2f1b15bf20dc65c07920d9d3e565a315d42d840866bcd8f6f03"
OLD64_SHA256 = "8d078f81c8657704df68dc1a30354fa5bc1a6c30743231897e5b559ee4044055"
EVALUATION_SHA256 = "132e8bbe418cfb0579a4e5ce13b5cabb36352afe64917746bbfab12cd05bd243"
EXPANSION = "results/autoresearch/20261128-qa-interface/data-expansion-64"
SOURCE = EXPANSION + "/raw/repliqa_0-00000-of-00001.parquet"
OLD64 = EXPANSION + "/natural64-with-original-validation.jsonl"
EVALUATION = "results/autoresearch/20261128-confirmation/quality-v1/evaluation-rows.json"
TOKENIZER = "results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target"
OUTPUT = "results/autoresearch/20261129-lazy-accuracy-v1/data"
REPORT = "reports/2026-11-29-lazy-accuracy-data"
PROTECTED = "data/processed/handoff/repliqa.jsonl"
PREVIEW_DOCUMENT_IDS = ("kiqpsbuw", "mycoqoci", "nndbkyfx", "mnovuvpz", "mphghmlq", "npygpdnh")
AUDIT_METADATA = (
    "reports/2026-11-29-eight-hour-audit/CRITERIA-CANDIDATE-KEY-ROOT-ONLY.json",
)
SEED = 62002901
LIMIT = 96 * 1024 * 1024


def sha256(payload):
    return hashlib.sha256(payload.encode("utf-8") if isinstance(payload, str) else payload).hexdigest()


def finish_row(tokenizer, row):
    """Exact document_then_question_v1 formatting, without importing torch.

    The canonical helper source is pinned in readiness; fixture tests compare
    this formatting with that helper. Neither function creates a model.
    """
    row = dict(row)
    base = [{"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": "Document:\n" + row["context_text"]}]
    kwargs = dict(tokenize=True, enable_thinking=False)
    prefix = tokenizer.apply_chat_template(base, add_generation_prompt=False, **kwargs)
    full = tokenizer.apply_chat_template(base + [{"role": "user", "content": "Question:\n" + row["question"]}],
                                         add_generation_prompt=True, **kwargs)
    if full[:len(prefix)] != prefix:
        raise ValueError("Chat-template boundary changed tokenization")
    row.update(context_sha256=sha256(row["context_text"]),
               context_token_count=len(tokenizer.encode(row["context_text"], add_special_tokens=False)),
               prompt_template_id=PROMPT_ID, tokenizer_revision=TOKENIZER_REVISION,
               prefix_ids=prefix, suffix_ids=full[len(prefix):], answer=row["answers"][0])
    row["gold_ids"] = tokenizer.encode(row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    return row


def audit(rows):
    seen, docs, hashes = set(), {}, {}
    for row in rows:
        if row["context_sha256"] != sha256(row["context_text"]):
            raise ValueError("Context hash mismatch")
        if row["example_id"] in seen:
            raise ValueError("Duplicate example ID")
        seen.add(row["example_id"])
        for key, mapping in ((row["document_id"], docs), (row["context_sha256"], hashes)):
            if key in mapping and mapping[key] != row["split"]:
                raise ValueError("Document/content leakage across splits")
            mapping[key] = row["split"]


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Input/output escapes the canonical project root")
    if path == (root / PROTECTED).resolve():
        raise ValueError("Protected original handoff JSONL must never be opened")
    return path


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_metadata(text, keys):
    """Extract string metadata only; never deserialize article/question/answer objects."""
    out = {}
    for key in keys:
        pattern = r'"' + re.escape(key) + r'"\s*:\s*("(?:[^"\\]|\\.)*")'
        out[key] = {json.loads(m.group(1)) for m in re.finditer(pattern, text)}
    return out


def audit_source_path_documents(text):
    """Raw source IDs from recorded paths, never opaque article aliases/answers."""
    sources = safe_metadata(text, ("source",))["source"]
    # Only JSON object keys with an explicit prediction filename are relevant.
    # json.loads sees those quoted path strings, never candidate answer values.
    pattern = r'("(?:[^"\\]|\\.)*/[a-z]{8}-q[1-5]\.json")\s*:'
    path_keys = {json.loads(m.group(1)) for m in re.finditer(pattern, text)}
    paths = sources | path_keys
    documents = {m.group(1) for path in paths for m in re.finditer(r'(?:^|/)([a-z]{8})-q[1-5](?:\.|/|$)', path)}
    return documents, {"record_source_paths": len(sources), "source_pin_filename_keys": len(path_keys)}


def protocol():
    return {
        "schema": 1, "status": "UNRUN", "seed": SEED,
        "source_revision": SOURCE_REVISION, "source_sha256": SOURCE_SHA256,
        "tokenizer_revision": TOKENIZER_REVISION, "prompt_template_id": PROMPT_ID,
        "documents": {"existing_train": 64, "new_train": 192, "total_train": 256,
                      "fresh_dev": 32, "sealed_test": 128},
        "max_document_tokens": 2048, "max_gold_tokens_including_EOS": 64,
        "max_native_prefix_tokens": 4096, "max_question_suffix_tokens": 128,
        "post_seal_prompt_overflow": "Fail without replacement/reselection; preserve attempted IDs for coordinator review.",
        "source_questions_per_document": 5,
        "eligibility": "Whole natural document; at least one answerable QA; reject whole family if any answerable answer+EOS exceeds 64 tokens; omit only unanswerable rows.",
        "partition": "Sort eligible document IDs, shuffle once with Python random.Random(seed); first128 test, next32 dev, next192 new train. Never stratify/select on outputs or semantic difficulty.",
        "deduplication": "Reject historical exact context hashes; retain lexicographically first eligible ID per exact context hash. Reject duplicate source question IDs. No semantic/near-duplicate independence claim.",
        "exposure_order": "Compute eligibility from contexts/answer sentinels/token counts only, without question strings; freeze IDs/hash metadata before extracting any selected question strings. Test content is written only into sealed/test.jsonl.",
        "old64": "Preserve every existing eligible training row object, primary answer/question strings, IDs, token IDs, annotations and construction seed; do not add old validation rows.",
        "monitor": {"documents": 8, "source": "existing64 train", "seed": SEED + 1},
        "dev_capture": "First lexicographic eligible dev example_id, selected without outputs.",
        "source_only_dev": "Full dev articles and questions only, no reference answers, support annotations, tokenized gold or candidate responses.",
        "output_budget_bytes": LIMIT, "model_forward": False, "new_download": False,
        "historical_coverage_limit": "Recorded registry plus explicit current panels/audit metadata/preview IDs; not exhaustive unregistered history, pretraining, semantic or near-duplicate audit.",
    }


def collect_exclusions(root=ROOT):
    root = Path(root)
    registry_path = EXPANSION + "/exclusion-registry.json"
    old_registry = json.loads(safe_path(root, registry_path).read_text())
    docs = set(old_registry["document_ids"])
    hashes = set(old_registry["context_hashes"])
    coverage = [{"path": registry_path, "kind": "recorded historical union",
                 "document_ids": len(docs), "context_hashes": len(hashes),
                 "historical_source_pins": old_registry["source_manifest_hashes"],
                 "original_sources_reopened": False}]
    old_text = safe_path(root, OLD64).read_text()
    train, validation = [], []
    for line in old_text.splitlines():
        fields = safe_metadata(line, ("document_id", "context_sha256", "example_id", "split"))
        if any(len(fields[k]) != 1 for k in fields):
            raise ValueError("Missing/ambiguous saved current64 metadata")
        row = {k: next(iter(v)) for k, v in fields.items()}
        if row["split"] == "train":
            train.append(row)
        elif row["split"] == "validation":
            validation.append(row)
        else:
            raise ValueError("Unexpected split in saved current64 manifest")
        docs.add(row["document_id"]); hashes.add(row["context_sha256"])
    if len(train) != 242 or len({r["document_id"] for r in train}) != 64:
        raise ValueError("Current64 cohort count changed")
    if len(validation) != 40 or len({r["document_id"] for r in validation}) != 8:
        raise ValueError("Original validation cohort count changed")
    coverage.append({"path": OLD64, "kind": "current64 train plus old8 validation",
                     "train_rows": 242, "train_documents": 64, "validation_raw_rows": 40,
                     "validation_documents": 8})
    for name in (EVALUATION,) + AUDIT_METADATA:
        text = safe_path(root, name).read_text()
        details = {}
        if name in AUDIT_METADATA:
            found, details = audit_source_path_documents(text)
            context_hashes = set()
        else:
            fields = safe_metadata(text, ("document_id", "context_sha256"))
            found, context_hashes = fields["document_id"], fields["context_sha256"]
            if len(found) != 128:
                raise ValueError("Spent confirmation document count changed")
        if not found:
            raise ValueError("Audit exclusion metadata contains no usable document IDs")
        details.update(overlap_with_prior_document_ids=len(found & docs),
                       newly_added_document_ids=len(found - docs))
        docs.update(found); hashes.update(context_hashes)
        coverage.append({"path": name, "kind": "spent saved metadata only",
                         "document_ids": len(found), "context_hashes": len(context_hashes), **details})
    docs.update(PREVIEW_DOCUMENT_IDS)
    coverage.append({"kind": "official HF dataset-viewer examples exposed before freeze",
                     "document_ids": list(PREVIEW_DOCUMENT_IDS), "context_hashes_available": False})
    return {"document_ids": sorted(docs), "context_hashes": sorted(hashes), "coverage": coverage,
            "old_train_document_ids": sorted({r["document_id"] for r in train}),
            "old_train_example_ids": sorted(r["example_id"] for r in train),
            "protected_original_opened": False, "coverage_limit": protocol()["historical_coverage_limit"]}


def readiness(root=ROOT):
    root = Path(root)
    inputs = [SOURCE, OLD64, EVALUATION, EXPANSION + "/exclusion-registry.json",
              EXPANSION + "/PREPARATION.json", EXPANSION + "/raw/DOWNLOAD.json",
              EXPANSION + "/raw/SOURCE-CARD.md", EXPANSION + "/raw/SOURCE-CARD-PROVENANCE.json",
              "scripts/autoresearch_qa_data.py", "src/cis6200_llm_research/handoff/data.py"]
    inputs += list(AUDIT_METADATA)
    inputs += [str(p.relative_to(root)) for p in sorted(safe_path(root, TOKENIZER).iterdir())
               if p.is_file() and (p.name.startswith("tokenizer") or p.name in ("vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"))]
    pins = {name: file_sha256(safe_path(root, name)) for name in inputs}
    if pins[SOURCE] != SOURCE_SHA256 or pins[OLD64] != OLD64_SHA256 or pins[EVALUATION] != EVALUATION_SHA256:
        raise ValueError("A pinned cached source/current64/evaluation artifact changed")
    previous = json.loads(safe_path(root, EXPANSION + "/PREPARATION.json").read_text())
    if pins[TOKENIZER + "/tokenizer.json"] != previous["tokenizer_json_sha256"]:
        raise ValueError("Pinned native target tokenizer changed")
    download = json.loads(safe_path(root, EXPANSION + "/raw/DOWNLOAD.json").read_text())
    if download["revision"] != SOURCE_REVISION or download["sha256"] != SOURCE_SHA256:
        raise ValueError("Cached source provenance changed")
    card = json.loads(safe_path(root, EXPANSION + "/raw/SOURCE-CARD-PROVENANCE.json").read_text())
    if pins[EXPANSION + "/raw/SOURCE-CARD.md"] != card["sha256"]:
        raise ValueError("Cached source card changed")
    exclusions = collect_exclusions(root)
    versions = {name: importlib.metadata.version(name) for name in ("pyarrow", "transformers", "tokenizers")}
    if versions["pyarrow"] != "21.0.0":
        raise ValueError("Use the pinned pyarrow 21.0.0 project environment")
    return {"schema": 1, "status": "UNRUN_READY_FOR_ROOT_REVIEW", "protocol": protocol(),
            "builder_sha256": file_sha256(Path(__file__)), "input_pins": pins,
            "exclusion_metadata": exclusions, "versions": versions,
            "fresh_supply_count": None, "fresh_supply_verified": False,
            "parquet_rows_inspected": False, "tokenizer_constructed": False,
            "model_constructed": False, "new_download": False}


def is_answerable(answer, support):
    if not isinstance(answer, str) or not answer.strip():
        return False
    if isinstance(support, str) and support.strip().upper() == "NA":
        return False
    return answer.strip().lower() not in {"na", "n/a", "unanswerable", "no answer", "unknown",
                                         "the answer is not found in the document."}


def eligible_metadata(documents, load_context, load_answers, tokenizer, excluded_docs,
                      excluded_hashes, max_context_tokens=2048, max_gold_tokens=64):
    """Only deterministic eligibility signals; never call a question-text loader."""
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must have an EOS token")
    candidates, stats, hashes, seen_questions = [], Counter(), set(), set()
    for doc in sorted(documents):
        stats["source_documents"] += 1
        if doc in excluded_docs:
            stats["historical_id_excluded"] += 1
            continue
        payload = load_context(doc)
        context_hash = sha256(payload)
        if context_hash in excluded_hashes:
            stats["historical_hash_excluded"] += 1
            continue
        context = payload.decode("utf-8") if isinstance(payload, bytes) else payload
        n = len(tokenizer.encode(context, add_special_tokens=False))
        if not 0 < n <= max_context_tokens:
            stats["context_budget_excluded"] += 1
            continue
        answers = load_answers(doc)
        if len(answers) != 5 or any(q["document_id"] != doc for q in answers):
            raise ValueError("Incomplete or misassigned five-question document")
        qids = [q["question_id"] for q in answers]
        if len(set(qids)) != 5 or set(qids) & seen_questions:
            raise ValueError("Duplicate source question ID")
        seen_questions.update(qids)
        eligible = [q for q in answers if is_answerable(q["answer"], q.get("long_answer"))]
        if not eligible:
            stats["no_answerable_qa_excluded"] += 1
            continue
        if any(len(tokenizer.encode(q["answer"], add_special_tokens=False)) + 1 > max_gold_tokens for q in eligible):
            stats["gold_budget_family_excluded"] += 1
            continue
        if context_hash in hashes:
            stats["exact_context_alias_excluded"] += 1
            continue
        hashes.add(context_hash)
        candidates.append({"document_id": doc, "context_sha256": context_hash,
                           "context_token_count": n, "example_ids": sorted(q["question_id"] for q in eligible),
                           "all_source_example_ids": sorted(qids)})
    stats["eligible_unique_documents"] = len(candidates)
    return candidates, dict(stats)


def partition(candidates, seed=SEED, test_count=128, dev_count=32, train_count=192):
    if any(n < 1 for n in (test_count, dev_count, train_count)):
        raise ValueError("Every fresh split needs at least one document")
    by_id = {r["document_id"]: r for r in candidates}
    if len(by_id) != len(candidates) or len({r["context_sha256"] for r in candidates}) != len(candidates):
        raise ValueError("Duplicate document or exact context in eligible metadata")
    ids = sorted(by_id); random.Random(seed).shuffle(ids)
    total = test_count + dev_count + train_count
    if len(ids) < total:
        raise ValueError(f"Insufficient eligible disjoint supply: {len(ids)} documents; need {total}")
    return {"test": [by_id[d] for d in ids[:test_count]],
            "validation": [by_id[d] for d in ids[test_count:test_count + dev_count]],
            "train": [by_id[d] for d in ids[test_count + dev_count:total]]}


def materialize(metadata, split, load_context, load_questions, tokenizer):
    rows = []
    for item in metadata:
        doc = item["document_id"]
        payload = load_context(doc)
        if sha256(payload) != item["context_sha256"]:
            raise ValueError("Selected context changed after ID seal")
        context = payload.decode("utf-8") if isinstance(payload, bytes) else payload
        eligible_ids = set(item["example_ids"])
        questions = load_questions(doc)
        if len(questions) != 5 or {q["question_id"] for q in questions} != set(item["all_source_example_ids"]):
            raise ValueError("Selected question family changed after ID seal")
        for q in sorted(questions, key=lambda x: x["question_id"]):
            if q["question_id"] not in eligible_ids:
                continue
            if q["document_id"] != doc or not is_answerable(q["answer"], q.get("long_answer")):
                raise ValueError("Selected QA eligibility changed after ID seal")
            row = finish_row(tokenizer, dict(example_id=q["question_id"], document_id=doc,
                family_id=doc, source_name="repliqa", source_revision=SOURCE_REVISION,
                source_split="repliqa_0", split=split, context_text=context,
                question=q["question"], answers=[q["answer"]], answerable=True,
                initial_qa_eligible=True, support_annotation=q.get("long_answer"),
                length_variant="natural", document_topic=q.get("document_topic"),
                document_path=q.get("document_path"), construction_seed=SEED, distractor_document_ids=[]))
            if len(row["gold_ids"]) > 64 or row["context_token_count"] > 2048:
                raise ValueError("Materialized QA exceeds frozen token budgets")
            if len(row["prefix_ids"]) > 4096 or len(row["suffix_ids"]) > 128:
                raise ValueError("Selected native prompt exceeds runner budget; fail without reselection")
            rows.append(row)
    return rows


def preserve_old64(rows, tokenizer, expected_documents=64, expected_rows=242):
    selected = [r for r in rows if r["split"] == "train"]
    if len(selected) != expected_rows or len({r["document_id"] for r in selected}) != expected_documents:
        raise ValueError("Existing64 cohort changed")
    audit(selected)
    for row in selected:
        if not row["answerable"] or not row["initial_qa_eligible"] or not is_answerable(row["answer"], row.get("support_annotation")):
            raise ValueError("Existing64 contains ineligible QA")
        if row["answers"][0] != row["answer"] or row["context_token_count"] > 2048 or not 1 < len(row["gold_ids"]) <= 64:
            raise ValueError("Existing64 schema/budget mismatch")
        if row["prompt_template_id"] != PROMPT_ID or row["tokenizer_revision"] != TOKENIZER_REVISION:
            raise ValueError("Existing64 prompt/tokenizer mismatch")
        rebuilt = finish_row(tokenizer, row)
        if any(rebuilt[k] != row[k] for k in ("prefix_ids", "suffix_ids", "gold_ids", "context_sha256", "context_token_count")):
            raise ValueError("Existing64 native tokenization changed")
    return selected


def source_only_packet(dev_rows):
    return {"schema_version": 1, "split": "dev", "cases": [
        {"case_id": row["example_id"], "document_id": row["document_id"],
         "source": row["context_text"], "question": row["question"]}
        for row in sorted(dev_rows, key=lambda r: r["example_id"])]}


class OutputWriter:
    def __init__(self, output, limit=LIMIT):
        self.output, self.limit, self.bytes = Path(output), limit, 0
        self.output.mkdir(parents=True, exist_ok=False)

    def write(self, name, value, *, jsonl=False, sealed=False):
        payload = (("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in value)) if jsonl
                   else json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        if self.bytes + len(payload) > self.limit:
            raise ValueError("Dataset output budget would exceed 96 MiB")
        path = self.output / name
        if not path.resolve().is_relative_to(self.output.resolve()):
            raise ValueError("Output path escapes dataset directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        if sealed:
            path.parent.chmod(0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if sealed else 0o644)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
        self.bytes += len(payload)
        record = {"path": str(path), "sha256": sha256(payload), "bytes": len(payload)}
        if jsonl:
            record.update(examples=len(value), documents=len({r["document_id"] for r in value}))
        return record


def verify_freeze(freeze, record, readiness_sha256, protocol_sha256):
    expected = {"status": "approved_for_data_preparation", "builder_sha256": record["builder_sha256"],
                "readiness_sha256": readiness_sha256, "protocol_sha256": protocol_sha256,
                "input_pins": record["input_pins"]}
    if any(freeze.get(k) != v for k, v in expected.items()):
        raise ValueError("Root approval freeze does not match builder/protocol/readiness/input pins")


def execute(root, frozen_readiness, freeze_path):
    root = Path(root)
    readypath = safe_path(root, frozen_readiness)
    previous = json.loads(readypath.read_text())
    current = readiness(root)
    if current != previous:
        raise ValueError("Readiness inputs, builder or exclusion metadata changed; root must review again")
    proto = safe_path(root, REPORT + "/PROTOCOL.json")
    freeze_path = safe_path(root, freeze_path)
    freeze = json.loads(freeze_path.read_text())
    verify_freeze(freeze, current, file_sha256(readypath), file_sha256(proto))
    if json.loads(proto.read_text()) != protocol():
        raise ValueError("Frozen data protocol differs from implemented protocol")
    from transformers import AutoTokenizer
    import pyarrow as pa
    import pyarrow.parquet as pq
    tokenizer = AutoTokenizer.from_pretrained(safe_path(root, TOKENIZER), local_files_only=True)
    source = pq.ParquetFile(safe_path(root, SOURCE))
    ids = source.read(columns=["document_id", "question_id"])
    index = defaultdict(list)
    question_ids = ids.column("question_id").to_pylist()
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Duplicate source question IDs in pinned parquet")
    for i, doc in enumerate(ids.column("document_id").to_pylist()):
        index[doc].append(i)
    if any(len(ix) != 5 for ix in index.values()):
        raise ValueError("Pinned source is not five questions per document")
    excluded = current["exclusion_metadata"]
    forbidden = set(excluded["document_ids"])
    contexts = source.read(columns=["document_extracted"]).column("document_extracted")
    answers = source.read(columns=["document_id", "question_id", "answer", "long_answer"])
    questions = None
    def context(doc):
        if doc in forbidden:
            raise ValueError("Historical source context access blocked")
        buffers = [contexts[i].as_buffer().to_pybytes() for i in index[doc]]
        if len({sha256(b) for b in buffers}) != 1:
            raise ValueError("Source document has inconsistent context strings")
        return buffers[0]
    def eligibility_answers(doc):
        if doc in forbidden:
            raise ValueError("Historical source answer access blocked")
        return answers.take(pa.array(index[doc])).to_pylist()
    ids_sealed = False
    def selected_questions(doc):
        nonlocal questions
        if not ids_sealed or doc in forbidden:
            raise ValueError("Selected QA access before ID seal or for historical source")
        if questions is None:
            questions = source.read(columns=["document_id", "document_topic", "document_path",
                                             "question_id", "question", "answer", "long_answer"])
        return questions.take(pa.array(index[doc])).to_pylist()
    eligible, stats = eligible_metadata(index, context, eligibility_answers, tokenizer, forbidden,
                                       set(excluded["context_hashes"]))
    splits = partition(eligible)
    writer = OutputWriter(safe_path(root, OUTPUT))
    seal = {"schema": 1, "seed": SEED, "freeze_path": str(freeze_path.relative_to(root)),
            "freeze_sha256": file_sha256(freeze_path), "splits": splits,
            "eligible_unique_documents": len(eligible), "selection_statistics": stats,
            "selected_question_strings_decoded_before_seal": False}
    idseal = writer.write("SEALED-IDS.json", seal)
    ids_sealed = True
    old_rows = [json.loads(line) for line in safe_path(root, OLD64).read_text().splitlines()]
    old_train = preserve_old64(old_rows, tokenizer)
    train = old_train + materialize(splits["train"], "train", context, selected_questions, tokenizer)
    dev = materialize(splits["validation"], "validation", context, selected_questions, tokenizer)
    test = materialize(splits["test"], "test", context, selected_questions, tokenizer)
    audit(train + dev + test)
    selected_old = [r for r in train if r["document_id"] in set(excluded["old_train_document_ids"])]
    if selected_old != old_train:
        raise ValueError("Old64 primary rows were changed or not preserved")
    files = {"train": writer.write("train.jsonl", train, jsonl=True),
             "dev": writer.write("dev.jsonl", dev, jsonl=True),
             "sealed_test": writer.write("sealed/test.jsonl", test, jsonl=True, sealed=True)}
    for entry in files.values():
        entry["path"] = str(Path(entry["path"]).relative_to(root))
    monitor_docs = sorted({r["document_id"] for r in old_train})
    random.Random(SEED + 1).shuffle(monitor_docs)
    monitor_docs = set(monitor_docs[:8])
    monitor = [r for r in old_train if r["document_id"] in monitor_docs]
    files["train_monitor"] = writer.write("train-monitor.jsonl", monitor, jsonl=True)
    files["train_monitor"]["path"] = str(Path(files["train_monitor"]["path"]).relative_to(root))
    files["dev_source_only"] = writer.write("dev-source-only.json", source_only_packet(dev))
    files["dev_source_only"]["path"] = str(Path(files["dev_source_only"]["path"]).relative_to(root))
    denied = {"paths": [OUTPUT + "/sealed", files["sealed_test"]["path"]],
              "document_ids": sorted(m["document_id"] for m in splits["test"]),
              "family_ids": sorted(m["document_id"] for m in splits["test"]),
              "example_ids": sorted(e for m in splits["test"] for e in m["all_source_example_ids"]),
              "context_sha256": sorted(m["context_sha256"] for m in splits["test"])}
    guard = {"schema": 1, "allowed": {k: files[k] for k in ("train", "dev", "train_monitor")},
             "denied": denied, "dev_capture_example_id": min(r["example_id"] for r in dev),
             "sealed_ids_sha256": idseal["sha256"], "root_freeze_sha256": file_sha256(freeze_path)}
    guardfile = writer.write("TRAINER-GUARD.json", guard)
    result = {"schema": 1, "status": "PREPARED_NOT_TRAINED_TEST_SEALED", "files": files,
              "trainer_guard": {"path": OUTPUT + "/TRAINER-GUARD.json", "sha256": guardfile["sha256"]},
              "seed": SEED, "source_revision": SOURCE_REVISION,
              "tokenizer_revision": TOKENIZER_REVISION, "prompt_template_id": PROMPT_ID,
              "input_pins": current["input_pins"], "builder_sha256": current["builder_sha256"],
              "exclusion_metadata": excluded, "selection_statistics": stats,
              "fresh_supply_verified": True, "eligible_unique_new_documents": len(eligible),
              "remaining_eligible_unused_document_count": len(eligible) - 352,
              "remaining_supply_scope": "Only pinned source, frozen eligibility and recorded exclusions; no semantic-family or pretraining independence claim.",
              "splits": {k: {"document_ids": sorted({r["document_id"] for r in rows}),
                              "example_ids": sorted(r["example_id"] for r in rows),
                              "context_sha256": sorted({r["context_sha256"] for r in rows})}
                         for k, rows in (("train", train), ("validation", dev), ("test", test))},
              "old64_rows_preserved": True, "old_validation_excluded": True,
              "source_only_packet_has_no_reference_or_candidate_answers": True,
              "protected_original_opened": False, "model_constructed": False,
              "new_download": False, "test_used_for_training_development_or_grading": False,
              "output_bytes_before_final_manifest": writer.bytes,
              "attribution": "RepLiQA, ServiceNow, Monteiro et al., NeurIPS Datasets 2024, CC BY 4.0"}
    # Recheck only bytes, not test row contents. Input changes invalidate the build.
    if any(file_sha256(safe_path(root, name)) != pin for name, pin in current["input_pins"].items()):
        raise ValueError("An input changed during data preparation")
    writer.write("SPLIT-MANIFEST.json", result)
    return {"status": result["status"], "counts": {k: {x: files[k][x] for x in ("examples", "documents")} for k in ("train", "dev", "sealed_test")},
            "trainer_guard_sha256": guardfile["sha256"], "output_bytes": writer.bytes,
            "eligible_unique_new_documents": len(eligible), "test_contents_printed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--freeze", help="Coordinator-owned approved data-freeze JSON")
    args = parser.parse_args()
    if args.execute:
        if not args.freeze:
            parser.error("--execute requires a coordinator-owned --freeze")
        result = execute(ROOT, REPORT + "/READINESS.json", args.freeze)
    else:
        if args.freeze:
            parser.error("--freeze is meaningful only with --execute")
        result = readiness()
        target = safe_path(ROOT, REPORT)
        target.mkdir(parents=True, exist_ok=True)
        for name, value in (("PROTOCOL.json", protocol()), ("READINESS.json", result)):
            path = target / name
            payload = json.dumps(value, sort_keys=True, indent=2) + "\n"
            if path.exists() and path.read_text() != payload:
                raise FileExistsError("Existing readiness/protocol differs; preserve it for root review")
            if not path.exists():
                path.write_text(payload)
        result = {"status": result["status"], "builder_sha256": result["builder_sha256"],
                  "readiness_sha256": file_sha256(target / "READINESS.json"),
                  "protocol_sha256": file_sha256(target / "PROTOCOL.json"),
                  "excluded_document_ids": len(result["exclusion_metadata"]["document_ids"]),
                  "fresh_supply_verified": False, "parquet_rows_inspected": False}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
