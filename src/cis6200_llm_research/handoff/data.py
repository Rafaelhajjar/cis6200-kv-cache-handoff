"""Small text manifests, disjoint document groups, and transparent QA scoring."""
import collections
import json
import random
import re
import string
from pathlib import Path

import numpy as np

from .common import atomic_json, digest, read_jsonl

PROMPT_ID = "document_then_question_v1"
INSTRUCTION = "Answer the question using the document. Return only the answer, without explanation. If the document does not contain the answer, say UNKNOWN."


def answerable(answer, support=None):
    return support != "NA" and answer.strip().lower() not in (
        "unanswerable", "no answer", "unknown", "the answer is not found in the document.")


def prompt(tokenizer, context, question):
    base = [{"role": "system", "content": INSTRUCTION}]
    if context is not None:
        base.append({"role": "user", "content": "Document:\n" + context})
    kwargs = dict(tokenize=True, enable_thinking=False)
    prefix = tokenizer.apply_chat_template(base, add_generation_prompt=False, **kwargs) if context is not None else []
    full = tokenizer.apply_chat_template(base + [{"role": "user", "content": "Question:\n" + question}],
                                         add_generation_prompt=True, **kwargs)
    if full[:len(prefix)] != prefix:
        raise ValueError("Chat-template boundary changed tokenization.")
    return prefix, full[len(prefix):]


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score(prediction, answers):
    p = normalize(prediction)
    em, f1 = 0.0, 0.0
    for answer in answers:
        a = normalize(answer)
        overlap = sum((collections.Counter(p) & collections.Counter(a)).values())
        em = max(em, float(p == a))
        f1 = max(f1, 2 * overlap / (len(p) + len(a)) if p or a else 1.0)
    return {"em": em, "f1": f1}


def synthetic(tokenizer, split, count, lengths, seed):
    """A custom retrieval debug task, deliberately NOT labeled RULER."""
    rows = []
    for i in range(count):
        doc_id = f"synthetic-{split}-{seed}-{i}"
        rng = random.Random(doc_id)
        key = "".join(rng.choices(string.ascii_uppercase, k=8))
        value = str(rng.randrange(10000000, 99999999))
        fact = f"The access code for project {key} is {value}.\n"
        filler = "This archive contains routine maintenance reports. The equipment was checked and returned to storage.\n"
        fraction = (0.1, 0.5, 0.9)[i % 3]
        for length in lengths:
            # Budget refers to document tokens, without chat and question overhead.
            available = length - len(tokenizer.encode(fact, add_special_tokens=False)) - 8
            padding = tokenizer.encode(filler * (length // 10 + 1), add_special_tokens=False)[:max(0, available)]
            cut = int(len(padding) * fraction)
            context = tokenizer.decode(padding[:cut]) + "\n" + fact + tokenizer.decode(padding[cut:])
            rows.append(dict(example_id=f"{doc_id}-{length}", document_id=doc_id,
                             source_name="synthetic_debug", source_revision="generator_v1",
                             split=split, context_text=context, question=f"What is the access code for project {key}?",
                             answers=[value], answerable=True, support_annotation=fact.strip(),
                             length_variant=length, evidence_position=fraction, construction_seed=seed,
                             distractor_document_ids=[]))
    return rows


def audit(rows):
    ids, docs, hashes = set(), {}, {}
    for row in rows:
        if row["context_sha256"] != digest(row["context_text"]):
            raise ValueError("Context hash mismatch")
        if row["example_id"] in ids:
            raise ValueError("Duplicate example ID")
        ids.add(row["example_id"])
        for key, mapping in ((row["document_id"], docs), (row["context_sha256"], hashes)):
            if key in mapping and mapping[key] != row["split"]:
                raise ValueError("Document/content leakage across splits")
            mapping[key] = row["split"]
    return {"examples": len(rows), "documents": len(docs), "splits": dict(collections.Counter(r["split"] for r in rows))}


def save_manifest(path, rows, tokenizer, revision):
    for row in rows:
        row.update(context_sha256=digest(row["context_text"]), prompt_template_id=PROMPT_ID,
                   tokenizer_revision=revision,
                   context_token_count=len(tokenizer.encode(row["context_text"], add_special_tokens=False)))
        if row["source_name"] != "fineweb_edu":
            row["prefix_ids"], row["suffix_ids"] = prompt(tokenizer, row["context_text"], row["question"])
    report = audit(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(payload)
    tmp.replace(path)
    report.update(sha256=digest(payload), source_revisions=sorted({r["source_revision"] for r in rows}),
                  min_tokens=min(r["context_token_count"] for r in rows),
                  max_tokens=max(r["context_token_count"] for r in rows))
    atomic_json(path.with_suffix(".manifest.json"), report)
    return report


def prepare(cfg, tokenizer, synthetic_only=False):
    from datasets import load_dataset
    d = cfg["data"]
    root = Path(d["directory"])
    spec = {"seed": cfg["seed"], "data": d, "tokenizer_revision": cfg["target"]["revision"], "schema": 2}
    spec_path = root / "preparation.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("Data settings changed; choose another data.directory instead of reusing these splits")
    if (root / "synthetic.jsonl").exists():
        names = ["synthetic"] if synthetic_only else ["synthetic", "repliqa", "train"]
        reports = {}
        for name in names:
            path = root / (name + ".jsonl")
            if not path.exists() or not path.with_suffix(".manifest.json").exists():
                raise FileExistsError(f"Incomplete dataset in {root}; choose a new data.directory to preserve existing files.")
            report = json.loads(path.with_suffix(".manifest.json").read_text())
            if digest(path.read_bytes()) != report["sha256"]:
                raise ValueError(f"Manifest hash mismatch: {path}")
            audit(read_jsonl(path))
            reports[name] = report
        atomic_json(spec_path, spec)
        print("Existing manifests verified; no data changed.", flush=True)
        return reports
    rows = []
    atomic_json(spec_path, spec)
    for split, count in (("debug", d["debug_documents"]), ("dev", d["development_documents"]),
                         ("test", d["holdout_documents"])):
        rows.extend(synthetic(tokenizer, split, count, d["lengths"], cfg["seed"]))
    reports = {"synthetic": save_manifest(root / "synthetic.jsonl", rows, tokenizer, cfg["target"]["revision"])}
    print("Synthetic manifests ready.", flush=True)
    if synthetic_only:
        return reports
    revision = d["repliqa_revision"]
    # Read one published release; keep all questions for each chosen document.
    dataset = load_dataset("ServiceNow/repliqa", revision=revision, split=d["repliqa_split"],
                          streaming=True, token=False, cache_dir=str(root / ".hf-cache"))
    groups = collections.defaultdict(list)
    needed = d["development_documents"] + d["holdout_documents"]
    for row in dataset:
        doc = row["document_id"]
        if doc not in groups and len(groups) >= needed:
            break
        if len(tokenizer.encode(row["document_extracted"], add_special_tokens=False)) > d["max_document_tokens"]:
            continue  # Whole documents only; never trim supporting evidence.
        groups[doc].append(row)
    if len(groups) < needed:
        raise ValueError("Not enough eligible RepLiQA documents")
    documents = list(groups)
    random.Random(cfg["seed"]).shuffle(documents)
    rows = []
    for index, doc in enumerate(documents):
        split = "dev" if index < d["development_documents"] else "test"
        for r in groups[doc]:
            answer = r["answer"]
            rows.append(dict(example_id=r["question_id"], document_id=doc, source_name="repliqa",
                             source_revision=revision, split=split, context_text=r["document_extracted"],
                             question=r["question"], answers=[answer],
                             answerable=answerable(answer, r.get("long_answer")),
                             support_annotation=r.get("long_answer"), length_variant="natural",
                             distractor_document_ids=[], construction_seed=cfg["seed"]))
    reports["repliqa"] = save_manifest(root / "repliqa.jsonl", rows, tokenizer, cfg["target"]["revision"])
    print("RepLiQA manifests ready.", flush=True)
    revision = d["fineweb_revision"]
    stream = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", revision=revision,
                          split="train", streaming=True, token=False,
                          cache_dir=str(root / ".hf-cache")).shuffle(seed=cfg["seed"], buffer_size=64)
    rows = []
    n, continuation = d["training_prefix_tokens"], d["continuation_tokens"]
    seen = set()
    for r in stream:
        text = r["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < n + continuation or digest(text) in seen:
            continue
        seen.add(digest(text))
        rows.append(dict(example_id=r["id"], document_id=r["id"], source_name="fineweb_edu",
                         source_revision=revision, split="train", context_text=text, source_url=r.get("url"),
                         prefix_ids=ids[:n], suffix_ids=ids[n:n + continuation]))
        if len(rows) == d["training_documents"]:
            break
    if len(rows) != d["training_documents"]:
        raise ValueError("Not enough training documents")
    reports["training"] = save_manifest(root / "train.jsonl", rows, tokenizer, cfg["target"]["revision"])
    print("Training manifest ready.", flush=True)
    return reports


def summarize(rows, draws=1000, seed=6200, min_benefit=0.05):
    """Paired document bootstrap, separately by dataset and length cell."""
    result = {}
    cells = sorted({(r["source_name"], str(r["length_variant"])) for r in rows})
    for cell in cells:
        subset = [r for r in rows if (r["source_name"], str(r["length_variant"])) == cell]
        documents = sorted({r["document_id"] for r in subset})
        methods = sorted({r["method"] for r in subset})
        expected = None
        for method in methods:
            ids = [r.get("example_id", r["document_id"]) for r in subset if r["method"] == method]
            if len(ids) != len(set(ids)) or (expected is not None and set(ids) != expected):
                raise ValueError("Unpaired or duplicate example predictions")
            expected = set(ids)
        rng = np.random.default_rng(seed)
        indices = rng.integers(len(documents), size=(draws, len(documents)))
        values = {}
        for metric in ("em", "f1"):
            means = {}
            bootstrap = {}
            for method in methods:
                grouped = [[r[metric] for r in subset if r["method"] == method and r["document_id"] == doc]
                           for doc in documents]
                if any(not g for g in grouped):
                    raise ValueError("Unpaired or missing method predictions")
                sums = np.array([sum(g) for g in grouped])
                counts = np.array([len(g) for g in grouped])
                means[method] = float(sums.sum() / counts.sum())
                bootstrap[method] = sums[indices].sum(1) / counts[indices].sum(1)
            denominator = means["native"] - means["no_context"]
            boot_den = bootstrap["native"] - bootstrap["no_context"]
            values[metric] = {}
            for method in methods:
                delta = bootstrap[method] - bootstrap["native"]
                valid = abs(denominator) >= min_benefit and denominator > 0
                # If any resample has a tiny denominator, do not hide it by dropping draws.
                ratio_ci = None
                if valid and np.all(boot_den >= min_benefit):
                    ratios = (bootstrap[method] - bootstrap["no_context"]) / boot_den
                    ratio_ci = np.quantile(ratios, [0.025, 0.975]).tolist()
                values[metric][method] = dict(score=means[method], ci95=np.quantile(bootstrap[method], [0.025, 0.975]).tolist(),
                    delta_native_ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
                    context_benefit=denominator,
                    recovered_context_benefit=(means[method] - means["no_context"]) / denominator if valid else None,
                    recovered_ci95=ratio_ci)
        costs = {}
        for method in methods:
            selected = [r for r in subset if r["method"] == method]
            if "handoff_matmul_flops" in selected[0]:
                times = [t for r in selected for t in r["first_answer_token_seconds"]]
                costs[method] = dict(mean_handoff_matmul_flops=float(np.mean([r["handoff_matmul_flops"] for r in selected])),
                                     first_answer_token_seconds_median=float(np.median(times)),
                                     first_answer_token_seconds_p10_p90=np.quantile(times, [0.1, 0.9]).tolist(),
                                     max_target_cache_bytes=max(r["target_cache_bytes"] for r in selected))
        result["/".join(cell)] = dict(documents=len(documents), metrics=values, costs=costs)
    return result
