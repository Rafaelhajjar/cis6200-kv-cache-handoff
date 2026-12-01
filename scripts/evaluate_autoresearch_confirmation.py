"""One-shot, frozen-recipe QA confirmation with a separate development mode.

Import and --help are standard-library-only. Preparing a development recipe
never opens the protected source. Only an explicitly reviewed FREEZE.json,
successful full development parity, and an exclusive persistent attempt marker
permit confirmation data access. There is deliberately no resume or retry flag.
"""
import argparse
from collections import Counter, defaultdict
import fcntl
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import shutil
import string
import time

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = ROOT / "data/processed/handoff/repliqa.jsonl"
METADATA = ROOT / "data/processed/handoff/repliqa.manifest.json"
PREPARATION = ROOT / "data/processed/handoff/preparation.json"
ATTEMPT = ROOT / "results/autoresearch/20261128-confirmation/ATTEMPT.json"
MODEL_ROOT = ROOT / "results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models"
MSE_PROVENANCE = ROOT / "results/comparisons/20261124-no-distillation-matched-blocked/calibration-provenance.json"
MSE_TRAINING_EXAMPLES = ROOT / "results/comparisons/20261104-initial-baselines-calibration6144/training-examples.json"
MSE_SOURCE_MANIFEST = ROOT / "results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/project/data/processed/handoff/train.jsonl"
INITIAL_MSE_HASHES = dict(lazy="3693754de92d6ffbd4da681d1fbe567c385fa3bf879242a231a3f807f7fe7acb",
                          dense="b0e4271e88fda90755c9e3fae1d7d6876fd8a85ad9770e38e007e9203fa5012f")
KNOWN_DATA_SHA256 = "69412c9c33f46f537d821a00c8f7d2d4a7aed9d1a132b5d199e3f71a72e4a944"
EXPECTED_HASHES = ["37ce4d954309df4412e5d3a46228ba19c8c4638e8fcf8c68c87101bae12040d2",
                   "d55c150054c4fa9fb08996002825bd376a336d06378c9ce1e34d3bd1ad59b3b7"]
CONTROLS = ["native_A", "native_B", "no_context_B"]
PROTOCOL = dict(prompt_template_id="document_then_question_v1", max_new_tokens=64,
                greedy=True, stop_token_ids=[151643, 151645], answerable_only=True,
                max_document_tokens=4096, truncate_documents=False,
                document_weighting="equal document means; all answerable questions paired",
                bootstrap_draws=20000, bootstrap_seed=62002871,
                state_reuse="one prefix per document; fresh native question/answer tail",
                quality_reader=dict(lazy="ChunkedLazyAttention", dense="ordinary materialized cache"),
                unanswerable_policy="omit from scored cohort; retain IDs and omission reasons",
                unknown_answerable_test_count=True, updates=0)
DEPENDENCIES = ["scripts/evaluate_autoresearch_confirmation.py",
                "scripts/run_no_distillation_comparison.py", "scripts/no_distillation_chunked_reader.py",
                "scripts/no_distillation_batched_reader.py", "scripts/autoresearch_dense_reader.py",
                "src/cis6200_llm_research/handoff/architecture_routed_lazy.py",
                "src/cis6200_llm_research/handoff/models.py", "src/cis6200_llm_research/handoff/data.py",
                "src/cis6200_llm_research/handoff/common.py", "src/cis6200_llm_research/handoff/baselines.py"]


def relative(path):
    return str(resolve(path).relative_to(ROOT.resolve()))


def resolve(path):
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def deny_protected(path):
    target, protected = resolve(path), PROTECTED.resolve()
    if target == protected or (target.exists() and protected.exists() and target.samefile(protected)):
        raise ValueError("Protected confirmation source requires the explicit freeze gate")


def digest_file(path, *, permit_protected=False):
    path = resolve(path)
    if not permit_protected:
        deny_protected(path)
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def stable_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    deny_protected(path)
    return json.loads(resolve(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def pin(path):
    return dict(path=relative(path), sha256=digest_file(path))


def check_pin(value):
    if not isinstance(value, dict) or not re.fullmatch(r"[0-9a-f]{64}", value.get("sha256", "")):
        raise ValueError("Missing immutable file pin")
    if digest_file(value["path"]) != value["sha256"]:
        raise ValueError("Pinned file drift: " + value["path"])


def canonical_score(prediction, answers):
    def normalize(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", text).split()
    p = normalize(prediction)
    em = f1 = 0.0
    for answer in answers:
        a = normalize(answer)
        overlap = sum((Counter(p) & Counter(a)).values())
        em = max(em, float(p == a))
        f1 = max(f1, 2 * overlap / (len(p) + len(a)) if p or a else 1.0)
    return dict(em=em, f1=f1)


def checkpoint_path(campaign, choice):
    if choice in ("best", "final"):
        return campaign / (choice + ".pt")
    if choice.isdigit():
        return campaign / "checkpoints" / f"step-{int(choice):06d}.pt"
    raise ValueError("Checkpoint must be best, final or an actual numerical saved step")


def model_metadata_paths():
    return [MODEL_ROOT / role / filename for role in ("source", "target")
            for filename in ("config.json", "generation_config.json", "tokenizer_config.json",
                             "tokenizer.json", "vocab.json", "merges.txt")]


def calibration_lineage():
    """Small JSON provenance only; sampled cache tensors are never opened."""
    provenance = read_json(MSE_PROVENANCE)
    training = read_json(MSE_TRAINING_EXAMPLES)
    deny_protected(MSE_SOURCE_MANIFEST)
    source = [json.loads(line) for line in MSE_SOURCE_MANIFEST.read_text().splitlines() if line.strip()]
    pins = dict(provenance=pin(MSE_PROVENANCE), training_examples=pin(MSE_TRAINING_EXAMPLES),
                source_manifest=pin(MSE_SOURCE_MANIFEST))
    if provenance.get("training_manifest_sha256") != pins["training_examples"]["sha256"] or training.get("source_manifest_sha256") != pins["source_manifest"]["sha256"]:
        raise ValueError("MSE provenance/training/source hash lineage differs")
    fit, validation = training.get("fit_documents", []), training.get("validation_documents", [])
    source_ids = [row["document_id"] for row in source]
    positions = provenance.get("original_positions", [])
    position_ids = [row["document_id"] for row in positions]
    if len(fit) != 24 or len(set(fit)) != 24 or len(validation) != 8 or len(set(validation)) != 8 or set(fit) & set(validation):
        raise ValueError("Expected disjoint24-fit/8-validation MSE source documents")
    if len(source_ids) != 32 or len(set(source_ids)) != 32 or set(source_ids) != set(fit + validation):
        raise ValueError("MSE source corpus document membership differs")
    if len(position_ids) != 24 or set(position_ids) != set(fit) or provenance.get("documents") != 24 or provenance.get("positions") != 6144:
        raise ValueError("MSE sampled-position cohort differs")
    if provenance.get("coordinates") != "ordinary post-RoPE K; raw V":
        raise ValueError("MSE cache coordinates differ")
    if not re.fullmatch(r"[0-9a-f]{64}", provenance.get("input_sha256", "")):
        raise ValueError("MSE sampled tensor recorded hash missing")
    for key, expected in (("fit", set(fit)), ("validation", set(validation))):
        if {r["document_id"] for r in training.get(key, [])} != expected:
            raise ValueError("MSE prepared prefix group membership differs")
    largest = {doc: max(len(r["prefix_ids"]) for r in training["fit"] if r["document_id"] == doc) for doc in fit}
    if sum(len(r["positions"]) for r in positions) != 6144:
        raise ValueError("MSE sampled position count differs")
    for row in positions:
        values = row["positions"]
        if len(values) != 256 or any(type(v) is not int or v < 0 or v >= largest[row["document_id"]] for v in values) or values != sorted(set(values)):
            raise ValueError("MSE sampled positions invalid for source prefix")
    for row in source:
        if row.get("source_name") != "fineweb_edu" or row.get("source_revision") != "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9" or row.get("split") != "train":
            raise ValueError("Unexpected MSE source dataset/revision/split")
        if hashlib.sha256(row["context_text"].encode()).hexdigest() != row.get("context_sha256"):
            raise ValueError("MSE source context hash differs")
    pins["summary"] = dict(fit_documents=sorted(fit), validation_documents=sorted(validation),
        excluded_documents=sorted(source_ids), excluded_context_sha256=sorted({r["context_sha256"] for r in source}),
        excluded_example_ids=sorted({r["example_id"] for r in source}), fit_positions=6144,
        sampled_cache_sha256_recorded=provenance["input_sha256"],
        sampled_cache_tensor_rehashed=False,
        exclusion_policy="24 actual MSE fit documents plus8 original source-validation documents conservatively excluded")
    return pins


def prepare_development(selection):
    """Pin a chosen recipe; never inspect torch checkpoints or protected data."""
    manifest = resolve(selection["manifest"])
    deny_protected(manifest)
    methods = []
    for spec in selection["methods"]:
        config = read_json(spec["config"])
        campaign = ROOT / config["root"] / "campaigns" / (spec["arm"] + "-" + spec["tag"])
        identity = read_json(campaign / "identity.json")
        environment = read_json(campaign / "environment.json")
        training_manifest = ROOT / config["natural_manifest"]
        deny_protected(training_manifest)
        if identity["config"] != config or identity["manifest_sha256"] != digest_file(training_manifest):
            raise ValueError("Frozen training identity/config/manifest mismatch")
        if identity["arm"] != spec["arm"] or identity["tag"] != spec["tag"]:
            raise ValueError("Frozen campaign arm/tag mismatch")
        if environment["frozen_model_hashes"] != EXPECTED_HASHES:
            raise ValueError("Unexpected training model hashes")
        if type(spec.get("checkpoint_step")) is not int or spec["checkpoint_step"] < 0:
            raise ValueError("Explicit actual checkpoint_step required; runtime verifies saved tensor metadata")
        chosen = checkpoint_path(campaign, spec["checkpoint"])
        initial = ROOT / config["initial_lazy" if spec["arm"].startswith("lazy") else "initial_dense"]
        methods.append(dict(name=spec["name"], arm=spec["arm"], tag=spec["tag"],
            checkpoint_selection=spec["checkpoint"], checkpoint_step=spec["checkpoint_step"],
            checkpoint=pin(chosen), training_config=pin(spec["config"]),
            initial_adapter=pin(initial),
            training_identity=pin(campaign / "identity.json"), training_environment=pin(campaign / "environment.json"),
            training_manifest=pin(training_manifest), frozen_training_identity=identity,
            expected_torch=environment["torch"], development_reference=spec["development_reference"]))
    code = set(DEPENDENCIES)
    for method in methods:
        code.update(method["frozen_training_identity"]["code"])
    result = dict(schema=1, mode="development", frozen=False, protocol=PROTOCOL,
        methods=methods, model_metadata=[pin(path) for path in model_metadata_paths()],
        mse_calibration=calibration_lineage(),
        frozen_model_hashes=EXPECTED_HASHES, code=[pin(ROOT / path) for path in sorted(code)],
        dataset=dict(source=relative(manifest), source_sha256=digest_file(manifest), split="validation",
                     metadata=pin(METADATA), preparation=pin(PREPARATION),
                     expected_raw_rows=40, expected_raw_documents=8, expected_answerable_rows=34,
                     expected_answerable_documents=8),
        development_controls=selection["development_controls"],
        device=selection.get("device", "mps"), seed=620028, updates=0)
    validate_recipe(result, confirmation=False)
    return result


def validate_recipe(recipe, *, confirmation):
    """Validate all safe metadata before any caller may touch protected bytes."""
    if recipe.get("schema") != 1 or recipe.get("protocol") != PROTOCOL or recipe.get("updates") != 0:
        raise ValueError("Unsupported schema or protocol drift")
    if recipe.get("mode") != ("confirmation" if confirmation else "development"):
        raise ValueError("Explicit development/confirmation mode mismatch")
    methods = recipe.get("methods", [])
    names = [m.get("name", "") for m in methods]
    if len(methods) < 2 or len(names) != len(set(names)) or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", n) or n in CONTROLS for n in names):
        raise ValueError("Need distinct safe method names, at least lazy and dense")
    if not any(m.get("arm", "").startswith("lazy") for m in methods) or not any(m.get("arm", "").startswith("dense") for m in methods):
        raise ValueError("Both lazy and dense recipes required")
    if recipe.get("frozen_model_hashes") != EXPECTED_HASHES or recipe.get("device") != "mps":
        raise ValueError("Frozen model/device contract differs")
    pins = recipe.get("code", []) + recipe.get("model_metadata", [])
    if {p.get("path") for p in recipe.get("model_metadata", [])} != {relative(p) for p in model_metadata_paths()}:
        raise ValueError("Incomplete model configs/tokenizer pins")
    code = {p["path"]: p["sha256"] for p in recipe.get("code", [])}
    if not set(DEPENDENCIES) <= set(code):
        raise ValueError("Missing evaluator/deployment dependency pins")
    for method in methods:
        if method.get("arm") not in ("lazy_natural", "dense_natural"):
            raise ValueError("Only natural QA-trained adapters supported")
        if type(method.get("checkpoint_step")) is not int or method["checkpoint_step"] < 0:
            raise ValueError("Actual checkpoint step required")
        for key in ("checkpoint", "initial_adapter", "training_config", "training_identity", "training_environment", "training_manifest"):
            pins.append(method[key])
        config = read_json(method["training_config"]["path"])
        identity = read_json(method["training_identity"]["path"])
        env = read_json(method["training_environment"]["path"])
        if identity != method["frozen_training_identity"] or identity["config"] != config:
            raise ValueError("Training identity must remain unchanged, distinct from evaluation identity")
        if identity["arm"] != method["arm"] or identity["tag"] != method["tag"]:
            raise ValueError("Training method identity differs")
        if identity["manifest_sha256"] != method["training_manifest"]["sha256"]:
            raise ValueError("Training manifest identity was rewritten")
        family = "lazy" if method["arm"].startswith("lazy") else "dense"
        if method["initial_adapter"]["sha256"] != identity.get("initial_sha256") or method["initial_adapter"]["sha256"] != INITIAL_MSE_HASHES[family]:
            raise ValueError("QA initial adapter does not match the pinned MSE lineage")
        if resolve(method["initial_adapter"]["path"]) != resolve(config["initial_" + family]):
            raise ValueError("Initial adapter path differs from frozen training config")
        if any(code.get(path) != expected for path, expected in identity["code"].items()):
            raise ValueError("Checkpoint dependency code differs from frozen training")
        if env["frozen_model_hashes"] != EXPECTED_HASHES or env["torch"] != method["expected_torch"]:
            raise ValueError("Training environment differs")
        campaign = resolve(method["training_identity"]["path"]).parent
        if resolve(method["checkpoint"]["path"]) != checkpoint_path(campaign, method["checkpoint_selection"]).resolve():
            raise ValueError("Checkpoint path/selection disagree")
    dataset = recipe["dataset"]
    if recipe.get("mse_calibration") != calibration_lineage():
        raise ValueError("Frozen MSE calibration lineage differs")
    pins.extend([dataset["metadata"], dataset["preparation"]])
    metadata = read_json(METADATA)
    preparation = read_json(PREPARATION)
    if dataset["metadata"]["path"] != relative(METADATA) or dataset["preparation"]["path"] != relative(PREPARATION):
        raise ValueError("Canonical dataset metadata required")
    if metadata["sha256"] != KNOWN_DATA_SHA256 or preparation["data"]["holdout_documents"] != 128:
        raise ValueError("Canonical held corpus metadata changed")
    if confirmation:
        if recipe.get("frozen") is not True:
            raise ValueError("Explicit reviewed freeze required")
        expected_dataset = dict(source=relative(PROTECTED), source_sha256=KNOWN_DATA_SHA256, split="test",
            metadata=dataset["metadata"], preparation=dataset["preparation"], expected_raw_rows=640,
            expected_raw_documents=128, expected_answerable_rows=None, expected_answerable_documents=None)
        if dataset != expected_dataset:
            raise ValueError("Confirmation must preserve all canonical 128 documents/640 raw test rows; eligible count unknown")
        review = recipe.get("review", {})
        if not all(isinstance(review.get(k), str) and review[k].strip() for k in ("reviewed_by", "utc", "selection_rationale")) or review.get("no_further_tuning_on_confirmation") is not True:
            raise ValueError("Freeze review and no-tuning declaration required")
        parity = review.get("development_parity", {})
        check_pin(parity)
        evidence = read_json(parity["path"])
        if evidence.get("status") != "complete" or evidence.get("all_tokens_text_metrics_exact") is not True:
            raise ValueError("Full development parity evidence required before confirmation")
        if evidence.get("method_checkpoint_pins") != {m["name"]: m["checkpoint"]["sha256"] for m in methods}:
            raise ValueError("Parity did not validate every exact selected checkpoint")
        if evidence.get("protocol_sha256") != stable_digest(PROTOCOL) or evidence.get("questions") != 34 or evidence.get("documents") != 8:
            raise ValueError("Parity must cover the entire 34-question/8-document development cohort")
        if evidence.get("code_pins") != recipe["code"] or evidence.get("model_metadata_pins") != recipe["model_metadata"]:
            raise ValueError("Development parity used another evaluator/model/tokenizer recipe")
        if evidence.get("training_identity_pins") != {m["name"]: m["training_identity"]["sha256"] for m in methods}:
            raise ValueError("Development parity used another frozen training identity")
        if evidence.get("mse_calibration") != recipe["mse_calibration"] or evidence.get("initial_adapter_pins") != {m["name"]: m["initial_adapter"]["sha256"] for m in methods}:
            raise ValueError("Development parity used another initial-adapter/calibration lineage")
    else:
        deny_protected(dataset["source"])
        if recipe.get("frozen") is not False or dataset.get("split") != "validation":
            raise ValueError("Development mode only permits explicit validation source")
        if dataset.get("expected_raw_rows") != 40 or dataset.get("expected_answerable_rows") != 34 or dataset.get("expected_raw_documents") != 8 or dataset.get("expected_answerable_documents") != 8:
            raise ValueError("Development parity requires the full current 40/34-row, 8-document cohort")
        pins.append(dict(path=dataset["source"], sha256=dataset["source_sha256"]))
    for value in pins:
        check_pin(value)
    return recipe


def acquire_attempt(freeze_path, recipe, output, *, attempt_path=ATTEMPT):
    """Exclusive marker is consumed before the first protected hash/read."""
    if Path(freeze_path).name != "FREEZE.json":
        raise ValueError("Confirmation requires an explicitly named FREEZE.json")
    if Path(output).exists():
        raise FileExistsError("Existing output forbidden; confirmation never resumes")
    attempt_path = Path(attempt_path)
    attempt_path.parent.mkdir(parents=True, exist_ok=True)
    value = dict(stage="attempt_consumed_before_protected_access", freeze=pin(freeze_path),
        recipe_sha256=stable_digest(recipe), output=str(Path(output).resolve()),
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        policy="No retry/resume, even if this attempt fails; preserve all artifacts")
    with attempt_path.open("x") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
    return value


def is_answerable(row):
    answer = row.get("answers", [""])[0]
    semantic = row.get("support_annotation") != "NA" and answer.strip().lower() not in (
        "unanswerable", "no answer", "unknown", "the answer is not found in the document.")
    if type(row.get("answerable")) is not bool or row["answerable"] != semantic:
        raise ValueError("Answerability annotation disagrees with canonical sentinel/support policy")
    return semantic


def select_cohort(rows, dataset):
    selected, omitted, seen = [], [], set()
    doc_contexts = {}
    for row in rows:
        if row.get("split") != dataset["split"]:
            raise ValueError("Loader exposed an unexpected split")
        if row["example_id"] in seen:
            raise ValueError("Duplicate example ID")
        seen.add(row["example_id"])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", row["example_id"]):
            raise ValueError("Unsafe example ID")
        doc = row["document_id"]
        if doc in doc_contexts and doc_contexts[doc] != row["context_text"]:
            raise ValueError("Document has multiple contexts")
        doc_contexts[doc] = row["context_text"]
        actual = hashlib.sha256(row["context_text"].encode()).hexdigest()
        if row.get("context_sha256") != actual:
            raise ValueError("Context hash differs")
        if row.get("prompt_template_id") != PROTOCOL["prompt_template_id"] or row.get("length_variant") != "natural":
            raise ValueError("Unexpected prompt/source protocol")
        if row.get("context_token_count", 4097) > PROTOCOL["max_document_tokens"]:
            raise ValueError("Whole document exceeds frozen safety cap; never truncate")
        if is_answerable(row):
            selected.append(row)
        else:
            omitted.append(dict(example_id=row["example_id"], document_id=doc,
                reason="canonical unanswerable support/sentinel", answers=row["answers"],
                support_annotation=row.get("support_annotation")))
    if len(rows) != dataset["expected_raw_rows"] or len(doc_contexts) != dataset["expected_raw_documents"]:
        raise ValueError("Raw cohort count differs from frozen metadata")
    if not selected:
        raise ValueError("No answerable questions")
    selected_docs = {r["document_id"] for r in selected}
    for key, actual in (("expected_answerable_rows", len(selected)), ("expected_answerable_documents", len(selected_docs))):
        if dataset.get(key) is not None and dataset[key] != actual:
            raise ValueError("Answerable cohort differs: " + key)
    report = dict(raw_rows=len(rows), raw_documents=len(doc_contexts), answerable_rows=len(selected),
        answerable_documents=len(selected_docs), omitted_rows=len(omitted), omissions=omitted,
        raw_document_ids=sorted(doc_contexts), raw_example_ids=sorted(seen),
        raw_context_sha256=sorted({r["context_sha256"] for r in rows}),
        documents_without_answerable_questions=sorted(set(doc_contexts) - selected_docs),
        selected_example_ids=[r["example_id"] for r in selected], selected_document_ids=sorted(selected_docs),
        row_signature_sha256=stable_digest([{k: r[k] for k in ("example_id", "document_id", "context_sha256", "question", "answers", "prefix_ids", "suffix_ids")} for r in selected]))
    return selected, report


def load_rows_after_gate(recipe, *, consumed_attempt=None):
    dataset = recipe["dataset"]
    protected = resolve(dataset["source"]) == PROTECTED.resolve()
    if protected and (recipe["mode"] != "confirmation" or not consumed_attempt or consumed_attempt.get("recipe_sha256") != stable_digest(recipe)):
        raise ValueError("Protected source has no consumed reviewed freeze attempt")
    if not protected:
        deny_protected(dataset["source"])
    if digest_file(dataset["source"], permit_protected=protected) != dataset["source_sha256"]:
        raise ValueError("Evaluation manifest bytes differ from frozen metadata")
    rows = []
    with resolve(dataset["source"]).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            # Other-split row contents are never deserialized or retained.
            split = re.search(r'"split"\s*:\s*"([^"\\]*)"', line)
            if not split:
                raise ValueError("Unrecognized split field")
            if split.group(1) == dataset["split"]:
                rows.append(json.loads(line))
    return select_cohort(rows, dataset)


def verify_exclusion_boundaries(recipe, cohort):
    """Confirmation excludes every fitted/selection document, including omitted QA."""
    report = {}
    for method in recipe["methods"]:
        path = resolve(method["training_manifest"]["path"])
        deny_protected(path)
        text = path.read_text()
        rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
        # Development legitimately reuses its validation panel. Confirmation
        # must exclude both fitting and model-selection documents.
        excluded = rows if recipe["mode"] == "confirmation" else [r for r in rows if r["split"] == "train"]
        overlaps = dict(document_ids=sorted(set(cohort["raw_document_ids"]) & {r["document_id"] for r in excluded}),
            example_ids=sorted(set(cohort["raw_example_ids"]) & {r["example_id"] for r in excluded}),
            context_sha256=sorted(set(cohort["raw_context_sha256"]) & {r["context_sha256"] for r in excluded}))
        if any(overlaps.values()):
            raise ValueError("Evaluation/fitting-selection boundary overlap: " + method["name"] + " " + json.dumps(overlaps))
        report[method["name"]] = dict(training_manifest=method["training_manifest"],
            excluded_rows=len(excluded), excluded_documents=len({r["document_id"] for r in excluded}),
            excluded_splits=sorted({r["split"] for r in excluded}), overlaps=overlaps,
            policy="all fitting/selection manifest rows excluded" if recipe["mode"] == "confirmation" else "training rows excluded; validation reuse explicit")
    calibration = recipe["mse_calibration"]["summary"]
    overlap = dict(document_ids=sorted(set(cohort["raw_document_ids"]) & set(calibration["excluded_documents"])),
        example_ids=sorted(set(cohort["raw_example_ids"]) & set(calibration["excluded_example_ids"])),
        context_sha256=sorted(set(cohort["raw_context_sha256"]) & set(calibration["excluded_context_sha256"])))
    if any(overlap.values()):
        raise ValueError("Evaluation/MSE-calibration boundary overlap: " + json.dumps(overlap))
    return dict(qa_training=report, mse_calibration=dict(
        provenance_pins={k: v for k, v in recipe["mse_calibration"].items() if k != "summary"},
        actual_fit_documents=24, actual_fit_positions=6144, original_source_validation_documents=8,
        excluded_documents=len(calibration["excluded_documents"]), overlaps=overlap,
        policy=calibration["exclusion_policy"]))


def verify_tokenization(tokenizer, rows, prompt_fn):
    for row in rows:
        prefix, suffix = prompt_fn(tokenizer, row["context_text"], row["question"])
        if prefix != row["prefix_ids"] or suffix != row["suffix_ids"]:
            raise ValueError("Saved canonical prefix/suffix differs from exact current tokenizer")
        if len(tokenizer.encode(row["context_text"], add_special_tokens=False)) != row["context_token_count"]:
            raise ValueError("Saved whole-document token count differs")


def assert_clean_state(state):
    if state.tail_length != 0 or any(k.shape[-2] or v.shape[-2] for k, v in state.native_tail):
        raise RuntimeError("Previous question contaminated shared prefix state")


def verify_saved_checkpoint(saved, method):
    if saved.get("identity") != method["frozen_training_identity"]:
        raise ValueError("Checkpoint training identity must not be replaced with evaluation identity")
    if saved.get("step") != method["checkpoint_step"] or not saved.get("state"):
        raise ValueError("Saved checkpoint step/state differs from reviewed selection")
    if method["checkpoint_selection"] == "final" and saved["step"] != saved["identity"]["config"]["training"]["steps"]:
        raise ValueError("Final checkpoint did not finish fixed training budget")


def validate_prediction(record, row, method, identity, decode=None):
    if record.get("evaluation_identity_sha256") != identity or record.get("method") != method:
        raise ValueError("Prediction evaluation identity/method differs")
    if any(record.get(k) != row[k] for k in ("example_id", "document_id", "answers")):
        raise ValueError("Prediction row references differ")
    tokens = record.get("token_ids")
    if not isinstance(tokens, list) or not tokens or len(tokens) > 64 or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("Invalid full generation token trajectory")
    stops = set(PROTOCOL["stop_token_ids"])
    ended = tokens[-1] in stops
    if any(t in stops for t in tokens[:-1]) or (not ended and len(tokens) != 64):
        raise ValueError("Invalid stopping trajectory")
    if record.get("terminated_with_eos") is not ended or record.get("cap_stop") is not (not ended):
        raise ValueError("EOS/cap marker differs from full token IDs")
    prediction = record.get("prediction")
    if not isinstance(prediction, str) or (decode is not None and decode(tokens) != prediction):
        raise ValueError("Prediction text does not decode from saved tokens")
    if any(record.get(k) != v for k, v in canonical_score(prediction, row["answers"]).items()):
        raise ValueError("Prediction scores do not recompute")


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    low, high = math.floor(pos), math.ceil(pos)
    return values[low] + (values[high] - values[low]) * (pos - low)


def summarize(records, rows, methods, draws=20000, seed=62002871):
    expected = {(m, r["example_id"]) for m in methods for r in rows}
    indexed = {(r["method"], r["example_id"]): r for r in records}
    if len(indexed) != len(records) or set(indexed) != expected:
        raise ValueError("Incomplete/duplicate/unpaired method coverage")
    docs = sorted({r["document_id"] for r in rows})
    by_doc = {d: [r["example_id"] for r in rows if r["document_id"] == d] for d in docs}
    if draws < 1:
        raise ValueError("Positive bootstrap count required")
    rng = random.Random(seed)
    samples = [[rng.randrange(len(docs)) for _ in docs] for _ in range(draws)]
    quality, vectors, boots = {}, {}, {}
    for method in methods:
        quality[method], vectors[method], boots[method] = {}, {}, {}
        for metric in ("em", "f1", "terminated_with_eos", "cap_stop"):
            values = [sum(indexed[(method, e)][metric] for e in by_doc[d]) / len(by_doc[d]) for d in docs]
            draws_values = [sum(values[i] for i in sample) / len(docs) for sample in samples]
            vectors[method][metric], boots[method][metric] = values, draws_values
            quality[method][metric] = dict(document_mean=sum(values) / len(docs),
                question_mean=sum(indexed[(method, r["example_id"])][metric] for r in rows) / len(rows),
                ci95=[percentile(draws_values, .025), percentile(draws_values, .975)])
    comparisons = []
    for a, b in itertools.combinations(methods, 2):
        metrics = {}
        for metric in ("em", "f1"):
            diff = [x - y for x, y in zip(boots[a][metric], boots[b][metric])]
            metrics[metric] = dict(document_mean_difference=sum(x - y for x, y in zip(vectors[a][metric], vectors[b][metric])) / len(docs),
                ci95=[percentile(diff, .025), percentile(diff, .975)])
        comparisons.append(dict(a=a, b=b, metrics=metrics))
    return dict(questions=len(rows), documents=len(docs), conditions=len(records), quality=quality,
        paired_comparisons=comparisons, bootstrap=dict(draws=draws, seed=seed,
            independent_unit="document; all questions and methods remain paired", documents=len(docs)),
        metric_scope="Normalized exact match and word-overlap F1; F1 is not semantic accuracy")


def check_development_parity(recipe, output):
    if recipe["mode"] != "development":
        raise ValueError("Parity only runs on development outputs")
    summary = read_json(Path(output) / "summary.json")
    if summary.get("status") != "complete" or summary.get("recipe_sha256") != stable_digest(recipe):
        raise ValueError("Need complete exact-recipe development evaluation")
    cohort = read_json(Path(output) / "cohort.json")
    if cohort["answerable_rows"] != 34 or cohort["answerable_documents"] != 8:
        raise ValueError("Full 34-question development parity required")
    ids = cohort["selected_example_ids"]
    controls = {}
    controls_folder = resolve(recipe["development_controls"])
    for path in (controls_folder / "records").glob("*.json"):
        old = read_json(path)
        if old["example_id"] in ids:
            for condition in old["conditions"]:
                controls[(condition["method"], old["example_id"])] = condition
    references, pins = {}, []
    for method in recipe["methods"]:
        folder = resolve(method["development_reference"])
        campaign = resolve(method["training_identity"]["path"]).parent
        if folder != campaign / ("evaluate-validation-" + method["checkpoint_selection"]):
            raise ValueError("Development reference must be the chosen campaign/checkpoint's full validation phase")
        phase = read_json(folder / "summary.json")
        if phase.get("status") != "evaluation_complete" or phase.get("step") != method["checkpoint_step"] or phase.get("checkpoint") != method["checkpoint_selection"] or phase.get("split") != "validation" or phase.get("count") != 34:
            raise ValueError("Primary development reference is incomplete or uses another checkpoint")
        pins.append(pin(folder / "summary.json"))
        for example_id in ids:
            path = folder / (example_id + ".json")
            references[(method["name"], example_id)] = read_json(path)
            pins.append(pin(path))
    methods = [m["name"] for m in recipe["methods"]] + CONTROLS
    differences = []
    for method in methods:
        for example_id in ids:
            current = read_json(Path(output) / "predictions" / method / (example_id + ".json"))
            old = controls[(method, example_id)] if method in CONTROLS else references[(method, example_id)]
            fields = [key for key in ("token_ids", "prediction", "em", "f1") if current[key] != old[key]]
            if fields:
                differences.append(dict(method=method, example_id=example_id, fields=fields,
                    current_tokens=current["token_ids"], reference_tokens=old["token_ids"]))
    pins.extend(pin(path) for path in sorted((controls_folder / "records").glob("*.json")))
    report = dict(status="complete" if not differences else "failed", all_tokens_text_metrics_exact=not differences,
        questions=34, documents=8, checked_conditions=len(methods) * 34, methods=methods,
        method_checkpoint_pins={m["name"]: m["checkpoint"]["sha256"] for m in recipe["methods"]},
        protocol_sha256=stable_digest(PROTOCOL), evaluation_recipe_sha256=stable_digest(recipe),
        code_pins=recipe["code"], model_metadata_pins=recipe["model_metadata"],
        training_identity_pins={m["name"]: m["training_identity"]["sha256"] for m in recipe["methods"]},
        initial_adapter_pins={m["name"]: m["initial_adapter"]["sha256"] for m in recipe["methods"]},
        mse_calibration=recipe["mse_calibration"],
        summary=pin(Path(output) / "summary.json"), reference_record_pins=pins, differences=differences)
    atomic_json(Path(output) / "development-parity.json", report)
    if differences:
        raise RuntimeError("Development generation differs; preserve evidence and do not freeze confirmation")
    return report


def execute(recipe_path, output, *, confirmation=False):
    recipe_path, output = resolve(recipe_path), resolve(output)
    recipe = read_json(recipe_path)
    validate_recipe(recipe, confirmation=confirmation)
    if output.exists():
        raise FileExistsError("Existing output forbidden; there is no resume")
    # The lock must be obtained before consuming the one-shot attempt.
    lock = (ROOT / "results/handoff/.compute.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempt = None
    try:
        if confirmation:
            attempt = acquire_attempt(recipe_path, recipe, output)
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output / "recipe.json", recipe)
        if attempt:
            atomic_json(output / "attempt.json", attempt)
        def event(stage, **values):
            value = dict(stage=stage, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **values)
            atomic_json(output / "status.json", value)
            with (output / "events.jsonl").open("a") as stream:
                stream.write(json.dumps(value, allow_nan=False) + "\n")
            print(json.dumps(value), flush=True)
        event("compute_lock_acquired", confirmation=confirmation, updates=0)
        try:
            rows, cohort = load_rows_after_gate(recipe, consumed_attempt=attempt)
            cohort["exclusion_boundaries"] = verify_exclusion_boundaries(recipe, cohort)
            atomic_json(output / "cohort.json", cohort)
            atomic_json(output / "evaluation-rows.json", rows)
            identity = dict(recipe_sha256=stable_digest(recipe), recipe_file_sha256=digest_file(recipe_path),
                cohort=cohort, updates=0, final_holdout_used=confirmation)
            identity_hash = stable_digest(identity)
            atomic_json(output / "identity.json", identity)
            for dep in recipe["code"]:
                target = output / "code" / dep["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resolve(dep["path"]), target)
            # Heavy dependencies are reached only after the gate and fresh output.
            from run_no_distillation_comparison import (make_module, freeze, prefill, parameter_hash,
                generate_lazy, native_generate, torch, AutoModelForCausalLM, AutoTokenizer)
            from no_distillation_chunked_reader import ChunkedLazyAttention
            from cis6200_llm_research.handoff.data import prompt, score
            import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
            torch.set_num_threads(4)
            torch.manual_seed(recipe["seed"])
            random.seed(recipe["seed"])
            if any(torch.__version__ != m["expected_torch"] for m in recipe["methods"]):
                raise ValueError("Torch version differs from frozen training environment")
            models = [freeze(AutoModelForCausalLM.from_pretrained(MODEL_ROOT / role,
                local_files_only=True, trust_remote_code=False, dtype=torch.float32,
                attn_implementation="sdpa").to(recipe["device"])) for role in ("source", "target")]
            a, b = models
            before = [parameter_hash(model) for model in models]
            if before != EXPECTED_HASHES:
                raise ValueError("Loaded language model parameter hashes differ")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT / "target", local_files_only=True)
            for model in models:
                stops = model.generation_config.eos_token_id
                if sorted(stops if isinstance(stops, list) else [stops]) != PROTOCOL["stop_token_ids"]:
                    raise ValueError("Model full EOS policy differs")
            verify_tokenization(tokenizer, rows, prompt)
            if any(score("fixture", r["answers"]) != canonical_score("fixture", r["answers"]) for r in rows):
                raise RuntimeError("Scoring helper parity failed")
            grouped = defaultdict(list)
            for row in rows:
                grouped[row["document_id"]].append(row)
            decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip()
            records, adapter_hashes = [], {}
            def save_prediction(method, row, result):
                prediction, tokens, _, timing = result
                ended = bool(tokens and tokens[-1] in PROTOCOL["stop_token_ids"])
                record = dict(evaluation_identity_sha256=identity_hash, method=method,
                    example_id=row["example_id"], document_id=row["document_id"], answers=row["answers"],
                    prediction=prediction, token_ids=tokens, terminated_with_eos=ended, cap_stop=not ended,
                    timing=timing, **canonical_score(prediction, row["answers"]))
                validate_prediction(record, row, method, identity_hash, decode)
                atomic_json(output / "predictions" / method / (row["example_id"] + ".json"), record)
                records.append(record)
                event("prediction", method=method, example_id=row["example_id"], completed=len(records),
                    expected=len(rows) * (len(recipe["methods"]) + 3))
            # Controls are generated once for the common question cohort.
            with torch.no_grad():
                for document_id, questions in sorted(grouped.items()):
                    source = prefill(a, questions[0]["prefix_ids"])
                    native_b = prefill(b, questions[0]["prefix_ids"])
                    for row in questions:
                        no_prefix, noctx = prompt(tokenizer, None, row["question"])
                        if no_prefix:
                            raise ValueError("No-context canonical prompt contains a document prefix")
                        for method, model, cache, suffix in (("native_A", a, source, row["suffix_ids"]),
                            ("native_B", b, native_b, row["suffix_ids"]), ("no_context_B", b, None, noctx)):
                            save_prediction(method, row, native_generate(model, tokenizer, suffix, cache, 64))
                    del source, native_b
                    gc.collect()
                    torch.mps.empty_cache()
                # Only one adapter resident at a time. Each sees exactly the same
                # document prefix, with source prefill once per method/document.
                for method in recipe["methods"]:
                    saved = torch.load(resolve(method["checkpoint"]["path"]), map_location="cpu", weights_only=True)
                    verify_saved_checkpoint(saved, method)
                    reader = ChunkedLazyAttention()
                    implementation.lazy_affine_attention = reader
                    lazy = method["arm"].startswith("lazy")
                    adapter = make_module("routed_lazy_mse" if lazy else "dense_mse", a.config, b.config)
                    state_dict = saved["state"]
                    if not lazy:
                        if not state_dict or any(not key.startswith("mapper.") for key in state_dict):
                            raise ValueError("Dense QA checkpoint wrapper must contain only mapper.* state")
                        state_dict = {key[len("mapper."):]: value for key, value in state_dict.items()}
                    adapter.load_state_dict(state_dict)
                    del saved, state_dict
                    adapter = adapter.to(b.device).eval().requires_grad_(False)
                    adapter_before = parameter_hash(adapter)
                    for document_id, questions in sorted(grouped.items()):
                        reader.clear()
                        source = prefill(a, questions[0]["prefix_ids"])
                        state = adapter.compile(source, a, b, questions[0]["prefix_ids"]) if lazy else adapter(source)
                        for row in questions:
                            if lazy:
                                assert_clean_state(state)
                                result = generate_lazy(adapter, b, tokenizer, row["suffix_ids"], state, 64)
                                assert_clean_state(state)
                            else:
                                result = native_generate(b, tokenizer, row["suffix_ids"], state, 64)
                            save_prediction(method["name"], row, result)
                        del source, state
                        reader.clear()
                        gc.collect()
                        torch.mps.empty_cache()
                    adapter_after = parameter_hash(adapter)
                    if adapter_before != adapter_after:
                        raise RuntimeError("Frozen adapter parameters changed")
                    adapter_hashes[method["name"]] = adapter_after
                    del adapter
                    reader.clear()
                    gc.collect()
                    torch.mps.empty_cache()
            # Re-read every record and independently verify complete persisted coverage.
            methods = [m["name"] for m in recipe["methods"]] + CONTROLS
            persisted = []
            for method in methods:
                paths = sorted((output / "predictions" / method).glob("*.json"))
                if len(paths) != len(rows):
                    raise RuntimeError("Persisted prediction coverage differs")
                expected = {row["example_id"]: row for row in rows}
                for path in paths:
                    record = read_json(path)
                    if path.stem not in expected:
                        raise RuntimeError("Unexpected persisted example")
                    validate_prediction(record, expected[path.stem], method, identity_hash, decode)
                    persisted.append(record)
            after = [parameter_hash(model) for model in models]
            if before != after:
                raise RuntimeError("Frozen language models changed")
            # Verify all safe inputs and protected source bytes again after completion.
            validate_recipe(recipe, confirmation=confirmation)
            if read_json(recipe_path) != recipe:
                raise RuntimeError("Recipe changed during execution")
            if digest_file(recipe["dataset"]["source"], permit_protected=confirmation) != recipe["dataset"]["source_sha256"]:
                raise RuntimeError("Evaluation source changed during execution")
            verification = dict(models_unchanged=True, adapter_unchanged=True, checkpoint_and_code_pins_unchanged=True,
                frozen_model_hashes=after, adapter_hashes=adapter_hashes, updates=0)
            atomic_json(output / "frozen-verification.json", verification)
            summary = summarize(persisted, rows, methods, PROTOCOL["bootstrap_draws"], PROTOCOL["bootstrap_seed"])
            summary.update(status="complete", mode=recipe["mode"], recipe_sha256=stable_digest(recipe),
                evaluation_identity_sha256=identity_hash, verification=verification, cohort=cohort,
                final_holdout_used=confirmation, updates=0,
                cost_scope="Quality evaluation only; source/model jobs run sequentially, not a deployment benchmark")
            atomic_json(output / "summary.json", summary)
            event("complete", questions=len(rows), documents=len(grouped), conditions=len(persisted))
            if not confirmation:
                check_development_parity(recipe, output)
        except BaseException as exc:
            event("failed_no_resume", error=repr(exc), confirmation_attempt_consumed=confirmation)
            raise
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-development", metavar="SELECTION_JSON")
    action.add_argument("--development", metavar="RECIPE_JSON")
    action.add_argument("--confirmation", metavar="FREEZE_JSON")
    action.add_argument("--check-parity", metavar="RECIPE_JSON")
    parser.add_argument("--output", required=True, help="Fresh evaluation directory, or recipe JSON for preparation")
    args = parser.parse_args()
    if args.prepare_development:
        output = resolve(args.output)
        if output.exists():
            raise FileExistsError("Do not overwrite a prepared recipe")
        atomic_json(output, prepare_development(read_json(args.prepare_development)))
    elif args.check_parity:
        recipe = read_json(args.check_parity)
        validate_recipe(recipe, confirmation=False)
        check_development_parity(recipe, resolve(args.output))
    else:
        execute(args.confirmation or args.development, args.output, confirmation=bool(args.confirmation))


if __name__ == "__main__":
    main()
