"""CPU-only evidence audit and paired-document analysis for QA-interface runs.

This module uses only the standard library, never imports a model runtime, and
never treats a planned schedule, a status label, or partial predictions as a
completed experiment. Re-run it safely while campaign JSON files are growing.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import string

PROJECT = Path(__file__).resolve().parents[1]
EOS_ID = 151645
VALID_STOP_IDS = (151645, 151643)
NATURAL_VALIDATION_QUESTIONS = 34
NATURAL_VALIDATION_DOCUMENTS = 8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return [], []
    lines = path.read_text().splitlines(keepends=True)
    rows, warnings = [], []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1 and not line.endswith("\n"):
                warnings.append("Ignored incomplete final JSONL line; writer may still be active")
            else:
                raise ValueError(f"Malformed complete JSONL line {i+1}: {path}")
    return rows, warnings


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score(prediction, answers):
    """Independent implementation of the project's explicitly defined scorer."""
    p = normalize(prediction)
    em, f1 = 0.0, 0.0
    for answer in answers:
        a = normalize(answer)
        overlap = sum((Counter(p) & Counter(a)).values())
        em = max(em, float(p == a))
        f1 = max(f1, 2 * overlap / (len(p) + len(a)) if p or a else 1.0)
    return dict(em=em, f1=f1)


def describe(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not values:
        return dict(n=0)
    values.sort()
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=values[0], maximum=values[-1], p95=values[math.ceil(.95 * len(values))-1])


def document_mean(records, metric):
    groups = defaultdict(list)
    for row in records:
        groups[row["document_id"]].append(row[metric])
    return statistics.mean(statistics.mean(v) for v in groups.values()) if groups else None


def paired_bootstrap(left, right, metric, draws=2000, seed=620028):
    """Right minus left, equal document weight, paired across rows and documents."""
    if draws < 1:
        raise ValueError("Positive bootstrap draws required")
    def index(rows):
        values = {}
        for row in rows:
            if row["example_id"] in values:
                raise ValueError("Duplicate prediction in paired comparison")
            values[row["example_id"]] = row
        return values
    a, b = index(left), index(right)
    common = sorted(a.keys() & b.keys())
    groups = defaultdict(list)
    for key in common:
        if a[key]["document_id"] != b[key]["document_id"]:
            raise ValueError("Paired example changed independent document ID")
        groups[a[key]["document_id"]].append(b[key][metric] - a[key][metric])
    values = [statistics.mean(groups[k]) for k in sorted(groups)]
    result = dict(metric=metric, direction="right_minus_left", paired_examples=len(common),
                  paired_documents=len(values), left_only_examples=len(a.keys()-b.keys()),
                  right_only_examples=len(b.keys()-a.keys()), independent_unit="document_id",
                  estimand="equal-weight mean of paired per-document mean differences")
    if not values:
        return dict(result, delta=None, ci95=None)
    rng = random.Random(seed)
    bootstrap = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(draws))
    def quantile(fraction):
        position = (len(bootstrap)-1) * fraction
        lo, hi = math.floor(position), math.ceil(position)
        return bootstrap[lo] * (hi-position) + bootstrap[hi] * (position-lo) if hi != lo else bootstrap[lo]
    return dict(result, delta=statistics.mean(values), ci95=[quantile(.025), quantile(.975)], draws=draws, seed=seed,
                small_sample_warning=len(values)<10)


def resolve(path, project):
    path = Path(path)
    return path if path.is_absolute() else project / path


def generation_stop_policy(project):
    """Read pinned JSON configuration only; no tokenizer or language-model load."""
    models = {}
    for role in ("source", "target"):
        path = Path(project)/"results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models"/role/"generation_config.json"
        if path.exists():
            value = read_json(path)["eos_token_id"]
            ids = value if isinstance(value, list) else [value]
            models[role] = dict(stop_token_ids=sorted(set(ids)), generation_config_sha256=sha(path), source=str(path))
        else:
            models[role] = dict(stop_token_ids=sorted(VALID_STOP_IDS), source="pinned Qwen3 fallback; local config absent")
    if models["source"]["stop_token_ids"] != models["target"]["stop_token_ids"]:
        raise ValueError("Source/target generation stop policies differ; per-method analysis required")
    return dict(gold_answer_eos_id=EOS_ID, valid_generation_stop_ids=models["target"]["stop_token_ids"],
                models=models, recorded_flag_scope="Frozen runner terminated_with_eos checks only gold EOS 151645")


def validation_signature(rows):
    fields = ("example_id", "document_id", "context_sha256", "question", "answers", "prefix_ids", "suffix_ids")
    selected = [{k:r.get(k) for k in fields} for r in rows if r["split"]=="validation" and r.get("answerable", True)]
    selected.sort(key=lambda r:r["example_id"])
    return hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()


def natural_cohort_errors(expected):
    """This sprint's approved cohort is all 34 answerable questions / 8 docs."""
    rows = list(expected.values()) if isinstance(expected, dict) else list(expected)
    errors = []
    if len(rows) != NATURAL_VALIDATION_QUESTIONS or len({r['document_id'] for r in rows}) != NATURAL_VALIDATION_DOCUMENTS:
        errors.append("Natural validation cohort must contain exactly 34 questions in 8 documents")
    if len({r['example_id'] for r in rows}) != len(rows):
        errors.append("Natural validation cohort has duplicate question IDs")
    if any(r.get('split') != 'validation' or not r.get('answerable', True) or r.get('length_variant') != 'natural' for r in rows):
        errors.append("Natural validation cohort contains non-eligible/non-validation rows")
    return errors


def qualified_id(root, name):
    return str(Path(root).resolve()) + "::" + name


def campaign_recipe(campaign):
    """Expose actual frozen recipes; a shared validation set does not match fit data."""
    identity = campaign.get('_identity', {})
    return dict(config=identity.get('config', {}), code_sha256=identity.get('code', {}),
                initial_sha256=identity.get('initial_sha256'), manifest_sha256=identity.get('manifest_sha256'),
                arm=identity.get('arm'))


def recipe_differences(a, b):
    ai, bi = a.get('_identity', {}), b.get('_identity', {})
    keys = ('arm', 'initial_sha256', 'manifest_sha256', 'code')
    differences = {k:dict(left=ai.get(k),right=bi.get(k)) for k in keys if ai.get(k)!=bi.get(k)}
    ac, bc = ai.get('config', {}), bi.get('config', {})
    for key in sorted(ac.keys() | bc.keys()):
        if ac.get(key)!=bc.get(key):
            differences['config.'+key] = dict(left=ac.get(key),right=bc.get(key))
    return differences


def checkpoint_evidence(campaign, evaluation):
    """Initial maps need no training; fitted checkpoints need observed steps."""
    label, step = evaluation['checkpoint_label'], evaluation['checkpoint_step']
    errors = []
    if not evaluation['verified_complete'] or campaign.get('errors'):
        errors.append('Evaluation identity/completion/frozen-model evidence is not verified')
    if label == 'initial':
        if step != 0 or not campaign.get('_identity',{}).get('initial_sha256'):
            errors.append('Initial evaluation needs step zero and an identified initial mapping')
    else:
        training = campaign.get('training', {})
        if not training.get('verified_complete') or training.get('smoke'):
            errors.append('Fitted checkpoint lacks verified completed training')
        if not isinstance(step,int) or not 0 <= step <= (training.get('last_logged_step') or 0):
            errors.append('Evaluated checkpoint step is not covered by actual logged training')
        declared = campaign.get('_identity',{}).get('config',{}).get('training',{}).get('steps')
        if label in ('final','best') and training.get('logged_updates') != declared:
            errors.append('Final/best selection lacks the complete declared training budget')
        if label == 'final' and (step != declared or training.get('logged_updates') != declared):
            errors.append('Final checkpoint does not match the declared final update count')
        if label == 'best' and step != campaign.get('validation',{}).get('independently_lowest_ce_step'):
            errors.append('Best checkpoint does not match independently verified validation selection')
        if label.isdigit() and step != int(label):
            errors.append('Numerical checkpoint does not match its declared step')
    return dict(verified=not errors,label=label,step=step,requires_training=label!='initial',errors=errors)


def termination_metrics(tokens, max_new_tokens=64, stop_ids=VALID_STOP_IDS, gold_eos_id=EOS_ID):
    valid = bool(tokens and tokens[-1] in stop_ids)
    return dict(gold_eos_151645=float(bool(tokens and tokens[-1] == gold_eos_id)),
                valid_termination=float(valid), alternate_stop_151643=float(bool(tokens and tokens[-1] == 151643)),
                cap_stop=float(bool(tokens) and not valid and len(tokens) == max_new_tokens),
                short_without_valid_stop=float(bool(tokens) and not valid and len(tokens) < max_new_tokens))


def training_summary(folder, identity, rows):
    records, warnings = read_jsonl(folder / "training.jsonl")
    schedule = read_json(folder / "executed-schedule.json", [])
    summary = read_json(folder / "summary.json", {})
    errors = []
    manifest = {r["example_id"]:r for r in rows}
    if len(records) > len(schedule):
        errors.append("More logged updates than planned schedule")
    for i, planned in enumerate(schedule):
        row = manifest.get(planned.get("example_id"))
        if row is None:
            errors.append(f"Scheduled unknown example at index {i}")
            continue
        if row["split"] != "train" or not row.get("answerable", True):
            errors.append(f"Scheduled non-eligible training example at index {i}")
        for field in ("document_id", "length_variant", "gold_ids"):
            if planned.get(field) != row.get(field):
                errors.append(f"Scheduled {field} differs from manifest at index {i}")
        if planned.get("step") != i+1:
            errors.append(f"Schedule step order differs at index {i}")
    for i, row in enumerate(records):
        if row.get("step") != i+1:
            errors.append(f"Noncontiguous or duplicate logged training step at index {i}")
        if i < len(schedule):
            for field in ("step", "example_id", "document_id", "length_variant"):
                if row.get(field) != schedule[i].get(field):
                    errors.append(f"Logged {field} differs from planned schedule at step {i+1}")
            if row.get("gold_tokens") != len(schedule[i].get("gold_ids", [])):
                errors.append(f"Logged gold-token count differs at step {i+1}")
        for field in ("ce", "first_ce", "eos_probability", "gradient_norm", "train_seconds"):
            if field in row and not math.isfinite(float(row[field])):
                errors.append(f"Nonfinite {field} at step {i+1}")
    clip = identity.get("config", {}).get("training", {}).get("gradient_clip", 1.0)
    clipped = [r["gradient_norm"]>clip for r in records if "gradient_norm" in r]
    norms = {key:describe(r.get("gradient_groups", {}).get(key) for r in records)
             for key in ("key", "value", "router")}
    router_fractions = []
    for r in records:
        g = r.get("gradient_groups", {})
        total = sum(float(v)**2 for v in g.values())
        if total:
            router_fractions.append(float(g.get("router", 0))**2/total)
    by_length = {}
    for length in sorted({str(r["length_variant"]) for r in records}):
        group = [r for r in records if str(r["length_variant"]) == length]
        by_length[length] = {f:describe(r.get(f) for r in group) for f in ("ce", "first_ce", "eos_probability", "gradient_norm", "train_seconds")}
    terminal = summary.get("status") in ("training_complete", "smoke_complete")
    if terminal and summary.get("step") != len(records):
        errors.append("Terminal summary step does not equal actual logged updates")
    if terminal and len(records) != len(schedule):
        errors.append("Terminal training summary does not cover planned schedule")
    if terminal and summary.get("models_unchanged") is not True:
        errors.append("Terminal summary lacks frozen-LM verification")
    metrics = {f:describe(r.get(f) for r in records) for f in ("ce", "first_ce", "eos_probability", "gradient_norm", "train_seconds")}
    effective_scales = [min(1., clip/r["gradient_norm"]) if r["gradient_norm"]>0 else 1. for r in records if "gradient_norm" in r]
    return dict(recorded_status=summary.get("status", "no_terminal_summary"),
        verified_complete=terminal and not errors, smoke=folder.name.endswith("-smoke"),
        planned_schedule_rows=len(schedule), logged_updates=len(records),
        last_logged_step=records[-1]["step"] if records else None,
        schedule_sha256=sha(folder/"executed-schedule.json") if schedule else None,
        errors=errors, warnings=warnings, metrics=metrics, by_length=by_length,
        gradient_groups=norms, clipping_fraction=statistics.mean(clipped) if clipped else None,
        estimated_global_clip_scale=describe(effective_scales), router_squared_gradient_fraction=describe(router_fractions),
        summed_logged_training_seconds=sum(r.get("train_seconds", 0) for r in records),
        latest_invocation_summary=summary, resume_events=sum(1 for r in read_jsonl(folder/"events.jsonl")[0] if r.get("stage")=="resumed"),
        _schedule=schedule, _records=records)


def validation_summary(folder, rows):
    expected = {r["example_id"] for r in rows if r["split"] == "validation" and r.get("answerable", True)}
    results = []
    for path in sorted((folder/"validation").glob("step-*.json")):
        value = read_json(path)
        records = value.get("records", [])
        ids = [r["example_id"] for r in records]
        errors = []
        if len(ids) != len(set(ids)) or set(ids) != expected:
            errors.append("Validation checkpoint IDs differ from eligible validation manifest")
        measured = document_mean(records, "ce")
        if measured is not None and not math.isclose(measured, value.get("mean_document_ce", float("inf")), abs_tol=1e-7):
            errors.append("Saved validation document CE differs from raw records")
        results.append(dict(step=int(path.stem.split("-")[-1]), examples=len(records), documents=len({r["document_id"] for r in records}),
                            expected_examples=len(expected), complete=not errors, errors=errors,
                            mean_document_ce=measured,
                            first_ce=describe(r.get("first_ce") for r in records),
                            eos_probability=describe(r.get("eos_probability") for r in records)))
    valid = [r for r in results if r["complete"]]
    best = min(valid, key=lambda r:(r["mean_document_ce"], r["step"])) if valid else None
    return dict(checkpoints=results, independently_lowest_ce_step=best["step"] if best else None)


def evaluation_summary(folder, rows, split, checkpoint, stage, eos_id=EOS_ID,
                       max_new_tokens=64, stop_ids=VALID_STOP_IDS):
    if split == "historical":
        expected_rows = rows
    else:
        expected_rows = [r for r in rows if r["split"] == split and r.get("answerable", True)]
    expected = {r["example_id"]:r for r in expected_rows}
    summary = read_json(folder/"summary.json", {})
    events, warnings = read_jsonl(folder.parent/"events.jsonl")
    errors, records, seen = [], [], set()
    methods = defaultdict(list)
    for path in sorted(folder.glob("*.json")):
        if path.name == "summary.json":
            continue
        raw = read_json(path)
        key = raw.get("example_id")
        if key not in expected:
            errors.append(f"Unknown evaluation example: {key}")
            continue
        if key in seen:
            errors.append(f"Duplicate evaluation example: {key}")
            continue
        seen.add(key)
        reference = expected[key]
        for field in ("document_id", "length_variant"):
            if raw.get(field) != reference.get(field):
                errors.append(f"Evaluation {field} differs for {key}")
        conditions = raw.get("conditions", []) if stage == "controls" else [raw]
        for condition in conditions:
            label = condition.get("method", "adapter")
            measured = score(condition["prediction"], reference["answers"])
            for field in ("em", "f1"):
                if not math.isclose(measured[field], condition.get(field, float("inf")), abs_tol=1e-10):
                    errors.append(f"Saved {field} disagrees with scorer for {key}/{label}")
            if "answers" in condition and condition["answers"] != reference["answers"]:
                errors.append(f"Prediction answers differ from manifest for {key}")
            tokens = condition.get("token_ids", [])
            eos = bool(tokens and tokens[-1] == eos_id)
            termination = termination_metrics(tokens, max_new_tokens, stop_ids, eos_id)
            presence = bool(reference["answers"][0] in condition["prediction"])
            if "terminated_with_eos" in condition and condition["terminated_with_eos"] != eos:
                errors.append(f"Saved EOS indicator disagrees with tokens for {key}")
            if "code_present" in condition and condition["code_present"] != presence:
                errors.append(f"Saved literal-answer presence disagrees for {key}")
            if not tokens or len(tokens) > max_new_tokens or any(t in stop_ids for t in tokens[:-1]):
                errors.append(f"Invalid generation token sequence/length for {key}")
            if termination["short_without_valid_stop"]:
                errors.append(f"Generation ends early without a valid configured stop token for {key}")
            row = dict(example_id=key, document_id=reference["document_id"],
                       length_variant=reference["length_variant"], **measured,
                       code_present=float(presence), terminated_with_eos=float(eos),
                       recorded_terminated_with_eos=condition.get("terminated_with_eos"), **termination,
                       literal_exact=float(condition["prediction"].strip() in [a.strip() for a in reference["answers"]]),
                       token_count=len(tokens), preparation_seconds=condition.get("preparation_seconds"),
                       timing=condition.get("timing", {}))
            methods[label].append(row)
            records.append(row)
        if stage == "controls" and (len(conditions) != 2 or {r.get("method") for r in conditions} != {"native_A", "native_B"}):
            errors.append(f"Missing/duplicate native control methods for {key}")
    counts_complete = seen == set(expected) and bool(expected) and not errors
    terminal = summary.get("status") == "evaluation_complete"
    if terminal and summary.get("count") != len(seen):
        errors.append("Evaluation summary count differs from unique saved records")
    if terminal and (summary.get("split") != split or summary.get("checkpoint") != checkpoint):
        errors.append("Evaluation summary split/checkpoint differs from its directory")
    if terminal and checkpoint == "initial" and summary.get("step") != 0:
        errors.append("Initial evaluation reports a nonzero trained checkpoint step")
    if terminal and checkpoint.isdigit() and summary.get("step") != int(checkpoint):
        errors.append("Numerical evaluation checkpoint label differs from saved step")
    completion = [e for e in events if e.get("stage") == "evaluation_complete" and e.get("split") == split
                  and e.get("checkpoint") == checkpoint and e.get("models_unchanged") is True
                  and e.get("step") == summary.get("step") and e.get("count") == summary.get("count")
                  and e.get("elapsed_seconds") == summary.get("elapsed_seconds")]
    groups = {}
    for method, measured in methods.items():
        groups[method] = {}
        for length in sorted({str(r["length_variant"]) for r in measured}):
            subset = [r for r in measured if str(r["length_variant"]) == length]
            groups[method][length] = dict(examples=len(subset), documents=len({r["document_id"] for r in subset}),
                question_weighted={f:statistics.mean(r[f] for r in subset) for f in ("em", "f1", "code_present", "literal_exact", "terminated_with_eos", "gold_eos_151645", "valid_termination", "alternate_stop_151643", "cap_stop")},
                document_weighted={f:document_mean(subset, f) for f in ("em", "f1")},
                exact_answers=sum(r["em"] for r in subset), eos_answers=sum(r["terminated_with_eos"] for r in subset),
                valid_termination_answers=sum(r["valid_termination"] for r in subset),
                alternate_stop_answers=sum(r["alternate_stop_151643"] for r in subset),
                cap_stop_answers=sum(r["cap_stop"] for r in subset),
                timing=latency_summary(subset))
        if method == "adapter" and summary.get("quality"):
            for length, metrics in groups[method].items():
                saved = summary["quality"].get(length, {})
                for a, b in (("em", "em"), ("f1", "f1"), ("code_presence", "code_present"), ("eos", "terminated_with_eos")):
                    if a in saved and not math.isclose(saved[a], metrics["question_weighted"][b], abs_tol=1e-10):
                        errors.append(f"Summary {length}/{a} disagrees with independently scored predictions")
    return dict(stage=stage, split=split, checkpoint_label=checkpoint,
        checkpoint_step=summary.get("step"), expected_examples=len(expected), saved_examples=len(seen),
        missing_examples=len(set(expected)-seen), predictions_complete=counts_complete and not errors,
        frozen_models_verified=bool(completion), verified_complete=counts_complete and terminal and bool(completion) and not errors,
        errors=errors, warnings=warnings, quality=groups, recorded_summary=summary, _methods=dict(methods))


def latency_summary(records):
    first, preparation, decode, elapsed = [], [], [], []
    decode_total, transitions = 0., 0
    for r in records:
        t = r.get("timing", {})
        if r.get("preparation_seconds") is not None:
            preparation.append(r["preparation_seconds"])
        if "query_first_token_seconds" in t:
            first.append(t["query_first_token_seconds"])
        if "generation_seconds" in t:
            elapsed.append(t["generation_seconds"])
        if r.get("token_count", 0)>1 and all(k in t for k in ("query_first_token_seconds", "generation_seconds")):
            seconds = t["generation_seconds"]-t["query_first_token_seconds"]
            decode.append(seconds/(r["token_count"]-1))
            decode_total += seconds
            transitions += r["token_count"]-1
    return dict(preparation_seconds=describe(preparation), first_token_seconds=describe(first),
                generation_seconds=describe(elapsed), per_example_decode_seconds_per_transition=describe(decode),
                pooled_decode_seconds_per_transition=decode_total/transitions if transitions else None,
                timed_decode_transitions=transitions,
                scope="saved generation timing only; excludes source prefill, captures and prior training")


def schedule_parity(a, b):
    planned_a, planned_b = a.get("_schedule", []), b.get("_schedule", [])
    history_a, history_b = a.get("_records", []), b.get("_records", [])
    fields = ("document_id", "gold_ids")
    def same(x, y):
        paired = all(x.get(k)==y.get(k) for k in fields)
        # A synthetic example ID includes its deliberately varied length. A
        # natural document can have several questions, so question ID matters.
        if str(x.get("length_variant")) == "natural" or str(y.get("length_variant")) == "natural":
            paired = paired and x.get("example_id") == y.get("example_id")
        return paired
    planned_matches = len(planned_a)==len(planned_b) and all(same(x,y) for x,y in zip(planned_a, planned_b))
    completed = min(len(history_a), len(history_b))
    return dict(planned_document_gold_sequence_equal=planned_matches,
                left_planned_updates=len(planned_a), right_planned_updates=len(planned_b),
                left_logged_updates=len(history_a), right_logged_updates=len(history_b),
                common_logged_prefix_updates=completed,
                actual_document_sequence_equal_in_common_prefix=all(x["document_id"]==y["document_id"] for x,y in zip(history_a, history_b)),
                same_completed_update_count=len(history_a)==len(history_b),
                actual_gold_sequence_equal_in_common_prefix=all(same(x,y) for x,y in zip(planned_a[:completed], planned_b[:completed])))


def campaign_summary(folder, project, historical_manifest, stop_ids=VALID_STOP_IDS):
    identity = read_json(folder/"identity.json", {})
    if not identity:
        return dict(name=folder.name, errors=["No frozen identity"], evaluations=[], _identity={}, _training={})
    config = identity["config"]
    manifest = resolve(config["natural_manifest" if "natural" in identity["arm"] else "synthetic_manifest"], project)
    rows, warnings = read_jsonl(manifest)
    errors = []
    if len({r['example_id'] for r in rows}) != len(rows):
        errors.append("Manifest has duplicate example IDs")
    if sha(manifest) != identity.get("manifest_sha256"):
        errors.append("Current data manifest differs from frozen identity")
    for relative, expected_sha in identity.get("code", {}).items():
        saved = folder/"code"/relative
        if not saved.exists() or sha(saved) != expected_sha:
            errors.append(f"Frozen source snapshot missing or hash changed: {relative}")
    training = training_summary(folder, identity, rows)
    validation = validation_summary(folder, rows)
    validation_rows = [r for r in rows if r['split']=='validation' and r.get('answerable', True)]
    train_rows = [r for r in rows if r['split']=='train' and r.get('answerable', True)]
    if identity['arm'].endswith('natural'):
        errors.extend(natural_cohort_errors(validation_rows))
    best = training.get("latest_invocation_summary", {}).get("best")
    if best is not None and validation["independently_lowest_ce_step"] != best.get("step"):
        errors.append("Recorded best step differs from complete validation checkpoint selection")
    evaluations = []
    for path in sorted(folder.iterdir()):
        match = re.fullmatch(r"(evaluate|controls)-(validation|diagnostic|train|historical)-(final|best|initial|[0-9]+)", path.name)
        if path.is_dir() and match:
            stage, split, checkpoint = match.groups()
            eval_rows = read_jsonl(historical_manifest)[0] if split == "historical" else rows
            evaluations.append(evaluation_summary(path, eval_rows, split, checkpoint, stage,
                max_new_tokens=config["evaluation"]["max_new_tokens"] if "evaluation" in config else 64,
                stop_ids=stop_ids))
    return dict(name=folder.name, arm=identity["arm"], tag=identity.get("tag"),
                manifest=str(manifest), manifest_sha256=identity.get("manifest_sha256"),
                initial_sha256=identity.get("initial_sha256"), identity_sha256=sha(folder/"identity.json"),
                environment=read_json(folder/"environment.json", {}), recorded_status=read_json(folder/"status.json", {}),
                errors=errors, warnings=warnings, training=training, validation=validation, evaluations=evaluations,
                validation_signature=validation_signature(rows),
                validation_cohort=dict(questions=len(validation_rows),documents=len({r['document_id'] for r in validation_rows})),
                training_data=dict(questions=len(train_rows),documents=len({r['document_id'] for r in train_rows})),
                _validation_expected={r['example_id']:r for r in validation_rows},
                _validation_ids=[r['example_id'] for r in validation_rows],
                _identity=identity, _training=training)


def compare_campaigns(campaigns, draws, seed):
    comparisons = []
    for a, b in itertools.combinations(campaigns, 2):
        if not a.get("_identity") or not b.get("_identity") or a.get("training", {}).get("smoke") or b.get("training", {}).get("smoke"):
            continue
        ai, bi = a["_identity"], b["_identity"]
        parity = schedule_parity(a["_training"], b["_training"])
        cross_root = a.get('root') != b.get('root')
        natural_pair = ai['arm'].endswith('natural') and bi['arm'].endswith('natural')
        same_models = a.get('environment',{}).get('frozen_model_hashes')==b.get('environment',{}).get('frozen_model_hashes') and bool(a.get('environment',{}).get('frozen_model_hashes'))
        for x in a["evaluations"]:
            for y in b["evaluations"]:
                if any(x[k] != y[k] for k in ("stage", "split", "checkpoint_label")) or x["stage"] != "evaluate":
                    continue
                # Explicit extra roots authorize the shared natural validation
                # comparison, never a search across train/diagnostic/holdout.
                if cross_root and (not natural_pair or x['split'] != 'validation'):
                    continue
                cohort_matches = (a.get("validation_signature")==b.get("validation_signature")
                                  if x["split"]=="validation" else a["manifest_sha256"]==b["manifest_sha256"])
                if not cohort_matches and not natural_pair:
                    continue
                left = x["_methods"].get("adapter", [])
                right = y["_methods"].get("adapter", [])
                left_checkpoint, right_checkpoint = checkpoint_evidence(a,x), checkpoint_evidence(b,y)
                lengths = ['natural'] if natural_pair and x['split']=='validation' else sorted({str(r['length_variant']) for r in left+right})
                for length in lengths:
                    metric = "f1" if length == "natural" else "em"
                    extra = {}
                    if length == 'natural' and x['split']=='validation':
                        blocked = [] if cohort_matches else ['Validation cohort signatures differ; reused IDs do not establish identical questions']
                        if a['errors'] or b['errors'] or x['errors'] or y['errors']:
                            blocked.append('Campaign or evaluation integrity errors prevent paired inference')
                        if not left_checkpoint['verified'] or not right_checkpoint['verified']:
                            blocked.append('Initial/fitted checkpoint execution evidence is not verified')
                        if not same_models:
                            blocked.append('Frozen model pairs differ or lack identified parameter hashes')
                        result = exact_natural_comparison(left,right,a.get('_validation_expected', {}),draws,seed,blocked)
                        pair = result['paired_document_bootstrap']
                        extra = {k:v for k,v in result.items() if k!='paired_document_bootstrap'}
                    else:
                        pair = paired_bootstrap([r for r in left if str(r['length_variant'])==length],
                                                [r for r in right if str(r['length_variant'])==length],metric,draws,seed)
                    comparisons.append(dict(left=a.get('campaign_id',a['name']), right=b.get('campaign_id',b['name']),
                        left_name=a['name'],right_name=b['name'],left_root=a.get('root'),right_root=b.get('root'),cross_root=cross_root,split=x["split"],
                        checkpoint_label=x["checkpoint_label"], left_step=x["checkpoint_step"], right_step=y["checkpoint_step"],
                        length_variant=length, paired=pair, schedule_parity=parity,
                        left_checkpoint_evidence=left_checkpoint,right_checkpoint_evidence=right_checkpoint,
                        both_verified_complete=cohort_matches and left_checkpoint['verified'] and right_checkpoint['verified'] and (same_models or not natural_pair),
                        both_training_verified_complete=a["training"]["verified_complete"] and b["training"]["verified_complete"],
                        same_seed=ai["config"].get("seed")==bi["config"].get("seed"),
                        same_training_manifest=a["manifest_sha256"]==b["manifest_sha256"],
                        same_validation_signature=a.get("validation_signature")==b.get("validation_signature"),
                        training_config_equal=ai["config"].get("training")==bi["config"].get("training"),
                        same_initial_checkpoint=ai.get('initial_sha256')==bi.get('initial_sha256'),
                        same_frozen_model_pair=same_models,
                        recipe_differences=recipe_differences(a,b),architecture_only_comparison=False,
                        interpretation="Validation is for selection; incomplete natural cohorts receive no paired CI; best may select different updates. Training manifests and recipes may differ. No architecture-only causal claim.",**extra))
    return comparisons


def natural_control_summary(folder, root, project, stop_ids):
    """Independently rescore the shared natural A/B/no-context panel schema."""
    identity = read_json(folder/"identity.json", {})
    errors, warnings = [], []
    if not identity:
        return dict(name=folder.name, errors=["Missing control-panel identity"], verified_complete=False, _methods={})
    manifest = root/"data/natural.jsonl"
    rows, row_warnings = read_jsonl(manifest)
    warnings.extend(row_warnings)
    expected = {r["example_id"]:r for r in rows if r["split"]=="validation" and r.get("answerable", True)}
    errors.extend(natural_cohort_errors([r for r in rows if r['split']=='validation' and r.get('answerable',True)]))
    if not expected or len(expected)!=sum(r["split"]=="validation" and r.get("answerable", True) for r in rows):
        errors.append("Natural validation manifest is empty or has duplicate question IDs")
    if sha(manifest)!=identity.get("manifest_sha256"):
        errors.append("Control manifest differs from frozen panel identity")
    if set(identity.get("selected_examples", []))!=set(expected) or len(identity.get("selected_examples", []))!=len(expected):
        errors.append("Control identity selection is not exact eligible natural validation coverage")
    identity_hash = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    for relative, expected_sha in identity.get("code", {}).items():
        snapshot = folder/"code"/relative
        if not snapshot.exists() or sha(snapshot)!=expected_sha:
            errors.append(f"Control frozen source snapshot missing/changed: {relative}")
    methods = defaultdict(list)
    seen = set()
    max_tokens = identity.get("max_new_tokens", 64)
    for path in sorted((folder/"records").glob("*.json")):
        record = read_json(path)
        key = record.get("example_id")
        if record.get("identity_sha256")!=identity_hash:
            errors.append(f"Control record identity differs: {path.name}")
        if key not in expected or key in seen:
            errors.append(f"Unexpected/duplicate control question: {key}")
            continue
        seen.add(key)
        reference = expected[key]
        if record.get("document_id")!=reference["document_id"]:
            errors.append(f"Control document differs: {key}")
        conditions = record.get("conditions", [])
        labels = [c.get("method") for c in conditions]
        if len(labels)!=3 or set(labels)!={"native_A", "native_B", "no_context_B"}:
            errors.append(f"Control question lacks exact three unique methods: {key}")
        for c in conditions:
            label = c.get("method")
            if label not in {"native_A", "native_B", "no_context_B"}:
                continue
            measured = score(c.get("prediction", ""), reference["answers"])
            if c.get("answers")!=reference["answers"]:
                errors.append(f"Control answer reference differs: {key}/{label}")
            for field in ("em", "f1"):
                if not math.isclose(measured[field], c.get(field, float("inf")), abs_tol=1e-10):
                    errors.append(f"Control {field} disagrees with raw prediction: {key}/{label}")
            tokens = c.get("token_ids", [])
            termination = termination_metrics(tokens, max_tokens, stop_ids)
            if not tokens or len(tokens)>max_tokens or any(t in stop_ids for t in tokens[:-1]) or termination["short_without_valid_stop"]:
                errors.append(f"Invalid control generation token sequence: {key}/{label}")
            for field in ("valid_termination", "gold_eos_151645", "cap_stop"):
                if c.get(field)!=bool(termination[field]):
                    errors.append(f"Control stop/cap indicator differs from tokens: {key}/{label}/{field}")
            if label=="no_context_B":
                if c.get("prefix_token_count")!=0 or c.get("cache_is_none") is not True or not c.get("question_only_suffix_ids"):
                    errors.append(f"No-context prompt/cache structural contract failed: {key}")
            elif c.get("prefix_token_count")!=len(reference["prefix_ids"]) or c.get("cache_is_none") is not False:
                errors.append(f"Native control document access contract failed: {key}/{label}")
            methods[label].append(dict(example_id=key, document_id=reference["document_id"],length_variant="natural",
                **measured, **termination, terminated_with_eos=termination["gold_eos_151645"],
                recorded_terminated_with_eos=None))
    summary = read_json(folder/"summary.json", {})
    frozen = read_json(folder/"frozen-verification.json", {})
    expected_hashes = identity.get("expected_model_parameter_hashes", {})
    models_verified = bool(expected_hashes) and all(frozen.get(k)==expected_hashes for k in ("before", "after")) and frozen.get("models_unchanged") is True
    quality = {}
    metrics = ("em", "f1", "gold_eos_151645", "valid_termination", "alternate_stop_151643", "cap_stop")
    for method, measured in methods.items():
        quality[method] = dict(questions=len(measured),documents=len({r["document_id"] for r in measured}),
            question_weighted={m:statistics.mean(r[m] for r in measured) for m in metrics},
            document_weighted={m:document_mean(measured,m) for m in ("em", "f1")})
        saved = summary.get("quality", {}).get(method, {})
        for weighting in ("question_weighted", "document_weighted"):
            for metric, value in saved.get(weighting, {}).items():
                actual = quality[method][weighting].get(metric)
                if actual is not None and not math.isclose(actual,value,abs_tol=1e-10):
                    errors.append(f"Control summary {method}/{weighting}/{metric} differs from predictions")
    complete_coverage = set(expected)==seen and all(len(methods.get(m, []))==len(expected) for m in ("native_A", "native_B", "no_context_B"))
    if summary.get("status")=="complete" and (summary.get("questions")!=len(seen) or summary.get("conditions")!=sum(map(len,methods.values()))):
        errors.append("Terminal control summary count differs from actual question/condition records")
    events, event_warnings = read_jsonl(folder/"events.jsonl")
    warnings.extend(event_warnings)
    completed = any(e.get("stage")=="complete" and e.get("questions")==len(expected) and e.get("conditions")==3*len(expected) for e in events)
    verified = complete_coverage and not errors and summary.get("status")=="complete" and summary.get("identity_sha256")==identity_hash and models_verified and completed
    return dict(name=folder.name, expected_questions=len(expected),expected_documents=len({r["document_id"] for r in expected.values()}),
        saved_questions=len(seen),missing_questions=len(set(expected)-seen),manifest_sha256=identity.get("manifest_sha256"),
        verified_complete=verified,models_verified=models_verified,errors=errors,warnings=warnings,quality=quality,
        model_parameter_hashes=expected_hashes,validation_signature=validation_signature(rows),
        identity_sha256=sha(folder/'identity.json'),canonical_identity_sha256=identity_hash,manifest=str(manifest),
        source_hashes={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*.json')) if p.is_file()},
        event_log_sha256=sha(folder/'events.jsonl') if (folder/'events.jsonl').exists() else None,
        _methods=dict(methods),_expected=expected)


def exact_natural_comparison(baseline, candidate, expected, draws, seed, blocked=()):
    """Require the full same question set; never bootstrap a selected intersection."""
    a, b = {r["example_id"]:r for r in baseline}, {r["example_id"]:r for r in candidate}
    expected_ids = set(expected)
    errors = list(blocked)
    errors.extend(natural_cohort_errors(expected))
    if len(a)!=len(baseline) or len(b)!=len(candidate):
        errors.append("Duplicate baseline/candidate questions")
    if set(a)!=set(expected_ids) or set(b)!=set(expected_ids):
        errors.append("Baseline/candidate do not cover the exact same eligible validation question set")
    if any(a[k]["document_id"]!=b[k]["document_id"] for k in a.keys()&b.keys()):
        errors.append("Paired question changed its document identity")
    if any(rows[k]['document_id'] != expected[k]['document_id'] for rows in (a,b) for k in rows.keys()&expected_ids):
        errors.append('Paired question document differs from validation manifest')
    coverage = dict(expected_questions=len(expected_ids),baseline_questions=len(a),candidate_questions=len(b),
                    expected_documents=len({r['document_id'] for r in expected.values()}),
                    baseline_documents=len({r['document_id'] for r in baseline}),candidate_documents=len({r['document_id'] for r in candidate}),
                    baseline_missing=len(expected_ids-a.keys()),candidate_missing=len(expected_ids-b.keys()),
                    baseline_extra=len(a.keys()-expected_ids),candidate_extra=len(b.keys()-expected_ids))
    if errors:
        return dict(comparison_ready=False,coverage=coverage,errors=errors,question_weighted=None,document_weighted=None,paired_document_bootstrap=None)
    question = dict(baseline=statistics.mean(r["f1"] for r in baseline),candidate=statistics.mean(r["f1"] for r in candidate))
    document = dict(baseline=document_mean(baseline,"f1"),candidate=document_mean(candidate,"f1"))
    question["delta"] = question["candidate"]-question["baseline"]
    document["delta"] = document["candidate"]-document["baseline"]
    return dict(comparison_ready=True,coverage=coverage,errors=[],direction="candidate_minus_baseline",
                question_weighted=question,document_weighted=document,
                paired_document_bootstrap=paired_bootstrap(baseline,candidate,"f1",draws,seed))


def natural_baseline_comparisons(campaigns, panels, draws, seed):
    comparisons = []
    for campaign in campaigns:
        if not campaign.get("arm", "").endswith("natural"):
            continue
        evaluations = [e for e in campaign.get("evaluations", []) if e["stage"]=="evaluate" and e["split"]=="validation"]
        for evaluation in evaluations:
            candidate = evaluation["_methods"].get("adapter", [])
            checkpoint = checkpoint_evidence(campaign,evaluation)
            for panel in panels:
                same_cohort = panel.get('validation_signature')==campaign.get('validation_signature')
                model_hashes = panel.get("model_parameter_hashes", {})
                expected_models = [model_hashes.get("source"),model_hashes.get("target")]
                pair_verified = campaign.get("environment", {}).get("frozen_model_hashes")==expected_models and None not in expected_models
                for method in ("no_context_B", "native_A", "native_B"):
                    blocked = [] if same_cohort else ['Shared control and campaign validation signatures differ']
                    if panel.get('errors') or campaign['errors'] or evaluation['errors'] or not pair_verified:
                        blocked.append('Control/campaign integrity or frozen model-pair mismatch prevents paired inference')
                    if not checkpoint['verified']:
                        blocked.append('Initial/fitted checkpoint execution evidence is not verified')
                    result = exact_natural_comparison(panel.get('_methods', {}).get(method, []),candidate,campaign.get('_validation_expected', {}),draws,seed,blocked)
                    comparisons.append(dict(campaign=campaign.get('campaign_id',campaign['name']),campaign_name=campaign['name'],
                        campaign_root=campaign.get('root'),checkpoint_label=evaluation["checkpoint_label"],
                        checkpoint_step=evaluation["checkpoint_step"],baseline=method,baseline_panel=panel.get('panel_id',panel['name']),
                        baseline_panel_name=panel['name'],baseline_panel_root=panel.get('root'),
                        baseline_source_hashes=panel.get('source_hashes',{}),baseline_identity_sha256=panel.get('identity_sha256'),
                        same_validation_signature=same_cohort,campaign_validation_signature=campaign.get('validation_signature'),
                        baseline_validation_signature=panel.get('validation_signature'),
                        checkpoint_evidence=checkpoint,
                        model_pair_matches=pair_verified,
                        evidence_verified=same_cohort and panel.get('verified_complete',False) and checkpoint['verified'] and pair_verified,**result))
            initial = next((e for e in evaluations if e["checkpoint_label"]=="initial"),None)
            if initial is not None and evaluation["checkpoint_label"]!="initial":
                # Manifest expected coverage includes missing predictions, not
                # merely those present in the initial prediction directory.
                expected = campaign.get('_validation_expected', {})
                blocked = ['Campaign/initial evaluation integrity errors prevent paired inference'] if campaign['errors'] or initial['errors'] or evaluation['errors'] else []
                initial_checkpoint = checkpoint_evidence(campaign,initial)
                if not checkpoint['verified'] or not initial_checkpoint['verified']:
                    blocked.append('Initial/fitted checkpoint execution evidence is not verified')
                result = exact_natural_comparison(initial['_methods'].get('adapter', []),candidate,expected,draws,seed,blocked)
                comparisons.append(dict(campaign=campaign.get('campaign_id',campaign['name']),campaign_name=campaign['name'],
                    campaign_root=campaign.get('root'),checkpoint_label=evaluation["checkpoint_label"],
                    checkpoint_step=evaluation["checkpoint_step"],baseline="initial_mapping",baseline_step=initial["checkpoint_step"],
                    checkpoint_evidence=checkpoint,baseline_checkpoint_evidence=initial_checkpoint,
                    evidence_verified=initial_checkpoint['verified'] and checkpoint['verified'],**result))
    return comparisons


def public(value):
    if isinstance(value, dict):
        return {k:public(v) for k,v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [public(v) for v in value]
    return value


def analyze(root, project=PROJECT, draws=2000, seed=620028, additional_roots=(), control_root=None):
    project = Path(project).resolve()
    roots = [resolve(path,project).resolve() for path in [root,*additional_roots]]
    if len(set(roots)) != len(roots):
        raise ValueError('Duplicate campaign roots after path resolution; do not duplicate evidence')
    root = roots[0]
    control_roots = [resolve(control_root,project).resolve()] if control_root is not None else roots
    historical = project/"results/comparisons/20261104-initial-baselines-calibration6144/evaluation-examples.jsonl"
    campaigns = []
    stop_policy = generation_stop_policy(project)
    for source_root in roots:
        for path in sorted((source_root/'campaigns').glob('*')):
            if not path.is_dir():
                continue
            try:
                campaign = campaign_summary(path,project,historical,stop_policy['valid_generation_stop_ids'])
            except (ValueError, KeyError, TypeError, OSError) as exc:
                campaign = dict(name=path.name,errors=[f'Analysis could not verify campaign: {type(exc).__name__}: {exc}'],
                                evaluations=[],_identity={},_training={})
            campaign.update(root=str(source_root),path=str(path),campaign_id=qualified_id(source_root,path.name))
            campaign['recipe'] = campaign_recipe(campaign)
            campaigns.append(campaign)
    comparisons = compare_campaigns(campaigns, draws, seed)
    panels = []
    for source_root in control_roots:
        for path in sorted((source_root/'control-panels').glob('natural-validation-*')):
            if not path.is_dir():
                continue
            try:
                panel = natural_control_summary(path,source_root,project,stop_policy['valid_generation_stop_ids'])
            except (ValueError, KeyError, TypeError, OSError) as exc:
                panel = dict(name=path.name,errors=[f'Could not verify control panel: {type(exc).__name__}: {exc}'],
                             verified_complete=False,_methods={})
            panel.update(root=str(source_root),path=str(path),panel_id=qualified_id(source_root,path.name))
            panels.append(panel)
    natural_comparisons = natural_baseline_comparisons(campaigns,panels,draws,seed)
    return public(dict(schema=4, generated_utc=datetime.now(timezone.utc).isoformat(), generation_stop_policy=stop_policy,
        scope="CPU-only saved-JSON analysis; no model inference or live-process liveness claim",
        root=str(root), roots=[dict(path=str(p),exists=p.is_dir(),campaigns=sum(c['root']==str(p) for c in campaigns)) for p in roots],
        control_roots=[dict(path=str(p),exists=p.is_dir()) for p in control_roots],
        campaign_count=len(campaigns), campaigns=campaigns, comparisons=comparisons,
        natural_control_panels=panels,natural_baseline_comparisons=natural_comparisons,
        metric_definition="Project normalized exact match and word-overlap F1; F1 is not semantic answer accuracy",
        bootstrap="Paired equal-weight document mean; right minus left; natural CIs require exact34-question/8-document coverage and identical full validation signatures; length groups and checkpoint labels kept separate",
        safeguards="No final-test text read; historical98 only when explicitly present as campaign evaluation; no PT files loaded"))


def make_figures(root, output, report=None):
    """Optional standard scientific plots; never installs a plotting package."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return dict(status="unavailable", reason="matplotlib is not installed; no dependencies were installed", files=[])
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = analyze(root) if report is None else report
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = plt.get_cmap("tab10")
    plotted = False
    active = [c for c in report["campaigns"] if not c.get("training", {}).get("smoke") and "training" in c]
    for index, campaign in enumerate(active):
        folder = Path(campaign.get('path',root/'campaigns'/campaign['name']))
        label = campaign.get('campaign_id',campaign['name'])
        history, _ = read_jsonl(folder/"training.jsonl")
        lengths = sorted({str(r["length_variant"]) for r in history})
        for j, length in enumerate(lengths):
            records = [r for r in history if str(r["length_variant"])==length]
            for ax, metric in zip(axes[:2], ("ce", "first_ce")):
                ax.plot([r["step"] for r in records], [r[metric] for r in records],
                        color=colors(index%10), linestyle=("-", "--", ":")[j%3],
                        linewidth=1, alpha=.8, label=f"{label} / {length}")
                plotted = True
        validation = defaultdict(list)
        for path in sorted((folder/"validation").glob("step-*.json")):
            value = read_json(path)
            step = int(path.stem.split("-")[-1])
            for length in sorted({str(r["length_variant"]) for r in value.get("records", [])}):
                subset = [r for r in value["records"] if str(r["length_variant"])==length]
                validation[length].append((step, document_mean(subset, "ce")))
        for j, (length, values) in enumerate(sorted(validation.items())):
            axes[2].plot([v[0] for v in values], [v[1] for v in values], marker="o",
                         color=colors(index%10), linestyle=("-", "--", ":")[j%3],
                         label=f"{label} / {length}")
    for ax, title in zip(axes, ("Training answer+EOS CE", "Training first-answer-token CE", "Held-validation document CE")):
        ax.set(title=title, xlabel="Completed adapter update", ylabel="Cross entropy (nats)")
        ax.set_yscale("symlog", linthresh=1e-5)
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=6)
    fig.suptitle("Training diagnostics and held-validation CE; these are not generation accuracy")
    fig.tight_layout()
    files = []
    if plotted:
        for extension in ("png", "svg"):
            path = output/f"training-diagnostics.{extension}"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            files.append(str(path))
    plt.close(fig)
    # Each panel has exactly one split/checkpoint-label/length, with saved
    # checkpoint update numbers written in every bar label.
    quality = defaultdict(list)
    for campaign in active:
        for evaluation in campaign.get("evaluations", []):
            if evaluation["stage"] != "evaluate":
                continue
            for length, metrics in evaluation.get("quality", {}).get("adapter", {}).items():
                metric = "f1" if length == "natural" else "em"
                quality[(evaluation["split"], evaluation["checkpoint_label"], length, metric)].append(
                    (campaign.get('campaign_id',campaign['name']), evaluation["checkpoint_step"], metrics["document_weighted"][metric], evaluation["verified_complete"]))
    if quality:
        fig, axes = plt.subplots(len(quality), 1, figsize=(10, max(3, 2.8*len(quality))), squeeze=False)
        for ax, (key, values) in zip(axes[:, 0], sorted(quality.items())):
            labels = [f"{name}\nstep {step}" + (" / partial" if not complete else "") for name, step, _, complete in values]
            ax.bar(labels, [100*v[2] for v in values], color=["#4477aa" if v[3] else "#bbbbbb" for v in values])
            ax.set(title=f"{key[0]} / {key[1]} / {key[2]} — document-weighted {key[3].upper()}", ylabel="Percent", ylim=(0, 100))
            ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        for extension in ("png", "svg"):
            path = output/f"generation-quality.{extension}"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            files.append(str(path))
        plt.close(fig)
    return dict(status="complete" if files else "no_data", files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results/autoresearch/20261128-qa-interface")
    parser.add_argument('--additional-root',action='append',default=[],help='Additional campaign root; repeat for multiple roots. Cross-root inference is natural validation only.')
    parser.add_argument('--control-root',help='Explicit shared natural control-panel root; defaults to scanning control panels in all specified campaign roots')
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=620028)
    parser.add_argument("--figures", help="Optional figure directory; requires already installed matplotlib")
    args = parser.parse_args()
    result = analyze(args.root,project=PROJECT,draws=args.draws,seed=args.seed,additional_roots=args.additional_root,control_root=args.control_root)
    if args.figures:
        result["figures"] = make_figures(resolve(args.root, PROJECT), resolve(args.figures, PROJECT), result)
    target = resolve(args.output, PROJECT)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    temporary.replace(target)
    print(json.dumps(dict(output=str(target), campaigns=result["campaign_count"], comparisons=len(result["comparisons"]),
                          campaigns_with_errors=sum(bool(r["errors"]) for r in result["campaigns"]))))


if __name__ == "__main__":
    main()
