#!/usr/bin/env python3
"""Stdlib-only, model-judged binary QA scoring and checkpoint selection.

No language model is called here. Source-only requirements must be frozen and
independently accepted before any generation. Two independent reviewers receive
the same anonymous packet; their JSON judgments are validated and sealed before
the private crosswalk is joined. See the companion report for the JSON schemas.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MAX_JSON_BYTES = 32 * 1024 * 1024
METRIC = "MODEL-JUDGED joint complete-and-source-supported binary QA; equal-document mean"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha256_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def path_in_root(value, root):
    root = Path(root).resolve()
    path = Path(value)
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    require(path == root or root in path.parents, f"path escapes project root: {value}")
    return path


def load_json(path):
    path = Path(path)
    require(path.stat().st_size <= MAX_JSON_BYTES, f"JSON exceeds 32 MiB: {path}")
    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(path.read_text(), object_pairs_hook=no_duplicates,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"nonfinite JSON: {value}")))


def write_json(path, value):
    """Create immutable output, permitting only an identical idempotent repeat."""
    path = Path(path)
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    require(len(raw) <= MAX_JSON_BYTES, "output JSON exceeds 32 MiB")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == raw, f"refusing to replace frozen output: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(raw)
    return path


def sealed(payload):
    return {"schema_version": 1, "payload_sha256": digest(payload), "payload": payload}


def read_sealed(path):
    envelope = load_json(path)
    require(set(envelope) == {"schema_version", "payload_sha256", "payload"}, "invalid seal fields")
    require(envelope["schema_version"] == 1 and digest(envelope["payload"]) == envelope["payload_sha256"], "changed or invalid seal")
    return envelope["payload"]


def file_ref(path, root):
    path = path_in_root(path, root)
    return {"path": str(path.relative_to(Path(root).resolve())), "sha256": sha256_file(path)}


def check_ref(ref, root):
    require(isinstance(ref, dict) and set(ref) == {"path", "sha256"}, "invalid file reference")
    path = path_in_root(ref["path"], root)
    require(path.is_file() and sha256_file(path) == ref["sha256"], f"changed or missing artifact: {ref['path']}")
    return path


def unique_ids(values, label):
    require(isinstance(values, list) and values and all(isinstance(x, str) and x for x in values), f"{label} must be nonempty string IDs")
    require(len(values) == len(set(values)), f"duplicate {label}")
    return set(values)


def unique_records(records, key, label):
    require(isinstance(records, list), f"{label} must be a list")
    result = {}
    for record in records:
        require(isinstance(record, dict) and key in record, f"invalid {label} record")
        identity = record[key]
        require(isinstance(identity, str) and identity and identity not in result, f"duplicate/invalid {label} ID: {identity}")
        result[identity] = record
    return result


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.tzinfo is not None, "timestamp needs explicit timezone")
    return parsed


def checkpoint_key(trial_id, step):
    return f"{trial_id}@{step}"


def validate_inputs(registration_path, source_path, requirements_path, root=ROOT):
    registration = load_json(path_in_root(registration_path, root))
    source = load_json(path_in_root(source_path, root))
    rubric = load_json(path_in_root(requirements_path, root))
    require(all(x.get("schema_version") == 1 for x in [registration, source, rubric]), "unsupported schema_version")
    dev = unique_ids(registration["development_case_ids"], "development_case_ids")
    protected = set(registration["protected_case_ids"])
    require(not dev & protected, "protected test overlap in development IDs")
    eligible = unique_ids(registration.get("eligible_case_ids", registration["development_case_ids"]), "eligible_case_ids")
    require(eligible <= dev and not eligible & protected, "eligible IDs outside development or overlap protected test")
    steps = registration["steps"]
    require(isinstance(steps, list) and steps and all(type(s) is int and s >= 0 for s in steps) and
            steps == sorted(set(steps)) and steps[0] == 0, "registered step grid must be sorted unique nonnegative integers including zero")
    methods = unique_ids(registration["methods"], "methods")
    require(registration["max_new_tokens"] == 64, "generation cap must be 64")
    require(isinstance(registration["prompt_sha256"], str) and len(registration["prompt_sha256"]) == 64, "invalid prompt hash")
    expected = {}
    for item in registration["eligible_checkpoints"]:
        require(item["method"] in methods and type(item["step"]) is int and item["step"] in steps, "unregistered method or step outside grid")
        require(type(item["selectable"]) is bool, "selectable must be boolean")
        require(not item["selectable"] or item["method"] not in {"native_A", "native_B"}, "native controls cannot be selectable")
        key = checkpoint_key(item["trial_id"], item["step"])
        require(key not in expected, "duplicate registered checkpoint")
        expected[key] = item
    require(expected and any(x["selectable"] for x in expected.values()), "no selectable registered checkpoints")
    baseline = registration["baseline_checkpoint"]
    baseline_key = checkpoint_key(baseline["trial_id"], baseline["step"])
    require(baseline_key in expected, "baseline checkpoint is unregistered")
    require(source["split"] == "dev", "only development source packs may be selected")
    cases = unique_records(source["cases"], "case_id", "source case")
    require(set(cases) == dev, "source pack must exactly cover registered development IDs")
    for case in cases.values():
        require(set(case) == {"case_id", "document_id", "source", "question"}, "source cases must contain source/question only, no reference answers")
        require(all(isinstance(case[x], str) and case[x] for x in case), "empty/nonstring source case field")
        require(case["document_id"] not in set(registration.get("protected_document_ids", [])), "protected test document in source pack")
    require(rubric["source_sha256"] == sha256_file(path_in_root(source_path, root)), "requirements source hash mismatch")
    require(rubric["frozen_before_candidates"] is True and rubric["audit"]["accepted"] is True and rubric["audit"]["reviewer_id"], "requirements not independently audited and frozen before candidates")
    timestamp(rubric["frozen_at"])
    requirements = unique_records(rubric["cases"], "case_id", "requirements case")
    require(set(requirements) == eligible, "requirements must exactly cover frozen eligible cases")
    for case_id, row in requirements.items():
        require(set(row) == {"case_id", "requirements"}, "requirements cases must contain only fixed source-derived requirements")
        reqs = unique_records(row["requirements"], "requirement_id", "requirement")
        require(reqs, f"no asked-fact requirements: {case_id}")
        for req in reqs.values():
            require(set(req) == {"requirement_id", "text", "evidence_quotes"}, "invalid source-only requirement fields")
            require(isinstance(req["text"], str) and req["text"].strip(), "empty asked-fact requirement")
            quotes = req["evidence_quotes"]
            require(isinstance(quotes, list) and quotes and all(isinstance(q, str) and q and q in cases[case_id]["source"] for q in quotes), "requirement evidence quote is not a literal source substring")
    return registration, cases, requirements, rubric, expected, eligible


def build_candidate_pack(registration_path, source_path, requirements_path, generation_paths, out_dir, root=ROOT):
    root = Path(root).resolve()
    registration, cases, requirements, rubric, expected, eligible = validate_inputs(registration_path, source_path, requirements_path, root)
    inputs = [file_ref(p, root) for p in [registration_path, source_path, requirements_path]]
    source_hash, requirements_hash = inputs[1]["sha256"], inputs[2]["sha256"]
    candidates, crosswalk, generations, seen_checkpoints = {}, [], [], set()
    for manifest_path in generation_paths:
        manifest_path = path_in_root(manifest_path, root)
        manifest = load_json(manifest_path)
        require(manifest.get("schema_version") == 1, "unsupported generation schema")
        key = checkpoint_key(manifest["trial_id"], manifest["step"])
        require(key in expected and expected[key]["method"] == manifest["method"], "unregistered method/checkpoint or step outside grid")
        require(key not in seen_checkpoints, "duplicate generation checkpoint")
        seen_checkpoints.add(key)
        require(manifest["prompt_sha256"] == registration["prompt_sha256"] and manifest["max_new_tokens"] == 64, "prompt or generation cap differs")
        require(manifest["source_sha256"] == source_hash, "generation source identity differs")
        require(timestamp(manifest["generated_at"]) >= timestamp(rubric["frozen_at"]), "candidate generated before requirements freeze")
        for field in ["checkpoint", "generation_code", "input_identity", "output"]:
            check_ref(manifest[field], root)
        ce = manifest.get("ce_diagnostic")
        require(ce is None or (type(ce) in [float, int] and math.isfinite(ce)), "CE diagnostic must be finite or null")
        records = unique_records(manifest["records"], "case_id", "generation case")
        require(set(records) == eligible and not set(records) & set(registration["protected_case_ids"]), "generation must exactly cover frozen eligible development cases; protected test IDs forbidden")
        raw = load_json(check_ref(manifest["output"], root))
        require(raw["records"] == manifest["records"], "manifest records differ from raw generation output")
        for case_id, row in records.items():
            require(set(row) == {"case_id", "answer", "token_ids"}, "invalid raw generation record fields")
            require(isinstance(row["answer"], str), "answer must be an exact string")
            require(isinstance(row["token_ids"], list) and len(row["token_ids"]) <= 64 and all(type(t) is int and t >= 0 for t in row["token_ids"]), "invalid raw token IDs")
            candidate = {"case_id": case_id, "source_sha256": digest(cases[case_id]),
                         "requirements_sha256": digest(requirements[case_id]), "answer": row["answer"]}
            candidate_hash = digest(candidate)
            candidate_id = "c_" + candidate_hash
            candidate.update(candidate_id=candidate_id, candidate_sha256=candidate_hash)
            require(candidate_id not in candidates or candidates[candidate_id] == candidate, "candidate ID collision")
            candidates[candidate_id] = candidate
            crosswalk.append({"checkpoint_key": key, "case_id": case_id, "candidate_id": candidate_id})
        generations.append({"checkpoint_key": key, "manifest": file_ref(manifest_path, root), "provenance": manifest})
    require(generations, "no generation manifests")
    packet = {"metric": METRIC, "human_reviewed": False,
              "protocol": "Judge only minimal facts explicitly asked. All asked facts must be complete and every answer claim source-supported. Do not demand unasked context. Unassessable answers score zero without an automatic hallucination label.",
              "source_sha256": source_hash, "requirements_sha256": requirements_hash,
              "source_cases": [cases[k] for k in sorted(eligible)],
              "requirements": [requirements[k] for k in sorted(eligible)],
              "candidates": [candidates[k] for k in sorted(candidates)]}
    out_dir = path_in_root(out_dir, root)
    packet_path = write_json(out_dir / "packet.json", sealed(packet))
    join = {"registration": inputs[0], "source": inputs[1], "requirements": inputs[2],
            "packet": file_ref(packet_path, root), "generations": generations,
            "crosswalk": sorted(crosswalk, key=lambda x: (x["checkpoint_key"], x["case_id"])),
            "complete_registered_batch": seen_checkpoints == set(expected)}
    join_path = write_json(out_dir / "join.json", sealed(join))
    return {"packet": file_ref(packet_path, root), "join": file_ref(join_path, root),
            "unique_candidates": len(candidates), "generation_rows": len(crosswalk),
            "complete_registered_batch": join["complete_registered_batch"]}


def validate_gradebook(gradebook, packet, packet_ref):
    header = {"schema_version", "reviewer_id", "packet_sha256", "source_sha256", "requirements_sha256", "records"}
    require(set(gradebook) == header and gradebook["schema_version"] == 1, "invalid gradebook header fields")
    require(isinstance(gradebook["reviewer_id"], str) and gradebook["reviewer_id"].strip(), "missing independent reviewer ID")
    require(gradebook["packet_sha256"] == packet_ref["sha256"] and
            gradebook["source_sha256"] == packet["source_sha256"] and
            gradebook["requirements_sha256"] == packet["requirements_sha256"], "wrong grade packet/source/requirements hash")
    records = unique_records(gradebook["records"], "candidate_id", "grade candidate")
    candidates = {row["candidate_id"]: row for row in packet["candidates"]}
    sources = {row["case_id"]: row for row in packet["source_cases"]}
    requirements = {row["case_id"]: row for row in packet["requirements"]}
    require(set(records) == set(candidates), "gradebook must cover every candidate exactly once; missing/extra candidate IDs")
    fields = {"candidate_id", "case_id", "source_sha256", "requirements_sha256", "candidate_sha256",
              "assessable", "complete", "supported", "missing_requirement_ids", "wrong_or_unsupported_claims", "evidence_quotes", "uncertainty_reason"}
    for candidate_id, row in records.items():
        require(set(row) == fields, "invalid graded record fields")
        candidate = candidates[candidate_id]
        require(all(row[k] == candidate[k] for k in ["case_id", "source_sha256", "requirements_sha256", "candidate_sha256"]), "grade candidate/source/requirements identity mismatch")
        require(all(type(row[k]) is bool for k in ["assessable", "complete", "supported"]), "grade flags must be booleans")
        missing, wrong, quotes = row["missing_requirement_ids"], row["wrong_or_unsupported_claims"], row["evidence_quotes"]
        req_ids = {r["requirement_id"] for r in requirements[row["case_id"]]["requirements"]}
        require(isinstance(missing, list) and len(missing) == len(set(missing)) and set(missing) <= req_ids, "invalid missing requirement IDs")
        require(isinstance(wrong, list) and all(isinstance(x, str) and x.strip() for x in wrong), "invalid unsupported-claim list")
        require(isinstance(quotes, list) and all(isinstance(q, str) and q and q in sources[row["case_id"]]["source"] for q in quotes), "grade evidence quote is not a literal source substring")
        reason = row["uncertainty_reason"]
        require(isinstance(reason, str), "uncertainty_reason must be a string")
        if row["assessable"]:
            require(not reason and row["complete"] == (not missing) and row["supported"] == (not wrong), "inconsistent grade flags, missing facts or unsupported claims")
            require(not (row["complete"] and row["supported"]) or quotes, "accepted answer needs literal source evidence")
        else:
            require(not row["complete"] and not row["supported"] and reason.strip(), "unassessable grade must be zero with an uncertainty reason")
    return records


def seal_gradebook(packet_path, gradebook_path, out_path, root=ROOT):
    packet_path, gradebook_path = path_in_root(packet_path, root), path_in_root(gradebook_path, root)
    packet = read_sealed(packet_path)
    gradebook = load_json(gradebook_path)
    validate_gradebook(gradebook, packet, file_ref(packet_path, root))
    return file_ref(write_json(path_in_root(out_path, root), sealed({"packet": file_ref(packet_path, root),
                    "raw_gradebook": file_ref(gradebook_path, root), "gradebook": gradebook})), root)


def reusable_gradebook(old_sealed_grade_path, new_packet_path, out_path, root=ROOT):
    """Rebind an exact sealed judgment subset to a new blind packet, no identities."""
    old = read_sealed(path_in_root(old_sealed_grade_path, root))
    old_packet = read_sealed(check_ref(old["packet"], root))
    check_ref(old["raw_gradebook"], root)
    old_records = validate_gradebook(old["gradebook"], old_packet, old["packet"])
    new_path = path_in_root(new_packet_path, root)
    new_packet = read_sealed(new_path)
    require(new_packet["source_sha256"] == old_packet["source_sha256"] and new_packet["requirements_sha256"] == old_packet["requirements_sha256"], "cannot reuse judgments with changed source or requirements")
    new_candidates = {r["candidate_id"]: r for r in new_packet["candidates"]}
    old_candidates = {r["candidate_id"]: r for r in old_packet["candidates"]}
    reused = [copy.deepcopy(old_records[k]) for k in sorted(new_candidates) if k in old_candidates and old_candidates[k] == new_candidates[k]]
    require(reused, "no exact sealed judgments can be reused")
    result = {"schema_version": 1, "reviewer_id": old["gradebook"]["reviewer_id"],
              "packet_sha256": sha256_file(new_path), "source_sha256": new_packet["source_sha256"],
              "requirements_sha256": new_packet["requirements_sha256"], "records": reused}
    write_json(path_in_root(out_path, root), result)
    return {"reused": len(reused), "remaining_candidate_ids": sorted(set(new_candidates) - {r["candidate_id"] for r in reused}),
            "reuse_provenance": file_ref(old_sealed_grade_path, root), "out": file_ref(out_path, root)}


def select_checkpoint(join_path, sealed_grade_paths, out_path, root=ROOT):
    require(len(sealed_grade_paths) == 2, "exactly two independent sealed gradebooks required")
    join = read_sealed(path_in_root(join_path, root))
    for field in ["registration", "source", "requirements", "packet"]:
        check_ref(join[field], root)
    registration, cases, requirements, rubric, expected, eligible = validate_inputs(join["registration"]["path"], join["source"]["path"], join["requirements"]["path"], root)
    require(join["complete_registered_batch"], "incomplete registered checkpoint batch cannot commit best")
    packet = read_sealed(check_ref(join["packet"], root))
    require(packet["source_sha256"] == join["source"]["sha256"] and
            packet["requirements_sha256"] == join["requirements"]["sha256"] and
            packet["source_cases"] == [cases[k] for k in sorted(eligible)] and
            packet["requirements"] == [requirements[k] for k in sorted(eligible)], "packet source/requirements differs from frozen files")
    # Rebuild the packet/crosswalk in memory by revalidating the manifests and all
    # original provenance. Requiring the deterministic payloads to match rejects
    # a sealed but manually edited join rather than trusting a caller-made seal.
    generation_paths = []
    for item in join["generations"]:
        path = check_ref(item["manifest"], root)
        require(load_json(path) == item["provenance"], "generation provenance changed")
        for field in ["checkpoint", "generation_code", "input_identity", "output"]:
            check_ref(item["provenance"][field], root)
        generation_paths.append(item["manifest"]["path"])
    require({x["checkpoint_key"] for x in join["generations"]} == set(expected), "missing or unregistered checkpoints")
    packet_candidates = {x["candidate_id"]: x for x in packet["candidates"]}
    expected_crosswalk = []
    for item in join["generations"]:
        manifest = item["provenance"]
        require(manifest["method"] == expected[item["checkpoint_key"]]["method"] and
                checkpoint_key(manifest["trial_id"], manifest["step"]) == item["checkpoint_key"], "generation method/checkpoint mismatch")
        require(manifest["source_sha256"] == join["source"]["sha256"] and manifest["max_new_tokens"] == 64 and manifest["prompt_sha256"] == registration["prompt_sha256"], "changed generation protocol")
        require({r["case_id"] for r in manifest["records"]} == eligible and len(manifest["records"]) == len(eligible), "incomplete or duplicate generation coverage")
        for row in manifest["records"]:
            candidate = {"case_id": row["case_id"], "source_sha256": digest(cases[row["case_id"]]), "requirements_sha256": digest(requirements[row["case_id"]]), "answer": row["answer"]}
            candidate_hash = digest(candidate)
            candidate_id = "c_" + candidate_hash
            candidate.update(candidate_id=candidate_id, candidate_sha256=candidate_hash)
            require(packet_candidates.get(candidate_id) == candidate, "packet candidate differs from generation/source/requirements")
            expected_crosswalk.append({"checkpoint_key": item["checkpoint_key"], "case_id": row["case_id"], "candidate_id": candidate_id})
    require(join["crosswalk"] == sorted(expected_crosswalk, key=lambda x: (x["checkpoint_key"], x["case_id"])), "crosswalk differs from original generations")
    require(set(packet_candidates) == {r["candidate_id"] for r in expected_crosswalk}, "packet has missing/extra candidates")
    gradebooks, grade_refs = [], []
    for path in sealed_grade_paths:
        path = path_in_root(path, root)
        envelope = read_sealed(path)
        require(envelope["packet"] == join["packet"], "sealed gradebook refers to wrong packet")
        check_ref(envelope["raw_gradebook"], root)
        require(load_json(check_ref(envelope["raw_gradebook"], root)) == envelope["gradebook"], "raw/sealed gradebook differs")
        validate_gradebook(envelope["gradebook"], packet, join["packet"])
        gradebooks.append(envelope["gradebook"])
        grade_refs.append(file_ref(path, root))
    require(gradebooks[0]["reviewer_id"] != gradebooks[1]["reviewer_id"], "reviewers must be independent identities")
    indexed = [{r["candidate_id"]: r for r in g["records"]} for g in gradebooks]
    scores = {}
    question_results = []
    for row in join["crosswalk"]:
        a, b = [g[row["candidate_id"]] for g in indexed]
        accepted = lambda r: r["assessable"] and r["complete"] and r["supported"]
        success = int(accepted(a) and accepted(b))
        uncertain = not (a["assessable"] and b["assessable"])
        disagreement = any(a[k] != b[k] for k in ["assessable", "complete", "supported"])
        result = dict(row, document_id=cases[row["case_id"]]["document_id"], accepted=success,
                      uncertain=uncertain, reviewer_disagreement=disagreement,
                      explicit_wrong_or_unsupported_claims=bool(a["wrong_or_unsupported_claims"] or b["wrong_or_unsupported_claims"]))
        question_results.append(result)
        docs = scores.setdefault(row["checkpoint_key"], {})
        document = docs.setdefault(result["document_id"], {"numerator": 0, "denominator": 0})
        document["numerator"] += success
        document["denominator"] += 1
    summaries, exact_scores = [], {}
    provenance = {x["checkpoint_key"]: x["provenance"] for x in join["generations"]}
    for key in sorted(scores):
        docs = scores[key]
        exact_scores[key] = sum((Fraction(v["numerator"], v["denominator"]) for v in docs.values()), Fraction()) / len(docs)
        documents = [{"document_id": d, **v, "fraction": v["numerator"] / v["denominator"]} for d, v in sorted(docs.items())]
        rows = [r for r in question_results if r["checkpoint_key"] == key]
        summaries.append({"checkpoint_key": key, **expected[key], "metric_fraction": float(exact_scores[key]),
                          "documents": documents, "question_numerator": sum(r["accepted"] for r in rows), "question_denominator": len(rows),
                          "uncertain_questions": sum(r["uncertain"] for r in rows), "reviewer_disagreement_questions": sum(r["reviewer_disagreement"] for r in rows),
                          "explicit_wrong_or_unsupported_questions": sum(r["explicit_wrong_or_unsupported_claims"] for r in rows),
                          "ce_secondary_diagnostic": provenance[key].get("ce_diagnostic")})
    baseline = registration["baseline_checkpoint"]
    baseline_key = checkpoint_key(baseline["trial_id"], baseline["step"])
    baseline_score = next(r for r in summaries if r["checkpoint_key"] == baseline_key)
    for summary in summaries:
        summary["difference_from_baseline"] = float(exact_scores[summary["checkpoint_key"]] - exact_scores[baseline_key])
        base_docs = {d["document_id"]: d["fraction"] for d in baseline_score["documents"]}
        for document in summary["documents"]:
            document["difference_from_baseline"] = document["fraction"] - base_docs[document["document_id"]]
    best = min((s for s in summaries if s["selectable"]), key=lambda s: (-exact_scores[s["checkpoint_key"]], s["step"], s["trial_id"], s["method"]))
    selected_manifest = provenance[best["checkpoint_key"]]
    output = {"schema_version": 1, "status": "selected_model_judged_pending_human_review", "metric": METRIC,
              "human_reviewed": False, "requires_human_review_for_validated_accuracy_claim": True,
              "selection_rule": "highest equal-document joint binary score; earliest step on ties, then lexical trial_id/method; CE never selects",
              "baseline_checkpoint_key": baseline_key, "selected": {"checkpoint_key": best["checkpoint_key"],
                 "trial_id": best["trial_id"], "method": best["method"], "step": best["step"],
                 "metric_fraction": best["metric_fraction"], "checkpoint": selected_manifest["checkpoint"]},
              "summaries": summaries, "questions": question_results,
              "join": file_ref(join_path, root), "gradebooks": grade_refs}
    write_json(path_in_root(out_path, root), sealed(output))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    for flag in ["registration", "source", "requirements"]:
        build.add_argument("--" + flag, required=True)
    build.add_argument("--generations", action="append", required=True)
    build.add_argument("--out", required=True)
    seal = sub.add_parser("seal-gradebook")
    seal.add_argument("--packet", required=True)
    seal.add_argument("--grades", required=True)
    seal.add_argument("--out", required=True)
    reuse = sub.add_parser("reuse")
    reuse.add_argument("--sealed-grades", required=True)
    reuse.add_argument("--packet", required=True)
    reuse.add_argument("--out", required=True)
    select = sub.add_parser("select")
    select.add_argument("--join", required=True)
    select.add_argument("--grades", action="append", required=True)
    select.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            result = build_candidate_pack(args.registration, args.source, args.requirements, args.generations, args.out, args.root)
        elif args.command == "seal-gradebook":
            result = seal_gradebook(args.packet, args.grades, args.out, args.root)
        elif args.command == "reuse":
            result = reusable_gradebook(args.sealed_grades, args.packet, args.out, args.root)
        else:
            result = select_checkpoint(args.join, args.grades, args.out, args.root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
