"""Synthetic CPU-only fixtures; no real candidate judgments or model imports."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/lazy_accuracy_selection.py"
SPEC = importlib.util.spec_from_file_location("lazy_accuracy_selection", SCRIPT)
scoring = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scoring)


def put(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return path


def fixture(root):
    cases = [
        {"case_id": "q1", "document_id": "docA", "source": "Alpha is 10. Beta is 20.", "question": "What is Alpha?"},
        {"case_id": "q2", "document_id": "docA", "source": "Alpha is 10. Beta is 20.", "question": "What is Beta?"},
        {"case_id": "q3", "document_id": "docB", "source": "Gamma is 30.", "question": "What is Gamma?"},
    ]
    source = put(root, "source.json", {"schema_version": 1, "split": "dev", "cases": cases})
    rubric = put(root, "requirements.json", {
        "schema_version": 1, "source_sha256": scoring.sha256_file(source),
        "frozen_before_candidates": True, "frozen_at": "2026-11-29T15:00:00Z",
        "audit": {"reviewer_id": "source_only_auditor", "accepted": True},
        "cases": [{"case_id": c["case_id"], "requirements": [{"requirement_id": "fact", "text": c["question"],
                  "evidence_quotes": [c["source"]]}]} for c in cases],
    })
    checkpoints = [{"trial_id": "baseline", "method": "lazy", "step": step, "selectable": True}
                   for step in [0, 360, 720]]
    checkpoints.append({"trial_id": "native_B", "method": "native_B", "step": 0, "selectable": False})
    reg = put(root, "registration.json", {
        "schema_version": 1, "development_case_ids": [c["case_id"] for c in cases],
        "protected_case_ids": ["test_q"], "protected_document_ids": ["test_doc"],
        "methods": ["lazy", "native_B"], "steps": [0, 360, 720],
        "prompt_sha256": "a" * 64, "max_new_tokens": 64,
        "eligible_checkpoints": checkpoints, "baseline_checkpoint": {"trial_id": "baseline", "step": 0},
    })
    (root / "code.txt").write_text("synthetic fixture, no model\n")
    (root / "input.txt").write_text("synthetic input\n")
    # Step 360 wins by equal-document accuracy despite worse CE; step 720
    # ties in accuracy and cannot win using its better CE.
    correctness = {0: [True, True, False], 360: [True, False, True], 720: [True, False, True]}
    manifests = []
    for checkpoint in checkpoints:
        trial, step = checkpoint["trial_id"], checkpoint["step"]
        name = f"{trial}_{step}"
        (root / f"{name}.bin").write_bytes(name.encode())
        good = [True, True, True] if trial == "native_B" else correctness[step]
        rows = [{"case_id": c["case_id"], "answer": (str((i + 1) * 10) if good[i] else "incorrect"), "token_ids": [i + 1]}
                for i, c in enumerate(cases)]
        output = put(root, f"{name}_output.json", {"records": rows})
        manifest = {"schema_version": 1, "trial_id": trial, "method": checkpoint["method"], "step": step,
                    "checkpoint": scoring.file_ref(root / f"{name}.bin", root),
                    "generation_code": scoring.file_ref(root / "code.txt", root),
                    "input_identity": scoring.file_ref(root / "input.txt", root),
                    "prompt_sha256": "a" * 64, "max_new_tokens": 64,
                    "source_sha256": scoring.sha256_file(source), "generated_at": "2026-11-29T16:00:00Z",
                    "ce_diagnostic": {0: 0.01, 360: 9.0, 720: 0.02}[step],
                    "output": scoring.file_ref(output, root), "records": rows}
        manifests.append(put(root, f"{name}_manifest.json", manifest))
    return reg, source, rubric, manifests


def build(root, **kwargs):
    reg, source, rubric, manifests = fixture(root)
    scoring.build_candidate_pack(reg, source, rubric, manifests, root / "pack", root)
    return reg, source, rubric, manifests


def make_gradebook(root, reviewer="A", packet_name="pack/packet.json"):
    packet_path = root / packet_name
    packet = scoring.read_sealed(packet_path)
    source_by_id = {c["case_id"]: c for c in packet["source_cases"]}
    records = []
    for candidate in packet["candidates"]:
        good = candidate["answer"] != "incorrect"
        records.append({k: candidate[k] for k in ["candidate_id", "case_id", "source_sha256", "requirements_sha256", "candidate_sha256"]} | {
            "assessable": True, "complete": good, "supported": good,
            "missing_requirement_ids": [] if good else ["fact"],
            "wrong_or_unsupported_claims": [] if good else ["synthetic wrong answer"],
            "evidence_quotes": [source_by_id[candidate["case_id"]]["source"]], "uncertainty_reason": ""})
    return {"schema_version": 1, "reviewer_id": reviewer, "packet_sha256": scoring.sha256_file(packet_path),
            "source_sha256": packet["source_sha256"], "requirements_sha256": packet["requirements_sha256"], "records": records}


def seal_grades(root, a=None, b=None):
    paths = []
    for name, value in [("A", a), ("B", b)]:
        raw = put(root, f"grades_{name}.json", value or make_gradebook(root, name))
        out = root / f"grades_{name}.sealed.json"
        scoring.seal_gradebook(root / "pack/packet.json", raw, out, root)
        paths.append(out)
    return paths


def test_accuracy_selects_despite_ce_wrong_winner_and_native_control(tmp_path):
    build(tmp_path)
    result = scoring.select_checkpoint(tmp_path / "pack/join.json", seal_grades(tmp_path), tmp_path / "selection.json", tmp_path)
    assert result["selected"]["checkpoint_key"] == "baseline@360"
    assert result["selected"]["step"] == 360  # 720 ties; earliest checkpoint wins.
    assert result["human_reviewed"] is False
    assert "MODEL-JUDGED" in result["metric"]
    summaries = {x["checkpoint_key"]: x for x in result["summaries"]}
    assert summaries["baseline@0"]["ce_secondary_diagnostic"] < summaries["baseline@360"]["ce_secondary_diagnostic"]
    assert summaries["native_B@0"]["metric_fraction"] == 1
    assert result["selected"]["metric_fraction"] == 0.75
    assert summaries["baseline@360"]["difference_from_baseline"] == 0.25
    assert summaries["baseline@360"]["question_numerator"] == 2
    assert summaries["baseline@360"]["question_denominator"] == 3
    assert [(d["numerator"], d["denominator"]) for d in summaries["baseline@360"]["documents"]] == [(1, 2), (1, 1)]
    assert result["selected"]["checkpoint"]["sha256"] == scoring.sha256_file(tmp_path / "baseline_360.bin")
    assert not list(tmp_path.rglob("*.pt"))


def test_equal_document_mean_is_not_question_mean_and_ties_ignore_ce(tmp_path):
    reg, source, rubric, manifests = fixture(tmp_path)
    registration = scoring.load_json(reg)
    registration["eligible_checkpoints"] = registration["eligible_checkpoints"][:2]
    put(tmp_path, reg.name, registration)
    manifest = scoring.load_json(manifests[1])
    manifest["records"][0]["answer"] = "incorrect"
    raw_path = scoring.check_ref(manifest["output"], tmp_path)
    put(tmp_path, raw_path.name, {"records": manifest["records"]})
    manifest["output"] = scoring.file_ref(raw_path, tmp_path)
    put(tmp_path, manifests[1].name, manifest)
    scoring.build_candidate_pack(reg, source, rubric, manifests[:2], tmp_path / "pack", tmp_path)
    result = scoring.select_checkpoint(tmp_path / "pack/join.json", seal_grades(tmp_path), tmp_path / "selection.json", tmp_path)
    first, second = result["summaries"]
    assert first["metric_fraction"] == second["metric_fraction"] == 0.5
    assert first["question_numerator"] != second["question_numerator"]
    assert result["selected"]["step"] == 0


@pytest.mark.parametrize("mutation,match", [
    (lambda g: g["records"].pop(), "every candidate"),
    (lambda g: g["records"].append(copy.deepcopy(g["records"][0])), "duplicate/invalid"),
    (lambda g: g.update(packet_sha256="0" * 64), "wrong grade"),
    (lambda g: g["records"][0].update(candidate_sha256="0" * 64), "identity mismatch"),
    (lambda g: g["records"][0].update(evidence_quotes=["fabricated source quote"]), "literal source"),
    (lambda g: g["records"][0].update(complete=True, missing_requirement_ids=["fact"]), "inconsistent grade"),
    (lambda g: g["records"][0].update(supported=True, wrong_or_unsupported_claims=["extra claim"]), "inconsistent grade"),
])
def test_gradebook_fails_closed_on_missing_duplicate_identity_and_field_inconsistency(tmp_path, mutation, match):
    build(tmp_path)
    grades = make_gradebook(tmp_path)
    mutation(grades)
    raw = put(tmp_path, "bad.json", grades)
    with pytest.raises(ValueError, match=match):
        scoring.seal_gradebook(tmp_path / "pack/packet.json", raw, tmp_path / "bad.sealed.json", tmp_path)
    assert not (tmp_path / "bad.sealed.json").exists()


def test_complete_answer_with_unsupported_extra_claim_scores_zero(tmp_path):
    build(tmp_path)
    a = make_gradebook(tmp_path, "A")
    target = next(r for r in a["records"] if r["complete"])
    target.update(supported=False, wrong_or_unsupported_claims=["unasked unsupported detail"])
    result = scoring.select_checkpoint(tmp_path / "pack/join.json", seal_grades(tmp_path, a=a), tmp_path / "selection.json", tmp_path)
    rows = [r for r in result["questions"] if r["candidate_id"] == target["candidate_id"]]
    assert rows and all(r["accepted"] == 0 and r["explicit_wrong_or_unsupported_claims"] for r in rows)


def test_uncertainty_and_disagreement_score_zero_without_hallucination_label(tmp_path):
    build(tmp_path)
    a = make_gradebook(tmp_path, "A")
    target = next(r for r in a["records"] if r["complete"])
    target.update(assessable=False, complete=False, supported=False, uncertainty_reason="source relation ambiguous")
    result = scoring.select_checkpoint(tmp_path / "pack/join.json", seal_grades(tmp_path, a=a), tmp_path / "selection.json", tmp_path)
    rows = [r for r in result["questions"] if r["candidate_id"] == target["candidate_id"]]
    assert rows and all(r["accepted"] == 0 and r["uncertain"] and r["reviewer_disagreement"] for r in rows)
    assert all(not r["explicit_wrong_or_unsupported_claims"] for r in rows)


@pytest.mark.parametrize("artifact", ["source.json", "requirements.json", "baseline_360.bin", "code.txt", "input.txt", "baseline_360_output.json"])
def test_changed_frozen_artifact_prevents_best_commit(tmp_path, artifact):
    build(tmp_path)
    grades = seal_grades(tmp_path)
    with (tmp_path / artifact).open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError, match="changed or missing"):
        scoring.select_checkpoint(tmp_path / "pack/join.json", grades, tmp_path / "selection.json", tmp_path)
    assert not (tmp_path / "selection.json").exists()


def test_incomplete_checkpoint_batch_cannot_commit_best(tmp_path):
    reg, source, rubric, manifests = fixture(tmp_path)
    result = scoring.build_candidate_pack(reg, source, rubric, manifests[:1], tmp_path / "pack", tmp_path)
    assert not result["complete_registered_batch"]
    with pytest.raises(ValueError, match="incomplete registered"):
        scoring.select_checkpoint(tmp_path / "pack/join.json", seal_grades(tmp_path), tmp_path / "selection.json", tmp_path)
    assert not (tmp_path / "selection.json").exists()


@pytest.mark.parametrize("field,value,match", [
    ("step", 120, "unregistered method/checkpoint"),
    ("method", "unregistered", "unregistered method/checkpoint"),
    ("max_new_tokens", 256, "cap differs"),
    ("generated_at", "2026-11-29T14:59:59Z", "before requirements"),
])
def test_unregistered_method_step_prompt_or_pre_freeze_generation_rejected(tmp_path, field, value, match):
    reg, source, rubric, manifests = fixture(tmp_path)
    manifest = scoring.load_json(manifests[0])
    manifest[field] = value
    put(tmp_path, manifests[0].name, manifest)
    with pytest.raises(ValueError, match=match):
        scoring.build_candidate_pack(reg, source, rubric, manifests, tmp_path / "pack", tmp_path)


def test_protected_test_overlap_and_test_source_are_rejected(tmp_path):
    reg, source, rubric, manifests = fixture(tmp_path)
    registration = scoring.load_json(reg)
    registration["protected_case_ids"].append("q1")
    put(tmp_path, reg.name, registration)
    with pytest.raises(ValueError, match="protected test overlap"):
        scoring.build_candidate_pack(reg, source, rubric, manifests, tmp_path / "pack", tmp_path)
    registration["protected_case_ids"].remove("q1")
    put(tmp_path, reg.name, registration)
    source_value = scoring.load_json(source)
    source_value["split"] = "test"
    put(tmp_path, source.name, source_value)
    with pytest.raises(ValueError, match="only development"):
        scoring.build_candidate_pack(reg, source, rubric, manifests, tmp_path / "pack", tmp_path)


def test_test_case_in_generation_and_reference_answers_in_source_rejected(tmp_path):
    reg, source, rubric, manifests = fixture(tmp_path)
    manifest = scoring.load_json(manifests[0])
    manifest["records"][0]["case_id"] = "test_q"
    put(tmp_path, manifests[0].name, manifest)
    with pytest.raises(ValueError, match="protected test IDs forbidden"):
        scoring.build_candidate_pack(reg, source, rubric, manifests, tmp_path / "pack", tmp_path)
    source_value = scoring.load_json(source)
    source_value["cases"][0]["reference_answer"] = "10"
    put(tmp_path, source.name, source_value)
    with pytest.raises(ValueError, match="no reference answers"):
        scoring.build_candidate_pack(reg, source, rubric, manifests[1:], tmp_path / "pack2", tmp_path)


def test_same_reviewer_cannot_supply_both_votes(tmp_path):
    build(tmp_path)
    paths = seal_grades(tmp_path, a=make_gradebook(tmp_path, "same"), b=make_gradebook(tmp_path, "same"))
    with pytest.raises(ValueError, match="independent identities"):
        scoring.select_checkpoint(tmp_path / "pack/join.json", paths, tmp_path / "selection.json", tmp_path)


def test_candidate_pack_exact_dedup_is_deterministic_and_identity_blind(tmp_path):
    reg, source, rubric, manifests = fixture(tmp_path)
    first = scoring.build_candidate_pack(reg, source, rubric, manifests, tmp_path / "first", tmp_path)
    second = scoring.build_candidate_pack(reg, source, rubric, list(reversed(manifests)), tmp_path / "second", tmp_path)
    assert first["unique_candidates"] == second["unique_candidates"] == 5
    assert first["generation_rows"] == 12
    assert (tmp_path / "first/packet.json").read_bytes() == (tmp_path / "second/packet.json").read_bytes()
    packet = scoring.read_sealed(tmp_path / "first/packet.json")
    assert all(set(c) == {"candidate_id", "candidate_sha256", "case_id", "source_sha256", "requirements_sha256", "answer"} for c in packet["candidates"])
    packet_text = json.dumps(packet)
    assert all(label not in packet_text for label in ["native_B", "baseline", "ce_diagnostic", "token_ids", "checkpoint_key"])


def test_exact_sealed_judgments_reuse_without_method_identity_and_changed_rubric_fails(tmp_path):
    reg, source, rubric, manifests = build(tmp_path)
    sealed_paths = seal_grades(tmp_path)
    scoring.build_candidate_pack(reg, source, rubric, manifests[:1], tmp_path / "subset", tmp_path)
    result = scoring.reusable_gradebook(sealed_paths[0], tmp_path / "subset/packet.json", tmp_path / "reused.json", tmp_path)
    assert result["reused"] == 3 and result["remaining_candidate_ids"] == []
    reused = scoring.load_json(tmp_path / "reused.json")
    scoring.validate_gradebook(reused, scoring.read_sealed(tmp_path / "subset/packet.json"), scoring.file_ref(tmp_path / "subset/packet.json", tmp_path))
    changed = scoring.read_sealed(tmp_path / "subset/packet.json")
    changed["requirements_sha256"] = "b" * 64
    put(tmp_path, "changed_packet.json", scoring.sealed(changed))
    with pytest.raises(ValueError, match="changed source or requirements"):
        scoring.reusable_gradebook(sealed_paths[0], tmp_path / "changed_packet.json", tmp_path / "bad_reuse.json", tmp_path)


def test_output_seals_cannot_be_overwritten_and_modified_grades_fail(tmp_path):
    build(tmp_path)
    paths = seal_grades(tmp_path)
    grades = scoring.load_json(tmp_path / "grades_A.json")
    grades["records"][0]["uncertainty_reason"] = "edited"
    put(tmp_path, "grades_A.json", grades)
    with pytest.raises(ValueError, match="changed or missing"):
        scoring.select_checkpoint(tmp_path / "pack/join.json", paths, tmp_path / "selection.json", tmp_path)
    with pytest.raises(ValueError, match="refusing to replace"):
        scoring.write_json(tmp_path / "pack/packet.json", {"changed": True})


def test_project_paths_and_duplicate_json_keys_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="escapes project root"):
        scoring.path_in_root("../elsewhere", tmp_path)
    (tmp_path / "duplicate.json").write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        scoring.load_json(tmp_path / "duplicate.json")
