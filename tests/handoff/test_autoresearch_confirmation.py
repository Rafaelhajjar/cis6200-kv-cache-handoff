"""Small fake-file/CPU checks: no model imports, tensor loads or held data reads."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts/evaluate_autoresearch_confirmation.py"
SPEC = importlib.util.spec_from_file_location("confirmation_cpu_checks", PATH)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "PROTECTED", tmp_path / "data/protected.jsonl")
    monkeypatch.setattr(M, "METADATA", tmp_path / "data/manifest.json")
    monkeypatch.setattr(M, "PREPARATION", tmp_path / "data/preparation.json")
    monkeypatch.setattr(M, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(M, "MSE_PROVENANCE", tmp_path / "lineage/calibration-provenance.json")
    monkeypatch.setattr(M, "MSE_TRAINING_EXAMPLES", tmp_path / "lineage/training-examples.json")
    monkeypatch.setattr(M, "MSE_SOURCE_MANIFEST", tmp_path / "lineage/source.jsonl")
    monkeypatch.setattr(M, "DEPENDENCIES", ["scripts/eval.py"])
    write(tmp_path / "scripts/eval.py", {"fixture": "code bytes"})
    write(M.METADATA, dict(sha256=M.KNOWN_DATA_SHA256, documents=160, examples=800, splits=dict(dev=160, test=640)))
    write(M.PREPARATION, dict(data=dict(holdout_documents=128, max_document_tokens=4096)))
    for path in M.model_metadata_paths():
        write(path, {"fixture": path.name})
    M.MSE_SOURCE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    source = [dict(document_id=f"calib-{i}", example_id=f"calib-{i}",
        source_name="fineweb_edu", source_revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", split="train",
        context_text=f"calibration text {i}", context_sha256=hashlib.sha256(f"calibration text {i}".encode()).hexdigest()) for i in range(32)]
    M.MSE_SOURCE_MANIFEST.write_text("\n".join(json.dumps(row) for row in source))
    fit, validation = [r["document_id"] for r in source[:24]], [r["document_id"] for r in source[24:]]
    write(M.MSE_TRAINING_EXAMPLES, dict(fit_documents=fit, validation_documents=validation,
        source_manifest_sha256=M.digest_file(M.MSE_SOURCE_MANIFEST),
        fit=[dict(document_id=doc, prefix_ids=[1] * length) for doc in fit for length in (128, 256)],
        validation=[dict(document_id=doc, prefix_ids=[1] * length) for doc in validation for length in (128, 256)]))
    write(M.MSE_PROVENANCE, dict(training_manifest_sha256=M.digest_file(M.MSE_TRAINING_EXAMPLES),
        documents=24, positions=6144, coordinates="ordinary post-RoPE K; raw V", input_sha256="f" * 64,
        original_positions=[dict(document_id=doc, positions=list(range(256))) for doc in fit]))
    initial_hashes = {}
    for family in ("lazy", "dense"):
        p = tmp_path / "initial" / (family + ".pt")
        p.parent.mkdir(exist_ok=True); p.write_bytes(("small fake initial " + family).encode())
        initial_hashes[family] = M.digest_file(p)
    monkeypatch.setattr(M, "INITIAL_MSE_HASHES", initial_hashes)
    manifest = tmp_path / "data/development.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in fixture_rows()))
    methods = []
    for name, arm in (("old14_lazy", "lazy_natural"), ("old14_dense", "dense_natural")):
        config_path = write(tmp_path / "configs" / (name + ".json"),
            dict(root="results/train", natural_manifest="data/development.jsonl", training=dict(steps=720),
                 initial_lazy="initial/lazy.pt", initial_dense="initial/dense.pt"))
        config = json.loads(config_path.read_text())
        campaign = tmp_path / config["root"] / "campaigns" / (arm + "-v1")
        identity = dict(arm=arm, tag="v1", config=config, manifest_sha256=M.digest_file(manifest),
            initial_sha256=initial_hashes["lazy" if arm.startswith("lazy") else "dense"],
            code={"scripts/eval.py": M.digest_file(tmp_path / "scripts/eval.py")})
        write(campaign / "identity.json", identity)
        write(campaign / "environment.json", dict(torch="fixture-version", frozen_model_hashes=M.EXPECTED_HASHES))
        (campaign / "best.pt").write_bytes(b"small fake checkpoint, never deserialized")
        methods.append(dict(name=name, arm=arm, tag="v1", config=M.relative(config_path), checkpoint="best",
            checkpoint_step=120, development_reference=M.relative(campaign / "evaluate-validation-best")))
    recipe = M.prepare_development(dict(manifest=M.relative(manifest), methods=methods,
        development_controls="controls", device="mps"))
    return tmp_path, recipe


def fixture_rows(count=40, docs=8, split="validation", unanswerable=6):
    rows = []
    for i in range(count):
        context = "Document " + str(i % docs)
        answer = "UNKNOWN" if i < unanswerable else "alpha"
        rows.append(dict(example_id=f"q{i:03d}", document_id=f"d{i % docs:03d}", split=split,
            context_text=context, context_sha256=hashlib.sha256(context.encode()).hexdigest(),
            context_token_count=2, question="Which word?", answers=[answer], answerable=i >= unanswerable,
            support_annotation="NA" if i < unanswerable else "alpha", prompt_template_id="document_then_question_v1",
            length_variant="natural", prefix_ids=[10, i % docs], suffix_ids=[20, i]))
    return rows


def confirmation_recipe(root, development):
    frozen = copy.deepcopy(development)
    frozen.update(mode="confirmation", frozen=True)
    frozen["dataset"].update(source=M.relative(M.PROTECTED), source_sha256=M.KNOWN_DATA_SHA256, split="test",
        expected_raw_rows=640, expected_raw_documents=128, expected_answerable_rows=None,
        expected_answerable_documents=None)
    evidence = dict(status="complete", all_tokens_text_metrics_exact=True, questions=34, documents=8,
        method_checkpoint_pins={m["name"]: m["checkpoint"]["sha256"] for m in frozen["methods"]},
        protocol_sha256=M.stable_digest(M.PROTOCOL), code_pins=frozen["code"],
        model_metadata_pins=frozen["model_metadata"],
        training_identity_pins={m["name"]: m["training_identity"]["sha256"] for m in frozen["methods"]})
    evidence.update(mse_calibration=frozen["mse_calibration"],
        initial_adapter_pins={m["name"]: m["initial_adapter"]["sha256"] for m in frozen["methods"]})
    path = write(root / "dev/development-parity.json", evidence)
    frozen["review"] = dict(reviewed_by="root fixture", utc="2026-11-28T21:00:00Z",
        selection_rationale="Fixture selection, no actual experiment", no_further_tuning_on_confirmation=True,
        development_parity=M.pin(path))
    return frozen


def test_import_and_help_have_no_heavy_top_level_dependencies():
    import ast
    tree = ast.parse(PATH.read_text())
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [n.module if isinstance(n, ast.ImportFrom) else n.names[0].name for n in imports]
    assert not any(n.startswith(("torch", "transformers", "numpy", "run_")) for n in names)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    assert "resume" not in {n.value for n in ast.walk(main) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def test_prepare_never_opens_or_hashes_protected_source(sandbox, monkeypatch):
    root, recipe = sandbox
    protected = M.PROTECTED
    protected.write_text("THIS CONTENT MUST NOT BE READ")
    original = Path.open
    def guard(path, *a, **kw):
        if path.resolve() == protected.resolve():
            raise AssertionError("Protected file read during safe metadata validation")
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, "open", guard)
    M.validate_recipe(recipe, confirmation=False)
    frozen = confirmation_recipe(root, recipe)
    M.validate_recipe(frozen, confirmation=True)


def test_default_digest_and_json_read_deny_protected(sandbox):
    _, _ = sandbox
    for fn in (M.read_json, M.digest_file):
        with pytest.raises(ValueError, match="Protected"):
            fn(M.PROTECTED)


def test_development_source_cannot_alias_protected(sandbox):
    _, recipe = sandbox
    recipe["dataset"]["source"] = M.relative(M.PROTECTED)
    with pytest.raises(ValueError, match="Protected"):
        M.validate_recipe(recipe, confirmation=False)


def test_development_symlink_cannot_bypass_protected_guard(sandbox):
    root, recipe = sandbox
    alias = root / "alias.jsonl"
    alias.symlink_to(M.PROTECTED)
    recipe["dataset"]["source"] = M.relative(alias)
    with pytest.raises(ValueError, match="Protected"):
        M.validate_recipe(recipe, confirmation=False)


def test_development_hardlink_cannot_bypass_protected_guard(sandbox):
    root, recipe = sandbox
    M.PROTECTED.write_text("protected fixture, never read")
    alias = root / "alias.jsonl"
    alias.hardlink_to(M.PROTECTED)
    recipe["dataset"]["source"] = "alias.jsonl"
    with pytest.raises(ValueError, match="Protected"):
        M.validate_recipe(recipe, confirmation=False)


def test_arbitrary_four_methods_preserve_original_training_identity(sandbox):
    _, recipe = sandbox
    original = copy.deepcopy(recipe["methods"])
    extra = copy.deepcopy(original)
    for method in extra:
        method["name"] = method["name"].replace("old14", "new64_fixture")
    recipe["methods"].extend(extra)
    M.validate_recipe(recipe, confirmation=False)
    assert recipe["methods"][:2] == original
    for method in recipe["methods"]:
        saved = dict(identity=method["frozen_training_identity"], step=120, state={"fixture": 1})
        M.verify_saved_checkpoint(saved, method)
        changed = copy.deepcopy(saved)
        changed["identity"]["manifest_sha256"] = "evaluation manifest replacing training identity"
        with pytest.raises(ValueError, match="must not be replaced"):
            M.verify_saved_checkpoint(changed, method)


@pytest.mark.parametrize("field,value", [("checkpoint_step", 720), ("checkpoint_selection", "final")])
def test_saved_checkpoint_actual_step_and_final_budget_guard(sandbox, field, value):
    _, recipe = sandbox
    method = copy.deepcopy(recipe["methods"][0])
    method[field] = value
    saved = dict(identity=method["frozen_training_identity"], step=120, state={"fixture": 1})
    with pytest.raises(ValueError):
        M.verify_saved_checkpoint(saved, method)


@pytest.mark.parametrize("change", ["unfrozen", "no_review", "no_parity", "wrong_checkpoints", "wrong_code", "wrong_count", "changed_protocol"])
def test_confirmation_freeze_fails_closed_before_protected_access(sandbox, monkeypatch, change):
    root, recipe = sandbox
    recipe = confirmation_recipe(root, recipe)
    if change == "unfrozen": recipe["frozen"] = False
    elif change == "no_review": recipe.pop("review")
    elif change == "no_parity": recipe["review"].pop("development_parity")
    elif change in ("wrong_checkpoints", "wrong_code", "wrong_count"):
        p = M.resolve(recipe["review"]["development_parity"]["path"])
        report = json.loads(p.read_text())
        key = {"wrong_checkpoints": "method_checkpoint_pins", "wrong_code": "code_pins", "wrong_count": "questions"}[change]
        report[key] = 33
        write(p, report)
        recipe["review"]["development_parity"] = M.pin(p)
    else: recipe["protocol"] = dict(M.PROTOCOL, max_document_tokens=1500)
    original = Path.open
    def guard(path, *a, **kw):
        if path.resolve() == M.PROTECTED.resolve(): raise AssertionError("Protected read")
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, "open", guard)
    with pytest.raises((ValueError, KeyError)):
        M.validate_recipe(recipe, confirmation=True)


def test_test_answerable_count_cannot_be_guessed_before_freeze(sandbox):
    root, recipe = sandbox
    frozen = confirmation_recipe(root, recipe)
    frozen["dataset"]["expected_answerable_rows"] = 570
    with pytest.raises(ValueError, match="eligible count unknown"):
        M.validate_recipe(frozen, confirmation=True)


def test_attempt_is_exclusive_even_after_failure_or_different_output(sandbox):
    root, recipe = sandbox
    frozen = confirmation_recipe(root, recipe)
    path = write(root / "FREEZE.json", frozen)
    attempt = root / "persistent/ATTEMPT.json"
    first = M.acquire_attempt(path, frozen, root / "output1", attempt_path=attempt)
    assert first["recipe_sha256"] == M.stable_digest(frozen)
    assert attempt.exists() and not (root / "output1").exists()
    with pytest.raises(FileExistsError):
        M.acquire_attempt(path, frozen, root / "output2", attempt_path=attempt)


def test_existing_output_and_nonfreeze_name_rejected_before_attempt(sandbox):
    root, recipe = sandbox
    path = write(root / "not-freeze.json", recipe)
    attempt = root / "attempt.json"
    with pytest.raises(ValueError, match="FREEZE.json"):
        M.acquire_attempt(path, recipe, root / "output", attempt_path=attempt)
    path = write(root / "FREEZE.json", recipe)
    (root / "output").mkdir()
    with pytest.raises(FileExistsError):
        M.acquire_attempt(path, recipe, root / "output", attempt_path=attempt)
    assert not attempt.exists()


def test_confirmation_loader_requires_consumed_matching_attempt(sandbox):
    root, recipe = sandbox
    frozen = confirmation_recipe(root, recipe)
    with pytest.raises(ValueError, match="no consumed"):
        M.load_rows_after_gate(frozen)
    with pytest.raises(ValueError, match="no consumed"):
        M.load_rows_after_gate(frozen, consumed_attempt={"recipe_sha256": "other"})


def test_development_loader_exact_cohort_and_explicit_omissions(sandbox):
    _, recipe = sandbox
    rows, report = M.load_rows_after_gate(recipe)
    assert len(rows) == 34 and report["raw_rows"] == 40 and report["raw_documents"] == 8
    assert report["answerable_documents"] == 8 and report["omitted_rows"] == 6
    assert len(report["omissions"]) == 6 and all(r["reason"].startswith("canonical") for r in report["omissions"])


def test_loader_deserializes_only_explicit_selected_split(sandbox, monkeypatch):
    root, recipe = sandbox
    path = M.resolve(recipe["dataset"]["source"])
    with path.open("a") as stream:
        stream.write('\n{"split":"train","do_not_deserialize":"SENTINEL_OTHER_SPLIT"}\n')
    recipe["dataset"]["source_sha256"] = M.digest_file(path)
    loads = json.loads
    def guarded(text, *a, **kw):
        assert "SENTINEL_OTHER_SPLIT" not in text
        return loads(text, *a, **kw)
    monkeypatch.setattr(M.json, "loads", guarded)
    rows, _ = M.load_rows_after_gate(recipe)
    assert len(rows) == 34


@pytest.mark.parametrize("change", ["duplicate", "answerability", "context", "cap", "truncation", "split"])
def test_cohort_rejects_protocol_drift(sandbox, change):
    _, recipe = sandbox
    rows = fixture_rows()
    if change == "duplicate": rows[-1]["example_id"] = rows[-2]["example_id"]
    elif change == "answerability": rows[0]["answerable"] = True
    elif change == "context": rows[-1]["context_text"] = "different context"
    elif change == "cap": rows[-1]["context_token_count"] = 4097
    elif change == "truncation": rows.pop()
    else: rows[-1]["split"] = "test"
    with pytest.raises(ValueError):
        M.select_cohort(rows, recipe["dataset"])


def test_test_count_is_discovered_after_gate_and_docs_without_answers_explicit(sandbox):
    root, recipe = sandbox
    dataset = confirmation_recipe(root, recipe)["dataset"]
    rows = fixture_rows(count=640, docs=128, split="test", unanswerable=130)
    selected, report = M.select_cohort(rows, dataset)
    assert len(selected) == 510 and report["raw_documents"] == 128 and report["omitted_rows"] == 130
    assert report["answerable_documents"] == 128


def test_scoring_exactly_matches_known_normalization_and_empty_cases():
    assert M.canonical_score("The Alpha!", ["alpha"]) == dict(em=1., f1=1.)
    assert M.canonical_score("alpha beta", ["alpha"]) == dict(em=0., f1=2/3)
    assert M.canonical_score("", [""]) == dict(em=1., f1=1.)
    assert M.canonical_score("x", ["alpha", "x"]) == dict(em=1., f1=1.)


def valid_prediction(row, tokens=None):
    tokens = tokens or [101, 151645]
    ended = tokens[-1] in M.PROTOCOL["stop_token_ids"]
    return dict(evaluation_identity_sha256="fixture", method="map", example_id=row["example_id"],
        document_id=row["document_id"], answers=row["answers"], token_ids=tokens,
        prediction="alpha", terminated_with_eos=ended, cap_stop=not ended, em=1., f1=1.)


@pytest.mark.parametrize("tokens", [[101, 151645], [101, 151643], [101] * 64])
def test_generation_stop_policy_both_eos_and_full_cap(tokens):
    row = fixture_rows(unanswerable=0)[0]
    record = valid_prediction(row, tokens)
    M.validate_prediction(record, row, "map", "fixture", decode=lambda _: "alpha")


@pytest.mark.parametrize("change", ["empty", "early_eos", "short_no_eos", "wrong_score", "wrong_text", "wrong_id", "boolean_token"])
def test_prediction_rejects_incomplete_or_corrupted_trajectories(change):
    row = fixture_rows(unanswerable=0)[0]
    record = valid_prediction(row)
    if change == "empty": record["token_ids"] = []
    elif change == "early_eos": record["token_ids"] = [151645, 101, 151645]
    elif change == "short_no_eos": record["token_ids"] = [101]
    elif change == "wrong_score": record["f1"] = 0.
    elif change == "wrong_text": record["prediction"] = "wrong"
    elif change == "wrong_id": record["example_id"] = "other"
    else: record["token_ids"] = [True, 151645]
    with pytest.raises(ValueError):
        M.validate_prediction(record, row, "map", "fixture", decode=lambda _: "alpha")


def test_prefix_state_cleanliness_prevents_cross_question_contamination():
    empty = SimpleNamespace(shape=[1, 8, 0, 128])
    full = SimpleNamespace(shape=[1, 8, 1, 128])
    state = SimpleNamespace(tail_length=0, native_tail=[(empty, empty)])
    M.assert_clean_state(state)
    state.native_tail = [(full, full)]
    with pytest.raises(RuntimeError): M.assert_clean_state(state)
    state.native_tail = [(empty, empty)]; state.tail_length = 1
    with pytest.raises(RuntimeError): M.assert_clean_state(state)


def test_document_bootstrap_keeps_questions_paired_and_reports_question_weighting():
    rows = [dict(example_id="a", document_id="one"), dict(example_id="b", document_id="one"),
            dict(example_id="c", document_id="two")]
    records = []
    for method in ("lazy", "dense"):
        for row in rows:
            value = float(row["document_id"] == "one") if method == "lazy" else 0.
            records.append(dict(method=method, **row, em=value, f1=value, terminated_with_eos=True, cap_stop=False))
    result = M.summarize(records, rows, ["lazy", "dense"], draws=100, seed=12)
    assert result["documents"] == 2 and result["questions"] == 3
    assert result["quality"]["lazy"]["f1"]["document_mean"] == .5
    assert result["quality"]["lazy"]["f1"]["question_mean"] == 2/3
    assert result["paired_comparisons"][0]["metrics"]["f1"]["document_mean_difference"] == .5
    with pytest.raises(ValueError, match="coverage"):
        M.summarize(records[:-1], rows, ["lazy", "dense"], draws=5)
    with pytest.raises(ValueError, match="coverage"):
        M.summarize(records + records[:1], rows, ["lazy", "dense"], draws=5)


def test_development_tokenization_rejects_prefix_or_suffix_drift():
    rows = fixture_rows(unanswerable=0)[:1]
    tokenizer = SimpleNamespace(encode=lambda text, **kw: [1, 2])
    M.verify_tokenization(tokenizer, rows, lambda *a: (rows[0]["prefix_ids"], rows[0]["suffix_ids"]))
    with pytest.raises(ValueError, match="prefix/suffix"):
        M.verify_tokenization(tokenizer, rows, lambda *a: ([999], rows[0]["suffix_ids"]))


def test_exclusions_preserve_development_reuse_but_reject_confirmation_overlap(sandbox):
    _, recipe = sandbox
    _, cohort = M.load_rows_after_gate(recipe)
    report = M.verify_exclusion_boundaries(recipe, cohort)
    assert all(r["excluded_rows"] == 0 for r in report["qa_training"].values())
    assert report["mse_calibration"]["excluded_documents"] == 32
    recipe["mode"] = "confirmation"
    with pytest.raises(ValueError, match="boundary overlap"):
        M.verify_exclusion_boundaries(recipe, cohort)


def parity_files(root, recipe):
    output = root / "evaluated"
    rows, cohort = M.load_rows_after_gate(recipe)
    write(output / "cohort.json", cohort)
    write(output / "summary.json", dict(status="complete", recipe_sha256=M.stable_digest(recipe)))
    names = [m["name"] for m in recipe["methods"]] + M.CONTROLS
    for method in recipe["methods"]:
        folder = M.resolve(method["development_reference"])
        write(folder / "summary.json", dict(status="evaluation_complete", step=120, checkpoint="best", split="validation", count=34))
        for row in rows:
            record = valid_prediction(row); record["method"] = method["name"]
            write(folder / (row["example_id"] + ".json"), record)
    for row in rows:
        conditions = []
        for method in M.CONTROLS:
            record = valid_prediction(row); record["method"] = method
            conditions.append(record)
        write(root / "controls/records" / (row["example_id"] + ".json"),
            dict(example_id=row["example_id"], document_id=row["document_id"], conditions=conditions))
        for method in names:
            record = valid_prediction(row); record["method"] = method
            write(output / "predictions" / method / (row["example_id"] + ".json"), record)
    return output, rows


def test_full_development_exact_tokens_text_metrics_parity_is_required(sandbox):
    root, recipe = sandbox
    output, rows = parity_files(root, recipe)
    report = M.check_development_parity(recipe, output)
    assert report["all_tokens_text_metrics_exact"] is True
    assert report["checked_conditions"] == 170 and report["questions"] == 34 and report["documents"] == 8
    assert len(report["method_checkpoint_pins"]) == 2
    path = output / "predictions" / recipe["methods"][0]["name"] / (rows[0]["example_id"] + ".json")
    corrupted = json.loads(path.read_text()); corrupted["token_ids"] = [999, 151645]
    write(path, corrupted)
    with pytest.raises(RuntimeError, match="differs"):
        M.check_development_parity(recipe, output)
    assert json.loads((output / "development-parity.json").read_text())["status"] == "failed"


def test_development_parity_refuses_reference_for_different_checkpoint(sandbox):
    root, recipe = sandbox
    output, _ = parity_files(root, recipe)
    folder = M.resolve(recipe["methods"][0]["development_reference"])
    write(folder / "summary.json", dict(status="evaluation_complete", step=720, checkpoint="final", split="validation", count=34))
    with pytest.raises(ValueError, match="another checkpoint"):
        M.check_development_parity(recipe, output)


@pytest.mark.parametrize("change", ["training_hash", "source_hash", "fit_membership", "position_count", "position_bounds", "coordinates", "context_hash", "source_revision"])
def test_mse_lineage_rejects_broken_chain_without_tensor_reads(sandbox, change):
    _, recipe = sandbox
    if change in ("training_hash", "position_count", "position_bounds", "coordinates"):
        path = M.MSE_PROVENANCE; value = json.loads(path.read_text())
        if change == "training_hash": value["training_manifest_sha256"] = "0" * 64
        elif change == "position_count": value["original_positions"][0]["positions"].pop()
        elif change == "position_bounds": value["original_positions"][0]["positions"][-1] = 5000
        else: value["coordinates"] = "different coordinate system"
        write(path, value)
    elif change in ("source_hash", "fit_membership"):
        value = json.loads(M.MSE_TRAINING_EXAMPLES.read_text())
        if change == "source_hash": value["source_manifest_sha256"] = "0" * 64
        else: value["fit_documents"][0] = "unknown-document"
        write(M.MSE_TRAINING_EXAMPLES, value)
        provenance = json.loads(M.MSE_PROVENANCE.read_text())
        provenance["training_manifest_sha256"] = M.digest_file(M.MSE_TRAINING_EXAMPLES)
        write(M.MSE_PROVENANCE, provenance)
    else:
        rows = [json.loads(line) for line in M.MSE_SOURCE_MANIFEST.read_text().splitlines()]
        if change == "context_hash": rows[0]["context_text"] = "different unrecorded context"
        else: rows[0]["source_revision"] = "different revision"
        M.MSE_SOURCE_MANIFEST.write_text("\n".join(json.dumps(row) for row in rows))
        value = json.loads(M.MSE_TRAINING_EXAMPLES.read_text())
        value["source_manifest_sha256"] = M.digest_file(M.MSE_SOURCE_MANIFEST)
        write(M.MSE_TRAINING_EXAMPLES, value)
        provenance = json.loads(M.MSE_PROVENANCE.read_text())
        provenance["training_manifest_sha256"] = M.digest_file(M.MSE_TRAINING_EXAMPLES)
        write(M.MSE_PROVENANCE, provenance)
    with pytest.raises(ValueError, match="MSE"):
        M.calibration_lineage()


@pytest.mark.parametrize("overlap", ["fit_id", "validation_id", "context_hash", "example_id"])
def test_mse_source_exclusion_checks_actual_fit_and_conservative_validation(sandbox, overlap):
    _, recipe = sandbox
    _, cohort = M.load_rows_after_gate(recipe)
    calibration = recipe["mse_calibration"]["summary"]
    if overlap == "fit_id": cohort["raw_document_ids"].append(calibration["fit_documents"][0])
    elif overlap == "validation_id": cohort["raw_document_ids"].append(calibration["validation_documents"][0])
    elif overlap == "context_hash": cohort["raw_context_sha256"].append(calibration["excluded_context_sha256"][0])
    else: cohort["raw_example_ids"].append(calibration["excluded_example_ids"][0])
    with pytest.raises(ValueError, match="MSE-calibration boundary overlap"):
        M.verify_exclusion_boundaries(recipe, cohort)


def test_initial_mse_hash_must_match_original_qa_training_identity(sandbox):
    _, recipe = sandbox
    recipe["methods"][0]["initial_adapter"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="initial adapter"):
        M.validate_recipe(recipe, confirmation=False)


def test_confirmation_requires_parity_of_exact_mse_calibration_lineage(sandbox):
    root, recipe = sandbox
    frozen = confirmation_recipe(root, recipe)
    path = M.resolve(frozen["review"]["development_parity"]["path"])
    value = json.loads(path.read_text()); value["mse_calibration"] = {"another": "lineage"}
    write(path, value)
    frozen["review"]["development_parity"] = M.pin(path)
    with pytest.raises(ValueError, match="calibration lineage"):
        M.validate_recipe(frozen, confirmation=True)
