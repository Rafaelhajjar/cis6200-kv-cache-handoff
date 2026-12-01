"""Inference only: frozen historical local baselines on the guarded Nov29 dev135.

Default is a stdlib-only pinned-file preflight. Explicit execution loads only
the previously selected states and reuses their archived coordinate transforms.
No fitting, teacher distributions, reference-token prefill, or test access.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_lazy_accuracy_v2 as common
import legacy_bounded_loader

CAMPAIGN = Path("results/comparisons/20261130-legacy-baselines-same135")
OLD = Path("results/comparisons/20261104-initial-baselines-calibration6144")
DEV = Path("results/autoresearch/20261129-lazy-accuracy-v1")
LEGACY_CODE = OLD / "code-v3"
METHODS = ("kv_lingo", "cachelink", "cachebridge", "cfm")
STEPS = dict(kv_lingo=50, cachelink=50, cachebridge=0, cfm=0)
EOS = [151645, 151643]
REQUIRED_CODE = (
    "scripts/run_legacy_same135_v2.py", "scripts/legacy_bounded_loader.py", "scripts/run_lazy_accuracy_v2.py",
    *(str(LEGACY_CODE / "src/cis6200_llm_research/handoff" / (name + ".py"))
      for name in ("common", "models", "baselines")),
)
require, sha, write_json = common.require, common.sha, common.write_json


def safe_path(value, root=ROOT, denied=()):
    """Reject forbidden payloads before any content read, including hashing."""
    path = common.project_path(value, root)
    rel = path.relative_to(root.resolve())
    require("sealed" not in rel.parts and "protected" not in rel.parts and
            rel != Path("data/processed/handoff/repliqa.jsonl"), "Forbidden data path")
    for item in denied:
        forbidden = common.project_path(item, root)
        require(path != forbidden and not path.is_relative_to(forbidden), "Sealed test payload cannot be opened")
    return path


def checked_ref(spec, root=ROOT, denied=()):
    require(isinstance(spec, dict) and set(spec) == {"path", "sha256"}, "Exact path/SHA256 reference required")
    path = safe_path(spec["path"], root, denied)
    require(isinstance(spec["sha256"], str) and len(spec["sha256"]) == 64 and
            sha(path) == spec["sha256"], "Pinned file changed: " + spec["path"])
    return path


def checked_records(records, case_ids):
    require(isinstance(records, list) and [r.get("case_id") for r in records] == list(case_ids),
            "Generation records must exactly preserve ordered development coverage")
    for row in records:
        require(set(row) == {"case_id", "answer", "token_ids"} and isinstance(row["answer"], str),
                "Invalid generation record")
        ids = row["token_ids"]
        require(isinstance(ids, list) and 0 < len(ids) <= 64 and
                all(type(t) is int and t >= 0 for t in ids), "Invalid generated token IDs")
        require(not any(t in EOS for t in ids[:-1]) and (ids[-1] in EOS or len(ids) == 64),
                "Generation did not stop at the first EOS or the fixed cap")


def read_inputs(config, root=ROOT):
    require(config["guard"]["path"] == str(DEV / "data/TRAINER-GUARD.json"), "Wrong development guard")
    guard = json.loads(checked_ref(config["guard"], root).read_text())
    denied = guard["denied"]
    blocked = denied.get("paths", [])
    allowed = guard["allowed"]["dev"]
    require(config["dev"] == {key: allowed[key] for key in ("path", "sha256")} and
            config["dev"]["path"] == str(DEV / "data/dev.jsonl"), "Only exact guard-authorized dev is permitted")
    dev_path = checked_ref(config["dev"], root, blocked)
    require(allowed["examples"] == 135 and allowed["documents"] == 32 and allowed["bytes"] == dev_path.stat().st_size,
            "Guarded development population/byte counts differ")
    full_rows = common.checked_rows(dev_path, "validation", denied)
    require(len(full_rows) == 135 and len({r["document_id"] for r in full_rows}) == 32,
            "Expected exact fresh 135 questions / 32 documents")
    # Reference answers/IDs are allowed metadata in the manifest, but never
    # survive into the rows accepted by generation or the parity gate.
    fields = ("example_id", "document_id", "context_text", "question", "prefix_ids", "suffix_ids")
    rows = [{key: row[key] for key in fields} for row in full_rows]
    require(config["source_cases"]["path"] == str(DEV / "data/dev-source-only.json"), "Wrong source-only pack")
    source = json.loads(checked_ref(config["source_cases"], root, blocked).read_text())
    require(source["schema_version"] == 1 and source["split"] == "dev", "Development source-only pack required")
    cases = source["cases"]
    require(len(cases) == len(rows) and len({c["case_id"] for c in cases}) == len(rows), "Duplicate/missing source case")
    index = {c["case_id"]: c for c in cases}
    require(set(index) == {r["example_id"] for r in rows}, "Source-only case IDs differ")
    for row in rows:
        case = index[row["example_id"]]
        require(set(case) == {"case_id", "document_id", "source", "question"}, "Source pack contains extra fields")
        require(case["document_id"] == row["document_id"] and case["source"] == row["context_text"] and
                case["question"] == row["question"], "Source/question does not match guarded tokens")
    rubric = json.loads(checked_ref(config["requirements_gate"], root, blocked).read_text())
    require(rubric["schema_version"] == 1 and rubric["source_sha256"] == config["source_cases"]["sha256"] and
            rubric["frozen_before_candidates"] is True and rubric["audit"]["accepted"] is True and
            rubric["audit"]["reviewer_id"], "Source-only requirements must already be independently frozen")
    frozen = datetime.fromisoformat(rubric["frozen_at"].replace("Z", "+00:00"))
    require(frozen.tzinfo is not None and frozen <= datetime.now(timezone.utc), "Invalid rubric freeze")
    require(len(rubric["cases"]) == len(rows) and {c["case_id"] for c in rubric["cases"]} == set(index),
            "Requirements must cover exactly dev135")
    for case in rubric["cases"]:
        require(case["requirements"], "Missing asked-fact requirements")
        for requirement in case["requirements"]:
            require(requirement["evidence_quotes"] and all(q and q in index[case["case_id"]]["source"]
                    for q in requirement["evidence_quotes"]), "Requirement quotes differ from source")
    require(config["prompt"]["path"] == str(DEV / "control/PROMPT.json") and
            config["prompt_sha256"] == config["prompt"]["sha256"], "Original prompt descriptor must remain pinned")
    prompt = json.loads(checked_ref(config["prompt"], root, blocked).read_text())
    require(prompt["generation_eos"] == EOS and prompt["answer_token_cap"] == 64 and
            prompt["enable_thinking"] is False, "Changed original decoding protocol")
    native = json.loads(checked_ref(config["native_b_generation"], root, blocked).read_text())
    require(native["schema_version"] == 1 and native["method"] == native["trial_id"] == "native_B" and
            native["source_sha256"] == config["source_cases"]["sha256"] and
            native["prompt_sha256"] == config["prompt_sha256"] and native["max_new_tokens"] == 64,
            "Native-B reference uses a different population or protocol")
    checked_records(native["records"], [r["example_id"] for r in rows])
    for field in ("checkpoint", "generation_code", "input_identity", "output"):
        checked_ref(native[field], root, blocked)
    require(json.loads(checked_ref(native["output"], root, blocked).read_text())["records"] == native["records"],
            "Native-B reference records differ from raw output")
    native_proof = json.loads(checked_ref(native["frozen_verification"], root, blocked).read_text())
    require(native_proof["models_unchanged"] is True and native_proof["model_files_unchanged"] is True and
            native_proof["source_pins_unchanged"] is True and native_proof["hooks_restored"] is True and
            native_proof["physical_parameter_buffer_hashes"] == list(common.FROZEN_MODEL_STATE_HASHES),
            "Saved native-B reference lacks the original frozen-model proof")
    gate = config["native_gate_case_ids"]
    require(isinstance(gate, list) and len(gate) == len(set(gate)) == 2 and set(gate) <= set(index),
            "Exactly two frozen fresh native-B gate cases required")
    return rows, guard, native


def validate_config(config, root=ROOT, verify_files=True):
    require(config.get("schema_version") == 1 and config["campaign_root"] == str(CAMPAIGN), "Wrong campaign/schema")
    require(config["device"] == "mps" and config["dtype"] == "float32", "Frozen FP32/MPS only")
    require(config["legacy_code_root"] == str(LEGACY_CODE), "Use the exact archived code-v3 implementation")
    require(set(config["methods"]) == set(METHODS), "Exactly four historical local baselines are authorized")
    require(config["evaluation"] == dict(max_new_tokens=64, eos_token_ids=EOS, question_count=135, document_count=32),
            "Changed fixed development decoding protocol")
    limits = config["limits"]
    require(type(limits["max_wall_seconds"]) in (int, float) and 0 < limits["max_wall_seconds"] <= 7200 and
            limits["min_free_bytes"] == 4 * common.GIB and 0 < limits["campaign_bytes"] <= 2 * common.GIB,
            "Wall/disk limits exceed authorization")
    require(config["frozen_model_state_hashes"] == list(common.FROZEN_MODEL_STATE_HASHES),
            "Original frozen model parameter/buffer hashes required")
    require(set(REQUIRED_CODE) <= set(config["code_pins"]), "Missing executable source pins")
    for name in METHODS:
        method = config["methods"][name]
        require(set(method) == {"checkpoint", "step", "kind", "spec"} and method["step"] == STEPS[name],
                "Only frozen selected historical checkpoints are authorized")
        require(method["checkpoint"]["path"] == str(OLD / "checkpoints" / name / ("step-%06d.pt" % STEPS[name])),
                "Historical checkpoint path changed")
    if not verify_files:
        return None
    require(config["evaluation_context"]["path"] == str(OLD / "evaluation-context.json"), "Wrong historical selection context")
    context = json.loads(checked_ref(config["evaluation_context"], root).read_text())
    for name in METHODS:
        saved, current = context["methods"][name], config["methods"][name]
        require(current == dict(checkpoint=dict(path=str(OLD / saved["path"]), sha256=saved["sha256"]),
                                step=saved["step"], kind=saved["kind"], spec=saved["spec"]),
                "Selected historical method identity changed: " + name)
        checked_ref(current["checkpoint"], root)
    for relative, expected in config["code_pins"].items():
        require(Path(relative).suffix == ".py" and sha(safe_path(relative, root)) == expected,
                "Pinned executable source changed: " + relative)
        if Path(relative).is_relative_to(LEGACY_CODE):
            original = str(Path(relative).relative_to(LEGACY_CODE))
            require(context["code_files"].get(original) == expected, "Archive differs from historical selected code")
    for relative, expected in config["model_files"].items():
        require(sha(safe_path(relative, root)) == expected, "Pinned model file changed: " + relative)
    require(set(config["model_directories"]) == {"source", "target"}, "Source/target directories required")
    for role in ("source", "target"):
        require(config["model_directories"][role] == str(OLD / "input-snapshot/models" / role), "Wrong frozen model location")
        directory = safe_path(config["model_directories"][role], root)
        physical = {str(p.resolve().relative_to(root.resolve())) for p in directory.rglob("*") if p.is_file()}
        require(physical and physical <= set(config["model_files"]), "Unpinned local model/tokenizer file")
    rows, guard, native = read_inputs(config, root)
    return rows, guard, native, context


def load_archived_modules(root=ROOT):
    """Import exact old files under a distinct package; no current math shadowing."""
    folder = common.project_path(str(LEGACY_CODE / "src/cis6200_llm_research/handoff"), root)
    package_name = "_legacy_same135_archived"
    package = ModuleType(package_name)
    package.__path__ = [str(folder)]
    sys.modules[package_name] = package
    loaded = {}
    for name in ("common", "models", "baselines"):
        spec = importlib.util.spec_from_file_location(package_name + "." + name, folder / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded["models"], loaded["baselines"]


def load_selected_method(name, config, context, baselines, torch, root=ROOT):
    """Reconstruct only inference states, including CacheLink's pinned CFM base."""
    require(name in METHODS, "Unregistered method")
    spec = config["methods"][name]
    payload = torch.load(checked_ref(spec["checkpoint"], root), map_location="cpu", weights_only=True, mmap=True)
    require(payload["schema"] == 1 and payload["name"] == name and payload["step"] == spec["step"] and
            payload["kind"] == spec["kind"] and payload["spec"] == spec["spec"] and
            payload["config"] == context["config"], "Historical checkpoint payload identity changed")
    state = payload["state"]
    require(state and all(isinstance(t, torch.Tensor) and t.dtype == torch.float32 and
                         bool(torch.isfinite(t).all()) for t in state.values()), "Finite FP32 historical state required")
    if spec["kind"] == "affine":
        module = baselines.AffineMap(**spec["spec"])
        module.load_state_dict(state, strict=True)
    else:
        require(name == "cachelink" and spec["kind"] == "cachelink" and
                payload["base_checkpoint"] == "checkpoints/cfm/step-000000.pt", "Wrong CacheLink frozen base")
        require(not any(k.startswith("base.") for k in state), "CacheLink payload must omit its separate frozen base")
        base = load_selected_method("cfm", config, context, baselines, torch, root)
        require(base.spec == spec["spec"]["base"], "CacheLink base spec differs from selected CFM")
        module = baselines.CacheLink(base, spec["spec"]["stem_width"], spec["spec"]["fusion_width"])
        result = module.load_state_dict(state, strict=False)
        expected_missing = {"base." + key for key in base.state_dict()}
        require(not result.unexpected_keys and set(result.missing_keys) == expected_missing,
                "CacheLink non-base state is incomplete")
    # Discard all auxiliary saved tensors without constructing any update state.
    del state, payload
    return module.eval().requires_grad_(False)


def assert_frozen(module):
    require(not module.training and not any(p.requires_grad for p in module.parameters()), "Inference modules must be frozen/eval")


def decode(models, model, tokenizer, suffix_ids, cache):
    assert_frozen(model)
    require(isinstance(model.generation_config.eos_token_id, list) and
            set(model.generation_config.eos_token_id) == set(EOS), "Model stop IDs differ from frozen protocol")
    text, tokens, _, timing = models.generate(model, tokenizer, suffix_ids, cache, 64)
    checked_records([dict(case_id="boundary", answer=text, token_ids=tokens)], ["boundary"])
    return text, tokens, timing


def native_gate(config, rows, reference, b, tokenizer, models, limits):
    by_id = {r["example_id"]: r for r in rows}
    expected = {r["case_id"]: r for r in reference["records"]}
    records = []
    for case_id in config["native_gate_case_ids"]:
        limits.check()
        row = by_id[case_id]
        prefix = models.prefill(b, row["prefix_ids"])
        _, tokens, _ = decode(models, b, tokenizer, row["suffix_ids"], prefix)
        require(tokens == expected[case_id]["token_ids"], "Native-B token parity failed: " + case_id)
        records.append(dict(case_id=case_id, token_ids=tokens, exact_match=True))
        del prefix
    return dict(accepted=True, cases=records, reference=config["native_b_generation"],
                boundary="ordinary native B document prefix then exact question suffix; greedy cap64")


def generate_records(rows, mapper, a, b, tokenizer, models, limits, on_record):
    """Only A reads document during student generation; only suffix enters B."""
    records = []
    for row in rows:
        limits.check()
        for module in (mapper, a, b):
            assert_frozen(module)
        source = models.prefill(a, row["prefix_ids"])
        # Archived mapper removes A RoPE, maps post-key-norm/pre-RoPE content,
        # then applies B RoPE. Never substitute a new post-RoPE map here.
        mapped = mapper(source, a, b)
        text, tokens, timing = decode(models, b, tokenizer, row["suffix_ids"], mapped)
        record = dict(case_id=row["example_id"], answer=text, token_ids=tokens)
        records.append(record)
        on_record(record, timing)
        del source, mapped
    checked_records(records, [r["example_id"] for r in rows])
    return records


def file_ref(path, root=ROOT):
    return dict(path=str(path.resolve().relative_to(root.resolve())), sha256=sha(path))


def generation_manifest(config, config_path, name, records, output, proof, root=ROOT):
    checked_records(records, [r["case_id"] for r in records])
    require(len(records) == 135 and len({r["case_id"] for r in records}) == 135, "Incomplete final generation")
    method = config["methods"][name]
    return dict(schema_version=1, trial_id=name, method=name, step=method["step"], checkpoint=method["checkpoint"],
                generation_code=file_ref(common.project_path("scripts/run_legacy_same135_v2.py", root), root),
                input_identity=config["dev"], output=file_ref(output, root), source_sha256=config["source_cases"]["sha256"],
                prompt_sha256=config["prompt_sha256"], max_new_tokens=64, generated_at=datetime.now(timezone.utc).isoformat(),
                ce_diagnostic=None, records=records, config=file_ref(config_path, root),
                requirements_gate=config["requirements_gate"], frozen_verification=proof,
                fidelity="Frozen bounded local paper-mechanism implementations; unequal historical fitting/objectives; not full paper reproductions",
                coordinate_boundary="archived post-key-norm/pre-RoPE content maps, then target RoPE; ordinary B question/decode")


def execute(args, config, validated, config_path, root=ROOT):
    campaign = common.project_path(config["campaign_root"], root)
    campaign.mkdir(parents=True, exist_ok=True)
    limits = common.JobLimits(campaign, dict(config["limits"], pt_bytes=0))
    limits.check()
    lock_path = root / "results/handoff/.compute.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    attempt = campaign / "jobs" / args.method / "attempts" / args.attempt
    models, before, mapper, adapter_before, torch = [], None, None, None, None
    handlers = {}
    created = False
    config_digest = sha(config_path)
    rows, guard, reference, context = validated

    def event(stage, **values):
        record = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), method=args.method)
        record.update(values)
        with (attempt / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        write_json(attempt / "status.json", record)
        print(json.dumps(record, allow_nan=False), flush=True)

    def interrupted(signum, frame):
        raise InterruptedError("Signal " + str(signum))

    def verify_frozen():
        require(before is not None and before == [common.state_hash(m, torch) for m in models], "Frozen model tensors changed")
        require(adapter_before is not None and common.state_hash(mapper, torch) == adapter_before, "Frozen method tensors changed")
        require(sha(config_path) == config_digest, "Config changed during execution")
        validate_config(config, root)
        return dict(models_and_buffers_unchanged=True, physical_files_and_code_unchanged=True,
                    frozen_model_parameter_buffer_hashes=before, adapter_parameters_and_buffers_unchanged=True,
                    adapter_parameter_buffer_hash=adapter_before, config_sha256=config_digest)

    try:
        attempt.mkdir(parents=True, exist_ok=False)
        created = True
        limits.check()
        for relative in config["code_pins"]:
            target = attempt / "code" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(safe_path(relative, root), target)
        shutil.copy2(config_path, attempt / "config.json")
        write_json(attempt / "identity.json", dict(config_sha256=config_digest, method=args.method,
                   checkpoint=config["methods"][args.method], dev=config["dev"], code_pins=config["code_pins"],
                   model_files=config["model_files"], inference_only=True))
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
            handlers[signum] = signal.signal(signum, interrupted)
        signal.setitimer(signal.ITIMER_REAL, max(0.01, config["limits"]["max_wall_seconds"] -
                                              (time.monotonic() - limits.started)))
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        legacy_models, baselines = load_archived_modules(root)
        torch = legacy_models.torch
        require(torch.backends.mps.is_available(), "MPS required; no real-model CPU fallback")
        torch.set_num_threads(4)
        # Recheck pins under the compute lock before model/checkpoint loading.
        validate_config(config, root)
        event("loading", inference_only=True)
        models = [legacy_bounded_loader.load_frozen_model(safe_path(config["model_directories"][role], root), legacy_models, torch)
                  for role in ("source", "target")]
        a, b = models
        before = common.verify_initial_model_hashes(config, models, torch)
        tokenizers = [legacy_models.AutoTokenizer.from_pretrained(safe_path(config["model_directories"][role], root),
                      local_files_only=True, trust_remote_code=False) for role in ("source", "target")]
        require(tokenizers[0].get_vocab() == tokenizers[1].get_vocab() and
                tokenizers[0].chat_template == tokenizers[1].chat_template, "Tokenizer vocabulary/template mismatch")
        tokenizer = tokenizers[1]
        mapper = load_selected_method(args.method, config, context, baselines, torch, root).to("mps")
        adapter_before = common.state_hash(mapper, torch)
        with torch.inference_mode():
            gate = native_gate(config, rows, reference, b, tokenizer, legacy_models, limits)
            write_json(attempt / "native-parity.json", gate)
            event("native_gate_passed", cases=len(gate["cases"]))
            def on_record(record, timing):
                write_json(attempt / "predictions" / (record["case_id"] + ".json"), dict(record, timing=timing,
                           b_article_prefill=False, inference_only=True, native_gate_passed=True))
                event("prediction", case_id=record["case_id"])
            records = generate_records(rows, mapper, a, b, tokenizer, legacy_models, limits, on_record)
        limits.check()
        proof = verify_frozen()
        write_json(attempt / "frozen-verification.json", proof)
        # Scorer-visible outputs exist only after complete ordered coverage and
        # final model/buffer/file/code verification. Partial predictions stay.
        output = attempt / "raw-generation.json"
        write_json(output, dict(records=records, inference_only=True))
        jsonl = attempt / "answers.jsonl"
        temporary = jsonl.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
        temporary.replace(jsonl)
        manifest = generation_manifest(config, config_path, args.method, records, output, proof, root)
        write_json(attempt / "generation-manifest.json", manifest)
        limits.check()
        result = dict(status="generation_complete", method=args.method, questions=len(records), documents=32,
                      quality_status="pending_external_grading", inference_only=True,
                      generation_manifest=str((attempt / "generation-manifest.json").relative_to(root)),
                      elapsed_seconds=time.monotonic() - limits.started, **proof)
        write_json(attempt / "summary.json", result)
        event("complete", **result)
        return result
    except BaseException as exc:
        if created:
            failure = dict(status="interrupted" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed",
                           exception_type=type(exc).__name__, message=str(exc),
                           elapsed_seconds=time.monotonic() - limits.started)
            # A failed attempt never publishes a scorer-visible completed result.
            for name in ("generation-manifest.json", "raw-generation.json", "answers.jsonl", "summary.json"):
                path = attempt / name
                if path.exists():
                    path.rename(attempt / ("UNACCEPTED-" + name))
            if before is not None and adapter_before is not None:
                try:
                    failure["frozen_verification"] = verify_frozen()
                except BaseException as checking:
                    failure["frozen_verification_error"] = str(checking)
            write_json(attempt / "FAILED.json", failure)
            event("failed", **failure)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approval-sha256")
    args = parser.parse_args(argv)
    require(args.attempt and all(c.isalnum() or c in "-_" for c in args.attempt), "Safe exclusive attempt ID required")
    config_path = safe_path(args.config)
    require(config_path.is_relative_to(common.project_path(str(CAMPAIGN))), "Config must belong to this new campaign")
    config = json.loads(config_path.read_text())
    validated = validate_config(config)
    if not args.execute:
        print(json.dumps(dict(status="validated_unrun", method=args.method, config_sha256=sha(config_path),
                              questions=len(validated[0]), inference_only=True, sealed_test_opened=False)))
        return
    require(args.approval_sha256 == sha(config_path), "Explicit reviewed configuration digest required")
    execute(args, config, validated, config_path)


if __name__ == "__main__":
    main()
