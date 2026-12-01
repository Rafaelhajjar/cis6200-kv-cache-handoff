"""Bounded matched identity/SiLU residual cache maps; ordinary native-B decode.

Import and dry validation are stdlib-only. Only the explicitly approved execute
path imports torch/models. This runner never selects a checkpoint or reads test.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_lazy_accuracy_v2 as common

CAMPAIGN = common.CAMPAIGN
PLANNED_STEPS = (360, 720)
TRIALS = {"materialized_linear": "identity", "materialized_silu": "silu"}
SEED = 62002911
REQUIRED_CODE = tuple(dict.fromkeys(common.REQUIRED_CODE + (
    "scripts/run_materialized_accuracy_v2.py", "scripts/run_autoresearch_qa.py")))
require, sha, project_path, pinned = common.require, common.sha, common.project_path, common.pinned
write_json, manifest_inputs = common.write_json, common.manifest_inputs


def assert_frozen(model):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "Both language models must be frozen and in eval mode")


def make_mapper(torch, source_config, target_config, dense_state, activation, rank=32, seed=SEED):
    """Create a row-vector xW+b + phi(xD+bd)U+bu map per layer and K/V.

    K is already post-key-norm/post-RoPE; no extra rotation is applied. Every
    source head at the same layer participates. All six parameter groups train.
    Zero U/bu gives the exact dense warmstart for either activation.
    """
    require(activation in {"identity", "silu"} and type(rank) is int and rank > 0, "Invalid residual activation/rank")
    for config in [source_config, target_config]:
        require(config.model_type == "qwen3" and not config.use_sliding_window and
                all(x == "full_attention" for x in config.layer_types), "Dense full-attention Qwen3 only")
    layers = target_config.num_hidden_layers
    require(source_config.num_hidden_layers == layers, "Same-layer mapping needs equal layer counts")
    hs, ds = source_config.num_key_value_heads, source_config.head_dim
    ht, dt = target_config.num_key_value_heads, target_config.head_dim
    din, dout = hs * ds, ht * dt
    state = {k.removeprefix("mapper."): v for k, v in dense_state.items()}
    expected = {f"{kind}.{i}" for kind in ["weights", "biases"] for i in range(2 * layers)}
    require(set(state) == expected, "Warmstart must contain only the existing dense mapper weights/biases")

    class MaterializedResidualMap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.activation, self.rank, self.seed = activation, rank, seed
            self.source_heads, self.source_dim = hs, ds
            self.target_heads, self.target_dim, self.layers = ht, dt, layers
            self.weights, self.biases = torch.nn.ParameterList(), torch.nn.ParameterList()
            self.down, self.down_bias, self.up, self.up_bias = (torch.nn.ParameterList() for _ in range(4))
            generator = torch.Generator(device="cpu").manual_seed(seed)
            for i in range(2 * layers):
                w, b = state[f"weights.{i}"], state[f"biases.{i}"]
                require(tuple(w.shape) == (1, din, dout) and tuple(b.shape) == (1, 1, dout), "Dense warmstart geometry differs")
                require(w.dtype == b.dtype == torch.float32 and bool(torch.isfinite(w).all()) and bool(torch.isfinite(b).all()), "Finite FP32 warmstart required")
                self.weights.append(torch.nn.Parameter(w.detach().cpu().clone()))
                self.biases.append(torch.nn.Parameter(b.detach().cpu().clone()))
                self.down.append(torch.nn.Parameter(torch.randn(din, rank, generator=generator) / math.sqrt(din)))
                self.down_bias.append(torch.nn.Parameter(torch.zeros(rank)))
                self.up.append(torch.nn.Parameter(torch.zeros(rank, dout)))
                self.up_bias.append(torch.nn.Parameter(torch.zeros(dout)))

        def forward(self, cache, source_model=None, target_model=None):
            for model in [source_model, target_model]:
                if model is not None:
                    assert_frozen(model)
            require(len(cache) == self.layers, "Every source layer is required")
            batch, _, n, _ = cache[0][0].shape
            require(n > 0, "Nonempty source cache required")
            result = []
            for layer, pair in enumerate(cache):
                translated = []
                for kind, value in enumerate(pair):
                    i = 2 * layer + kind
                    require(tuple(value.shape) == (batch, hs, n, ds) and value.dtype == self.weights[i].dtype and
                            value.device == self.weights[i].device, "Source cache geometry/device/dtype differs")
                    x = value.detach().transpose(1, 2).reshape(batch, n, din)
                    base = torch.bmm(x, self.weights[i].expand(batch, -1, -1)) + self.biases[i]
                    hidden = x @ self.down[i] + self.down_bias[i]
                    if self.activation == "silu":
                        hidden = torch.nn.functional.silu(hidden)
                    y = base + hidden @ self.up[i] + self.up_bias[i]
                    translated.append(y.reshape(batch, n, ht, dt).transpose(1, 2))
                require(len(translated) == 2, "Each cache layer requires K and V")
                result.append(tuple(translated))
            return tuple(result)

    return MaterializedResidualMap()


def gold_objective(mapper, a, b, row, source, helpers, torch):
    """Actual differentiable materialization followed by ordinary native B."""
    assert_frozen(a)
    assert_frozen(b)
    require(row["suffix_ids"] and row["gold_ids"], "Nonempty question and gold+EOS required")
    mapped = mapper(source, a, b)
    out = helpers.continue_logits(b, row["suffix_ids"] + row["gold_ids"][:-1], mapped)
    selected = out.logits[:, len(row["suffix_ids"]) - 1:]
    labels = torch.tensor([row["gold_ids"]], dtype=torch.long, device=b.device)
    require(tuple(selected.shape[:2]) == tuple(labels.shape), "Gold+EOS logit alignment differs")
    loss = torch.nn.functional.cross_entropy(selected.reshape(-1, selected.shape[-1]), labels.reshape(-1))
    return loss, selected


def generate_answer(mapper, a, b, row, source, tokenizer, helpers):
    """Materialize exactly once, then pass only the question suffix to native B."""
    helpers.synchronize(b.device)
    begun = time.perf_counter()
    mapped = mapper(source, a, b)
    helpers.synchronize(b.device)
    materialization_seconds = time.perf_counter() - begun
    text, tokens, _, timing = helpers.native_generate(b, tokenizer, row["suffix_ids"], mapped, 64)
    require(isinstance(text, str) and 0 < len(tokens) <= 64 and all(type(t) is int and t >= 0 for t in tokens), "Invalid/capped native generation output")
    return text, tokens, timing, materialization_seconds


def generation_gate(config, rows, guard, root=ROOT):
    """Validate source-only rubric before any development answer is generated."""
    forbidden = set(guard["denied"].get("paths", []))
    for name in ["source_cases", "requirements_gate"]:
        require(name in config, "Generation requires frozen source_cases and requirements_gate pins")
        require(config[name]["path"] not in forbidden, "Sealed test payload cannot be opened")
    source_path = pinned(config["source_cases"], root)
    source = json.loads(source_path.read_text())
    require(source["schema_version"] == 1 and source["split"] == "dev", "Development source-only pack required")
    source_cases = {c["case_id"]: c for c in source["cases"]}
    require(len(source_cases) == len(source["cases"]) and set(source_cases) == {r["example_id"] for r in rows}, "Source case IDs differ from guarded development")
    for row in rows:
        case = source_cases[row["example_id"]]
        require(set(case) == {"case_id", "document_id", "source", "question"}, "Source-only pack cannot contain reference answers")
        require(case["document_id"] == row["document_id"] and case["source"] == row["context_text"] and
                case["question"] == row["question"], "Source question/context differs from guarded input")
    requirements_path = pinned(config["requirements_gate"], root)
    rubric = json.loads(requirements_path.read_text())
    require(rubric["source_sha256"] == sha(source_path) and rubric["frozen_before_candidates"] is True and
            rubric["audit"]["accepted"] is True and rubric["audit"]["reviewer_id"], "Source-only requirements are not audited and frozen")
    frozen = datetime.fromisoformat(rubric["frozen_at"].replace("Z", "+00:00"))
    require(frozen.tzinfo is not None and frozen <= datetime.now(timezone.utc), "Invalid/future rubric freeze timestamp")
    eligible = config["evaluation"].get("eligible_case_ids", [r["example_id"] for r in rows])
    require(eligible and len(eligible) == len(set(eligible)) and set(eligible) <= set(source_cases), "Invalid frozen eligible generation IDs")
    rubric_ids = [c["case_id"] for c in rubric["cases"]]
    require(len(rubric_ids) == len(set(rubric_ids)) and set(rubric_ids) == set(eligible), "Requirements differ from frozen generation cases")
    for case in rubric["cases"]:
        require(case["requirements"], "Every eligible question needs asked-fact requirements")
        for requirement in case["requirements"]:
            require(requirement["evidence_quotes"] and all(q and q in source_cases[case["case_id"]]["source"] for q in requirement["evidence_quotes"]), "Requirement quote not found in source")
    return [r for r in rows if r["example_id"] in set(eligible)]


def validate_config(config, root=ROOT, verify_files=True, mode="train"):
    require(config["campaign_root"] == str(CAMPAIGN), "Wrong campaign destination")
    require(config.get("device") == "mps" and config.get("dtype") == "float32", "Only frozen FP32/MPS execution")
    require(set(config["trials"]) == set(TRIALS), "Exactly the matched materialized identity/SiLU pair is authorized")
    for name, activation in TRIALS.items():
        recipe = config["trials"][name]
        require(recipe["activation"] == activation and recipe["rank"] == 32 and recipe["seed"] == SEED and
                recipe["learning_rate"] == 1e-4, "Matched activation/rank32/seed/LR recipe changed")
        require(recipe["objective"] == "gold_ce", "Materialized trials use gold CE only, no teacher")
    train = config["training"]
    require(train["steps"] == 720 and train["gradient_clip"] == 1.0 and train["weight_decay"] == 0.0,
            "Bounded matched training recipe changed")
    require(0 < train["cpu_cache_bytes"] <= 512 * 1024 ** 2, "CPU source cache exceeds 512 MiB")
    require(config["evaluation"]["max_new_tokens"] == 64 and config["checkpoint_selection"] == "external_grounded_accuracy", "Only external grounded-accuracy selection and 64-token cap")
    require(isinstance(config["prompt_sha256"], str) and len(config["prompt_sha256"]) == 64, "Pinned prompt SHA256 required")
    require(config["warmstart"]["step"] == 120, "Use the fixed old dense best120 warmstart")
    limits = config["limits"]
    require(0 < limits["max_wall_seconds"] <= 7200 and limits["min_free_bytes"] == 4 * common.GIB and
            0 < limits["campaign_bytes"] <= 4.5 * common.GIB and 0 < limits["pt_bytes"] <= 4.25 * common.GIB,
            "Campaign/time/disk budget exceeds authorization")
    require(config.get("frozen_model_state_hashes") == list(common.FROZEN_MODEL_STATE_HASHES),
            "Pinned frozen model parameter/buffer hashes are required")
    require(set(REQUIRED_CODE) <= set(config["code_pins"]), "Missing executable source pins")
    for role in ["source", "target"]:
        directory = project_path(config["model_directories"][role], root)
        require(any(project_path(p, root).is_relative_to(directory) for p in config["model_files"]), "Missing pinned model files")
    if not verify_files:
        return None
    for path, expected in config["code_pins"].items():
        require(sha(project_path(path, root)) == expected, "Executable source changed: " + path)
    inputs, guard = manifest_inputs(config, root)
    require(config["warmstart"]["path"] not in set(guard["denied"].get("paths", [])), "Sealed test payload cannot be opened")
    pinned(config["warmstart"], root)
    if mode == "generate":
        inputs["dev"] = generation_gate(config, inputs["dev"], guard, root)
    return inputs, guard


def cpu_tree(value, torch):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v, torch) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v, torch) for v in value)
    return value


def snapshot(mapper, optimizer, identity, step, torch, weight_checkpoint=None, root=ROOT):
    result = dict(identity=identity, step=step,
                  resumable=True,
                  checkpoint_selection="external_grounded_accuracy", quality_status="pending_external_grading")
    if weight_checkpoint is None:
        result["state"] = cpu_tree(mapper.state_dict(), torch)
    else:
        result["state_checkpoint"] = common.file_ref(weight_checkpoint, root=root)
    if optimizer is not None:
        result.update(optimizer=cpu_tree(optimizer.state_dict(), torch), rng_cpu=torch.get_rng_state(),
                      rng_python=random.getstate(), rng_mps=torch.mps.get_rng_state() if torch.backends.mps.is_available() else None)
    return result


def restore(mapper, optimizer, saved, identity, torch, trial=None, root=ROOT):
    require(saved["identity"] == identity and type(saved["step"]) is int and 0 <= saved["step"] <= 720, "Resume identity/step differs")
    require(saved.get("resumable", True) is True, "Interrupted snapshot is forensic only, not a completed update boundary")
    mapper.load_state_dict(common.load_snapshot_state(saved, trial, torch, root=root), strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng_cpu"])
    random.setstate(saved["rng_python"])
    if saved["rng_mps"] is not None:
        require(torch.backends.mps.is_available(), "Cannot restore MPS RNG without MPS")
        torch.mps.set_rng_state(saved["rng_mps"])
    return saved["step"]


def generation_manifest(config, config_path, trial_id, step, checkpoint, records, output_path, root=ROOT):
    """Scorer-v1 provenance; raw output contains exactly the same record list."""
    ref = lambda p: {"path": str(p.relative_to(root)), "sha256": sha(p)}
    manifest = dict(schema_version=1, trial_id=trial_id, method=trial_id, step=step,
                    checkpoint=ref(checkpoint), generation_code=ref(project_path("scripts/run_materialized_accuracy_v2.py", root)),
                    input_identity={k: config["guarded_dev_identity"][k] for k in ["path", "sha256"]}, output=ref(output_path),
                    source_sha256=config["source_cases"]["sha256"], prompt_sha256=config["prompt_sha256"],
                    max_new_tokens=64, generated_at=datetime.now(timezone.utc).isoformat(), ce_diagnostic=None,
                    records=records, config=ref(config_path), requirements_gate=config["requirements_gate"],
                    warmstart=config["warmstart"], initialization=config["trials"][trial_id])
    return manifest


def execute(args, config, inputs, guard, config_path):
    import run_no_distillation_comparison as helpers
    from run_autoresearch_qa import SourceCache
    torch = helpers.torch
    require(torch.backends.mps.is_available(), "MPS required; no real-model CPU fallback")
    campaign = project_path(config["campaign_root"])
    campaign.mkdir(parents=True, exist_ok=True)
    limits = common.JobLimits(campaign, config["limits"])
    trial = campaign / "materialized-jobs-v2" / args.trial
    trial.mkdir(parents=True, exist_ok=True)
    attempt = trial / "attempts" / args.attempt
    attempt.mkdir(parents=True, exist_ok=False)
    recipe = config["trials"][args.trial]
    identity = dict(config_sha256=sha(config_path), trial_id=args.trial, recipe=recipe,
                    warmstart=config["warmstart"], guard=config["guard"], code_pins=config["code_pins"],
                    model_files=config["model_files"], architecture="same-layer full-head post-RoPE materialized affine plus matched rank32 residual; native B; frozen A/B")
    identity_file = trial / "identity.json"
    if identity_file.exists():
        require(json.loads(identity_file.read_text()) == identity, "Trial identity changed")
    else:
        write_json(identity_file, identity)
    def event(stage, **values):
        record = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), trial_id=args.trial, mode=args.mode, **values)
        with (attempt / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        write_json(attempt / "status.json", record)
        print(json.dumps(record, allow_nan=False), flush=True)
    for relative in config["code_pins"]:
        target = attempt / "code" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project_path(relative), target)
    shutil.copy2(config_path, attempt / "config.json")
    models, before = [], None
    mapper = optimizer = None
    step = 0
    training_boundary_safe = False
    lock = (ROOT / "results/handoff/.compute.lock").open("a")
    handlers = {}
    def interrupted(signum, frame):
        raise InterruptedError("Signal " + str(signum))
    for signum in [signal.SIGINT, signal.SIGTERM]:
        handlers[signum] = signal.signal(signum, interrupted)
    def verify_frozen():
        require(before == [common.state_hash(m, torch) for m in models], "Frozen model parameters/buffers changed")
        for path, expected in {**config["model_files"], **config["code_pins"]}.items():
            require(sha(project_path(path)) == expected, "Pinned model/code file changed")
        for spec in [config["warmstart"], config["guard"], guard["allowed"]["train"], guard["allowed"]["dev"]]:
            pinned(spec)
        if args.mode == "generate":
            pinned(config["source_cases"])
            pinned(config["requirements_gate"])
        return dict(models_and_buffers_unchanged=True, physical_files_and_code_unchanged=True,
                    frozen_model_parameter_buffer_hashes=before)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        limits.check()
        for path, expected in config["model_files"].items():
            require(sha(project_path(path)) == expected, "Pinned model file changed")
        torch.set_num_threads(4)
        torch.manual_seed(recipe["seed"])
        random.seed(recipe["seed"])
        models = [common.load_frozen_model(project_path(config["model_directories"][role]), helpers, torch)
                  for role in ["source", "target"]]
        a, b = models
        before = common.verify_initial_model_hashes(config, models, torch)
        tokenizer = helpers.AutoTokenizer.from_pretrained(project_path(config["model_directories"]["target"]), local_files_only=True)
        if args.mode == "train":
            common.verify_labels(inputs["train"], tokenizer)
        warm = torch.load(pinned(config["warmstart"]), map_location="cpu", weights_only=True)
        require(warm["step"] == 120, "Warmstart payload is not fixed dense best120")
        mapper = make_mapper(torch, a.config, b.config, warm["state"], recipe["activation"], 32, recipe["seed"]).to("mps")
        del warm
        cache = SourceCache(a, config["training"]["cpu_cache_bytes"])
        write_json(attempt / "environment.json", dict(torch=torch.__version__, python=sys.version, device="mps", dtype="float32",
                   mapper_parameters=sum(p.numel() for p in mapper.parameters()), frozen_model_parameter_buffer_hashes=before,
                   reader="ordinary native B with once-materialized prefix", activation=recipe["activation"], rank=32,
                   data_counts={k: dict(questions=len(v), documents=len({r["document_id"] for r in v})) for k, v in inputs.items()}))
        event("created", quality_status="pending_external_grading", identity=identity)
        if args.mode == "train":
            optimizer = torch.optim.AdamW(mapper.parameters(), lr=1e-4, weight_decay=0.0)
            if args.resume:
                resume_path = project_path(args.resume)
                require(resume_path.is_relative_to(trial) and resume_path.name in {"latest.pt", "interrupted.pt"}, "Resume only this trial's saved optimizer snapshot")
                receipt = json.loads(resume_path.with_name(resume_path.name + ".json").read_text())
                require(sha(resume_path) == receipt["sha256"], "Resume snapshot hash changed")
                step = restore(mapper, optimizer, torch.load(resume_path, map_location="cpu", weights_only=True), identity, torch, trial=trial)
            else:
                require(not (trial / "latest.pt").exists(), "Existing fit requires explicit resume")
            require(step < args.until, "Already at/beyond requested step")
            training_boundary_safe = True
            order = common.document_order(inputs["train"], 720, SEED)
            schedule = [dict(step=i + 1, example_id=r["example_id"], document_id=r["document_id"]) for i, r in enumerate(order)]
            if (trial / "schedule.json").exists():
                require(json.loads((trial / "schedule.json").read_text()) == schedule, "Deterministic schedule changed")
            else:
                write_json(trial / "schedule.json", schedule)
            for index in range(step, args.until):
                limits.check(reserve_seconds=30)
                training_boundary_safe = False
                row = order[index]
                mapper.train()
                optimizer.zero_grad(set_to_none=True)
                source = cache.get(row)
                loss, logits = gold_objective(mapper, a, b, row, source, helpers, torch)
                require(bool(torch.isfinite(loss)), "Nonfinite gold CE")
                loss.backward()
                require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in mapper.parameters()), "Missing/nonfinite mapper gradient")
                norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                step = index + 1
                training_boundary_safe = True
                event("update", step=step, example_id=row["example_id"], document_id=row["document_id"], gold_ce=float(loss.detach().cpu()),
                      gradient_norm=float(norm.cpu()), actual_gold_tokens=len(row["gold_ids"]), elapsed_seconds=time.monotonic() - limits.started)
                del source, loss, logits
                if step in PLANNED_STEPS:
                    checkpoint = trial / "checkpoints" / f"step-{step:06d}.pt"
                    require(not checkpoint.exists(), "Planned checkpoint already exists")
                    common.pt_save(checkpoint, snapshot(mapper, None, identity, step, torch), torch, limits)
                    common.pt_save(trial / "latest.pt", snapshot(mapper, optimizer, identity, step, torch, checkpoint), torch, limits)
                if step % 10 == 0:
                    torch.mps.empty_cache()
            result = dict(status="training_complete", step=step, quality_status="pending_external_grading",
                          actual_exposures=dict(documents=dict(Counter(r["document_id"] for r in order[:step])),
                                                questions=dict(Counter(r["example_id"] for r in order[:step]))))
        else:
            step = 0 if args.checkpoint == "warmstart" else int(args.checkpoint)
            checkpoint = pinned(config["warmstart"])
            if step:
                checkpoint = trial / "checkpoints" / f"step-{step:06d}.pt"
                receipt = json.loads(checkpoint.with_name(checkpoint.name + ".json").read_text())
                require(sha(checkpoint) == receipt["sha256"], "Generation checkpoint hash changed")
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                require(saved["identity"] == identity and saved["step"] == step, "Generation checkpoint identity differs")
                mapper.load_state_dict(saved["state"], strict=True)
                del saved
            mapper.eval().requires_grad_(False)
            adapter_before = common.state_hash(mapper, torch)
            records = []
            with torch.no_grad():
                for row in inputs["dev"]:
                    limits.check()
                    source = cache.get(row)
                    text, tokens, timing, materialization_seconds = generate_answer(mapper, a, b, row, source, tokenizer, helpers)
                    record = dict(case_id=row["example_id"], answer=text, token_ids=tokens)
                    records.append(record)
                    write_json(attempt / "predictions" / (row["example_id"] + ".json"),
                               dict(record, document_id=row["document_id"], materialization_seconds=materialization_seconds,
                                    timing=timing, b_article_prefill=False, reader="ordinary native B", quality_status="pending_external_grading"))
                    del source
                    event("prediction", step=step, example_id=row["example_id"])
            require(common.state_hash(mapper, torch) == adapter_before, "Generation changed mapper")
            output = attempt / "raw-generation.json"
            write_json(output, dict(records=records, identity=identity, step=step))
            config_for_manifest = dict(config, guarded_dev_identity=guard["allowed"]["dev"])
            manifest = generation_manifest(config_for_manifest, config_path, args.trial, step, checkpoint, records, output)
            result = dict(status="generation_complete", step=step, questions=len(records), quality_status="pending_external_grading",
                          generation_manifest=str((attempt / "generation-manifest.json").relative_to(ROOT)))
        result.update(verify_frozen(), elapsed_seconds=time.monotonic() - limits.started)
        if args.mode == "generate":
            manifest["frozen_verification"] = {key: result[key] for key in ["models_and_buffers_unchanged", "physical_files_and_code_unchanged", "frozen_model_parameter_buffer_hashes"]}
            write_json(attempt / "generation-manifest.json", manifest)
        write_json(attempt / "summary.json", result)
        event("complete", **result)
        return result
    except BaseException as exc:
        failure = dict(status="interrupted" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed",
                       exception_type=type(exc).__name__, message=str(exc), step=step)
        if args.mode == "train" and mapper is not None and optimizer is not None:
            try:
                interrupted_state = snapshot(mapper, optimizer, identity, step, torch)
                interrupted_state["resumable"] = training_boundary_safe
                common.pt_save(attempt / "interrupted.pt", interrupted_state, torch, limits)
                failure["interrupt_snapshot"] = str((attempt / "interrupted.pt").relative_to(ROOT))
                failure["interrupt_snapshot_resumable"] = training_boundary_safe
            except BaseException as saving:
                failure["interrupt_snapshot_error"] = str(saving)
        if before is not None:
            try:
                failure["frozen_verification"] = verify_frozen()
            except BaseException as checking:
                failure["frozen_verification_error"] = str(checking)
        write_json(attempt / "FAILED.json", failure)
        event("failed", **failure)
        raise
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["train", "generate"], required=True)
    parser.add_argument("--trial", choices=list(TRIALS), required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--until", type=int, choices=PLANNED_STEPS, default=720)
    parser.add_argument("--checkpoint", choices=["warmstart", "360", "720"], default="warmstart")
    parser.add_argument("--resume")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approval-sha256")
    args = parser.parse_args(argv)
    require(args.attempt and all(c.isalnum() or c in "-_" for c in args.attempt), "Safe exclusive attempt ID required")
    require(args.mode == "train" or not args.resume, "Resume belongs to training only")
    config_path = project_path(args.config)
    config = json.loads(config_path.read_text())
    inputs, guard = validate_config(config, mode=args.mode)
    if not args.execute:
        print(json.dumps(dict(status="validated_unrun", config_sha256=sha(config_path), trial_id=args.trial,
                              mode=args.mode, sealed_test_opened=False, checkpoint_selection="external_grounded_accuracy")))
        return
    require(args.approval_sha256 == sha(config_path), "Root must approve exact reviewed configuration digest")
    execute(args, config, inputs, guard, config_path)


if __name__ == "__main__":
    main()
