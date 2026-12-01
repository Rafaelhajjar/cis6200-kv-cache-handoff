"""Common frozen-model training/evaluation for the four architecture proposals.

Importing or --validate-only never loads models or launches an experiment.
Architectures own their compiled state and continuation reader. The same teacher,
document splits, checkpoint rule, controls and accounting apply to all four.
"""
import argparse
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
import fcntl
import gc
import importlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import yaml

from .common import ROOT, atomic_json, digest, environment, memory, model_flops, timed
from .data import audit, score, summarize
from .models import cache_bytes, continue_logits, kl, load_pair, prefill, synchronize, unpack
from .still_experiment import event, file_hash, stage

ARCHITECTURES = ("error_transport", "boundary_reentry", "routed_lazy", "distribution_memory")


def project_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Input/output path must stay inside the project")
    return path


def module_name(cfg):
    name = cfg["architecture"]["name"]
    if name not in ARCHITECTURES:
        raise ValueError("Unknown architecture")
    expected = "cis6200_llm_research.handoff.architecture_" + name
    if cfg["architecture"].get("module", expected) != expected:
        raise ValueError("Architecture name and implementation module differ")
    return expected


def validate_inputs(cfg):
    module_name(cfg)
    for role in ("source", "target"):
        revision = cfg[role]["revision"]
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Model revisions must be pinned commit hashes")
    for key in ("steps", "checkpoint_every"):
        if type(cfg["training"][key]) is not int or cfg["training"][key] < 1:
            raise ValueError("Training steps and checkpoint interval must be positive integers")
    rate = cfg["training"]["learning_rate"]
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if cfg["generation"]["max_new_tokens"] < 1 or cfg["evaluation"]["timing_repetitions"] < 1:
        raise ValueError("Generation length and timing repetitions must be positive")
    training = json.loads(project_path(cfg["data"]["training_manifest"]).read_text())
    rows = [json.loads(line) for line in project_path(cfg["data"]["evaluation_manifest"]).read_text().splitlines() if line.strip()]
    audit(rows)
    if not rows or any(row["split"] != "dev" or not row["answerable"] for row in rows):
        raise ValueError("Only fixed answerable development examples are permitted")
    if any(row["tokenizer_revision"] != cfg["target"]["revision"] for row in rows):
        raise ValueError("Evaluation tokenizer revision differs")
    groups = {}
    for split in ("fit", "validation"):
        if not training[split]:
            raise ValueError("Empty training/validation split")
        groups[split] = {row["document_id"] for row in training[split]}
        if groups[split] != set(training[split + "_documents"]):
            raise ValueError("Training document manifest mismatch")
        for row in training[split]:
            for key in ("prefix_ids", "query_ids", "continuation_ids"):
                if not row[key] or any(type(v) is not int or v < 0 for v in row[key]):
                    raise ValueError("Training requires nonempty token ID sequences")
    if groups["fit"] & groups["validation"] or (groups["fit"] | groups["validation"]) & {r["document_id"] for r in rows}:
        raise ValueError("Document leakage between fit, validation and evaluation")
    if any(not row["prefix_ids"] or not row["suffix_ids"] for row in rows):
        raise ValueError("Evaluation prompts must be pretokenized")
    return training, rows


def implementation(cfg):
    return importlib.import_module(module_name(cfg))


def build(cfg, a, b):
    bridge = implementation(cfg).build_bridge(a, b, cfg["architecture"].get("settings", {})).to(b.device)
    frozen = {id(p) for model in (a, b) for p in model.parameters()}
    if any(id(p) in frozen for p in bridge.parameters()):
        raise ValueError("Frozen language models must not be registered in the adapter")
    if any(p.requires_grad for model in (a, b) for p in model.parameters()):
        raise ValueError("Source and target models must remain frozen")
    if not any(p.requires_grad for p in bridge.parameters()):
        raise ValueError("Architecture has no trainable adapter parameters")
    return bridge


def experiment_identity(cfg):
    # Include the whole small package: reader helpers are part of the experiment.
    files = sorted(Path(__file__).parent.glob("*.py"))
    return dict(config=cfg, training_sha256=file_hash(project_path(cfg["data"]["training_manifest"])),
                evaluation_sha256=file_hash(project_path(cfg["data"]["evaluation_manifest"])),
                code_files={str(p.resolve().relative_to(ROOT.resolve())): file_hash(p) for p in files})


def atomic_checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def rng_state():
    return dict(cpu=torch.get_rng_state(), mps=torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
                python=random.getstate())


def restore_rng(value):
    torch.set_rng_state(value["cpu"])
    if value.get("mps") is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(value["mps"])
    if value.get("python") is not None:
        random.setstate(value["python"])


def read_checkpoint(path, cfg, identity, a, b):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != identity:
        raise ValueError("Checkpoint belongs to another code/config/data identity")
    bridge = build(cfg, a, b)
    bridge.load_state_dict(saved["state"])
    return bridge, saved


def objective(bridge, row, a, b):
    probe = row["query_ids"] + row["continuation_ids"][:-1]
    with torch.no_grad():
        source = prefill(a, row["prefix_ids"])
        native = prefill(b, row["prefix_ids"])
        teacher = continue_logits(b, probe, native).logits[:, len(row["query_ids"]) - 1:].detach()
    state = bridge.compile(source, a, b, row["prefix_ids"])
    logits, _ = bridge.continue_logits(b, probe, state, last_only=False)
    behavior = kl(teacher, logits[:, len(row["query_ids"]) - 1:])
    auxiliary = bridge.auxiliary_loss() if hasattr(bridge, "auxiliary_loss") else None
    if auxiliary is None:
        auxiliary = behavior.new_zeros(())
    if not torch.is_tensor(auxiliary) or auxiliary.numel() != 1:
        raise ValueError("auxiliary_loss must return a scalar tensor or None")
    return behavior + auxiliary, behavior, auxiliary


@torch.no_grad()
def validate(bridge, rows, a, b):
    was_training = bridge.training
    bridge.eval()
    try:
        values = [float(objective(bridge, row, a, b)[1]) for row in rows]
        value = sum(values) / len(values)
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite validation KL")
        return dict(mean_kl=value, example_kl=values)
    finally:
        bridge.train(was_training)


def train(campaign, cfg, identity, training, a, b):
    method = cfg["architecture"]["name"]
    folder = campaign / "checkpoints" / method
    latest = folder / "latest.pt"
    if latest.exists():
        bridge, saved = read_checkpoint(latest, cfg, identity, a, b)
        calibration = saved["calibration"]
        restore_rng(saved["rng"])
    else:
        bridge, saved = build(cfg, a, b), None
        calibration = dict(status="not_required", seconds=0.0)
        if hasattr(bridge, "calibrate"):
            started = time.perf_counter()
            event(campaign, "Architecture calibration started", method=method)
            details = bridge.calibrate(a, b, training["fit"], cfg.get("calibration", {}))
            synchronize(b.device)
            calibration = dict(status="complete", seconds=time.perf_counter() - started, details=details)
            event(campaign, "Architecture calibration completed", method=method, **calibration)
        atomic_json(campaign / "calibration.json", calibration)
    optimizer = torch.optim.AdamW([p for p in bridge.parameters() if p.requires_grad],
                                 lr=cfg["training"]["learning_rate"], weight_decay=0)
    start, history = (saved["step"], saved["history"]) if saved else (0, [])
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
    settings = cfg["training"]
    if start > settings["steps"]:
        raise ValueError("Checkpoint exceeds the requested budget")
    best_path = folder / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None

    def save(step):
        nonlocal best
        metrics = validate(bridge, training["validation"], a, b)
        payload = dict(schema=1, identity=identity, state=bridge.state_dict(), step=step,
                       optimizer=optimizer.state_dict(), history=history, rng=rng_state(), calibration=calibration)
        atomic_checkpoint(latest, payload)
        atomic_json(folder / "latest.json", dict(path=str(latest.relative_to(campaign)), step=step))
        if best is None or metrics["mean_kl"] < best["mean_kl"]:
            atomic_checkpoint(folder / "best.pt", payload)
            best = dict(path=str((folder / "best.pt").relative_to(campaign)), step=step, **metrics)
            atomic_json(best_path, best)
        atomic_json(folder / "learning-curve.json", dict(history=history, best=best, latest_validation=metrics))
        event(campaign, "Checkpoint saved", method=method, step=step, validation_kl=metrics["mean_kl"], best=best)

    if saved is None:
        save(0)
    bridge.train()
    for step in range(start, settings["steps"]):
        synchronize(b.device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        row = training["fit"][step % len(training["fit"])]
        loss, behavior, auxiliary = objective(bridge, row, a, b)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite architecture training loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0, error_if_nonfinite=True))
        optimizer.step()
        synchronize(b.device)
        record = dict(step=step + 1, loss=float(loss.detach()), kl=float(behavior.detach()),
                      auxiliary=float(auxiliary.detach()), phase="continuation_kl", gradient_norm=norm,
                      example_id=row["example_id"], seconds=time.perf_counter() - started)
        history.append(record)
        event(campaign, "Training update", method=method, **record)
        del loss, behavior, auxiliary
        if (step + 1) % settings["checkpoint_every"] == 0 or step + 1 == settings["steps"]:
            save(step + 1)
        if (step + 1) % 10 == 0 and b.device.type == "mps":
            gc.collect()
            torch.mps.empty_cache()
    atomic_json(folder / "complete.json", dict(status="complete", updates=settings["steps"], best=best))


def retained_tensor_bytes(state):
    """Count unique backing tensor storage, including shared source references."""
    visited, storage = set(), {}
    def walk(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if torch.is_tensor(value):
            backing = value.untyped_storage()
            storage[(str(value.device), backing.data_ptr())] = backing.nbytes()
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        elif is_dataclass(value):
            for field in fields(value):
                walk(getattr(value, field.name))
        elif hasattr(value, "__dict__") and not isinstance(value, torch.nn.Module):
            for item in vars(value).values():
                walk(item)
    walk(state)
    return sum(storage.values())


def generate(bridge, model, tokenizer, suffix, state, max_new_tokens):
    synchronize(model.device)
    started = time.perf_counter()
    if bridge is None:
        output = continue_logits(model, suffix, state, last_only=True)
        logits, following = output.logits, unpack(output.past_key_values)
    else:
        logits, following = bridge.continue_logits(model, suffix, state, last_only=True)
    first_token = int(logits[0, -1].argmax())
    synchronize(model.device)
    first_seconds = time.perf_counter() - started
    first_logits = logits[:, -1].detach().float().cpu()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    tokens = []
    token = first_token
    for step in range(max_new_tokens):
        tokens.append(token)
        if token in eos or step + 1 == max_new_tokens:
            break
        if bridge is None:
            output = continue_logits(model, [token], following, last_only=True)
            logits, following = output.logits, unpack(output.past_key_values)
        else:
            logits, following = bridge.continue_logits(model, [token], following, last_only=True)
        token = int(logits[0, -1].argmax())
    synchronize(model.device)
    return tokenizer.decode(tokens, skip_special_tokens=True).strip(), tokens, first_logits, dict(
        query_first_token_seconds=first_seconds, generation_seconds=time.perf_counter() - started,
        final_retained_tensor_bytes=retained_tensor_bytes(following))


@torch.no_grad()
def evaluate(campaign, cfg, identity, rows, a, b, tokenizer):
    from .data import prompt
    method = cfg["architecture"]["name"]
    methods = ["native", "no_context", "reinject", method]
    best = json.loads((campaign / "checkpoints" / method / "best.json").read_text())
    path = campaign / best["path"]
    bridge, saved = read_checkpoint(path, cfg, identity, a, b)
    bridge.eval().requires_grad_(False)
    context = dict(identity=identity, checkpoint_sha256=file_hash(path), checkpoint_step=best["step"], methods=methods,
                   calibration=saved["calibration"],
                   cost_boundary="warm weights; A ordinary prefix sunk; all compilation, local B execution and reader work charged",
                   generation_implementation="immutable input states; each continuation may copy cache storage; serving optimization unclaimed")
    context_hash = digest(json.dumps(context, sort_keys=True))
    context["context_sha256"] = context_hash
    context_path = campaign / "evaluation-context.json"
    if context_path.exists() and json.loads(context_path.read_text()) != context:
        raise ValueError("Evaluation identity changed; choose a new campaign")
    atomic_json(context_path, context)
    records = {}
    for file in (campaign / "predictions").glob("*.json"):
        record = json.loads(file.read_text())
        if record["context_sha256"] != context_hash:
            raise ValueError("Prediction belongs to a different evaluation identity")
        records[(record["example_id"], record["method"])] = record
    parameters = sum(p.numel() for p in bridge.parameters())
    parameter_bytes = sum(p.numel() * p.element_size() for p in bridge.parameters())
    buffer_bytes = sum(p.numel() * p.element_size() for p in bridge.buffers())
    for index, row in enumerate(rows):
        if all((row["example_id"], name) in records for name in methods):
            continue
        prefix, suffix = prompt(tokenizer, row["context_text"], row["question"])
        if prefix != row["prefix_ids"] or suffix != row["suffix_ids"]:
            raise ValueError("Rendered prompt differs from fixed development selection")
        native, native_seconds = timed(lambda: prefill(b, prefix), b.device)
        reference = continue_logits(b, suffix, native, last_only=True).logits[:, -1].cpu()
        _, question_only = prompt(tokenizer, None, row["question"])
        for name in methods:
            key = (row["example_id"], name)
            if key in records:
                continue
            source, source_seconds, compilation_seconds = None, 0.0, 0.0
            diagnostics = {}
            if name == method:
                source, source_seconds = timed(lambda: prefill(a, prefix), a.device)
                state, compilation_seconds = timed(lambda: bridge.compile(source, a, b, prefix), b.device)
                diagnostics = bridge.diagnostics(state)
                active_bridge, state_seconds = bridge, compilation_seconds
            elif name == "no_context":
                state, active_bridge, state_seconds = None, None, 0.0
            else:
                state, active_bridge, state_seconds = native, None, native_seconds
            query = question_only if name == "no_context" else suffix
            samples = [generate(active_bridge, b, tokenizer, query, state, cfg["generation"]["max_new_tokens"])
                       for _ in range(cfg["evaluation"]["timing_repetitions"])]
            if any(sample[1] != samples[0][1] for sample in samples):
                raise RuntimeError("Generation changed across timing repetitions")
            prediction, tokens, logits, _ = samples[0]
            if name == "reinject" and tokens != records[(row["example_id"], "native")]["token_ids"]:
                raise RuntimeError("Native cache reinjection changed generation")
            record = {k: row[k] for k in ("example_id", "document_id", "source_name", "length_variant")}
            record.update(method=name, context_sha256=context_hash, prediction=prediction, token_ids=tokens,
                          answers=row["answers"], **score(prediction, row["answers"]),
                          first_token_kl=float(kl(reference, logits, precise=True)),
                          prefix_tokens=len(prefix), query_tokens=len(query),
                          first_answer_token_seconds=[state_seconds + sample[3]["query_first_token_seconds"] for sample in samples],
                          timing_samples=[sample[3] for sample in samples], state_seconds=state_seconds,
                          mapping_seconds=compilation_seconds, source_ordinary_prefill_seconds=source_seconds,
                          source_original_prefill_matmul_flops=model_flops(a.config, len(prefix)),
                          source_cache_bytes=cache_bytes(source) if source else 0,
                          compiled_state_tensor_bytes=retained_tensor_bytes(state),
                          translator_parameters=parameters if name == method else 0,
                          translator_parameter_bytes=parameter_bytes if name == method else 0,
                          translator_buffer_bytes=buffer_bytes if name == method else 0,
                          architecture_diagnostics=diagnostics, memory=memory())
            if name != method:
                state_flops = 0 if name == "no_context" else model_flops(b.config, len(prefix))
                query_flops = model_flops(b.config, len(query), 0 if state is None else len(prefix), logits=1)
                record.update(state_matmul_flops=state_flops, query_matmul_flops=query_flops,
                              handoff_matmul_flops=state_flops + query_flops,
                              target_cache_bytes=cache_bytes(state) if state else 0)
            else:
                # Architecture-specific readers have different work. Missing estimates
                # remain absent instead of being filled with native-equivalent FLOPs.
                record["operation_accounting"] = "See architecture diagnostics; unimplemented estimates are not zero"
            atomic_json(campaign / "predictions" / (digest("|".join(key)) + ".json"), record)
            records[key] = record
            event(campaign, "Prediction saved", example=index + 1, total=len(rows), method=name,
                  example_id=row["example_id"], em=record["em"], f1=record["f1"])
            del state, source, samples
        del native, reference
    ordered = [records[(row["example_id"], name)] for row in rows for name in methods]
    quality = summarize(ordered, cfg["evaluation"]["bootstrap_samples"], cfg["seed"],
                        cfg["evaluation"]["min_context_benefit"])
    for cell, result in quality.items():
        selected = [r for r in ordered if r["method"] == method and
                    r["source_name"] + "/" + str(r["length_variant"]) == cell]
        times = [value for r in selected for value in r["first_answer_token_seconds"]]
        result["costs"][method] = dict(first_answer_token_seconds_median=float(np.median(times)),
            first_answer_token_seconds_p10_p90=np.quantile(times, [0.1, 0.9]).tolist(),
            max_compiled_state_tensor_bytes=max(r["compiled_state_tensor_bytes"] for r in selected),
            translator_parameter_bytes=parameter_bytes, translator_buffer_bytes=buffer_bytes,
            complete_matmul_estimate_available=False)
    atomic_json(campaign / "summary.json", dict(status="complete", examples=len(rows), checkpoint_step=best["step"],
                quality=quality,
                architecture=cfg["architecture"], calibration=saved["calibration"], fidelity=cfg["fidelity"]))


def main(default_config=None, default_campaign=None):
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=default_config, required=default_config is None)
    parser.add_argument("--campaign", default=default_campaign, required=default_campaign is None)
    parser.add_argument("--project-root", type=Path, default=ROOT,
                        help="Data/model/output root; frozen code snapshots still use this project root")
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--wait-for-lock", action="store_true")
    args = parser.parse_args()
    ROOT = args.project_root.resolve()
    cfg = yaml.safe_load(project_path(args.config).read_text())
    training, rows = validate_inputs(cfg)
    if args.validate_only:
        print(json.dumps(dict(status="validated_only", architecture=cfg["architecture"], fit_examples=len(training["fit"]),
                              validation_examples=len(training["validation"]), evaluation_examples=len(rows),
                              models_loaded=False, experiment_started=False), indent=2))
        return
    campaign = project_path(args.campaign)
    if not campaign.is_relative_to((ROOT / "results/comparisons").resolve()):
        raise ValueError("Campaign must be under results/comparisons")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.chdir(ROOT)
    lock_path = ROOT / "results/handoff/.compute.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait_for_lock else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError("Another handoff computation is active; serialize GPU work.") from None
        if cfg["device"] == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable")
        torch.set_num_threads(cfg.get("cpu_threads", 4))
        torch.manual_seed(cfg["seed"])
        random.seed(cfg["seed"])
        identity = experiment_identity(cfg)
        identity_path = campaign / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("Campaign code/config/data changed; choose a new campaign")
        campaign.mkdir(parents=True, exist_ok=True)
        atomic_json(identity_path, identity)
        method = cfg["architecture"]["name"]
        stages = ["load-models", "train-" + method, "evaluate-" + method]
        atomic_json(campaign / "config.json", dict(cfg, methods=["native", "no_context", "reinject", method],
                    trainable_methods=[method], tracked_methods=[method], training_steps=cfg["training"]["steps"],
                    stage_order=stages))
        (campaign / "evaluation-examples.jsonl").write_bytes(project_path(cfg["data"]["evaluation_manifest"]).read_bytes())
        atomic_json(campaign / "environment.json", environment(cfg))
        with stage(campaign, "load-models"):
            a, b, tokenizer = load_pair(cfg)
        if args.stage in ("train", "all"):
            with stage(campaign, "train-" + method):
                train(campaign, cfg, identity, training, a, b)
        if args.stage in ("evaluate", "all"):
            if not (campaign / "checkpoints" / method / "complete.json").is_file():
                raise ValueError("Training must complete before evaluation")
            with stage(campaign, "evaluate-" + method):
                evaluate(campaign, cfg, identity, rows, a, b, tokenizer)


if __name__ == "__main__":
    main()
