"""Opt-in training/evaluation runner for the shared hidden-state memory bridge.

--validate-only reads configuration and manifests without loading language models
or creating a campaign. Importing this module never starts an experiment.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import torch
import yaml

from .common import ROOT, atomic_json, digest, environment, memory, model_flops, timed
from .data import audit, score, summarize
from .models import cache_bytes, continue_logits, generate, kl, load_pair, prefill, synchronize
from .still import StillBridge, StillSpec, collect_source_state, load_still, save_still

METHOD = "still_memory"
METHODS = ["native", "no_context", "reinject", METHOD]


class RunStopped(Exception):
    """A requested stop reached a safe update/prediction boundary."""


class StopRequest:
    def __init__(self):
        self.signum = None

    @property
    def requested(self):
        return self.signum is not None

    def request(self, signum, frame=None):
        # Never raise inside an optimizer update, checkpoint write, or GPU call.
        self.signum = signum

    def check(self):
        if self.requested:
            raise RunStopped(f"Stop requested by {signal.Signals(self.signum).name}")

    @contextmanager
    def handlers(self):
        previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            for s in previous:
                signal.signal(s, self.request)
            yield self
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def validate_inputs(cfg):
    """Read-only preflight. Explicit dev-only evaluation; final holdout excluded."""
    spec = StillSpec(**cfg["still"])
    for role in ("source", "target"):
        if len(cfg[role]["revision"]) != 40:
            raise ValueError("Model revisions must be pinned")
    settings = cfg["training"]
    for key in ("steps", "checkpoint_every"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"training.{key} must be positive")
    if not 0 <= settings["cache_warmup_steps"] < settings["steps"]:
        raise ValueError("cache_warmup_steps must leave at least one KL update")
    if not math.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if cfg["generation"]["max_new_tokens"] < 1 or cfg["evaluation"]["timing_repetitions"] < 1:
        raise ValueError("Generation length and timing repetitions must be positive")
    training_path = ROOT / cfg["data"]["training_manifest"]
    evaluation_path = ROOT / cfg["data"]["evaluation_manifest"]
    training = json.loads(training_path.read_text())
    rows = [json.loads(line) for line in evaluation_path.read_text().splitlines() if line.strip()]
    audit(rows)
    if not rows or any(row["split"] != "dev" or not row["answerable"] for row in rows):
        raise ValueError("This pilot accepts only fixed answerable development examples")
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
    if groups["fit"] & groups["validation"] or (groups["fit"] | groups["validation"]) & {
            row["document_id"] for row in rows}:
        raise ValueError("Document leakage between fitting, validation and evaluation")
    for row in rows:
        if not row["prefix_ids"] or not row["suffix_ids"]:
            raise ValueError("Evaluation prompts must be pretokenized")
    return spec, training, rows


def experiment_identity(cfg):
    files = [Path(__file__), Path(__file__).with_name("still.py"), Path(__file__).with_name("models.py"),
             Path(__file__).with_name("common.py"), Path(__file__).with_name("data.py")]
    return dict(config=cfg, training_sha256=file_hash(ROOT / cfg["data"]["training_manifest"]),
                evaluation_sha256=file_hash(ROOT / cfg["data"]["evaluation_manifest"]),
                code_files={str(p.relative_to(ROOT)): file_hash(p) for p in files})


def event(campaign, message, **values):
    row = dict(at=datetime.now(timezone.utc).isoformat(), message=message, **values)
    with (campaign / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(row, allow_nan=False), flush=True)


@contextmanager
def stage(campaign, name):
    path = campaign / "stages" / (name + ".json")
    started = time.perf_counter()
    record = dict(stage=name, status="running", started_at=datetime.now(timezone.utc).isoformat())
    atomic_json(path, record)
    try:
        yield
    except RunStopped as error:
        record.update(status="stopped", message=str(error))
        raise
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    else:
        record["status"] = "complete"
    finally:
        record.update(elapsed_seconds=time.perf_counter() - started, memory=memory(),
                      finished_at=datetime.now(timezone.utc).isoformat())
        atomic_json(path, record)


def objective(bridge, row, a, b, *, warmup=False):
    """Warm up on native-cache NMSE, then match B's continuation distribution."""
    probe = row["query_ids"] + row["continuation_ids"][:-1]
    with torch.no_grad():
        source = collect_source_state(a, row["prefix_ids"], keep_cache=False, offload=True)
        native = prefill(b, row["prefix_ids"])
        teacher = None if warmup else continue_logits(b, probe, native).logits[:, len(row["query_ids"]) - 1:].detach()
    predicted = bridge(source.hidden, b)
    if warmup:
        terms = [(x.float() - y.float()).square().mean() / y.float().square().mean().clamp_min(1e-8)
                 for pair, reference in zip(predicted, native) for x, y in zip(pair, reference)]
        return torch.stack(terms).mean()
    del native
    student = continue_logits(b, probe, predicted).logits[:, len(row["query_ids"]) - 1:]
    return kl(teacher, student)


@torch.no_grad()
def validate(bridge, rows, a, b, stop=None):
    was_training = bridge.training
    bridge.eval()
    try:
        values = []
        for row in rows:
            if stop:
                stop.check()
            values.append(float(objective(bridge, row, a, b)))
        if stop:
            stop.check()
        mean = sum(values) / len(values)
        if not math.isfinite(mean):
            raise FloatingPointError("Nonfinite validation KL")
        return dict(mean_kl=mean, example_kl=values)
    finally:
        bridge.train(was_training)


def train(campaign, cfg, identity, training, a, b, stop=None):
    stop = stop or StopRequest()
    spec = StillSpec(**cfg["still"])
    folder = campaign / "checkpoints" / METHOD
    latest = folder / "latest.pt"
    bridge = StillBridge(a.config, b.config, spec).to(b.device)
    saved = None
    if latest.exists():
        bridge, saved = load_still(latest, a.config, b.config, identity=identity, device=b.device)
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=0)
    start, history = (saved["step"], saved["history"]) if saved else (0, [])
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng_cpu"])
        if saved["rng_mps"] is not None:
            torch.mps.set_rng_state(saved["rng_mps"])
    settings = cfg["training"]
    if start > settings["steps"]:
        raise ValueError("Checkpoint is beyond the requested training budget")
    best_path = folder / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None

    def persist(step):
        # Persist BEFORE validation: a long validation pass must not delay a
        # usable restart checkpoint or make a stop lose the completed update.
        save_still(latest, bridge, identity=identity, optimizer=optimizer, step=step, history=history)
        atomic_json(folder / "latest.json", dict(path=str(latest.relative_to(campaign)), step=step))

    def stop_training(step):
        persist(step)
        atomic_json(folder / "learning-curve.json", dict(history=history, best=best, validation_pending=True))
        atomic_json(campaign / "stopped.json", dict(status="stopped", phase="training", step=step,
                    signal=signal.Signals(stop.signum).name,
                    checkpoint=str(latest.relative_to(campaign)), resume_ready=True))
        event(campaign, "Stop checkpoint saved", method=METHOD, step=step,
              checkpoint=str(latest.relative_to(campaign)))
        stop.check()

    def save(step):
        nonlocal best
        persist(step)
        try:
            validation = validate(bridge, training["validation"], a, b, stop)
        except RunStopped:
            stop_training(step)
        if best is None or validation["mean_kl"] < best["mean_kl"]:
            save_still(folder / "best.pt", bridge, identity=identity, step=step)
            best = dict(path=str((folder / "best.pt").relative_to(campaign)), step=step, **validation)
            atomic_json(best_path, best)
        atomic_json(folder / "learning-curve.json", dict(history=history, best=best, latest_validation=validation))
        atomic_json(folder / "latest.json", dict(path=str(latest.relative_to(campaign)), step=step, validated_step=step))
        event(campaign, "Checkpoint saved", method=METHOD, step=step, validation_kl=validation["mean_kl"], best=best)

    if stop.requested:
        stop_training(start)
    metadata_path = folder / "latest.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    validation_boundary = start == 0 or start % settings["checkpoint_every"] == 0 or start == settings["steps"]
    if saved is None or best is None or (validation_boundary and metadata.get("validated_step") != start):
        save(start)
    bridge.train()
    for step in range(start, settings["steps"]):
        if stop.requested:
            stop_training(step)
        synchronize(b.device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        warmup = step < settings["cache_warmup_steps"]
        row = training["fit"][step % len(training["fit"]) ]
        loss = objective(bridge, row, a, b, warmup=warmup)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0, error_if_nonfinite=True))
        optimizer.step()
        synchronize(b.device)
        record = dict(step=step + 1, loss=float(loss.detach()), kl=None if warmup else float(loss.detach()),
                      phase="cache_nmse" if warmup else "continuation_kl", gradient_norm=norm,
                      example_id=row["example_id"], seconds=time.perf_counter() - started)
        history.append(record)
        event(campaign, "Training update", method=METHOD, **record)
        del loss
        if stop.requested:
            stop_training(step + 1)
        if (step + 1) % settings["checkpoint_every"] == 0 or step + 1 == settings["steps"]:
            save(step + 1)
        if (step + 1) % 10 == 0 and b.device.type == "mps":
            gc.collect()
            torch.mps.empty_cache()
    atomic_json(folder / "complete.json", dict(status="complete", updates=settings["steps"], best=best))


def evaluate(campaign, cfg, identity, rows, a, b, tokenizer, stop=None):
    stop = stop or StopRequest()
    stop.check()
    from .data import prompt
    best = json.loads((campaign / "checkpoints" / METHOD / "best.json").read_text())
    path = campaign / best["path"]
    bridge, _ = load_still(path, a.config, b.config, identity=identity, device=b.device)
    bridge.eval().requires_grad_(False)
    context = dict(identity=identity, checkpoint_sha256=file_hash(path), checkpoint_step=best["step"],
                   methods=METHODS, source_hidden_coordinates="raw decoder-layer entrance before input RMSNorm",
                   cost_boundary="warm weights; A ordinary prefix sunk; hidden-capture overhead charged separately")
    context_hash = digest(json.dumps(context, sort_keys=True))
    context["context_sha256"] = context_hash
    context_path = campaign / "evaluation-context.json"
    if context_path.exists() and json.loads(context_path.read_text()) != context:
        raise ValueError("Evaluation identity changed; use a new campaign")
    atomic_json(context_path, context)
    records = {}
    for path in (campaign / "predictions").glob("*.json"):
        record = json.loads(path.read_text())
        if record["context_sha256"] != context_hash:
            raise ValueError("Existing prediction belongs to another evaluation identity")
        records[(record["example_id"], record["method"])] = record
    parameters = sum(p.numel() for p in bridge.parameters())
    with torch.no_grad():
        for index, row in enumerate(rows):
            stop.check()
            if all((row["example_id"], method) in records for method in METHODS):
                continue
            prefix, suffix = prompt(tokenizer, row["context_text"], row["question"])
            if prefix != row["prefix_ids"] or suffix != row["suffix_ids"]:
                raise ValueError("Rendered prompt differs from the fixed baseline selection")
            native, native_seconds = timed(lambda: prefill(b, prefix), b.device)
            reference = continue_logits(b, suffix, native, last_only=True).logits[:, -1].cpu()
            _, question_only = prompt(tokenizer, None, row["question"])
            for method in METHODS:
                stop.check()
                key = (row["example_id"], method)
                if key in records:
                    continue
                source = None
                capture_seconds = ordinary_seconds = overhead = mapping_seconds = 0.0
                if method == METHOD:
                    ordinary, ordinary_seconds = timed(lambda: prefill(a, prefix), a.device)
                    del ordinary
                    source, capture_seconds = timed(lambda: collect_source_state(a, prefix, offload=True), a.device)
                    overhead = max(0.0, capture_seconds - ordinary_seconds)
                    cache, mapping_seconds = timed(lambda: bridge(source.hidden, b), b.device)
                    state_seconds, state_flops = mapping_seconds + overhead, bridge.matmul_flops(len(prefix))
                elif method == "no_context":
                    cache, state_seconds, state_flops = None, 0.0, 0
                else:
                    cache, state_seconds, state_flops = native, native_seconds, model_flops(b.config, len(prefix))
                query = question_only if method == "no_context" else suffix
                samples = [generate(b, tokenizer, query, cache, cfg["generation"]["max_new_tokens"])
                           for _ in range(cfg["evaluation"]["timing_repetitions"])]
                if any(sample[1] != samples[0][1] for sample in samples):
                    raise RuntimeError("Generation changed across timing repetitions")
                prediction, tokens, logits, _ = samples[0]
                if method == "reinject" and tokens != records[(row["example_id"], "native")]["token_ids"]:
                    raise RuntimeError("Native reinjection control changed generation")
                query_flops = model_flops(b.config, len(query), 0 if cache is None else len(prefix), logits=1)
                record = {k: row[k] for k in ("example_id", "document_id", "source_name", "length_variant")}
                record.update(method=method, context_sha256=context_hash, prediction=prediction, token_ids=tokens,
                              answers=row["answers"], **score(prediction, row["answers"]),
                              first_token_kl=float(kl(reference, logits, precise=True)),
                              prefix_tokens=len(prefix), query_tokens=len(query),
                              first_answer_token_seconds=[state_seconds + r[3]["query_first_token_seconds"] for r in samples],
                              timing_samples=[r[3] for r in samples], state_seconds=state_seconds,
                              mapping_seconds=mapping_seconds, source_capture_seconds=capture_seconds,
                              source_ordinary_prefill_seconds=ordinary_seconds, source_capture_overhead_seconds=overhead,
                              source_original_prefill_matmul_flops=model_flops(a.config, len(prefix)),
                              source_hidden_bytes=source.hidden_bytes if source else 0,
                              source_cache_bytes=cache_bytes(source.cache) if source else 0,
                              target_cache_bytes=cache_bytes(cache) if cache else 0,
                              translator_parameters=parameters if method == METHOD else 0,
                              state_matmul_flops=state_flops, query_matmul_flops=query_flops,
                              handoff_matmul_flops=state_flops + query_flops, memory=memory())
                output = campaign / "predictions" / (digest("|".join(key)) + ".json")
                atomic_json(output, record)
                records[key] = record
                event(campaign, "Prediction saved", example=index + 1, total=len(rows), method=method,
                      example_id=row["example_id"], em=record["em"], f1=record["f1"])
                del cache, source, samples
                stop.check()
            del native, reference
    ordered = [records[(row["example_id"], method)] for row in rows for method in METHODS]
    atomic_json(campaign / "summary.json", dict(status="complete", examples=len(rows),
                checkpoint_step=best["step"], quality=summarize(ordered, cfg["evaluation"]["bootstrap_samples"],
                cfg["seed"], cfg["evaluation"]["min_context_benefit"]), fidelity=cfg["fidelity"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/handoff/still.yaml")
    parser.add_argument("--campaign", default="results/comparisons/still-hidden-memory-512")
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--validate-only", action="store_true", help="Read-only; no model loading or campaign writes")
    parser.add_argument("--wait-for-lock", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.chdir(ROOT)
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    spec, training, rows = validate_inputs(cfg)
    if args.validate_only:
        print(json.dumps(dict(status="validated_only", architecture=asdict(spec), fit_examples=len(training["fit"]),
                              validation_examples=len(training["validation"]), evaluation_examples=len(rows),
                              models_loaded=False, experiment_started=False), indent=2))
        return
    campaign = (ROOT / args.campaign).resolve()
    if not campaign.is_relative_to((ROOT / "results/comparisons").resolve()):
        raise ValueError("Campaign must be inside results/comparisons")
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
        identity = experiment_identity(cfg)
        path = campaign / "identity.json"
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError("Campaign configuration, code, or data changed; use a new campaign")
        campaign.mkdir(parents=True, exist_ok=True)
        atomic_json(path, identity)
        dashboard_config = dict(cfg, methods=METHODS, trainable_methods=[METHOD], tracked_methods=[METHOD],
                                training_steps=cfg["training"]["steps"],
                                stage_order=["load-models", "train-" + METHOD, "evaluate-still"])
        atomic_json(campaign / "config.json", dashboard_config)
        (campaign / "evaluation-examples.jsonl").write_bytes((ROOT / cfg["data"]["evaluation_manifest"]).read_bytes())
        atomic_json(campaign / "environment.json", environment(cfg))
        stop = StopRequest()
        try:
            with stop.handlers():
                with stage(campaign, "load-models"):
                    a, b, tokenizer = load_pair(cfg)
                    stop.check()
                if args.stage in ("train", "all"):
                    with stage(campaign, "train-" + METHOD):
                        train(campaign, cfg, identity, training, a, b, stop)
                stop.check()
                if args.stage in ("evaluate", "all"):
                    if not (campaign / "checkpoints" / METHOD / "complete.json").is_file():
                        raise ValueError("Training must complete before evaluation")
                    with stage(campaign, "evaluate-still"):
                        evaluate(campaign, cfg, identity, rows, a, b, tokenizer, stop)
        except RunStopped as error:
            event(campaign, "Run stopped safely", message_detail=str(error), resume_with_same_command=True)
            # A deliberate stop must also stop automatic queue progression. The
            # worker leaves the task for explicit review/resumption, not a retry.
            raise SystemExit(128 + stop.signum) from None


if __name__ == "__main__":
    main()
