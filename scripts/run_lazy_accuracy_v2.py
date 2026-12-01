"""Explicitly approved, bounded lazy-QA fitting and separate DIRECT generation.

Import/validation uses stdlib only. Nothing executes without --execute plus the
exact config digest. No checkpoint is selected here: CE is diagnostic only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import platform
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = Path("results/autoresearch/20261129-lazy-accuracy-v1")
PLANNED_STEPS = (360, 720)
GIB = 1024 ** 3
HASH_CHUNK_BYTES = 16 * 1024 ** 2
FROZEN_MODEL_STATE_HASHES = (
    "1e2438b4ef681e899762d1926162abfc33e5c13c1e88528b280b61d2c223de59",
    "78ae77d990060e5717d26afeb66d1140347e2fa4ba338deb3d3e54c414691923",
)
REQUIRED_CODE = (
    "scripts/run_lazy_accuracy_v2.py", "scripts/run_autoresearch_qa.py",
    "scripts/run_no_distillation_comparison.py", "scripts/run_lazy_qa_gate.py",
    "scripts/qa_lazy_reader.py", "scripts/no_distillation_chunked_reader.py",
    "scripts/no_distillation_batched_reader.py", "scripts/capture_reader_failures.py",
    "scripts/metal_direct_lazy_reader.py",
    "src/cis6200_llm_research/handoff/architecture_routed_lazy.py",
    "src/cis6200_llm_research/handoff/models.py",
    "src/cis6200_llm_research/handoff/common.py",
    "src/cis6200_llm_research/handoff/data.py",
    "src/cis6200_llm_research/handoff/baselines.py",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_ref(path, root=ROOT):
    return dict(path=str(Path(path).resolve().relative_to(root.resolve())), sha256=sha(path))


def project_path(value, root=ROOT):
    relative = Path(value)
    require(not relative.is_absolute() and ".." not in relative.parts,
            "Paths must be project-relative without traversal")
    result = (root / relative).resolve()
    require(result.is_relative_to(root.resolve()), "Path escapes project root")
    return result


def pinned(spec, root=ROOT):
    path = project_path(spec["path"], root)
    require(sha(path) == spec["sha256"], "Pinned file changed: " + spec["path"])
    return path


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def checked_rows(path, split, denied):
    rows = read_jsonl(path)
    seen = set()
    forbidden = {key: set(denied.get(key, [])) for key in
                 ("document_ids", "example_ids", "family_ids", "context_sha256")}
    for row in rows:
        require(row["split"] == split, "Wrong manifest split")
        require(row.get("answerable") is True, "Only explicit answerable rows are allowed")
        require(row["example_id"] not in seen, "Duplicate example ID")
        require(isinstance(row["example_id"], str) and row["example_id"] and
                all(c.isalnum() or c in "-_." for c in row["example_id"]), "Unsafe example ID")
        seen.add(row["example_id"])
        for field, key in (("document_id", "document_ids"), ("example_id", "example_ids"),
                           ("family_id", "family_ids"), ("context_sha256", "context_sha256")):
            require(row.get(field) not in forbidden[key], "Sealed test identity crossed: " + field)
        for field in ("prefix_ids", "suffix_ids", "gold_ids"):
            require(isinstance(row.get(field), list) and row[field] and
                    all(type(x) is int and x >= 0 for x in row[field]), "Invalid token IDs: " + field)
        require(isinstance(row.get("answers"), list) and row["answers"] and
                all(isinstance(x, str) and x for x in row["answers"]), "Missing gold answers")
        require(len(row["prefix_ids"]) <= 4096, "Document prefix exceeds declared cap")
        require(len(row["suffix_ids"]) <= 128, "DIRECT question prefill would fall back")
    require(rows, "Empty input manifest")
    return rows


def manifest_inputs(config, root=ROOT):
    """Read only guard-authorized train/dev; never open the sealed payload."""
    guard_path = pinned(config["guard"], root)
    guard = json.loads(guard_path.read_text())
    denied = guard["denied"]
    denied_paths = {project_path(x, root) for x in denied.get("paths", [])}
    result = {}
    for key, split in (("train", "train"), ("dev", "validation")):
        spec = guard["allowed"][key]
        path = project_path(spec["path"], root)
        require(path not in denied_paths, "Sealed test payload cannot be opened")
        require(path.is_relative_to(project_path(str(CAMPAIGN), root)),
                "Only newly prepared campaign manifests are permitted")
        pinned(spec, root)
        result[key] = checked_rows(path, split, denied)
    for field in ("document_id", "example_id", "family_id", "context_sha256"):
        left = {r[field] for r in result["train"] if r.get(field) is not None}
        right = {r[field] for r in result["dev"] if r.get(field) is not None}
        require(not left.intersection(right), "Train/dev identities intersect: " + field)
    prefix_sets = [{hashlib.sha256(json.dumps(r["prefix_ids"]).encode()).hexdigest() for r in result[key]}
                   for key in ("train", "dev")]
    require(not prefix_sets[0].intersection(prefix_sets[1]), "Identical source prefix crosses train/dev")
    return result, guard


def document_order(rows, steps, seed):
    """Every full round visits each document once, cycling its questions.

    Document imbalance is at most one visit at every prefix. Question cycles
    shuffle separately, without favoring a document because it has more Qs.
    """
    require(type(steps) is int and 0 <= steps <= 720, "At most 720 new updates")
    by_doc = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["example_id"]):
        by_doc[row["document_id"]].append(row)
    require(by_doc, "No training documents")
    docs = sorted(by_doc)
    doc_rng = random.Random(seed)
    question_rng = {doc: random.Random(str(seed) + ":" + doc) for doc in docs}
    cursors = {doc: [] for doc in docs}
    schedule = []
    while len(schedule) < steps:
        round_docs = list(docs)
        doc_rng.shuffle(round_docs)
        for doc in round_docs:
            if not cursors[doc]:
                cursors[doc] = list(by_doc[doc])
                question_rng[doc].shuffle(cursors[doc])
            schedule.append(cursors[doc].pop())
            if len(schedule) == steps:
                break
    return schedule


def checkpoint_name(value):
    require(value == "warmstart" or str(value) in {str(x) for x in PLANNED_STEPS},
            "Only warmstart/360/720; CE/best checkpoint selection is forbidden")
    return 0 if value == "warmstart" else int(value)


def validate_config(config, root=ROOT, verify_files=True):
    require(config["campaign_root"] == str(CAMPAIGN), "Wrong campaign destination")
    require(config.get("device") == "mps" and config.get("dtype") == "float32", "Frozen FP32/MPS only")
    require(1 <= len(config["trials"]) <= 4, "At most four authorized fits")
    for name, recipe in config["trials"].items():
        require(name and name != "baseline" and all(c.isalnum() or c in "-_" for c in name), "Invalid trial name")
        require(recipe["learning_rate"] == 1e-4, "Latest authorized lazy recipes use LR1e-4")
        require(type(recipe["seed"]) is int, "Explicit integer seed required")
        objective = recipe["objective"]
        require(objective["name"] in ("gold", "gold_plus_teacher_kl") and objective["temperature"] == 1.0,
                "Only registered gold or question/gold-conditioned teacher-KL objective")
        require(objective["kl_weight"] == (0.0 if objective["name"] == "gold" else 0.1),
                "Frozen gold CE anchor plus exact registered KL weight required")
    train = config["training"]
    require(train["steps"] == 720 and train["gradient_clip"] == 1.0 and
            train["weight_decay"] == 0.0, "Changed bounded gold-QA recipe")
    require(0 < train["cpu_cache_bytes"] <= 512 * 1024 ** 2, "A cache exceeds 512 MiB")
    require(0 < train["teacher_cpu_cache_bytes"] <= 512 * 1024 ** 2, "Teacher cache exceeds 512 MiB")
    require(config["evaluation"]["max_new_tokens"] == 64, "Frozen free-generation cap is 64")
    require(isinstance(config["prompt_sha256"], str) and len(config["prompt_sha256"]) == 64,
            "Explicit frozen prompt identity required")
    require(config.get("checkpoint_selection") == "external_grounded_accuracy",
            "Only externally graded grounded-accuracy selection is permitted")
    parity = config["parity"]
    require(0 < parity["max_abs_logit_error"] <= 2e-3 and 0 < parity["relative_l2"] <= 2e-5 and
            parity["argmax_exact"] is True, "Explicit numerical and exact-argmax parity gates required")
    limits = config["limits"]
    require(0 < limits["max_wall_seconds"] <= 7200 and limits["min_free_bytes"] == 4 * GIB,
            "Wall/disk floor exceeds authorized budget")
    require(0 < limits["campaign_bytes"] <= 4.5 * GIB and
            0 < limits["pt_bytes"] <= 4.25 * GIB, "Campaign/PT limits exceed latest authorization")
    require(config.get("frozen_model_state_hashes") == list(FROZEN_MODEL_STATE_HASHES),
            "Pinned frozen model parameter/buffer hashes are required")
    require(set(REQUIRED_CODE).issubset(config["code_pins"]), "Missing executable source pins")
    require(config["warmstart"].get("step") == 240, "Warmstart must be frozen old new64 step240")
    for role in ("source", "target"):
        project_path(config["model_directories"][role], root)
        require(any(project_path(p, root).is_relative_to(project_path(config["model_directories"][role], root))
                    for p in config["model_files"]), "Missing pinned model files")
    if verify_files:
        for name, digest in config["code_pins"].items():
            require(sha(project_path(name, root)) == digest, "Source pin changed: " + name)
        rows, guard = manifest_inputs(config, root)
        denied_paths = {project_path(p, root) for p in guard["denied"].get("paths", [])}
        sentinel = project_path(config["sentinel_manifest"]["path"], root)
        require(sentinel not in denied_paths and sentinel.is_relative_to(project_path(str(CAMPAIGN), root)),
                "Sentinels must be separately prepared, never the sealed payload")
        warmstart = project_path(config["warmstart"]["path"], root)
        require(warmstart not in denied_paths and warmstart.suffix == ".pt", "Warmstart is not an adapter checkpoint")
        pinned(config["warmstart"], root)
        pinned(config["sentinel_manifest"], root)
        for name in ("source_cases", "requirements_gate"):
            path = project_path(config[name]["path"], root)
            require(path not in denied_paths and path.is_relative_to(project_path(str(CAMPAIGN), root)),
                    "Source/requirements must be separately prepared outside sealed test")
            pinned(config[name], root)
        requirement_gate = json.loads(project_path(config["requirements_gate"]["path"], root).read_text())
        require(requirement_gate["frozen_before_candidates"] is True and
                requirement_gate["audit"]["accepted"] is True and
                requirement_gate["source_sha256"] == config["source_cases"]["sha256"],
                "Requirements not accepted/frozen for the exact source cases")
        frozen_at = datetime.fromisoformat(requirement_gate["frozen_at"].replace("Z", "+00:00"))
        require(frozen_at.tzinfo is not None and frozen_at.timestamp() <= time.time(),
                "Requirements freeze timestamp is invalid or in the future")
        source_cases = json.loads(project_path(config["source_cases"]["path"], root).read_text())
        require(source_cases["split"] == "dev" and
                {c["case_id"] for c in source_cases["cases"]} == {r["example_id"] for r in rows["dev"]},
                "Source cases must exactly match frozen development IDs")
        require(config["evaluation"]["capture_example_id"] in {r["example_id"] for r in rows["dev"]},
                "Predetermined capture sentinel missing from development")
        return rows, guard
    return None


@contextmanager
def installed_reader(implementation, reader):
    previous = implementation.lazy_affine_attention
    implementation.lazy_affine_attention = reader
    try:
        yield
    finally:
        implementation.lazy_affine_attention = previous
        reader.clear()


class JobLimits:
    def __init__(self, folder, limits):
        self.folder, self.limits, self.started = folder, limits, time.monotonic()

    def check(self, extra=0, pt_extra=0, reserve_seconds=0):
        require(time.monotonic() - self.started < self.limits["max_wall_seconds"] - reserve_seconds,
                "Job wall limit reached")
        require(shutil.disk_usage(self.folder).free - extra >= self.limits["min_free_bytes"],
                "Configured 4 GiB disk reserve would be crossed")
        files = [p for p in self.folder.rglob("*") if p.is_file()]
        require(sum(p.stat().st_size for p in files) + extra <= self.limits["campaign_bytes"],
                "Physical campaign disk cap reached")
        pt = sum(p.stat().st_size for p in files if p.name.endswith((".pt", ".pt.tmp")))
        require(pt + pt_extra <= self.limits["pt_bytes"], "Physical PT cap reached")


def tensor_hash_chunks(value, torch):
    """Yield logical C-order tensor bytes with bounded CPU conversion/copies."""
    elements = max(1, HASH_CHUNK_BYTES // value.element_size())
    def slices(tensor):
        if tensor.is_contiguous() or tensor.ndim <= 1:
            flat = tensor.reshape(-1)
            for start in range(0, flat.numel(), elements):
                yield flat[start:start + elements]
        elif tensor.numel() <= elements:
            yield tensor
        else:
            # Avoid an unbounded contiguous CPU copy for a strided tensor.
            for index in range(tensor.shape[0]):
                yield from slices(tensor[index])
    for part in slices(value.detach()):
        chunk = part.cpu().contiguous().reshape(-1).view(torch.uint8)
        yield chunk.numpy().tobytes()


def state_hash(module, torch):
    """Preserve v1 name/dtype/shape/value bytes with <=16 MiB CPU chunks.

    Contiguous MPS tensors flatten as views; only bounded slices transfer to
    CPU. Strided tensors visit bounded logical C-order slices, preserving the
    exact bytes emitted by the v1 full contiguous CPU conversion.
    """
    result = hashlib.sha256()
    for kind, items in (("parameter", module.named_parameters()), ("buffer", module.named_buffers())):
        for name, value in items:
            result.update(json.dumps([kind, name, str(value.dtype), list(value.shape)]).encode())
            for chunk in tensor_hash_chunks(value, torch):
                result.update(chunk)
    return result.hexdigest()


def load_frozen_model(path, helpers, torch):
    """Load local native checkpoint dtype on CPU, then cast once to MPS FP32.

    Both frozen checkpoints contain BF16 values. This keeps the exact v1
    FP32 values/compute while avoiding an initial full FP32 CPU model copy.
    No forward, download, device-map dispatch, or extra dependency is needed.
    """
    model = helpers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype="auto", attn_implementation="sdpa")
    return helpers.freeze(model.to("mps", dtype=torch.float32))


def verify_initial_model_hashes(config, models, torch):
    actual = [state_hash(model, torch) for model in models]
    require(actual == config["frozen_model_state_hashes"],
            "Loaded model parameters/buffers differ from pinned original FP32 hashes")
    return actual


def pt_save(path, value, torch, limits):
    def size(x):
        if isinstance(x, torch.Tensor):
            return x.numel() * x.element_size()
        if isinstance(x, dict):
            return sum(size(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return sum(size(v) for v in x)
        return 0
    estimate = size(value) + 8 * 1024 ** 2
    limits.check(extra=estimate, pt_extra=estimate)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    require(not temporary.exists(), "Orphan PT temporary must be reviewed before retry")
    torch.save(value, temporary)
    limits.check()
    temporary.replace(path)
    write_json(path.with_name(path.name + ".json"),
               dict(path=str(path.relative_to(ROOT)), sha256=sha(path), bytes=path.stat().st_size,
                    step=value.get("step"), identity=value.get("identity")))


def verify_labels(rows, tokenizer):
    for row in rows:
        expected = tokenizer.encode(row["answers"][0], add_special_tokens=False) + [tokenizer.eos_token_id]
        require(row["gold_ids"] == expected, "Gold tokens/EOS differ from locked primary reference")
        require(tokenizer.decode(row["gold_ids"][:-1], skip_special_tokens=False) == row["answers"][0],
                "Gold tokens do not exactly decode to reference")


def load_snapshot_state(saved, trial, torch, root=ROOT):
    """Resolve a compact optimizer snapshot against its immutable weights."""
    require(saved.get("resumable", True) is True, "Forensic snapshot is not resumable")
    require(("state" in saved) != ("state_checkpoint" in saved),
            "Snapshot must contain exactly one weight source")
    if "state" in saved:
        return saved["state"]
    require(trial is not None, "Referenced snapshot requires its trial directory")
    reference = saved["state_checkpoint"]
    require(set(reference) == {"path", "sha256"}, "Invalid referenced weight identity")
    weight_path = project_path(reference["path"], root)
    require(weight_path.is_relative_to(Path(trial).resolve() / "checkpoints") and
            weight_path.name == "step-%06d.pt" % saved["step"], "Referenced weights leave trial or step")
    require(sha(weight_path) == reference["sha256"], "Referenced weight hash changed")
    weights = torch.load(weight_path, map_location="cpu", weights_only=True)
    require(weights["identity"] == saved["identity"] and weights["step"] == saved["step"] and
            "state" in weights and "state_checkpoint" not in weights,
            "Referenced checkpoint provenance differs")
    return weights["state"]


def teacher_distribution_kl(student_logits, teacher_probabilities, torch):
    """Mean vocabulary KL across all supplied answer AND EOS positions, T=1."""
    require(student_logits.shape == teacher_probabilities.shape, "Teacher/student answer+EOS positions differ")
    return torch.nn.functional.kl_div(student_logits.float().log_softmax(-1),
                                     teacher_probabilities.detach(), reduction="none").sum(-1).mean()


def first_answer_capture(bridge, b, row, state, torch):
    """Only last question-token vectors; never persist document/tail K/V."""
    records = [{} for _ in b.model.layers]
    handles = []
    def receive(layer, name, pre=False):
        def hook(module, args, output=None):
            value = args[0] if pre else output
            if isinstance(value, tuple):
                value = value[0]
            records[layer][name] = value[:, -1:].detach().cpu().clone()
        return hook
    for i, layer in enumerate(b.model.layers):
        handles.extend((layer.self_attn.q_norm.register_forward_hook(receive(i, "q_norm")),
                        layer.self_attn.o_proj.register_forward_pre_hook(receive(i, "readout", True)),
                        layer.register_forward_hook(receive(i, "block_output"))))
    try:
        logits, _ = bridge.continue_logits(b, row["suffix_ids"], state, last_only=True)
        return dict(example_id=row["example_id"], document_id=row["document_id"],
                    prefix_ids=row["prefix_ids"], suffix_ids=row["suffix_ids"],
                    first_answer_position=len(row["prefix_ids"]) + len(row["suffix_ids"]) - 1,
                    layers=records, first_logits=logits[0, -1].detach().float().cpu().clone(),
                    b_article_prefill=False)
    finally:
        for handle in handles:
            handle.remove()


def parity_gate(bridge, a, b, tokenizer, sentinels, source_cache, qa, direct, implementation,
                config, torch, helpers, limits, expect_baseline):
    records = []
    for row in sentinels:
        limits.check()
        qa.clear()
        direct.clear()
        source = source_cache.get(row)
        state = bridge.compile(source, a, b, row["prefix_ids"])
        def replay(reader):
            with installed_reader(implementation, reader):
                logits, tail = bridge.continue_logits(b, row["suffix_ids"], state, last_only=True)
                values = [logits[0, -1].float().cpu()]
                for token in row["gold_ids"][:-1]:
                    logits, tail = bridge.continue_logits(b, [token], tail, last_only=True)
                    values.append(logits[0, -1].float().cpu())
                return torch.stack(values)
        original, modified = replay(qa), replay(direct)
        require(torch.isfinite(original).all().item() and torch.isfinite(modified).all().item(),
                "Nonfinite sentinel logits")
        error = modified - original
        numerical = dict(max_abs_logit_error=float(error.abs().max()),
                         relative_l2=float(error.norm() / original.norm().clamp_min(1e-12)),
                         argmax_equal=bool(torch.equal(original.argmax(-1), modified.argmax(-1))))
        require(numerical["max_abs_logit_error"] <= config["parity"]["max_abs_logit_error"] and
                numerical["relative_l2"] <= config["parity"]["relative_l2"] and numerical["argmax_equal"],
                "DIRECT full-vocabulary gold replay parity failed")
        with installed_reader(implementation, qa):
            ref, ref_tokens, _, _ = helpers.generate_lazy(bridge, b, tokenizer, row["suffix_ids"], state, 64)
        before = direct.stats["metal_calls"]
        with installed_reader(implementation, direct):
            text, tokens, _, _ = helpers.generate_lazy(bridge, b, tokenizer, row["suffix_ids"], state, 64)
        require(tokens == ref_tokens and text == ref, "DIRECT greedy raw-token parity failed")
        if expect_baseline:
            require(tokens == row["baseline_token_ids"], "Frozen current-baseline sentinel changed")
        require(direct.stats["pack_fallback_calls"] == 0 and
                direct.stats["metal_calls"] - before == len(b.model.layers) * len(tokens),
                "DIRECT fallback or incomplete direct coverage")
        records.append(dict(case_id=row["example_id"], numerical=numerical,
                            tokens=tokens, baseline_checked=expect_baseline,
                            reader_stats=dict(direct.stats)))
        del source, state, original, modified
    return records


def execute(args, config, inputs, guard, config_path):
    """Model imports and model work are confined to this explicitly gated call."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_no_distillation_comparison as helpers
    from run_autoresearch_qa import SourceCache, gold_objective, gradient_groups
    from run_lazy_qa_gate import cpu_tree
    from qa_lazy_reader import QALazyAttention
    from metal_direct_lazy_reader import MetalDirectLazyAttention
    import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
    torch = helpers.torch
    require(torch.backends.mps.is_available(), "MPS unavailable; no CPU fallback")
    campaign = project_path(config["campaign_root"])
    campaign.mkdir(parents=True, exist_ok=True)
    job_limits = JobLimits(campaign, config["limits"])
    jobs = campaign / "jobs-v2"
    trial = jobs / args.trial
    trial.mkdir(parents=True, exist_ok=True)
    attempt = trial / "attempts" / args.attempt
    attempt.mkdir(parents=True, exist_ok=False)
    recipe = (config["trials"][next(iter(config["trials"]))] if args.trial == "baseline"
              else config["trials"].get(args.trial))
    require(recipe is not None, "Trial is not explicitly authorized")
    require(args.trial != "baseline" or (args.mode != "train" and args.checkpoint == "warmstart"),
            "Baseline is the frozen warmstart reference, never a fit")
    identity = dict(config_sha256=sha(config_path), trial_id=args.trial, recipe=recipe,
                    warmstart=config["warmstart"], guard=config["guard"],
                    code_pins=config["code_pins"], model_files=config["model_files"],
                    data_family_coverage_limit=config.get("data_family_coverage_limit"),
                    architecture="unchanged R4 shared hard K/V route; frozen A/B; no B article input")
    identity_file = trial / "identity.json"
    if identity_file.exists():
        require(json.loads(identity_file.read_text()) == identity, "Trial identity changed")
    else:
        write_json(identity_file, identity)
    def event(stage, **values):
        record = dict(stage=stage, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      pid=os.getpid(), trial_id=args.trial, mode=args.mode, population=args.population)
        record.update(values)
        with (attempt / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        write_json(attempt / "status.json", record)
        print(json.dumps(record, allow_nan=False), flush=True)
    event("created", identity=identity, actual_pid=os.getpid(), quality_status="pending_external_grading")
    for relative in config["code_pins"]:
        target = attempt / "code" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project_path(relative), target)
        require(sha(target) == config["code_pins"][relative], "Archived executable source pin differs")
    write_json(attempt / "frozen-code.json", dict(code_pins=config["code_pins"],
        archived_sources={relative: file_ref(attempt / "code" / relative) for relative in config["code_pins"]}))
    shutil.copy2(config_path, attempt / "config.json")
    write_json(attempt / "input-identity.json", dict(identity=identity, guard=config["guard"],
               source_cases=config["source_cases"], prompt_sha256=config["prompt_sha256"],
               requirements_gate=config["requirements_gate"], requirements_visible_to_model=False,
               mode=args.mode, population="dev", max_new_tokens=64))
    before = None
    models = []
    bridge = optimizer = None
    step = 0
    training_boundary_safe = False
    pending_manifests = []
    original_handlers = {}
    def interrupt(signum, frame):
        raise InterruptedError("Signal " + str(signum))
    for signum in (signal.SIGINT, signal.SIGTERM):
        original_handlers[signum] = signal.signal(signum, interrupt)
    def frozen_verification():
        actual = [state_hash(m, torch) for m in models]
        require(before == actual, "Frozen model physical parameters/buffers changed")
        for path, digest in config["model_files"].items():
            require(sha(project_path(path)) == digest, "Physical model file changed")
        for path, digest in config["code_pins"].items():
            require(sha(project_path(path)) == digest, "Executable source changed during job")
        return dict(models_unchanged=True, physical_parameter_buffer_hashes=actual,
                    model_files_unchanged=True, source_pins_unchanged=True)
    lock = (ROOT / "results/handoff/.compute.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        event("compute_lock_acquired")
        job_limits.check()
        for path, digest in config["model_files"].items():
            require(sha(project_path(path)) == digest, "Model file pin changed: " + path)
        torch.set_num_threads(4)
        torch.manual_seed(recipe["seed"])
        random.seed(recipe["seed"])
        models = [load_frozen_model(project_path(config["model_directories"][role]), helpers, torch)
                  for role in ("source", "target")]
        a, b = models
        before = verify_initial_model_hashes(config, models, torch)
        tokenizer = helpers.AutoTokenizer.from_pretrained(project_path(config["model_directories"]["target"]),
                                                          local_files_only=True)
        verify_labels(inputs["train"] + inputs["dev"], tokenizer)
        qa, direct = QALazyAttention(), MetalDirectLazyAttention()
        bridge = helpers.make_module("routed_lazy_mse", a.config, b.config).to("mps")
        bridge.checkpoint_reader = True
        warm = torch.load(pinned(config["warmstart"]), map_location="cpu", weights_only=True)
        require(warm["step"] == 240, "Warmstart payload is not frozen step240")
        bridge.load_state_dict(warm["state"])
        del warm
        cache = SourceCache(a, config["training"]["cpu_cache_bytes"])
        teacher_cache = SourceCache(b, config["training"]["teacher_cpu_cache_bytes"])
        teacher_statistics = dict(prefill_count=0, forward_count=0, forward_seconds=0.0,
                                  prefill_seconds=0.0, cache_hits=0, cache_misses=0)
        environment = dict(torch=torch.__version__, python=sys.version, platform=sys.platform,
                           runtime_versions={name: importlib.metadata.version(name)
                                             for name in ("torch", "transformers", "numpy", "safetensors")},
                           macos=platform.mac_ver()[0],
                           mps=True, dtype="float32", model_hashes=before,
                           adapter_parameters=sum(p.numel() for p in bridge.parameters()),
                           data_counts={key: dict(questions=len(rows), documents=len({r['document_id'] for r in rows}))
                                        for key, rows in inputs.items()},
                           tokenizer_eos=tokenizer.eos_token_id,
                           stop_ids=b.generation_config.eos_token_id)
        write_json(attempt / "environment.json", environment)
        hooks_before = [(dict(l.self_attn._forward_hooks), dict(l.self_attn._forward_pre_hooks),
                         l.self_attn.__dict__.get("forward")) for l in b.model.layers]
        with installed_reader(implementation, qa):
            if args.mode == "train":
                require(args.until in PLANNED_STEPS, "Training target must be planned checkpoint")
                optimizer = torch.optim.AdamW(bridge.parameters(), lr=recipe["learning_rate"], weight_decay=0.0)
                if args.resume:
                    resume = project_path(args.resume)
                    require(resume.is_relative_to(trial) and resume.name in ("latest.pt", "interrupted.pt"),
                            "Resume only this trial's pinned optimizer snapshot")
                    receipt = json.loads(resume.with_name(resume.name + ".json").read_text())
                    require(receipt["sha256"] == sha(resume), "Resume file digest differs")
                    saved = torch.load(resume, map_location="cpu", weights_only=True)
                    require(saved["identity"] == identity, "Resume identity differs")
                    require(saved.get("resumable", True) is True, "Interrupted snapshot is forensic only, not a completed update boundary")
                    step = saved["step"]
                    bridge.load_state_dict(load_snapshot_state(saved, trial, torch))
                    optimizer.load_state_dict(saved["optimizer"])
                    torch.set_rng_state(saved["rng_cpu"])
                    torch.mps.set_rng_state(saved["rng_mps"])
                    random.setstate(saved["rng_python"])
                    del saved
                else:
                    require(not (trial / "latest.pt").exists(), "Existing fit requires explicit --resume")
                require(step < args.until, "Resume is already at/beyond requested target")
                training_boundary_safe = True
                order = document_order(inputs["train"], 720, recipe["seed"])
                schedule = [dict(step=i + 1, example_id=row["example_id"], document_id=row["document_id"],
                                 gold_ids=row["gold_ids"], prefix_tokens=len(row["prefix_ids"]))
                            for i, row in enumerate(order)]
                schedule_path = trial / "schedule.json"
                if schedule_path.exists():
                    require(json.loads(schedule_path.read_text()) == schedule, "Deterministic schedule differs")
                else:
                    write_json(schedule_path, schedule)
                event("training_started", step=step, until=args.until, adamw_reset=not bool(args.resume))
                def snapshot(include_optimizer, weight_checkpoint=None):
                    value = dict(identity=identity, step=step,
                                 resumable=True,
                                 checkpoint_selection="external_grounded_accuracy", quality_status="pending_external_grading")
                    if weight_checkpoint is None:
                        value["state"] = cpu_tree(bridge.state_dict())
                    else:
                        value["state_checkpoint"] = file_ref(weight_checkpoint)
                    if include_optimizer:
                        value.update(optimizer=cpu_tree(optimizer.state_dict()), rng_cpu=torch.get_rng_state(),
                                     rng_mps=torch.mps.get_rng_state(), rng_python=random.getstate())
                    return value
                for index in range(step, args.until):
                    job_limits.check(reserve_seconds=30)
                    training_boundary_safe = False
                    row = order[index]
                    qa.clear()
                    source = cache.get(row)
                    bridge.train()
                    optimizer.zero_grad(set_to_none=True)
                    gold_ce, logits = gold_objective(bridge, a, b, row, source)
                    teacher_metrics = {}
                    kl = torch.zeros((), device=b.device)
                    if recipe["objective"]["name"] == "gold_plus_teacher_kl":
                        with torch.no_grad():
                            prefix = teacher_cache.get(row)
                            helpers.synchronize(b.device)
                            teacher_begun = time.perf_counter()
                            teacher_out = helpers.continue_logits(b, row["suffix_ids"] + row["gold_ids"][:-1], prefix)
                            teacher_logits = teacher_out.logits[:, len(row["suffix_ids"]) - 1:]
                            require(teacher_logits.shape == logits.shape, "Teacher/student answer+EOS positions differ")
                            require(torch.isfinite(teacher_logits).all().item(), "Nonfinite teacher logits")
                            teacher_probs = teacher_logits.float().softmax(-1)
                            teacher_metrics = dict(teacher_gold_ce=float(torch.nn.functional.cross_entropy(
                                teacher_logits.reshape(-1, teacher_logits.shape[-1]),
                                torch.tensor(row["gold_ids"], device=b.device)).cpu()),
                                teacher_argmax_gold_fraction=float((teacher_logits.argmax(-1)[0] ==
                                    torch.tensor(row["gold_ids"], device=b.device)).float().mean().cpu()))
                            helpers.synchronize(b.device)
                            teacher_statistics["forward_seconds"] += time.perf_counter() - teacher_begun
                            teacher_statistics["forward_count"] += 1
                            teacher_statistics.update(prefill_count=teacher_cache.misses,
                                prefill_seconds=teacher_cache.prefill_seconds, cache_hits=teacher_cache.hits,
                                cache_misses=teacher_cache.misses)
                            del prefix, teacher_out, teacher_logits
                        kl = teacher_distribution_kl(logits, teacher_probs, torch)
                        del teacher_probs
                    loss = gold_ce + recipe["objective"]["kl_weight"] * kl
                    require(torch.isfinite(loss).item(), "Nonfinite gold-QA loss")
                    loss.backward()
                    gradients = gradient_groups(bridge)
                    norm = torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0, error_if_nonfinite=True)
                    old = {name: p.detach().clone() for name, p in bridge.named_parameters()}
                    optimizer.step()
                    step = index + 1
                    training_boundary_safe = True
                    updates = defaultdict(float)
                    for name, parameter in bridge.named_parameters():
                        group = "router" if "router" in name else ("key" if "key" in name else "value")
                        updates[group] += float((parameter.detach() - old[name]).float().square().sum().cpu())
                    del old
                    event("update", step=step, example_id=row["example_id"], document_id=row["document_id"],
                          ce=float(gold_ce.detach().cpu()), kl=float(kl.detach().cpu()), total_loss=float(loss.detach().cpu()),
                          objective=recipe["objective"], teacher_statistics=dict(teacher_statistics), **teacher_metrics,
                          gradient_norm=float(norm.cpu()), gradient_groups=gradients,
                          update_groups={key: value ** .5 for key, value in updates.items()},
                          gold_tokens=len(row["gold_ids"]), elapsed_seconds=time.monotonic() - job_limits.started)
                    del source, loss, logits, gold_ce, kl
                    qa.clear()
                    if step in PLANNED_STEPS:
                        destination = trial / "checkpoints" / ("step-%06d.pt" % step)
                        require(not destination.exists(), "Planned checkpoint already exists")
                        pt_save(destination, snapshot(False), torch, job_limits)
                        pt_save(trial / "latest.pt", snapshot(True, destination), torch, job_limits)
                        write_json(attempt / ("checkpoint-%d.json" % step),
                                   dict(step=step, path=str(destination.relative_to(ROOT)), sha256=sha(destination),
                                        quality_status="pending_external_grading", requires="separate DIRECT generation and external grades"))
                    if step % 10 == 0:
                        torch.mps.empty_cache()
                actual = order[:step]
                result = dict(status="training_complete", step=step, until=args.until,
                              quality_status="pending_external_grading",
                              teacher_statistics=teacher_statistics,
                              actual_exposures=dict(documents=dict(Counter(r["document_id"] for r in actual)),
                                                    questions=dict(Counter(r["example_id"] for r in actual))))
            else:
                step = checkpoint_name(args.checkpoint)
                if step:
                    checkpoint = trial / "checkpoints" / ("step-%06d.pt" % step)
                    receipt = json.loads(checkpoint.with_name(checkpoint.name + ".json").read_text())
                    require(sha(checkpoint) == receipt["sha256"], "Checkpoint digest differs")
                    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    require(saved["identity"] == identity and saved["step"] == step, "Checkpoint provenance differs")
                    bridge.load_state_dict(saved["state"])
                    del saved
                bridge.eval().requires_grad_(False)
                adapter_before = state_hash(bridge, torch)
                with torch.no_grad():
                    if args.mode == "generate":
                        sentinel_path = pinned(config["sentinel_manifest"])
                        sentinels = checked_rows(sentinel_path, "validation", guard["denied"])
                        require(len(sentinels) == 3 and all(isinstance(r.get("baseline_token_ids"), list) and
                                r["baseline_token_ids"] for r in sentinels), "Three registered exact baseline sentinels required")
                        verify_labels(sentinels, tokenizer)
                        # Always check old current baseline before loading a candidate into DIRECT.
                        if step:
                            candidate = cpu_tree(bridge.state_dict())
                            warm = torch.load(pinned(config["warmstart"]), map_location="cpu", weights_only=True)
                            bridge.load_state_dict(warm["state"])
                            del warm
                        baseline = parity_gate(bridge, a, b, tokenizer, sentinels, cache, qa, direct,
                                               implementation, config, torch, helpers, job_limits, True)
                        write_json(attempt / "baseline-parity.json", baseline)
                        if step:
                            bridge.load_state_dict(candidate)
                            del candidate
                            candidate_gate = parity_gate(bridge, a, b, tokenizer, sentinels, cache, qa, direct,
                                                         implementation, config, torch, helpers, job_limits, False)
                            write_json(attempt / "candidate-parity.json", candidate_gate)
                    generated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    scorer_records = defaultdict(list)
                    for row in inputs["dev"]:
                        job_limits.check()
                        source = cache.get(row)
                        common = dict(case_id=row["example_id"], example_id=row["example_id"], document_id=row["document_id"],
                                      trial_id=args.trial, step=step, population=args.population,
                                      identity=identity, answers=row["answers"])
                        if args.mode == "native":
                            for label, model, prefix in (("native_A", a, source),
                                                         ("native_B", b, helpers.prefill(b, row["prefix_ids"]))):
                                text, tokens, _, timing = helpers.native_generate(model, tokenizer, row["suffix_ids"], prefix, 64)
                                write_json(attempt / "predictions" / (row["example_id"] + "-" + label + ".json"),
                                           dict(common, trial_id=label, method=label, answer=text, prediction=text, tokens=tokens,
                                                token_ids=tokens, timing=timing, b_article_prefill=label == "native_B"))
                                scorer_records[label].append(dict(case_id=row["example_id"], answer=text, token_ids=tokens))
                        else:
                            direct.clear()
                            with installed_reader(implementation, direct):
                                started = time.perf_counter()
                                state = bridge.compile(source, a, b, row["prefix_ids"])
                                helpers.synchronize(b.device)
                                preparation = time.perf_counter() - started
                                calls_before = direct.stats["metal_calls"]
                                text, tokens, _, timing = helpers.generate_lazy(bridge, b, tokenizer, row["suffix_ids"], state, 64)
                                require(direct.stats["pack_fallback_calls"] == 0 and
                                        direct.stats["metal_calls"] - calls_before == 28 * len(tokens),
                                        "DIRECT fallback or incomplete free generation")
                                method = "lazy_gold" if args.trial == "baseline" else args.trial
                                record = dict(common, method=method, answer=text, prediction=text, tokens=tokens,
                                              token_ids=tokens, timing=timing, preparation_seconds=preparation,
                                              terminated_with_eos=tokens[-1] in set(environment["stop_ids"] if
                                                  isinstance(environment["stop_ids"], list) else [environment["stop_ids"]]),
                                              b_article_prefill=False, reader_stats=dict(direct.stats),
                                              quality_status="pending_external_grading")
                                write_json(attempt / "predictions" / (row["example_id"] + ".json"), record)
                                scorer_records[method].append(dict(case_id=row["example_id"], answer=text, token_ids=tokens))
                                if args.population == "dev" and row["example_id"] == config["evaluation"]["capture_example_id"]:
                                    capture = first_answer_capture(bridge, b, row, state, torch)
                                    capture.update(identity=identity, step=step, method="DIRECT lazy first answer",
                                                   checkpoint_sha256=sha(checkpoint) if step else config["warmstart"]["sha256"])
                                    require(int(capture["first_logits"].argmax()) == tokens[0], "Capture changed first decision")
                                    pt_save(attempt / "first-answer.pt", capture, torch, job_limits)
                                del state
                        del source
                        event("prediction", example_id=row["example_id"], step=step)
                    require(state_hash(bridge, torch) == adapter_before, "Generation changed adapter tensors")
                for method, records in scorer_records.items():
                    if args.mode == "native":
                        role = "source" if method == "native_A" else "target"
                        prefix = project_path(config["model_directories"][role])
                        weights = [project_path(path) for path in config["model_files"]
                                   if project_path(path).is_relative_to(prefix) and
                                   (path.endswith(".safetensors") or path.endswith(".bin"))]
                        require(weights, "Native model weight checkpoint is not pinned")
                        checkpoint_ref = file_ref(sorted(weights)[0])
                    else:
                        checkpoint_ref = file_ref(checkpoint) if step else config["warmstart"].copy()
                        checkpoint_ref.pop("step", None)
                    output = attempt / ("output-" + method + ".json")
                    write_json(output, dict(records=records, trial_id=method if args.mode == "native" else args.trial,
                                            method=method, step=step, generated_at=generated_at))
                    pending_manifests.append((attempt / ("generation-" + method + ".json"), dict(schema_version=1,
                        trial_id=method if args.mode == "native" else args.trial, method=method, step=step,
                        checkpoint=checkpoint_ref, generation_code=file_ref(attempt / "frozen-code.json"),
                        input_identity=file_ref(attempt / "input-identity.json"), output=file_ref(output),
                        source_sha256=config["source_cases"]["sha256"], prompt_sha256=config["prompt_sha256"],
                        requirements_gate=config["requirements_gate"], max_new_tokens=64, generated_at=generated_at,
                        ce_diagnostic=None, records=records, quality_status="pending_external_grading")))
                result = dict(status="generation_complete", step=step, questions=len(inputs["dev"]),
                              quality_status="pending_external_grading", mode=args.mode, population=args.population)
        hooks_after = [(dict(l.self_attn._forward_hooks), dict(l.self_attn._forward_pre_hooks),
                        l.self_attn.__dict__.get("forward")) for l in b.model.layers]
        require(hooks_before == hooks_after, "Receiver attention hooks/forwards were not restored")
        verified = frozen_verification()
        write_json(attempt / "frozen-verification.json", dict(verified, hooks_restored=True))
        for manifest_path, payload in pending_manifests:
            payload["frozen_verification"] = file_ref(attempt / "frozen-verification.json")
            write_json(manifest_path, payload)
        result.update(verified, hooks_restored=True, elapsed_seconds=time.monotonic() - job_limits.started)
        write_json(attempt / "summary.json", result)
        event("complete", **result)
        return result
    except BaseException as exc:
        failure = dict(status="interrupted" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else "failed",
                       exception_type=type(exc).__name__, message=str(exc), step=step, pid=os.getpid())
        if args.mode == "train" and bridge is not None and optimizer is not None:
            try:
                # A distinct optimizer snapshot preserves this attempt; never replace the last safe latest.
                payload = dict(identity=identity, step=step, state=cpu_tree(bridge.state_dict()),
                               resumable=training_boundary_safe,
                               optimizer=cpu_tree(optimizer.state_dict()), rng_cpu=torch.get_rng_state(),
                               rng_mps=torch.mps.get_rng_state(), rng_python=random.getstate())
                pt_save(attempt / "interrupted.pt", payload, torch, job_limits)
                failure["interrupt_snapshot"] = str((attempt / "interrupted.pt").relative_to(ROOT))
                failure["interrupt_snapshot_resumable"] = training_boundary_safe
            except BaseException as saving:
                failure["interrupt_snapshot_error"] = str(saving)
        if before is not None:
            try:
                failure["frozen_verification"] = frozen_verification()
            except BaseException as checking:
                failure["frozen_verification_error"] = str(checking)
        write_json(attempt / "FAILED.json", failure)
        event("failed", **failure)
        raise
    finally:
        for signum, handler in original_handlers.items():
            signal.signal(signum, handler)
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("train", "generate", "native"), required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--until", type=int, choices=PLANNED_STEPS, default=360)
    parser.add_argument("--checkpoint", default="warmstart")
    parser.set_defaults(population="dev")
    parser.add_argument("--resume")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approval-sha256")
    args = parser.parse_args(argv)
    require(args.attempt and all(c.isalnum() or c in "-_" for c in args.attempt), "Invalid exclusive attempt ID")
    checkpoint_name(args.checkpoint)
    require(args.mode != "native" or (args.trial == "baseline" and args.checkpoint == "warmstart"),
            "Native reference generation is only the separate baseline/warmstart mode")
    config_path = project_path(args.config)
    config = json.loads(config_path.read_text())
    inputs, guard = validate_config(config)
    require(args.trial in config["trials"] or (args.trial == "baseline" and args.mode != "train"),
            "Trial is not authorized in frozen configuration")
    if not args.execute:
        print(json.dumps(dict(status="validated_unrun", config_sha256=sha(config_path), mode=args.mode,
                              trial_id=args.trial, checkpoint=args.checkpoint, until=args.until,
                              selection="external_grounded_accuracy", sealed_test_opened=False)))
        return
    require(args.approval_sha256 == sha(config_path), "Root must approve the exact reviewed configuration digest")
    execute(args, config, inputs, guard, config_path)


if __name__ == "__main__":
    main()
