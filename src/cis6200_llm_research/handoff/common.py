"""Run records, atomic writes, timing, and explicit operation estimates."""
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import platform
import random
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else str(value).encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg["generation"]["max_new_tokens"] < 1 or cfg["evaluation"]["timing_repetitions"] < 1:
        raise ValueError("Generation length and timing repetitions must be positive")
    if not cfg["data"]["lengths"] or min(cfg["data"]["lengths"]) < 64:
        raise ValueError("Debug document lengths must be at least 64 tokens")
    if cfg["device"] == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable in this process. Run in a normal Mac terminal, or explicitly set device: cpu.")
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    return cfg


def synchronize(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def timed(fn, device):
    synchronize(device)
    start = time.perf_counter()
    result = fn()
    synchronize(device)
    return result, time.perf_counter() - start


def environment(cfg):
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in
                     ("torch", "transformers", "datasets", "pyarrow", "huggingface-hub", "numpy")},
        "device": cfg["device"], "dtype": cfg["dtype"], "attention": cfg["attention"],
        "mps_available": torch.backends.mps.is_available(),
    }


def memory():
    return dict(process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                (1 if platform.system() == "Darwin" else 1024),
                mps_allocated_bytes=torch.mps.current_allocated_memory() if torch.backends.mps.is_available() else None,
                mps_driver_bytes=torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else None)


@contextlib.contextmanager
def run_record(name, cfg):
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + name + "-" + str(time.time_ns())[-6:]
    path = ROOT / "results/handoff" / run_id
    path.mkdir(parents=True)
    lock = (path.parent / ".compute.lock").open("a")
    if name != "prepare":
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise RuntimeError("Another handoff compute command is running; serialize GPU work.") from None
    files = [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    files += sorted((ROOT / "src/cis6200_llm_research/handoff").glob("*.py"))
    files += sorted((ROOT / "tests/handoff").glob("*.py"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)
    meta = dict(status="running", run_id=run_id, config=cfg, environment=environment(cfg),
                code_revision=revision, dirty_diff_sha256=digest(diff),
                code_files={str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files if p.exists()})
    atomic_json(path / "run.json", meta)
    with (ROOT / "docs/experiment-log.md").open("a") as f:
        f.write(f"\n- `{run_id}`: {name}; configuration and provenance: `results/handoff/{run_id}/run.json`.\n")
    print(f"Run: {path}", flush=True)
    try:
        yield path
    except BaseException as exc:
        meta.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        meta["status"] = "complete"
    finally:
        meta["memory"] = memory()
        atomic_json(path / "run.json", meta)
        lock.close()


def model_flops(c, tokens, past=0, logits=0):
    """Analytic dense matmul FLOPs (FMA=2); attention counts executed rectangles.

    Includes the rotary-frequency outer product. Excludes elementwise operations,
    norms, softmax, embedding lookups and copies.
    It is deliberately called matmul_flops, never total measured FLOPs.
    """
    h, d, q, k, m, layers = (c.hidden_size, c.head_dim, c.num_attention_heads,
                            c.num_key_value_heads, c.intermediate_size, c.num_hidden_layers)
    projections = 2 * tokens * (2 * h * q * d + 2 * h * k * d + 3 * h * m)
    attention = 4 * q * d * tokens * (past + tokens)
    return layers * (projections + attention) + 2 * logits * h * c.vocab_size + tokens * d
