# Environment and historical baseline commands

**Current navigation (November 24):** use [README](../README.md), [methods](methods.md), [study index](experiment-log.md) and `python3 scripts/research_handoff.py status`. The four-method comparison described below is the completed November 4–5 baseline. Its `CURRENT-COMPARISON.json` pointer is historical, not a live inventory of all work. The shared-hidden-memory campaign also completed despite its early deferred planning text. Do not rerun setup or start the old queue as onboarding.

The remaining text preserves detailed environment/engineering reference material; per-run frozen configs and completion artifacts take precedence.

## Historical handoff environment

The environment runs locally on the M4 Pro with 24 GB unified memory. It uses
an independent uv-managed Python 3.12, pinned dependencies in `uv.lock`, frozen Qwen3-0.6B → Qwen3-1.7B,
PyTorch/MPS, float32, SDPA, and deterministic non-thinking generation.
Float32 is the validated default; changing precision requires rerunning `check`.

## Four-method comparison

The current campaign is indexed by
[`results/comparisons/CURRENT-COMPARISON.json`](../results/comparisons/CURRENT-COMPARISON.json).
It prepares CFM, KV-Lingo, CacheBridge v2 and CacheLink on a common bounded pilot
budget, then evaluates 98 development examples in nine conditions. Read its
`PROTOCOL.md` for departures from the paper recipes, `recovery/INCIDENT.md` for
the runner restart, and `RECOVERY.md` for the archive/verification procedure.
The pointer records whether evaluation and final verification have finished.
The evidence below records the earlier engineering smoke checks.

## Commands

Run from the repository root:

```bash
cd "/Users/rafaelhajjar/Desktop/Fall 2026/02_CIS-6200_Advanced-ML/Projects/CIS 6200 Research Project"
uv sync --locked --extra test
.venv/bin/python -m pytest -q
.venv/bin/kv-handoff --help
```

Models and data are already downloaded on this machine. On a fresh checkout:

```bash
.venv/bin/kv-handoff fetch
.venv/bin/kv-handoff prepare
```

`fetch` uses the pinned model revisions. `prepare` uses pinned dataset revisions,
verifies existing manifests, and refuses changed data settings in the same directory.
For a smaller fresh dataset, use `--config configs/handoff/smoke.yaml` before the
subcommand. Check, fit, and evaluate default to the paths in the chosen config.

```bash
.venv/bin/kv-handoff check --lengths 256 2048 4096
.venv/bin/kv-handoff fit
.venv/bin/kv-handoff distill --checkpoint results/handoff/20261104-174735-fit-956000/bridge.pt
.venv/bin/kv-handoff evaluate --split debug --limit 12 --checkpoint ridge=results/handoff/20261104-174735-fit-956000/bridge.pt --checkpoint distilled=results/handoff/20261104-175004-distill-871000/bridge.pt
.venv/bin/kv-handoff evaluate --data data/processed/handoff/repliqa.jsonl --limit 8 --checkpoint distilled=results/handoff/20261104-175004-distill-871000/bridge.pt
```

Every command prints its output directory. New fitting/training runs produce a new
`bridge.pt`; substitute that path when evaluating. Resume by supplying its path
and `--steps 40`, for example: `steps` is the total update count, not additional
updates. Checkpoints include optimizer state, CPU RNG state, model revisions,
training-data hash, and loss history. Training is deterministic cyclic sampling,
with dropout disabled. Only one compute command can run at a time in this project.

## Verified evidence

- Unit tests cover cache continuation/isolation, both map layouts and layer supports,
  gradients, frozen weights, synthetic affine recovery, exact checkpoint resume,
  scoring, leakage checks, paired statistics, and a CPU profiler cross-check.
- `20261104-175719-check-717000`: native cache equivalence and translator backward
  pass at 256/2K/4K. Full and split generation agree. Maximum logit discrepancy is
  below 0.00034; diagnostic KL is below 6e-11. Cache rebuild error is exactly zero.
- The learning smoke reduces KL while SHA-256 checks confirm all A/B weights stay
  unchanged. Reloaded translator outputs agree exactly. Wrong-document and
  corrupted-value-cache controls change B's behavior.
- `20261104-174735-fit-956000`: ridge fitted on 32 FineWeb-Edu documents, 8,192
  prefix tokens. `20261104-175004-distill-871000`: 20 updates through frozen B.
- `20261104-175241-evaluate-138000`: 12 retrieval debug examples across 256/2K/4K,
  seven paired conditions. Native B, reinjection and source A score 12/12 EM;
  no-context, direct transfer, ridge and the short distilled run score 0/12 EM.
  This verifies a context-dependent task and the complete experiment path.
- `20261104-175856-evaluate-380000`: eight answerable RepLiQA development questions
  from two documents. Mean token F1: native B/reinjection 0.4368, no-context B
  0.0862, source A 0.4258, direct transfer 0.0454, ridge 0.1100, distilled ridge
  0.1083. This is a small functionality check, not a benchmark-quality estimate.
- Real-model resume: updates 21–22 together (`20261104-180243-distill-859000`)
  match saving after update 21 and resuming (`20261104-180451-distill-442000`).
  `results/handoff/resume-verification.json` records exact equality of translator
  weights, Adam state, loss history and RNG state. This also verifies training in
  the standalone Python environment.

The prepared pilot has 32 development and 128 reserved test documents for RepLiQA,
plus independent synthetic debug/development/test documents. Whole documents are
kept intact; natural RepLiQA lengths are approximately 931–1,755 tokens. They are
not mislabeled as 2K/4K tests. Unanswerable examples are retained in the manifest
and excluded from the current answerable-QA run. No final holdout has been evaluated.

## Costs and practical limits

The primary implemented compute estimate is **dense-matmul FLOPs**, with FMA=2,
including model projections, attention rectangles, output projection and rotary
frequency products. It excludes elementwise operations, normalization, softmax,
embedding lookups and copies. It is an analytic estimate, not measured total FLOPs.
The tiny eager CPU case matches the profiler's matmul counts exactly. Fused SDPA
may skip masked work, so these are dense-operation estimates for that backend.

Each result records state preparation, question processing through the first
answer token, complete answer-generation timing, cache bytes and translator
parameters. Timers synchronize MPS. There is no cross-question amortization; A's
ordinary prefix pass is sunk. Native-cache reinjection retains native preparation
cost. Both model weights are warm. The native prefix preparation has one timing
sample per example; question/generation timing has two. These smoke timings are
not a rigorous latency benchmark, and the initial shape may include compilation.
Inputs are pretokenized; prompt construction and scoring are outside the model
timers. Cache mounting clones prefix tensors for isolation in every cached condition,
including native B. That overhead is included in the question timer; benchmark an
optimized native prefill path before making a practical speedup claim.

At 4K, the float32 B prefix cache is about 903 MiB including prompt overhead.
The long-gradient check sampled about 10.7 GiB of live MPS tensor memory and
17.0 GiB of driver allocation. Driver allocation includes cached buffers; it is
not a separately additive process-memory measurement. Batch size is one.
Model files use about 5.2 GB, the environment about 0.9 GB, and text manifests
about 25 MB. No corpus of full caches is stored. Allow a few minutes for real
checks; the 12-example, seven-condition retrieval run takes several minutes.

Arrow 26.0.1 hung during preparation's process shutdown. Arrow is pinned to 21.0.0;
a fresh preparation and repeated-manifest verification both exit successfully.

## Research boundary

The environment works; the earlier short trained smoke baselines are weak. Their failure is
useful debugging evidence, not a SOTA result. See [baseline fidelity](baseline-fidelity.md).
The four-method campaign adds selected layer support, head mixing, CacheBridge
readout calibration and CacheLink residuals, with reduced data/training budgets.
Next: inspect development behavior and validation curves, strengthen the training
and data protocol, then choose the contribution. RULER, receiver repair and
hidden-state supplementation are not implemented. No novelty, near-native transfer,
or matched-cost superiority is claimed.

`run.json`, `predictions.jsonl`, `summary.json`, configuration snapshots, hashes and
checkpoints live under `results/handoff/<run_id>/`. Incomplete/failed runs remain
marked; predictions are flushed as they complete. Generated files stay out of Git.
