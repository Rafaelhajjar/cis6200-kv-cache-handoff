# Current experimental setting and interpretation contract

The frozen config and code inside each campaign are authoritative for that run. This page records common conventions and the November 24 comparison; it does not silently amend old results.

## Models and environment

Frozen Qwen3-0.6B → Qwen3-1.7B on local M4 Pro / 24 GB unified memory, MPS, float32, SDPA, batch one. Pinned source revision `c1899de289a04d12100db370d81485cdf75e47ca`; target revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Use the existing `.venv`, `uv.lock` and run `environment.json`; don't infer a dependency version from current package defaults. Models/tokenizers are archived under the baseline campaign's `input-snapshot/models/` and also have local cache locations.

The older root design's bf16 assumption was planning text. All reported pilot numbers cited here use the saved float32 environment. Disk capacity is live state, not a fixed 30 GB promise.

## Data and task boundaries

- November 24 fitting reuses 24 training documents and 6,144 sampled paired cache positions with exact recorded positions/hashes. The sampled cache features are stored pre-RoPE; the runner restores each original phase for the shared post-RoPE fits.
- Development evaluation: 48 synthetic cases = 16 documents × lengths 256/2048/4096, plus 50 RepLiQA questions from 10 documents. Length variants are interleaved by document in the manifest. Multiple questions/lengths from one document are dependent observations.
- Document train/validation/development boundaries and pinned manifests must remain disjoint as specified by each run. The development set has already been inspected repeatedly; do not call it untouched test data. Final RepLiQA holdout has not been used.
- Document/chat prefix is processed before the question. The suffix contains the question and no-thinking assistant prefix. Greedy generation is capped at 64 tokens in the matched comparison.

## Objectives are distinct

Historical baselines/architecture runs include raw-continuation output KL and method-specific calibration. November 24 fits cache reconstruction only: no LM output distillation, answer CE or B QA forwards during fitting. Expert fitting adds a normalized K-plus-V MSE optimization after initialization; fixed and dense fits are closed-form. Capacities and optimization budgets are not matched.

Raw-document calibration versus chat-QA deployment remains a known boundary/mismatch; the no-distillation comparison does not fix it. Fit-data reconstruction error is not held-document QA performance.

## Checks and statistics

Prompt boundaries, positions, cache isolation, frozen weights, gradient flow where needed, and reader/native/materialized parity have separate evidence. Native B roundtrip alone does not validate a new custom reader. Record actual distribution differences and token agreement, not an arbitrary absolute tolerance in isolation.

Use paired document-group bootstrap and report the number of independent groups. Report synthetic strict EM, exact code presence as a separate format-tolerant diagnostic, natural EM/token F1 and suitable likelihood diagnostics. Token F1 is not an accuracy percentage. Teacher-forced reference NLL is not free-generation accuracy; paraphrase and EOS conventions matter.

## Cost contract

Separate source prefill (sunk in the handoff scenario), translation/router compile and packing, retained state, B question/first-answer processing, per-token generation, and selective recomputation if a later method uses it. Measure total handoff FLOPs where supported and report memory/bytes and local latency separately. Padding/packing costs count. Retaining the full A cache is not a KV-memory saving. Historical control quality is reused in November 24 with fresh native parity checks on one item per dataset; historical control timing is not used to claim a new speedup.

## Study registration and change control

Before an assigned experiment, record a stable ID, question, input access, controls, exact versions/splits, fit budget, main outcome and decision criterion. Register it in `coordination/studies.json` and claim an assigned task. A change of coordinates, fit objective, model pair or reader semantics requires a new explicit version/campaign; preserve old checkpoints and frozen code. No new experimental direction is chosen by the documentation system.
