# Fixed lazy versus shared-QA baselines: quality and serving cost

**Status: stopped at the serving resource gate, 1 December 2026, 07:27 UTC.** All 26 first-seed QA points, including all 22 selectable points, are complete and independently audited. Frozen choices are headwise A600, dense A600 and nonlinear A960. The first cost part failed when its final document exceeded the preset swap-growth limit on both permitted attempts. There is no accepted full cost comparison. Replicas and held-out evaluation were not started; lazy received no new training and the final test remains sealed. [Stopped-state receipt](STOP-RECEIPT.json), [independent measurement-failure audit](../2026-12-01-quality-cost-serving-review/REPORT.md).

The nonlinear first setting reaches 74.22% QA, versus fixed lazy KD at 66.93%: +7.29 percentage points, paired-document 95% interval [1.56,13.39]. Headwise and dense reach 69.43% and 69.27%, with unresolved smaller gaps. The nonlinear result is promising development evidence, conditional on saved systems and model judgments. The first-seed screen is complete; replicas, held-out evaluation and serving costs are unfinished.

## Question and frozen protocol

Does the existing lazy reader earn its serving cost against properly QA-trained headwise and dense translation, wider closed-form/calibrated maps, nonlinear translation and native controls?

Frozen Qwen3-0.6B supplies the document state; frozen Qwen3-1.7B answers. Execution is FP32 on one M4 Pro Mac, using MPS/SDPA. Only interface coefficients are trained. New gradient baselines share 998 training questions from 256 documents, with the same saved example schedules: 240 warmup updates followed by 720 main updates. The first-seed screen has two main learning rates per gradient family and cumulative checkpoints at 0/240/600/960. The common warmup is reused between the two learning rates. All three first settings must finish before any second setting starts.

The primary metric requires **both independent blind model reviewers** to accept each answer as complete, source-supported and assessable. Average questions within each document, then weight documents equally. The development panel has 135 questions from 32 documents. Human validation is pending. Cross entropy and cache reconstruction do not select checkpoints.

The complete first-seed screen must be graded before family selection. Select the highest exact QA fraction, breaking ties by earlier cumulative step then lexical trial ID. Train two additional seeds at the frozen selected learning rate and horizon, with no further search or best-seed selection. Deterministic zero-update winners are references, not independent trained replicas. The separate final test has 128 documents and 490 answerable questions; it stays sealed until all preceding gates and independent acceptance are complete.

[Approved plan](../2026-11-30-baseline-quality-cost-plan/PLAN.md), [execution assignment](EXECUTION-ASSIGNMENT.json), [actual method cards](METHODS-V2.json), [QA registration](../../results/comparisons/20261130-baseline-quality-cost-v1/control/QA-REGISTRATION.json), [training catalog](../../results/comparisons/20261130-baseline-quality-cost-v1/control/TRAINING-CATALOG.json).

## Current development results

| System | Initialization | Warmup 240 | First setting 600 | First setting 960 |
|---|---:|---:|---:|---:|
| Headwise KL | 29.27% | 66.25% | 69.43% | 62.66% |
| Dense QA | 0.00% | 54.53% | 69.27% | 65.68% |
| Nonlinear CacheLink QA | 0.00% | 58.91% | 70.94% | 74.22% |

Fixed references: lazy KD 66.93% (90/135 accepted questions), lazy gold 65.73% (89/135), native B 65.21% (89/135), native A 62.92% (82/135). Question counts and equal-document percentages have different denominators.

CFM2 and CFM8 each score 0.00% (0/135). CacheBridge2 scores 18.70% (25/135); CacheBridge8 scores 38.23% (48/135). All are fresh generations accepted with frozen-weight and implementation checks. These local recipes are not full reproductions of the papers.

![Selected first-seed systems and fixed references, with document-bootstrap intervals](firstseed-selected-quality.png)

Against fixed lazy KD, nonlinear600 is +4.01 percentage points, paired-document bootstrap 95% interval [−0.21,+8.70], and nonlinear960 is +7.29 points [1.56,+13.39]. The latter accepts 100/135 questions, with 34 incomplete cases and five explicit wrong/unsupported-claim cases; these failure counts overlap. All 135 outputs stop at EOS. Fixed lazy accepts 90/135, with 43 incomplete and 13 wrong-claim cases. Nonlinear960 averages 18.36 output tokens, versus lazy's 18.99.

Headwise600 is +2.50 points [−4.48,+9.58]; dense600 is +2.34 [−3.28,+8.44]; native B is −1.72 [−9.11,+5.94]. Those smaller gaps remain unresolved. CacheBridge8 is −28.70 points [−39.11,−16.72]. All intervals condition on these saved systems, cover document sampling only, and exclude training-seed and judge uncertainty. They are exploratory, with no multiplicity correction or post-selection coverage guarantee.

The first curves are not monotonic: headwise960 is below headwise600, and dense960 is below dense600. This alone does not establish overfitting or another specific cause. The second settings are evaluated as precommitted.

The higher-rate second settings score 62.55%/63.49% for headwise600/960, 56.61%/61.51% for dense, and 62.08%/72.55% for nonlinear. None improved its family's lower-rate peak. [Complete sealed screen](../../results/comparisons/20261130-baseline-quality-cost-v1/scoring/batch-009/ANALYSIS.json), [all 26 point scores](firstseed-screen-tables/all-firstseed-QA.csv), [all paired deviations from fixed lazy](firstseed-screen-tables/paired-deviation-from-fixed-lazy.csv).

The frozen trained-family choices are headwise600 at main LR0.0003, dense600 at LR0.00003 and nonlinear960 at LR0.00003. Each of the two new seeds will run 240 warmup plus 360 main updates for headwise/dense, or 240+720 for nonlinear; the original 720-step main scheduler horizon is preserved. Closed-form CFM2 wins its zero-score tie by the predefined lexical rule; CacheBridge8 is selected. Both widths remain in the development cost comparison. [Frozen choices](../../results/comparisons/20261130-baseline-quality-cost-v1/selections/SCREEN-FREEZE.json), [qualified independent selection audit](FIRSTSEED-SELECTION-INDEPENDENT-REVIEW.json).

Reuse is exact within each designated cumulative authority, including all 462 fixed-reference judgments. A broader audit found two identical answers from historical, nonreference lazy360 results outside that pool that were graded again. One changes an unselected DenseB600 question: its as-run score is 1087/1920 (56.61%); substituting the original sealed judgments gives 1067/1920 (55.57%). The other changes only wrong-claim wording. Every selected checkpoint, selected score and replica horizon is unchanged under this sensitivity. Canonical books and choices remain immutable; this is not a claim of global historical judgment reuse or an adjudication of which repeated judgment is correct. [Exact records, original seals and sensitivity](HISTORICAL-REUSE-SENSITIVITY.json).

[Sealed batch007 scores and per-question grades](../../results/comparisons/20261130-baseline-quality-cost-v1/scoring/batch-007/ANALYSIS.json), [paired calculations](INTERIM-PAIRED-QA-BATCH007.json), [vector figure](preliminary-quality-batch007.svg).

An independent audit reproduced all 20 point scores, 19 bootstrap intervals, checkpoint provenance and unchanged reused judgments. This checks arithmetic and provenance rather than adding human validation. [Independent audit](BATCH007-INDEPENDENT-REVIEW.json).

## Training opportunity and comparison limits

The fixed lazy checkpoints and their historical search are preserved. Lazy KD720 is a continuation of an earlier warm240, so its history contains 960 weight-affecting QA updates plus earlier fitting/search. The current study gives challengers the shared QA opportunity without rerunning lazy; it does not erase the incumbent's historical advantage. All training lineage and exposure differences remain disclosed.

Native A/B are frozen references and receive no QA adaptation. A trained interface exceeding native B's score therefore does not isolate better information extraction or establish that B lacks the underlying capability; adaptation and answer behavior also differ. A QA-adapted native-B control is outside this study.

The systems also differ in coordinates, support and capacity. Lazy reads cached post-key-normalization/post-RoPE keys, with document routes fixed before the question; B's attention queries remain dynamic. The headwise arm is a KV-Lingo-style shared-QA adaptation: same-layer/same-head raw pre-normalization maps, followed by target normalization/rotation and native-B KL training. Dense QA uses all source heads jointly in post-normalization/pre-RoPE coordinates. CacheLink adds a nonlinear residual over an eight-source-layer fitted base. Objectives and layer support differ as declared in the method cards. A complete-system quality gap cannot isolate routing or nonlinearity as its cause.

Metadata-only construction counts 7.34M coefficients for headwise KL, 58.78M for dense QA, and 29.82M for the fixed lazy architecture. CacheLink has 154.17M SGD-trainable residual coefficients plus a 469.82M frozen fitted base. CFM2/8 have 117.50M/469.82M fitted coefficients; CacheBridge2/8 have 14.74M/58.78M. Closed-form/calibrated coefficients are capacity, not SGD updates. All serving parameters are frozen. Parameter bytes exclude document caches, routes, workspace and allocator overhead. Native safetensors counts describe serialized slots, including separately stored embedding/output copies, not unique runtime parameters.

Both models use 28 layers, eight KV heads and head dimension 128. Retaining A's document cache therefore has the same nominal K/V tensor geometry as a translated B cache at the same token count and precision. Avoiding translation alone does not establish lower retained-cache memory; routes, adapters, tails and workspace must be counted separately.

[Lineage/exposures](TRAINING-LINEAGE.json), [corrected parameter metadata](PARAMETER-BUDGETS-V2.json), [independent count review and correction history](PARAMETER-COUNT-REVIEW.json).

## Execution evidence and incidents

Shared feature capture saved 256 training documents and 131,072 paired body positions in exact FP32. Every saved feature pack passed file-hash and tensor-equality readback. Later jobs check frozen manifests and file metadata. FP64 sufficient statistics are reused across overlapping supports without changing the fitting equation. The owned external namespace has a 144GiB cap and 16GiB reserve; no unrelated cleanup is authorized.

A bounded retrospective CFM check found good training-body reconstruction on one saved layer/document slice and no gross layout or CPU-arithmetic error there. All feature records omit 37 leading and two trailing prefix positions, so boundary reconstruction remains unvalidated. Its causal role is untested. Poor QA did not trigger retuning.

The original nonlinear warmup completed all 240 updates unchanged, despite intermittent memory pressure and slower steps. A reviewed prospective training-only housekeeping change applies to later CacheLink updates: at completed optimizer boundaries, synchronize, collect unreachable Python objects and release unused MPS allocator cache. Current/driver memory snapshots and housekeeping time are logged. No cross-step graph leak or bitwise training-trajectory equivalence was established. Data, precision, optimizer, learning rate, schedule and scored positions stay as declared. Serving measurement code remains the exact original frozen version.

The nonlinear first main setting completed all 720 updates and 13,299 scored positions in 2,590 seconds of training-phase wall time including checkpoint saving. Parent and child exited successfully; model, input and code proofs passed. [Accepted main summary](../../results/comparisons/20261130-baseline-quality-cost-v1/jobs/train-cachelink-s62002911-a/v1/summary.json), [exact second-setting/generation review](SECOND-SETTING-AND-CL-QA-REVIEW.json).

All nine first-seed gradient phases now reconcile to 5,040 retained updates: 1,680 updates and 30,826 scored answer/EOS positions per family, counting shared warmup and both main trials. Saved event sequences match the frozen phase schedules exactly; every recorded loss and gradient diagnostic is finite, and all model/input/code proofs pass. This is full search work, not the update count embodied in each selected checkpoint. [Training reconciliation](FIRSTSEED-TRAINING-ACCEPTANCE.json), [independent readiness audit](SCREEN-READINESS-INDEPENDENT-REVIEW.json).

The nonlinear zero-residual initialization reproduced all 135 saved CFM8 development token sequences and answers exactly. This checks the intended base-preserving initialization on this panel; it does not establish equivalence for all inputs. [Saved-output comparison, with no new model runs or judgments](NONLINEAR-ZERO-INIT-EQUIVALENCE.json).

[Feature acceptance](FEATURE-ACCEPTANCE.json), [fitting implementation](FIT-IMPLEMENTATION.json), [CFM diagnostic scope](CFM-FAILURE-AUDIT.json), [original nonlinear resource episode](NONLINEAR-WARMUP-RESOURCE-EPISODE.json), [memory-maintenance history](../../results/comparisons/20261130-baseline-quality-cost-v1/control/TRAINING-MEMORY-MAINTENANCE.json), [cost-source restoration witness](COST-SOURCE-RESTORATION.json).

## Serving resource failure and pending work

**The first-seed cost matrix is incomplete and unaccepted.** Part0 saved 68 whole paired attempts: 63 environment-valid blocks and five rejected attempts. The valid subset contains 32 controlled blocks and 31 natural document blocks; the full study requires 128 valid blocks plus the separate 64-group B-only control. Part1 and B-only never started. Block95 (`zzgensmp`) showed maximum sampled swap growth of 478.38MiB on its original attempt and 604.06MiB on its full retry, both above the fixed 256MiB limit. The earlier blocks80/90/92 each passed their one retry. All observations remain saved. No third retry, threshold relaxation, document exclusion, width/precision change or budget reset was made. [Original launch review](FIRSTSEED-COST-PRELAUNCH-REVIEW.json), [all raw attempt references and stopped-state facts](STOP-RECEIPT.json).

Measure switch-to-first-answer-token, subsequent-token decoding, complete-answer time and retained memory for the exact selected checkpoints. Controlled sequential fixed-history replay and natural generation stay separate. Charge document preparation once, preserve independent question tails, and include prepared native B as a reuse control. Raw-key methods are unavailable from an ordinary A cache unless their required raw state was captured beforehand; that boundary is N/A rather than free.

The controlled panel is eight documents × four questions, one/four-question reuse, four repetitions. Natural timing covers all 135 development questions twice. Frozen cyclic method order and paired environment checks retain slow valid observations; an invalid paired block permits one full retry. Separate B-only measurements avoid charging idle A residency to standalone B. Memory snapshots and logical storage are not true allocator peaks. Cold setup, adapter loading and warm serving have separate scopes.

The main handoff process keeps A and B resident. The separate B-only weight-loading probe uses a fresh model instance with uncontrolled filesystem-cache warmth; it does not measure an actual A-offload/B-load request. Any final switching-cost claim must retain this residency limitation.

Independent review reproduced all 35,043 environment observations and checked all 4,312 question measurements. Natural token IDs/text match their accepted checkpoint outputs, and the terminal proof preserves frozen models, inputs, code, evaluation modes and restored hooks/forwards. The failure concerns timing-environment validity. These system-wide swap readings do not identify a causal method or prove intrinsic hardware infeasibility. No latency ratios or complete memory/cost tradeoffs are published from the partial matrix. Eight matched, outcome-selected [development examples](matched-development-examples/REVIEW.md) are preserved as qualitative evidence, with no new judgments or causal interventions.

Remaining work is the full accepted cost comparison, both frozen replica seeds and their own costs, actual final completion-graph acceptance, source-only held-out criteria, one-shot test generation/grading, and the blind human-validation packet. This study has reached its predefined insufficient-resource stop/review condition; it is not complete. A fresh-process arrangement or another resource change would require a recorded prospective protocol revision and independent review. It cannot retroactively convert these failed attempts into an accepted original matrix.

The original hard deadline is **2 December 2026, 09:20:49 UTC**. Per-job limits, resource caps and update counters are not reset. The independent [budget/gate review](BUDGET-AND-GATE-REVIEW.json) finds conditional feasibility, with serving and late-test runtime still being observed. The frozen selections imply 4,320 replica updates after 5,040 first-seed updates, or 9,360 retained updates in total, within the 11,520 cap; five discarded mechanical-pilot updates are separate. Keep one model job at a time under the shared compute lock. No paid compute, API judges, installs, external messages or further architecture search are part of this study.

The compute task `baseline-quality-cost-root-20261130` is stopped at this resource blocker. A separate [independent stop/recovery review](../2026-12-01-quality-cost-stop-review/REPORT.md) confirms that no unchanged-protocol retry remains. Checkpoints, selections, sealed grades, RNG/optimizer states and raw timing evidence remain preserved. No owned model job is active; the owned awake helper has been stopped without changing unrelated processes or system settings. [Cleanup receipt](STOP-CLEANUP.json), [checked QA figure](STOP-QUALITY-FIGURE-REVIEW.json), [stopped status](CURRENT.json), [continuation record](CONTINUATION.md), [preserved earlier report](REPORT-through-batch006-before-edit.md).
