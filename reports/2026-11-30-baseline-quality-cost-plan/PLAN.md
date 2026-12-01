# Baseline training and serving-cost comparison, with lazy fixed

Proposed 30 November 2026. **Planning only.** No implementation, fitting, evaluation, timing run, executable queue or final-test access is authorized by this document. It replaces the proposed requirement to retrain lazy. The existing lazy checkpoint remains fixed.

**1. Question and success criterion**

Can our existing lazy reader deliver useful grounded-answer quality compared with substantially better-trained competing methods, and when does its total serving cost justify using it?

Keep the existing north-star metric: both independent reviewers accept that an answer is assessable, complete and source-supported; average questions within each document, then average documents equally. Report incorrect/unsupported claims, incomplete answers and grading disagreements separately. Do not replace this with cache reconstruction loss, word overlap or a weighted quality/latency score.

Measure switching and generation separately, then combine them. Present quality, switch-to-first-token latency, subsequent-token latency, complete-answer time and memory together. Do not announce a useful speedup from a switch-time improvement alone. Do not infer equal quality merely because confidence intervals overlap.

This is a practical comparison against a fixed, historically advantaged incumbent. It does not isolate routing or architecture as the cause of a quality difference. Unequal model capacities, source-layer access and historical search remain visible.

**2. What stays fixed and what we reuse**

- Source A: frozen Qwen3-0.6B. Receiver B: frozen Qwen3-1.7B. Reuse the pinned local model/tokenizer files and current FP32/MPS setting.
- Main incumbent: `lazy_kd@720`, checkpoint SHA256 `cf9b494cad216d60b90497372636dde6782e7048025738007ef1629e777a51c0`. Reuse its weights and accepted direct-source reader; no new lazy fitting or selection.
- Keep `lazy_gold@720` as a fixed secondary reference. Do not choose between the two after seeing new results.
- Training: the existing 998 questions / 256 documents. These include the unchanged old 242 questions / 64 documents plus 756 questions / 192 added documents.
- Development: the existing 135 questions / 32 documents, with unchanged tokenized prompts, non-thinking greedy decoding, 64-token cap, valid EOS stop set and frozen source-only rubric.
- Confirmation: the separate sealed 128-document test. Its contents are not needed for implementation, training, tuning or the development cost benchmark. Existing metadata records 490 questions; do not open or hash its payload during those stages.
- Preserve existing runs, judgments and failures. The earlier FineWeb-trained baseline results are historical saved-system checks, not the new fairer training comparison. The downloaded third-party KV-Lingo checkpoint is not part of this plan.

Training-file SHA256: `67302435c67f59994e5f6f6e9a8ca4f8c05e35944d8ae3e9d79be46a98037816`. Development-file SHA256: `cda8950f683985e4f79e3856f4974ce2aff7a48cdc520e100015164ec7bb84de`. The current [guard](../../results/autoresearch/20261129-lazy-accuracy-v1/data/TRAINER-GUARD.json) controls permitted inputs.

**3. Baselines and their exact identities**

| System | What we prepare | Training/fitting and deployment boundary |
|---|---|---|
| Lazy KD720 | Existing checkpoint, unchanged | Main incumbent; direct reader, document-only source cache, B computes question/answer tail |
| Lazy Gold720 | Existing checkpoint, unchanged | Secondary reference; no new training |
| KV-Lingo-style headwise | Bias-free, same-layer headwise K/V maps; raw pre-key-normalization keys; target key normalization then RoPE | Closed-form initialization plus forward native-B KL. Retrained on our QA corpus and document-handoff task; explicitly not a full paper reproduction |
| Dense-QA | Full-head affine translator at the corresponding layer | Gold-answer CE plus 0.1 forward native-B KL after warmup; materialize B's document cache once. This is not CFM |
| CacheLink-QA | Frozen fitted ridge base plus separate K/V stems, coupled nonlinear residual and zero-output initialization | Gold-answer CE plus 0.1 KL after warmup. Preserve the residual architecture; disclose adapted data/objective/budget |
| CFM | Layer selection and closed-form full-head affine fitting | Fit on the shared training articles; preserve the native reconstruction objective, without inventing SGD updates |
| CacheBridge | Compact head-local fitting plus constrained, layer-ordered attention-readout calibration | Use only shared training articles/questions; preserve fixed K maps and constrained V corrections, then fold corrections |
| Native A / Native B | Frozen models, no mapper training | Essential quality and cost controls; B's native document cache can be prepared once and reused |

Before execution, an independent mechanism review must pin each method's head/layer support, bias, normalization/RoPE handling, objective, source inputs and optimized serving path. The old dense, post-key-normalization KV-Lingo pilot must not be relabelled as the headwise pre-normalization method.

Source-layer support is a declared method choice, not a claim that wider is automatically better or more faithful. Propose `k=2` and `k=8` fitting variants for CFM and compact head-local CacheBridge, with training-only layer selection; select and report them under the same frozen development rule, and retain their width-specific quality/cost results. Use `k=8` for the main CacheLink-QA base, consistent with the architecture motivating that reference; any `k=2` mechanics/resource variant is named separately. The independent mechanism review must justify these choices for our model pair before fitting. A feasibility check comes first: at this shape, full-head `k=8` FP32 affine coefficients alone are about 1.75 GiB, before statistics, optimizer state or caches. If a wider configuration is infeasible locally, report that and revise the resource scope explicitly; do not publish a small variant as its replacement.

The main handoff remains **A reads the document before the question; B reads the question**. A full-prompt/question-aware source run answers a different question and is excluded here. KV-Lingo's final-prefix-token holdback must be implemented without dropping or duplicating tokens.

Raw pre-normalization keys are richer than an ordinary source cache. Capture them during A's prefill where required, and account for capture time, retained bytes and transient coexistence with the ordinary cache. If only an ordinary A cache exists, mark that method unavailable under that boundary unless a validated conversion exists. Do not claim lost normalization magnitude can simply be recovered.

**4. Training opportunity, with no lazy rerun**

First produce a safe aggregate lineage/exposure ledger from existing training metadata and allowed training records. Separate:

1. Weight-affecting history: lazy's older pseudoinverse/cache-MSE initialization, selected 240-update QA warmstart and 720 new KD updates.
2. Development effort: the warmstart was selected from a completed 720-update run, plus other historical calibration, tuning and checkpoint inspections. Charging only 960 updates would understate the work used to acquire it.

Verified older initialization used 24 FineWeb articles / 6,144 sampled cache positions plus expert MSE fitting. The new 720 updates used 13,299 scored answer-plus-EOS positions. Derive the exact inherited first-240 token exposure before describing challengers as exposure-comparable. Unknown historical work remains explicitly unknown; it does not trigger lazy retraining.

For the three gradient-trained challenger families, propose the same scheduled example IDs and answer-history positions in two stages:

| Stage | Data and exposure | Dense-QA / CacheLink-QA | Headwise KV-Lingo-style |
|---|---|---|---|
| Warmup | 240 updates on the retained 64-document / 242-question cohort | Gold CE | Native-B forward KL |
| Main | 720 updates on the full 256-document / 998-question corpus | Gold CE + 0.1 native-B forward KL | Native-B forward KL |

Use the saved document-balanced schedules where reconstructible, identical tokenization, effective batch/exposure, gold histories and EOS positions. Source and receiver weights remain frozen. Teacher B reads the article only during training, with no serving teacher. Log teacher prefills, teacher forward time and scored token counts. The KV arm's KL-only objective and extra teacher work during warmup are declared method differences, not an unnoticed supervision mismatch.

Fit initial maps and layer selection on a common deterministic, training-only set of article positions: up to512 evenly spaced unique body positions per training article, at most131,072 positions in total. Record actual counts and fit/conditioning diagnostics; this budget does not itself establish an adequate fit for a wider feature space. Stream feature/statistic accumulation instead of saving every article's full A/B caches. For CFM/initial head-local ridge, retain the documented summed-squared-error convention, ridge0.01 and unpenalized intercept, with FP64 statistics/solves; KV's bias-free pseudoinverse initialization is a separate native procedure. Pin the remaining method-specific calibration, regularization and query-position budgets in the fidelity cards before fitting; do not use development questions or final-test data for these statistics. CacheLink's fitted base stays frozen, with identical base identity for its learning-rate comparisons. CFM/CacheBridge consume the same permitted training pool but retain their actual fitting procedures; equal SGD counts are inapplicable to them.

Proposed bounded tuning and replication:

- Two preregistered learning rates per trainable family on the first seed. Proposed grids: headwise KL `{3e-4, 1e-3}`; Dense-QA and CacheLink-QA `{3e-5, 1e-4}`. Equalize search count, not necessarily numerical scale. Mechanism/feasibility review may amend these proposals before any results, with a recorded reason.
- Checkpoints at initialization, after the 240-update stage, and after 360/720 main updates. Select within each family by the same development QA metric. Ties: earlier cumulative update, then fixed lexical configuration ID. Do not break ties with noisy wall time. Loss is diagnostic, not the selector.
- First complete one learning-rate trajectory for every family, then the second rate for every family. Do not spend all compute on the first encouraging method.
- After the first-seed screen, freeze a learning rate and update horizon per family. Train two additional seeds at those settings. Do not select the best seed or retune settings on replica results.
- Maximum: six first-seed trajectories plus six replicas = 12 challenger trajectories, each at most 960 updates. This is an upper bound of 11,520 interface updates, not an execution authorization or promise of completion within eight hours.

Freeze seed identities before execution: first-seed main schedule62002911, matching the existing main training schedule; additional main schedule/initialization seeds62003012 and62003013. Reconstruct the saved first240 warmup IDs for the first-seed comparison. Within each replica seed, all challenger families receive the same example schedule, while family-specific parameter shapes naturally differ. If an initializer or warmup checkpoint wins, replicas stop at that selected horizon; identical deterministic initializers are not counted as independent trained successes.

Report preparation cost, supervised positions, teacher work, wall time and actual optimization behavior, including clipping and termination. Equal updates are not equal compute or evidence of convergence. If the fixed grids look underfit or unstable, state that limitation; do not launch an open-ended sweep.

A headwise CE+KL ablation can isolate the objective difference later, but is not part of the core run count. Adding it needs a separate bounded proposal. The shared-data experiment does not adopt the papers' full original corpora, model pairs, training scales or serving systems; method names retain their stated adaptations.

**5. Correctness and acceptance gates before measuring performance**

Check the cache/reader mechanics on tiny synthetic fixtures, then require actual checkpoint-specific native-token and reference-reader parity before accepting generated results or timings. Verify B question prefill as well as answer decoding; a hidden question-prefill materialization must be measured and disclosed.

Use exact saved input IDs. Free-generation code must not receive answer tokens, support annotations or teacher logits. Restore independent document-only cache state for every question so previous questions/answers do not contaminate later ones. Preserve model/buffer/checkpoint/code hashes before and after every accepted job. Require finite updates, complete case coverage, terminal exit zero and frozen-input verification; partial attempts are not completed experiments.

Dense/headwise/nonlinear baselines translate once per document, then use ordinary B attention. Do not remap at every generated token or force gratuitous prefix copies. Lazy uses its actual direct reader, including every recurring map, route-group read and native-tail operation. Do not substitute a materialized lazy surrogate for deployment timing. If an optimization cannot preserve behavior, retain the validated path and state the engineering limitation.

**6. Quality evaluation and checkpoint freeze**

Evaluate the selected development checkpoints on the same 135 questions / 32 documents. Reuse an old answer/judgment only when checkpoint, exact input, decoding, rubric and answer identity qualify; never transfer an old score to a newly fitted checkpoint. Keep reviewers blind to method/seed identity and scores. Deduplicate only exact same-case answer strings under the same source/rubric.

Report equal-document joint QA, accepted question counts, explicit wrong/unsupported-claim unions, incompleteness, EOS/cap behavior, reviewer disagreement and uncertainty. Existing judgments remain model-judged; prepare a balanced, method-blind human validation sample and report coverage rather than claiming human validation before it occurs. Do not change the frozen rubric in response to a method's outputs.

Use paired document resampling, 20,000 draws with a frozen analysis seed, for challenger-minus-fixed-lazy differences. Declare these exploratory development intervals; they do not cover training-seed uncertainty or judge bias. After replication, report all three challenger seeds, their mean and spread; lazy remains one fixed incumbent, not three reconstructed pseudo-seeds. No seed winner is chosen.

Preserve small development failure examples across all methods, but do not launch new causal interventions or architecture tweaks during this comparison. The main deliverable is a trustworthy comparison, not another diagnostic detour.

**7. Switching, per-token generation and complete-answer cost**

For an answer of L generated tokens, measure:

`T_answer(L) = T_switch_to_first_token + sum(t_i for i = 2..L)`.

The first term already includes producing token 1. Save component times and complete-request wall time independently rather than assuming all overlapping components add exactly.

| Quantity | Included work |
|---|---|
| A document preparation | A prefill and any required raw-state capture, measured once |
| Handoff preparation | Routing, grouping, packing if actually used, projection, target normalization/RoPE, installation and necessary copies |
| Switch to first answer token | Preparation plus B's question processing and first-token production |
| Subsequent-token latency | All attention, recurring lazy maps, native-tail updates and required synchronization |
| Complete answer | Actual question-to-answer completion, output count, stopping and corresponding QA grade |
| Model/adapter cold loading | Weight loading/offloading and first-use compilation, reported separately from warm handoff |

Benchmark these explicit reuse boundaries:

1. **An ordinary A document cache already exists.** Charge all additional usable preparation. A method requiring unavailable raw pre-normalization state is N/A, not zero-cost, here.
2. **A method's required source representation already exists.** For raw-key methods this is a separately labelled preplanned-capture workload, with its creation cost recorded elsewhere.
3. **Complete A-to-answer pipeline.** Include A prefill/capture once, all conversion work, B question processing and decoding.
4. **Prepared document state reused.** Reuse routing or translated B prefixes across questions. Include already-prepared native B as the strongest reuse control; do not force B to reread the document for every question.

State which model weights, adapters and caches are resident at each boundary. Measure only the loads/transfers that occur. Do not artificially charge idle A-model residency to a standalone B baseline or keep a disposable A cache alive after translation merely to inflate baseline memory. Conversely, the active lazy reader must retain the A state and map parameters it actually reads.

For each selected checkpoint, use two kinds of timing:

- **Controlled replay:** identical supplied answer histories and lengths for the same question across every method. This isolates execution differences; it is not a free-generation quality result.
- **Natural generation:** the frozen cap64 protocol, recording real output length, EOS and QA outcome. A short wrong answer must not masquerade as an efficient successful answer.

Freeze the saved development gold answer IDs as the controlled history source before new outputs. Replay sequentially, one token at a time with a growing native tail, not as a single parallel teacher-forced answer forward. Execute the normal next-token vocabulary projection/selection work, then supply the fixed history token to the next step. For a history of L tokens, there are exactly L-1 subsequent-token transitions after first-token production; L=1 contributes no decode-rate denominator.

Core controlled panel: choose eight development documents with at least four questions, using only IDs, question counts and source lengths before inspecting new outputs. Stratify by source length with deterministic ties and freeze the chosen four questions per document. Use one and four independent questions per document, four retained repetitions, and method/kernel warmups outside the retained timings. Average repetitions and questions within document; use documents as the independent unit. If a needed eligibility condition fails, amend before timing rather than selecting favorable outputs.

Use paired, balanced method order, fixed with seed62003021 and cyclic rotations across document/repetition blocks; synchronize MPS around timed intervals. The primary decode rate is synchronized complete sequential-decode interval divided by actual subsequent-token transitions. Do not add extra synchronization after every internal operation and sum those profiler times. Detailed stage profiling is a separate labelled measurement; unavoidable normal token/host synchronization is held consistent or disclosed. Keep precision, hardware and inputs fixed. Do not run other model jobs concurrently.

Save machine-pressure and swap diagnostics. Proposed environment-invalid flags, frozen before outcomes: a critical OS memory-pressure signal, swap-used growth exceeding256MiB during a retained replicate, or disk free space below4GiB. A global/background incident invalidates the paired block, not just its slower method; retain it with a reason and permit at most one complete block retry. Pressure consistently triggered by one method on an otherwise controlled machine is a resource limitation of that configuration, not a disposable outlier. Do not remove merely slow, otherwise valid observations. If exact allocator peak capture is unavailable, label memory observations as snapshots or bounds instead of calling their maximum a true peak.

Natural answer generation and its latency records cover the full135-question development panel, with two retained, independently reset timing repetitions after checkpoint freeze, rather than treating training-loop or debug-generation times as deployment measurements. Controlled and natural-generation results stay separate. Rebenchmark selected replica checkpoints rather than attaching one seed's cost to another seed's quality. For prepared-state reuse, the switch clock begins after previously paid preparation; the document-lifetime total still charges that preparation once.

After the core succeeds, optional cost-only scaling probes can use1K/2K/4K contexts,16/64/256-token fixed histories and16-question reuse. These are outside the core budget. Lengths beyond training support are engineering cost probes, not QA generalization results; do not truncate a QA article and silently retain a question whose evidence was removed. Lower-precision and multi-device/distributed experiments are separate extensions requiring their own quality/equivalence checks and resource scope.

**8. Memory, amortization and reporting**

Record unique retained bytes for ordinary A K/V, raw K/V, translated B prefixes, native question/answer tails, routes/group indices and adapter weights. Record workspace and transient coexistence separately. Count aliases once, not once per tensor view. Report persistent state, observed working-set memory and any genuine measured peak with distinct labels.

For repeated questions, charge reusable preparation once. Never rebuild B's native cache once per question while letting lazy reuse A. Conversely, do not assume every new request arrives with a free compiled lazy state. Report the actual release points for temporary source/mapped caches and the cost of restoring an independent question tail.

Deliver quality-versus-switch-time, quality-versus-total-answer-time, decode-time-versus-context/history length, and memory tables/figures. Report document-weighted mean paired costs and uncertainty, plus descriptive median/tail latency with the sample counts visible. A break-even answer length or reuse count is measured only where the workload was actually timed. Any fitted/interpolated crossing is labelled a model, with uncertainty and workload assumptions. Do not claim network speedups, production throughput or energy/dollar savings from a single-Mac latency experiment.

**9. Execution order, budgets and stop rules**

When execution is later authorized, work in this order:

1. Complete the lineage/exposure ledger, baseline fidelity cards and wider-mapper resource estimate. Freeze this study's actual recipes, tuning grids, grading references and timing matrix before candidate results.
2. Implement and independently review the missing training/serving adapters. Run only meaningful mechanical/parity/resource pilots first. A pilot cannot establish method quality.
3. Fit/calibrate CFM, CacheBridge and shared bases. Complete one training trajectory for each gradient-trained family before second learning-rate trials.
4. Finish the bounded first-seed tuning screen; seal development grades and select checkpoints by QA. Independently audit the training identity, selection and arithmetic.
5. Benchmark all first-seed selected systems plus fixed lazy/native/calibration references for both requested cost components and total answers. Produce an initial quality-cost report even if no method wins.
6. Run the two additional seeds at frozen family settings, without further search; benchmark and report all replicas. A one-seed comparison is useful screening evidence but is not a completed replication stage.
7. Freeze the methods, replica list, settings, scoring rules and analysis. Have source-only test eligibility and requirements authored/audited independently, blind to all candidate outputs, and freeze them before any test candidate generation. Then perform the one-shot sealed-test quality comparison and report it without subsequent recipe selection. Test results cannot trigger retraining in this study.

Keep proposals outside the executable queue until a later instruction starts the work. Use one model job at a time under the shared compute lock, the existing bounded loader where appropriate, a fixed resource reserve and a fresh campaign directory. No paid compute, API judging, unrelated storage cleanup or external messages are part of this proposal.

Before committing the full run, use the mechanical pilot to estimate calibration, fitting, generation, grading and timing costs separately. Then record an explicit campaign deadline, per-job timeout and artifact cap. The twelve-fit maximum is not a wall-time guarantee. The eight-hour timer from an older completed investigation is not restarted or inherited here. If a budget expires, preserve resumable state and report completed, pending, failed and unavailable work distinctly. Do not reset counters or silently reduce method width, context, precision or case counts to claim completion.

Mandatory stop/review conditions: missing guarded data/history, sealed-test access attempt, behavior/parity failure, changed frozen inputs or model states, nonfinite updates, insufficient resources, or an implementation that cannot represent the declared method. Weak or negative quality by itself is a result, not a reason to change the experiment mid-run.

**10. Completion deliverables**

- A reproducible method/data/training-history table, with every adaptation and resource limitation visible.
- New challenger checkpoints and logs; fixed incumbent identities; explicit selection and replica manifests.
- Same-panel QA results with source-grounded grades, uncertainty and failure counts.
- Switch-to-first-token, subsequent-token, total-answer and memory results at the stated cache/reuse boundaries.
- A final quality-cost comparison answering where lazy helps, where translation/native B wins, and where answering with A is sufficient.
- An independently checked report with a narrow conclusion, including a valid negative result if lazy's recurring cost removes its handoff advantage.

There is no requirement that lazy win. We are trying to determine whether the current system earns its cost, not to defend the chosen architecture.

Evidence read for this proposal: [current accuracy/training report](../2026-11-29-lazy-accuracy/REPORT.md), [paired training audit](../2026-11-29-lazy-accuracy/PAIRED-TRAINING-AUDIT.json), [data provenance](../2026-11-29-lazy-accuracy-data/REPORT.md), [older cost/usefulness study](../2026-11-29-eight-hour-audit/REPORT.md), [legacy protocol and departures](../../results/comparisons/20261104-initial-baselines-calibration6144/PROTOCOL.md). Method sources: [KV-Lingo](https://arxiv.org/html/2609.32610v1), [CFM](https://arxiv.org/html/2608.03893v1), [CacheLink](https://arxiv.org/html/2610.15509v1), [CacheBridge v2](https://arxiv.org/html/2609.00891v2).
