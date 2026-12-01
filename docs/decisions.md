# Decision record

Dates below refer to the evidence/history being consolidated. Decisions are separated from observations and unselected candidates. This cleanup selects no next scientific experiment.

| ID / date | Decision or constraint | Basis and scope |
|---|---|---|
| D01 / current pilot | Keep frozen A/B and one document-prefix handoff; original text/A KV available; account for all handoff costs. | Original user problem statement, retained in the pre-cleanup history; actual pilot config is authoritative for model versions/precision. |
| D02 / November 24 | Compare fixed-head, dense and existing hard-routed lazy with no output distillation. | Existing user-requested comparison. Interpretation used cache-tensor reconstruction only; applies to this study, not a permanent ban on all future supervision. |
| D03 / November 24 | Refit all three in shared post-RoPE coordinates instead of substituting the old dense pre-RoPE step-zero checkpoint. | Required for the specified coordinate-matched comparison; [reuse audit](../results/comparisons/20261124-no-distillation-matched-blocked/REUSE-AUDIT.json). This still does not match parameter/optimizer budgets. |
| D04 / November 24 | Preserve the first two stopped evaluation attempts and use the blocked-reader continuation as the current campaign. | Same fitted checkpoints, batching/packing changes with parity checks. These are continuation attempts, not independent studies or new fits. |
| D05 / November 24 | Pause the existing evaluation to capture QA states, preserve fits/predictions, then resume unchanged. | User asked for failure states if missing; training was already finished. Saved diagnostic is complete and frozen weights unchanged. |
| D06 / November 24 | Inspect saved dense/routed weights; do not launch a top-k model experiment as a side effect. | User clarified they wanted to see existing differences. The resulting CPU audit has no new LM forwards or fitting. |
| D07 / November 24 cleanup | Make the research record usable without chats and coordinate agents through narrow atomic task claims. | Current user instruction: another agent should be able to start assigned work without duplication. Historical documents and large run artifacts are preserved. |
| D08 / November 24 cleanup clarification | Do not decide the next research task while setting up the system. | Rafael explicitly clarified: the job is to set the system up, not choose what happens next. Task register contains existing ownership and documentation setup; new research priorities require an assignment. |
| D09 / November 24 | Run the tiny gold-QA gate with frozen LMs and existing architecture, using answer/EOS CE and changed-code/fresh controls. | Explicit user approval after the failure diagnosis; [completed gate](../reports/2026-11-24-lazy-qa-gate/REPORT.md). This is not a teacher-logit distillation run. |
| D10 / November 24 | Evaluate the selected QA-gate checkpoint unchanged on the existing 98 development examples. | Explicit user approval: evaluation only, original prompts/limits/scoring, state captures, no fitting/final holdout. [Protocol](../reports/2026-11-24-lazy-qa-development/REPORT.md). |

## Discussed but not selected by this setup

Query-dependent routing, full-hidden-state receiver adapters, QA-answer CE, output distillation, head mixtures, native-component repair and 4B extension have appeared in discussions/plans. This is not an authorization list. Their implementation/execution status is in the study register; don't infer a queued experiment from discussion alone.

## New entry format

Record date, who made the decision, the instruction/evidence, affected methods/studies, rejected alternatives only when relevant, and what would change the decision. Use a correction/superseding entry when a decision changes; preserve the earlier rationale. Don't promote an inference about routing or values into a user decision.

## D11 / 28 November — autonomous local research authorization

Rafael explicitly assigned a ten-hour autonomous research loop and requested several hours of sustained work. Scope includes new adapter training/data/code, matched QA lazy/dense comparisons, failure-driven interventions, stopping unproductive jobs and preserving exact evidence. Both language models stay frozen; existing local machine only; checkpoints/RNG/states retained; finalholdout untouched during recipe development. The first registered study is `autoresearch-qa-interface-20261128`; see its protocol and ledger. This supersedes earlier unassigned-next-experiment boundaries for this study, without altering completed November24 protocols.

## D12 / 28 November — frozen selection and final confirmation

Within D11, the agent froze all four common-validation-CE-selected recipes before final content access: old14 lazy/dense step120, new64 lazy240/dense120. Fixed720 development endpoints remain visible; their better generated F1 does not override the selection rule. The complete original128-document cohort was evaluated once after a persistent attempt. Equal-document word-F1, paired20,000-draw bootstrap and all secondary contrasts were fixed in [FREEZE](../reports/2026-11-28-autoresearch-confirmation/FREEZE.json). All720 fitting/search cost remains charged. No test-based winner selection or retuning is permitted.

## D13 / 28 November — disclosed archive-gate repair

Agent implementation decision within D11: preserve the original failed sealer and all original evaluation/code/FREEZE bytes, then fix its expected-code-archive handling in new versioned postprocessing executables. The old JSON-only guard rejected the producer's15 Python code copies before the independent audit body ran. The mechanical amendment was reviewed, tested and pinned before scores were examined. It admits only the exact17 frozen code/config copies with matching archive/canonical hashes, retaining the unchanged scoring/analysis and the same one-attempt reader-equivalence criteria. The optional gate is explicitly amended; the original frozen executable is not claimed to have run unchanged. [Amendment record](../reports/2026-11-28-autoresearch-audit-code-archive-correction/REPORT.md).

## D14 / 29 November — accuracy-selected experiment queue

Rafael explicitly authorized building and running the held-out QA accuracy optimization pipeline, then requested queued lazy-reader distillation and an evidence-led nonlinear non-lazy branch. This supersedes the preliminary LR sweep for the new study only. Run two matched pairs: lazy gold CE versus gold CE plus native-B teacher KL; materialized rank32 identity versus SiLU residual. The local KL weight0.1 is an agent-selected anchored screening recipe, not an exact KV-Lingo reproduction. Models stay frozen. Use fresh32-document development QA to choose checkpoints by equal-document joint complete/source-supported correctness; source criteria freeze before candidate generation. The fresh128-document test remains sealed until recipe freeze. Four initial720-update fits, one seed, steps0/360/720; no confirmed gain is inferred from one seed. [Full protocol](../reports/2026-11-29-lazy-accuracy/PLAN.json).

## D15 /29November — recorded prompt-description correction

The paired training audit found that the new campaign prompt descriptor incorrectly named151643 as the gold EOS. Actual data and every runner use/verify the tokenizer EOS151645; generation permits both151645/151643. Root checked all allowed train/dev row endings. The descriptor field is never used to construct inputs or loss. Preserve the original descriptor and all frozen identities, and attach [the explicit correction](../reports/2026-11-29-lazy-accuracy/PROMPT-METADATA-CORRECTION.json). No experiment, criterion, model or token sequence changed.


## D16 / 30 November — reuse existing baselines on the same QA panel

Rafael explicitly requested the existing KV-Lingo and other baselines on the same 135 questions, compared with lazy, with no retraining. Freeze the archived selected KV-Lingo50, CacheLink50, calibrated CacheBridge0 and CFM0 checkpoints. Generate 540 new answers with the unchanged prompt, 64-token cap and source-only rubric; reuse lazyKD720, lazyGold720 and nativeA/B answers and immutable judgments. Keep the final test sealed. This is a comparison of saved systems with different historical training, not matched-training architecture superiority or full paper replication. [New study](../reports/2026-11-30-legacy-baselines-same135/REPORT.md).


## D17 / 30 November — matched training is the intended comparison; plan only

Rafael clarified that “the actual thing” means giving the competing methods the same training, rather than evaluating an unrelated public checkpoint. The saved-system comparison has unmatched training and cannot establish a lazy architecture advantage. Stop the public-checkpoint detour before execution and stop further saved-system grading. The exact lazy training file (998questions/256documents) is available and hash-verified. Prepare a plan for shared data/supervision, accounted initialization and warmstart, matched exposure/update and tuning budgets, and common QA selection; do not start training or another evaluation without a later instruction. [Preserved comparison and limits](../reports/2026-11-30-legacy-baselines-same135/REPORT.md), [stopped public preparation](../reports/2026-11-30-public-kvlingo-same135/REPORT.md).


## D18 / 30 November — execute the fixed-lazy quality/cost plan

Rafael explicitly approved the complete baseline-quality-cost plan and requested autonomous resolution of routine snags, stopping only if truly stuck. This supersedes D17's plan-only boundary for the newly registered study. Keep lazyKD720 fixed; audit inherited exposure, train/calibrate challengers on the shared QA corpus with declared method-specific objectives, and measure switching, subsequent-token generation, complete answers and memory under reuse/native controls. Resource/mechanical gates precede bounded fitting/tuning/replication. The new final test remains sealed until recipes and source-first requirements freeze. No paid resources or external messages are authorized. [Execution record](../reports/2026-11-30-baseline-quality-cost-run/EXECUTION-ASSIGNMENT.json).


## D19 / 1 December — stop at the persistent serving resource failure

Agent execution decision within D18 and Rafael's instruction to stop if truly blocked: preserve all first-seed QA/selection results and stop model work after the last first-part timing block failed both its original and one permitted whole-block retry. Observed swap growth478.38MiB/604.06MiB exceeds the frozen256MiB limit. Independent review validates the environment flags and unchanged models/inputs/code. There is no accepted full cost matrix; part1, B-only, replicas and held-out evaluation remain unrun. Do not drop the failed document, relax the threshold, spend another retry or reset counters to claim original completion. New process granularity or a different resource arrangement would be a prospective protocol/resource revision with independent review; no such revision is selected here. [Stopped-state receipt](../reports/2026-11-30-baseline-quality-cost-run/STOP-RECEIPT.json), [independent measurement audit](../reports/2026-12-01-quality-cost-serving-review/REPORT.md).
