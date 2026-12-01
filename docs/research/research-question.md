# Current research question: useful cross-model KV-cache handoff

Updated 29 November 2026. The latest completed experiment is the [accuracy-selected distillation/nonlinear screen](../reports/2026-11-29-lazy-accuracy/REPORT.md), authorized in D14. Its fixed recipes and live receipts take precedence for that screen. The [completed November28 matched-QA study](../reports/2026-11-28-autoresearch/REPORT.md), its spent confirmation, and the separate eight-hour audit remain historical evidence with unchanged selections. Earlier continual-learning plans remain in [history](history/2026-11-24-pre-cleanup/docs/research-question.md).

## Use case and objective

A small model A has processed a reusable document prefix. A larger frozen model B receives a question at handoff. Can a learned interface preserve useful grounded QA from A's state, compared with equally QA-trained dense translation and native controls, at a useful total handoff cost?

These studies test this question for one model pair and task. It does not establish universal head semantics, a need for the larger receiver on every question, or a benefit caused specifically by routing. A-only answering remains an essential practical reference: native A quality is measured, while A-only serving latency is not.

## Current north-star and bounded queue

Optimize generated QA that is both complete and source-supported: both independent blind model reviewers must accept each answer, average questions within a document, then average documents equally. Cross entropy and cache reconstruction are diagnostics, not checkpoint selectors. Scores are model-judged pending human validation.

The new screen uses 998 training questions from 256 documents and 135 development questions from 32 fresh documents. Its separate 128-document test remains sealed; the previously spent confirmation cannot select the new recipes. Exact ID/context separation does not establish semantic or pretraining independence. Four fits of 720 updates compare lazy gold CE against gold CE plus 0.1 native-B forward KL, and materialized rank32 identity against SiLU residual maps with gold CE. Warmstart, data/order and optimizer match within each pair. Select each family separately at 0/360/720; native controls remain references. One seed and development selection do not establish a confirmed gain.

## Current implemented setting

- Frozen Qwen3-0.6B supplies the document cache; frozen Qwen3-1.7B answers. Both have 28 layers, 8 KV heads and head dimension 128, with shared tokenizer/template. Actual local execution is float32/MPS/SDPA.
- A sees the document before the question. B computes its own question/generated-token tail. Ordinary transfer uses no B-native document cache; full-native controls and oracle diagnostics are separate.
- Lazy chooses among four fixed cyclic source heads at the same layer for each target head and document position, sharing the K/V route. Its routes depend on A's cache before B sees the question. B's attention queries vary with the question; a B-hidden-state-conditioned router is unimplemented.
- Dense combines all eight source KV heads jointly at the same layer. Its larger capacity and support differ from lazy; lazy is not a top-k truncation of this independently fitted dense map.
- Historical November 28 old14/new64 cohorts used cache-MSE initialization and matched gold-answer/EOS CE without teacher KL or language-model updates. The current lazy pair continues the selected new64 lazy240 weights; the materialized pair continues new64 dense120. The native-B teacher runs only during training. Materialized identity/SiLU share a trainable affine base and a zero-output rank32 residual, with separate K/V and post-RoPE keys. These are local recipes, not exact paper reproductions.

## Evidence boundaries

Completed development includes synthetic length and question-conditioning probes, natural RepLiQA QA on 34 answerable questions from eight validation documents, saved failure states, context controls, and independently audited local costs. That small development panel has been repeatedly inspected. Word-overlap F1 is not established semantic-answer accuracy. Improvements from cache-MSE initialization to QA training jointly change objective and task/data/prompt exposure.

The original 128-document confirmation was reserved until a reviewed four-recipe freeze and a persistent one-shot attempt at 22:29 UTC. Independent verification confirms 560 answerable questions from 640 raw rows: new64 lazy word-F1 50.95 versus dense 44.86, paired +6.09 points [3.12,9.05]. Native B is 50.57 word-F1 but has higher EM; this is no overall accuracy-equivalence claim. Actual test articles contain 931–1,755 tokens, so the 4096 cap does not establish 4K natural-QA performance. No post-test checkpoint selection or tuning is allowed. Whole-document evaluation uses the canonical 4096-token cap, rather than the shorter development filter. Held out refers to recorded adapter fitting/development boundaries, not proven absence from base-model pretraining or all unregistered historical activity.

The direct Metal reader's correctness and measured development costs are distinct outcomes. It avoids packed prefix copies but still increases per-token decode cost. The full-confirmation implementation-equivalence supplement, using a disclosed mechanical archive-gate amendment, passed all 1,120 trajectories and 22,273 token decisions; its independent acceptance extends greedy-output identity to the full final population. Preparation, A prefill, first-answer latency, per-token decoding, retained prefix bytes and scratch memory remain separate. Multi-question crossings are models, not measured serving breakpoints.

## Questions remaining after this study

- Does learned position routing improve on a matched fixed-head or fixed-position assignment after the same gold-QA training? That matched baseline is unrun; a [prospective controlled brief](../reports/2026-11-28-autoresearch-next-experiment-brief/REPORT.md) is a proposal, not a queue.
- How much do head support, capacity, map fitting and K/V interactions limit the interface? Two captured oracle cases do not identify a universal keys-only, values-only or router-only cause.
- Would a B-current-state-conditioned reader help? This remains a separate proposed design.
- When is transferring to B useful compared with simply answering with A, particularly under reusable native-B caches, longer outputs and multiple questions?
- Do results transfer across independent training seeds, model pairs and natural tasks requiring stronger receiver capabilities?

[Findings](findings.md) separates observations from hypotheses; [decisions](decisions.md) records Rafael's authorization. D11 authorized the completed earlier autonomous study; D14 separately authorizes the current four-trial screen. Other proposed follow-ups are not automatically scheduled by this documentation.

## Success and evidence requirements

First establish reader/cache correctness, then held-document QA against matched training and native controls, then total handoff value. Lower reconstruction loss, attractive routes or success on a few examples do not suffice. Preserve frozen recipes, failed attempts and uncertainty; retain losing methods. Source-ground contribution claims separately. See the [experiment index](experiment-log.md) and [current report](../reports/2026-11-29-lazy-accuracy/REPORT.md).
