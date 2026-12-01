# Method definitions and version boundaries

This page describes local implementations and discussed candidates. It does not certify a published-method reproduction or establish novelty.

## Common tensor boundary

A and B are frozen Qwen3 models. A document cache is a tuple of per-layer `(K,V)` tensors with shape `[batch,8,document_position,128]`. Native cache keys are post-key-norm/post-RoPE; values are the raw projected values. B has 16 query heads grouped over 8 KV heads. All source/target layers are retained in the current pilot.

| Method/version | Inputs and transformation | Fit objective / online reader | Evidence |
|---|---|---|---|
| Native B reference | B reads the full document | Native question/answer attention | Historical controls and fresh parity items |
| Source A reference | A continues from its own document cache | Native A answer generation | Historical comparison |
| Historical local KV-Lingo-style dense | All A KV heads jointly predict B KV heads; pre-RoPE/post-key-norm K coordinates, then target-position rotation | Pseudoinverse initialization followed by output KL; ordinary materialized B cache | `20261104-initial-baselines-calibration6144`; selected step 50, not a no-distillation result |
| November 24 fixed-head MSE | B KV head h uses same-index A head h, matching layer; separate affine K/V maps | Closed-form pseudoinverse, ordinary post-RoPE K/raw V; ordinary B reader | `fixed_head_mse` checkpoint |
| November 24 dense MSE | Each B KV head receives a sum of matrix contributions from all 8 A KV heads at the same position/layer, plus one bias | Same closed-form fitting rule and coordinates as fixed-head; ordinary B reader | `dense_mse` checkpoint |
| November 24 routed-lazy MSE | Each B head/position chooses 1 of 4 fixed candidate A heads; separately fitted expert K/V maps and biases | Expert pseudoinverse initialization, then 200 cache-MSE minibatches per layer; no B forwards/answer loss/output KL during fitting | `routed_lazy_mse` checkpoint |
| Historical routed-lazy KL | Same hard-routed reader family with source-only routing | Raw-continuation output KL; selected update 850 | `architecture-routed_lazy` |
| November 29 lazy gold continuation | Unchanged four-expert source-conditioned hard-routed affine reader; selected new64 lazy240 warmstart | Gold answer+EOS CE; 720 new updates, document-balanced training on 256 documents; generated strict QA selection | [Current screen](../reports/2026-11-29-lazy-accuracy/REPORT.md) |
| November 29 distilled lazy continuation | Same reader, warmstart and schedule as the gold control | Gold CE + 0.1 forward KL from native B to student, T=1, exact gold answer+EOS positions; teacher article prefill only during training | [Paired training audit](../reports/2026-11-29-lazy-accuracy/PAIRED-TRAINING-AUDIT.json) |
| November 29 materialized identity/SiLU pair | Same-layer full-head affine base from selected new64 dense120 plus rank32 residual; separate K/V, post-RoPE; zero output residual initialization | Train all base/residual parameters with gold CE; same 62,506,752 parameters, seed, order, LR and budget; registered difference is activation; native B decodes after one-time materialization | [Protocol and actual run status](../reports/2026-11-29-lazy-accuracy/REPORT.md) |
| Receiver-conditioned reader | Proposed reader using B's current full hidden state to query A KV, with a mapped output/gate | Recipe not selected or run in this comparison | Discussed candidate; not a current experiment |

## Dense map versus routed experts

For one layer, target head h and document position t:

`dense K_h(t) = b_h + sum_s K_A,s(t) W^K_s,h`

`routed K_h(t) = c_h,e(t) + K_A,s(e(t))(t) U^K_h,e(t)`

The same distinction applies to V. Each connection is a 128×128 matrix, not a scalar probability. Dense W blocks are fitted jointly. Each routed U expert starts by predicting the entire target head from a single source head, then is updated with the router. U is not a retained W block. Correlated source features and cancellation make weight magnitude an imperfect proxy for useful information.

The per-expert maps are affine; source-dependent hard expert selection makes the overall routed translator piecewise affine. Thus the lazy family is not one global affine map. Its compiled source-dependent gates preserve the per-expert query/pooling shortcut. Comparing lazy against a dense affine mapper does not isolate nonlinearity.

Candidates are fixed in the implementation: for target KV head h, candidate source IDs are `(h+[0,1,2,3]) mod 8`, using zero-based IDs. K and V share one selected expert. Router scores depend on A K/V, before B sees the question. B's subsequent attention weights are query-dependent; the compiled source-head choice is not.

## Lazy read and accounting

The routed reader retains A's full KV cache plus route IDs. It pulls B's query through a selected key map, scores the corresponding source keys, pools source values and applies the value map. Prefix groups and the native B question/answer tail normalize together. It avoids constructing the B-format document cache; it does not establish reduced A-cache storage or fewer total B heads.

Lazy/materialized equivalence means equivalence to **that same learned hard-routed affine translator**, not equivalence to native B. The November 24 blocked reader is an inference batching/packing change with the same algebra. Its extra packing/padding and retained storage must be included in cost reports.

## Other completed pilots

[Error transport](architecture-error_transport.md), [boundary reentry](architecture-boundary_reentry.md), [distribution memory](architecture-distribution_memory.md), and [shared hidden memory](still-hidden-memory.md) have completed campaign artifacts. The early shared-hidden-memory document formerly called the run deferred; the current completion note and study index supersede that status. These pilots differ in capacity/recipes and are not a controlled architectural ranking.

## Excluded from current November 24 study

No new query-dependent router, no dense-map top-k model, no selective B document recomputation/hybrid repair, no LM weight updates and no final-test access. Key/value swaps use native B prefix components as **oracle diagnostics**, paying B document access; they are not deployable transfer methods or speedup results.

## Current nonlinear comparison boundary

The identity residual folds algebraically into the trainable full affine base. Its extra parameters change the optimization parameterization, while SiLU changes both optimization and representable functions. This matched recipe comparison cannot uniquely attribute any gain to missing nonlinear capacity. Generic nonlinear maps also do not commute through attention’s query/pooling operations, so a materialized SiLU result does not automatically transfer to the lazy reader. [Independent interpretive review](../reports/2026-11-29-lazy-accuracy/NONLINEARITY-INDEPENDENT-REVIEW.json).
