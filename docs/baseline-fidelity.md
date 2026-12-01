# Baseline fidelity

The four-method comparison is tracked by
[`CURRENT-COMPARISON.json`](../results/comparisons/CURRENT-COMPARISON.json).
Its exact mechanisms, bounded training budgets, and source versions are documented
in the campaign's `PROTOCOL.md`. It implements CFM, KV-Lingo, CacheBridge v2
readout calibration, and CacheLink mechanisms; it does not reproduce the full
published data/training/serving recipes. The section below describes the earlier
engineering smoke baselines under `results/handoff/`, rather than that campaign.

## Earlier engineering smoke baselines

The runnable translators are **engineering approximations**, not reproductions of
KV-Lingo or CacheBridge. The research environment is intended to make that next
work measurable. A poor score here is not evidence that either published method
fails, that A's complete cache lacks information, or that hidden states are needed.

| Implemented condition | Exact behavior |
|---|---|
| `native` | Frozen B prefills the document, reads the question, greedily generates. |
| `reinject` | The same native B prefix tensors pass through the cache adapter; full native preparation cost is retained. Diagnostic, not a speedup method. |
| `no_context` | B sees the same answer instruction and question without the document. |
| `source` | Frozen A continues from its existing document cache. Its original document prefill is sunk. |
| `identity` | A's post-RoPE cache goes directly to B, only for matching layouts. Mounting and B question processing are timed. |
| affine ridge | Separate affine K and V maps; headwise or dense head mixing; configurable contiguous relative-depth source-layer support; streamed CPU float64 regression statistics. Objective is mean squared error plus the configured weight penalty, with an unpenalized intercept. |
| distilled affine | Ridge initialization followed by temperature-one forward KL from frozen B's native continuation distributions. Only translator parameters receive updates. |

Keys are inverse-rotated from the ordinary source cache into **post-key-norm,
pre-RoPE** coordinates. Predictions are rotated using B's phases. The missing
pre-key-norm magnitude is not recovered or captured. Values are mapped separately.
This choice respects the ordinary-cache interface. It differs from KV-Lingo's
frequent pre-normalization capture recipe. The saved paper discusses this choice
in Sections 3 and appendices R/S; its results must not be attached to this code.

The current source-layer support is relative-depth-based, not selected by an R²
sweep. FineWeb-Edu prefix/continuation training is a small engineering corpus,
not KV-Lingo's full training mix or budget. Twenty updates establish that the
training path runs; they do not establish convergence or a strong baseline.

CacheBridge's attention-sensitivity-weighted fitting is not implemented. An
ordinary headwise map is not CacheBridge. CacheLink, selective receiver repair,
hidden-state methods, and RULER reproduction remain future method work. The
synthetic retrieval generator is explicitly named `synthetic_debug`.

Before a research comparison: implement the required paper mechanisms; pin and
audit any official code; document deviations; tune on development data; inspect
learning curves; repeat training seeds; and compare measured quality-cost curves.
Final holdout scores must not guide those decisions.
