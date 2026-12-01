# Routed Lazy KV-Cache Handoff — CIS 6200

Current code and research poster for Rafael Hajjar's CIS 6200 project at the University of Pennsylvania.
Frozen **Qwen3-0.6B** reads a document; frozen **Qwen3-1.7B** answers through a learned cache interface.

## Poster

**[Download the 36 × 24 inch poster PDF](poster/cis6200-poster-v4.pdf)** · [Editable SVG](poster/cis6200-poster-v4-editable.svg) · [Poster source](poster/build_poster.py)

![Current research poster](poster/cis6200-poster-v4-preview.png)

## What the current evidence says

Selected first-seed development results on 135 questions from 32 documents:

| Interface | Complete, source-supported QA (%) |
|---|---:|
| CacheLink-style nonlinear | 74.22 |
| KV-Lingo-style headwise | 69.43 |
| Dense QA | 69.27 |
| Routed lazy + distillation | 66.93 |
| Native receiver B | 65.21 |

These are **model-judged, development-selected, single-seed** scores, with equal document weighting. Human validation and the final held-out evaluation remain pending. The methods differ in representation, capacity, objectives and training history. These are local adaptations, not full paper reproductions. The serving-cost experiment stopped at its predefined swap-growth validity rule, so no complete speed or memory advantage is established.

[Study report](reports/2026-11-30-baseline-quality-cost-run/REPORT.md) · [All 26 scores](reports/2026-11-30-baseline-quality-cost-run/firstseed-screen-tables/all-firstseed-QA.csv) · [Paired contrasts](reports/2026-11-30-baseline-quality-cost-run/firstseed-screen-tables/paired-deviation-from-fixed-lazy.csv)

## Pick this up on another computer

```bash
git clone https://github.com/Rafaelhajjar/cis6200-kv-cache-handoff.git
cd cis6200-kv-cache-handoff
uv sync --frozen --extra test
uv run pytest -q tests/handoff/test_core.py tests/handoff/test_architecture_routed_lazy.py tests/handoff/test_baseline_quality_cost.py
```

The portable CPU mechanics check passed **67 tests** when this snapshot was prepared. It uses tiny randomly initialized CPU models, without pretrained-model downloads or scientific training. The production direct reader uses Apple Metal/MPS; transferring it to another GPU backend requires separate validation.

Code and poster are in this repository. The [trained lazy-reader resume kit](https://github.com/Rafaelhajjar/cis6200-research/releases/tag/lazy-reader-resume-2026-12-01) and the [larger available-state archive](https://github.com/Rafaelhajjar/cis6200-research/releases/tag/continuation-2026-12-01) are uploaded and remote-restore verified. **Saved model/checkpoint/data archives are separate downloads**, because they do not belong in Git history. See [artifact availability and restore instructions](docs/ARTIFACTS.md) before attempting an experiment. The currently unavailable latest baseline payloads are explicitly listed; a source-code clone alone is not a full experiment-state restore.

[Continuation guide](docs/CONTINUING.md) · [Poster rebuild instructions](poster/README.md) · [Publication manifest](PUBLICATION-MANIFEST.json)

## Code map

- `src/cis6200_llm_research/handoff/`: lazy reader, frozen-model utilities and baseline implementations.
- `scripts/baseline_quality_cost/`: shared-QA fitting/training, generation, cost measurement and frozen analysis gates.
- `scripts/metal_direct_lazy_reader.py`: direct source-cache Metal reader.
- `tests/handoff/`: mechanism and experiment-infrastructure tests.
- `poster/`: current poster, editable artwork and standalone builder.
- `reports/`: selected evidence and aggregate results; referenced large raw artifacts are separate.

This is a clean public snapshot. The original private research/backup repository and its history are preserved separately. No research job was launched or modified to prepare this publication.
