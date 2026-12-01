# Artifact availability and reproducibility boundaries

## What is portable

Code, configs, concise reports, task/study definitions and the documentation can be versioned. November 24 reports/metrics have been copied into canonical `reports/` with source hashes in each `IMPORTS.json`. Original chat exports remain unchanged; canonical reports are the research entry points.

## What requires local artifacts

The existing `.venv`, pretrained models, datasets, full caches, checkpoints and many `results/` files are local artifacts; `.gitignore` excludes them from ordinary Git additions. Saved models are in `results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/`; train/evaluation manifests and sampled features are in that campaign. The active/current comparison uses `results/comparisons/20261124-no-distillation-matched-blocked/`.

Reader captures are at `results/diagnostics/20261124-reader-states/`: 18 CPU PyTorch state bundles over three probes (two lengths of one synthetic document and one natural question), about 1.6 GiB total at capture. The imported state manifest lists hashes and original local paths. Full A/native-B/mapped prefix caches and full attention arrays are retained for the short case. Long/natural cases retain selected states, routes, logits and attention summaries/top positions; full prefixes would require pinned-model replay, which this cleanup does not perform.

## State axes and interpretation

`inputs.pt` gives exact row/tokens, gold/forced probe IDs, selected query indices and evidence positions. Per-method bundles include common gold-forced and early generated trajectories. Query/readout: `[batch,query_head,selected_query_position,head_dim]`; routes: `[batch,target_KV_head,document_position]`, indexing `expert_source_heads`. Layers/head IDs in JSON are zero-based; report prose may use layer 21 for index 20. The natural capture has no aligned exact evidence span, so its evidence-mass zeros do not mean the model ignored the relevant passage.

## Availability is not a backup receipt

The November 16 recovery history and `LAPTOP-BACKUP.md` describe earlier backups. This cleanup does not claim that new November 24 artifacts have been uploaded, backed up remotely or committed. Inspect current Git/artifact state before a transfer. Never put gigabytes of raw states into the documentation commit merely to make links appear portable.

When an expected local artifact is unavailable, report that coverage gap and consult the study protocol or recovery record. Don't silently rerun a completed expensive campaign or treat missing local models as evidence that an experiment never happened.
