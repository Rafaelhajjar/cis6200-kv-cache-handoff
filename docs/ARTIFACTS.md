# Saved research artifacts

Public code/poster: https://github.com/Rafaelhajjar/cis6200-kv-cache-handoff

Private continuation archive: https://github.com/Rafaelhajjar/cis6200-research/releases/tag/continuation-2026-12-01

**Transfer and remote restore verification are in progress.** The release completion receipt is authoritative; do not treat a partial upload as complete.

The intended archive includes locally available trained lazy/materialized checkpoints, optimizer/RNG-bearing latest states, current run metadata and logs, guarded data and local model files. It preserves trained work so it need not be repeated. Raw experiment data and internal records remain in the owner's private repository; the public repository contains aggregate evidence.

## Known availability gap

The November30 headwise, dense, nonlinear and fitted-base tensor descriptors refer to `/Volumes/Untitled/CIS6200-QualityCost-20261130`. That namespace is currently unavailable. The saved resource metadata calls it an external artifact namespace; its current physical location is not established. Searches of the research tree, Desktop, Documents and Downloads found no matching-size copies of the selected weight payloads. The original lazy checkpoints are present locally.

`MISSING-ARTIFACTS.json` records the expected missing file names, byte sizes and producer hashes. These files are not claimed to be uploaded or recovered. Their absence is a gap in latest-baseline continuation, even if all available archive contents verify.

## Restore

Use the archive's `RESTORE.md`, manifest, part checksums and completion receipt. Never deserialize an untrusted PyTorch pickle. Only restore files you obtained from the owner's verified archive and whose hashes match the manifest. Restoring the held-out payload is for preservation; do not inspect its contents or use it for selection before the scientific release gate.
