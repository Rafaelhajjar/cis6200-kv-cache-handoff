# Continuing the project

## Current scientific state

The first-seed 26-point development screen is complete, with frozen choices: headwise step600 at main LR3e-4, dense step600 at3e-5, nonlinear step960 at3e-5. Lazy KD remains the pre-existing fixed incumbent. Two additional seeds, human validation and final held-out evaluation have not been completed. Read the study report before drawing conclusions or launching work.

Timing part0 saved63 environment-valid paired blocks and5 invalid attempts. The final document failed both its original attempt and sole permitted retry for swap growth. The original run is stopped, not complete. Do not silently discard this document, reset retry counts, relax thresholds or relabel partial timings as a full benchmark. New resource/process arrangements require a recorded prospective revision.

## Restore sequence

1. Clone this public source/poster repository.
2. Download the private continuation archive described in `ARTIFACTS.md` using the project owner's GitHub login.
3. Verify every archive part against its SHA-256 and restore the `research/` subtree into a separate directory. The archive has original paths/configs and optimizer/RNG-bearing checkpoints where available.
4. Compare its manifest and missing-artifact inventory. The latest baseline tensor files must be available before those methods can be evaluated; descriptors are not weights.
5. Use Python3.12 and the provided dependency lock. Run the documented CPU tests first.
6. Recreate machine-specific resource settings explicitly. Historical absolute paths, volume IDs, MPS assumptions and expired job deadlines are provenance, not portable launch settings. Preserve frozen originals.
7. Do not automatically start old queue scripts. The failed timing study requires a prospective recovery decision; scientific test-release gates remain closed.

## Model and data references

The model pair is Qwen/Qwen3-0.6B and Qwen/Qwen3-1.7B. See the copied config files for exact revisions and `MODEL-FILES.json` for recorded physical-model file hashes. Full model files, saved data and trained adapters belong in the continuation archive rather than Git history.

A complete new-machine continuation is established only after both code and required tensor/data artifacts pass restore verification. This snapshot does not claim missing payloads are recovered or that the stopped study is complete.
