# Portable reproduction package

This repository contains the frozen analysis protocol, scientific code, minimal path-independent data adapters and aggregate result tables for a paired four-region evaluation of RGB matching and learned residuals on satellite building imagery under limited UAV supervision. It contains **no satellite/UAV imagery, building polygons, model weights or third-party data**. The code is released under the MIT License (see `LICENSE`); third-component notices are in `THIRD_PARTY_NOTICES.md`.

## Numerical provenance

`code/final_uav_budget_20261116/final_experiment.py` is the frozen scientific module with one I/O-only change: when an absolute NPZ path recorded in a historical dataset manifest is unavailable, the loader looks for the same basename in the package's authorised `pairs/` directory. The minimal adapters retain the same bicubic interpolation, masked scoring and small-CNN definitions as the frozen legacy interfaces. `SOURCE_PROVENANCE.json` records original and packaged hashes.

The scientific operations, hyperparameters, seeds, fitting weights and evaluation code are unchanged. `resume_frozen.py` only canonicalises JSON lists/tuples when comparing an existing manifest across processes; see the protocol audit.

## Authorised data required for full reproduction

Place authorised copies at these relative locations, preserving the original NPZ basenames and `dataset.json` hashes:

- `runs/uav_budget_pilot_20261113/dataset.json` and `pairs/*.npz`;
- `runs/beigen_budget_pilot_20261113/dataset.json` and `pairs/*.npz`;
- `runs/beigen_locked_test_20261113/pairs/*.npz` (93 files).

The dataset manifests contain historical absolute paths, but the portable adapters use each NPZ basename under these directories when those paths do not exist. Every pair is checked against its frozen SHA-256 before use. The 54-building buffer is not used.

Do not substitute new imagery or rebuild pairs while claiming exact reproduction. Full-window construction from source satellite/UAV imagery requires separate rights, geospatial dependencies and the archived preparation protocols; this minimal package reproduces from the frozen pairs.

## Quick no-data test

```bash
python smoke_test.py
```

Expected final status: `PASS`. This tests analytic matrix shapes, finite predictions, metrics, parameter counts and exact zero-initialised residual identity. It is not a full retraining test.

## Full deterministic sequence (authorised pairs and CUDA required)

Run from this package root, using the recorded PyTorch/CUDA environment:

```bash
python code/final_uav_budget_20261116/resume_frozen.py select --family tiny
python code/final_uav_budget_20261116/resume_frozen.py final --family analytic
python code/final_uav_budget_20261116/resume_frozen.py final --family tiny
python code/final_uav_budget_20261116/resume_frozen.py select --family rrdb
python code/final_uav_budget_20261116/resume_frozen.py final --family rrdb
python code/final_uav_budget_20261116/resume_frozen.py evaluate
python code/final_uav_budget_20261116/resume_frozen.py verify
python code/final_uav_budget_20261116/summarize_results.py
```

Do not overwrite an existing result directory with a different code/protocol/environment manifest. Evaluation is gated on all final weights. Verification requires 390 development records, 60 within-region frozen-check records and tensor-for-tensor equality for the prespecified repeated small-CNN run. Same-environment bitwise determinism does not guarantee identical results on other GPUs, CUDA versions or BLAS implementations.

## Aggregate results

The `paper/final_submission_20261116/tables/` directory contains aggregate CSV/JSON tables and their analysis receipt after the verified run. No development or frozen-check score is used for model selection. Analytic runs vary three sampling permutations; neural runs vary the 3×3 sampling–optimisation combinations.

The post hoc joint-sign diagnostic is regenerated without imagery or model files:

```bash
python code/final_uav_budget_20261116/make_metric_concordance.py
```

It reads only the included frozen development and locked93 run-metrics CSV files, verifies their hashes and group sizes, and writes the 12-row `metric_concordance.csv` plus its receipt. A jointly favourable run has positive macro-PSNR and pooled-PSNR differences and a negative macro-gradient-MSE difference against the same sampling permutation's affine model. The diagnostic was not used for selection, does not define a primary endpoint or population probability, and required no new training or inference.

## Sharing and licence gate

The authors must decide whether this package is submitted as supplementary material, deposited in a trusted repository, or restricted with an editor-approved explanation. “Available on request” is not automatically equivalent to journal compliance. Check all code and third-party notices before any distribution. See `THIRD_PARTY_NOTICES.md` and the project `AUTHOR_ACTIONS.md`.
