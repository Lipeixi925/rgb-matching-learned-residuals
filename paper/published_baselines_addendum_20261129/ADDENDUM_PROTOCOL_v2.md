# Published-baseline addendum protocol v2

Frozen on 2026-11-29 before any addendum score was produced. This addendum extends
`../published_baselines_20261127/BASELINE_PROTOCOL_v1.md`; it does not modify v1
outputs, selections or scores.

## 1. Three additions

1. A long-schedule EDSR control, to test whether the 4,000-update cap drives the v1
   baseline conclusion.
2. Paired building-level bootstrap intervals for the primary baseline-minus-affine
   contrast, computed from existing v1 scores without new training.
3. A modern channel-attention residual baseline (RCAN-style), to test whether a
   post-2017 architecture changes the conclusion.

All three are post hoc relative to the four-region extension. They add no new
region, no prospective or blind validation, and no surveyed ground control.

## 2. Long-schedule EDSR control

- Cells: SCAU observed satellite and Beigen observed satellite, sampling
  permutation 20261113, budget 32. These are the two development regions and the
  input setting on which the v1 conclusion rests.
- Model: the v1 EDSR-baseline, unchanged.
- Training: Adam, batch 8, masked RGB MSE, learning rate 1e-4 (the published EDSR
  learning rate), 20,000 updates. Checkpoints at 1,000, 2,000, 4,000, 8,000,
  12,000, 16,000 and 20,000 updates.
- Selection: optimisation seed 42, maximum inner-validation macro PSNR over the
  eight inner-validation buildings; ties choose fewer updates, then the lower
  learning rate (only one rate here).
- Final: refit on all 32 budget buildings with seeds 42, 43 and 44 at the selected
  update count; evaluate once on the frozen evaluation set.
- Reported only as a sensitivity control for the two cells, not as a new
  multi-cell primary result.

## 3. Paired bootstrap intervals

- Source: v1 evaluation records (144 runs) and the frozen extension affine records.
- For each cell and baseline family, per-building macro-PSNR differences are
  averaged over the three optimisation seeds of that sampling permutation, giving
  one paired difference per evaluation building.
- 5,000 bootstrap resamples of buildings with replacement, percentile 95% interval
  (2.5th and 97.5th percentiles). Seed 20261129.
- Intervals describe evaluation-building variability conditional on the fitted
  runs; they are not population intervals and involve no new training.

## 4. RCAN-style modern baseline

- Architecture: RCAN-style residual-in-residual network with channel attention:
  10 residual groups, each with 5 residual blocks, 64 features, channel-attention
  reduction 16, residual scaling 0.1, and a x2 pixel-shuffle tail. This is a
  reduced-depth variant of the published 20-block groups, chosen so that the full
  8-cell grid fits the registered compute envelope; it is not presented as the
  exact published configuration.
- Input: the 64 x 64 low-resolution window; direct prediction without the affine
  base.
- Cells: all four regions x both inputs at sampling permutation 20261113, budget
  32 (8 cells). The other two sampling permutations are not run for this baseline;
  the check is targeted, not a replacement for the 24-cell grid.
- Training and selection: identical to v1 - Adam, batch 8, masked RGB MSE,
  learning rates {1e-4, 3e-4, 1e-3}, checkpoints {500, 1000, 2000, 4000},
  selection seed 42 on the eight inner-validation buildings, tie rule as v1.
- Final: refit on all 32 budget buildings with seeds 42, 43 and 44.
- Contrasts: RCAN minus affine and RCAN minus CM-CNN, same-seed pairing, with
  per-building rows retained.

## 5. Outputs and verification

`runs/published_baselines_addendum_20261129/` holds per-cell results, checkpoints,
evaluation records and `results.json`. `paper/published_baselines_addendum_20261129/`
holds the protocol, verification, bootstrap table, summary tables and receipts.
An independent script recomputes summaries, checks selection and checkpoint hashes,
checks evaluation/fit separation, and checks that no addendum score entered v1
selection or the extension.

## 6. Interpretation boundary

These additions test robustness of the v1 baseline conclusion under a longer
schedule, building-level resampling and one modern architecture. They do not
establish state-of-the-art ranking, compute-matched scaling, or transfer to other
sensors, scales or regions.
