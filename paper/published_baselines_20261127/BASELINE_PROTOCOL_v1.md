# Registered published-baseline protocol v1

Frozen before any baseline score was produced, 2026-11-27.

## 1. Purpose and status

The four-region extension compared a matched pair of residual models but did not
compare against a published super-resolution architecture. This protocol adds two
published baselines under the **same cells, budgets, splits, masks and selection
rule** as `EXTENSION_PROTOCOL_v1.md`. It is a post hoc addition to the extension,
not part of the original registration, and it produces new outputs only. Frozen
extension scores, splits and selections are not modified.

Evidence levels are unchanged: SCAU and Beigen are development evaluations; Harlem
Heights and Steinhatchee River are retrospective external regions. No prospective,
blind or independently acquired region is added.

## 2. Baselines

Both baselines are used **as published**: direct prediction from a low-resolution
input, without the RGB affine base used by CM-CNN/CM-RRDB/FSGR. Giving them the
affine base would turn them into residual variants of our pipeline, which is not a
published configuration.

| Key | Architecture | Published configuration | Input | Output |
|---|---|---|---|---|
| `edsr` | EDSR-baseline (Lim et al., 2017) | nf = 64, 16 residual blocks, residual scaling 0.1, no batch normalisation, ×2 pixel-shuffle tail | the 64 × 64 low-resolution window `l` | 128 × 128 |
| `srcnn` | SRCNN (Dong et al., 2016) | 9-5-5 kernels, 64-32-3 channels | the 128 × 128 bicubic window `x` | 128 × 128 |

Parameter and multiply-accumulate counts are measured at one 128 × 128 output and
reported with every result. The comparison is **matched in supervision budget, not
in compute**; this is stated wherever the baselines are reported.

## 3. Cells, data and splits

Exactly the 24 cells of the extension: {SCAU, Beigen, Harlem, Steinhatchee} ×
{observed satellite (`real`), controlled (`controlled`)} × sampling seeds
{20261113, 20261114, 20261115}, budget 32. Per cell, the first 24 budget buildings
fit and the last 8 form the inner-validation set; the evaluation set is the frozen
region evaluation set and never enters fitting or selection.

No building, seed, cell or run is removed on the basis of its score. A run that
produces a non-finite loss is recorded as failed and excluded from selection for
that candidate only; the failure is reported.

## 4. Training and selection

- Masked RGB MSE identical to the extension: per building, squared error over the
  eroded support divided by three times the support pixel count, then averaged.
- Adam, batch size 8, deterministic PyTorch algorithms, fixed data order.
- Learning rates {1e-4, 3e-4, 1e-3}; checkpoints {500, 1000, 2000, 4000} updates.
- Selection on optimisation seed 42 and maximum inner-validation macro PSNR; ties
  choose fewer updates, then lower learning rate.
- Final refit on all 32 budget buildings with optimisation seeds 42, 43 and 44 at
  the selected learning rate and update count.

The checkpoint grid reaches 4,000 updates, twice the residual models' 2,000-step
maximum. The published training schedules are much longer than either; the wider
grid is a deliberate asymmetry in the baselines' favour, so a shortfall cannot be
attributed to a shorter optimisation window. Results are still a comparison under
the registered supervision budget, not a claim about these architectures trained
to convergence.

## 5. Evaluation and contrasts

Scoring uses the frozen `score` and `summarize` functions: macro PSNR, pooled PSNR
and macro gradient MSE over the same eroded support. Predictions are clipped to
[0, 1] before scoring.

Registered contrasts:

1. `baseline − affine` (same cell): the primary question, whether a published SR
   architecture beats the global RGB affine mapping under the same supervision.
2. `baseline − CM-CNN` (same cell, same optimisation seed): secondary, and
   confounded by the affine base that CM-CNN receives; reported with that caveat.

For each contrast, paired per-building differences, mean and observed range over
the three seeds, and joint-favourable counts (Δ macro PSNR > 0, Δ pooled PSNR > 0,
Δ gradient MSE < 0) are reported. Joint counts are descriptive and were not used
for selection.

## 6. Outputs and verification

`runs/published_baselines_20261127/` holds per-cell selection, final checkpoints,
evaluation records and `results.json`. `paper/published_baselines_20261127/analysis/`
holds run metrics, paired deltas, summaries and a compute table. An independent
verification script recomputes summaries from run rows, checks row counts, checks
that evaluation identifiers are disjoint from fit identifiers, checks checkpoint
hashes, and checks that no score was used before the evaluation gate.

## 7. Interpretation boundary

These baselines do not establish state-of-the-art ranking, compute-matched
architecture scaling, or transfer to other sensors, regions or resolutions. They
answer one narrow question: under this registered limited-supervision budget, does
a published SR architecture outperform the RGB affine mapping and the matched
residual CNN?
