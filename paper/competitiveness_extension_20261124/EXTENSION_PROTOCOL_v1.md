# Competitiveness Extension Protocol v1

Date: 2026-11-24  
Status: registered before any extension model selection, final training, model evaluation, or geometry scoring  
Relationship to the existing study: additive extension only. The frozen experiment, manuscript candidate package, hashes, selections, sample counts, evaluation order, and results under `final_uav_budget_20261116` are not modified.

**Pre-result implementation correction, 2026-11-24:** the first draft hand calculation counted one dense block instead of the three dense blocks inside the registered RRDB. The executable self-check rejected the initial counts before any training or evaluation. CM-CNN was therefore changed from width 30 to 32 and CM-RRDB from nf/gc 8/8 to 5/5, giving 11,011 versus 10,938 parameters and 179,306,496 versus 177,684,480 MACs. No scores existed when this correction was made; subsequent model widths are locked.

## 1. Purpose and evidentiary labels

This extension addresses three distinct questions:

1. Whether explicit frequency-separated residual control can reduce harmful learned corrections under limited supervision.
2. Whether a residual dense model differs from a conventional residual CNN when inference input, training grid, parameter scale, and multiply–accumulate count are closely matched.
3. Whether the registered rules can be reproduced in two additional CRASAR regions and whether image-derived edge/corner and raw-image registration diagnostics agree with radiometric scores.

SCAU and Beigen are **method-development evaluations**, because their earlier results informed the decision to study conservative residual control. Harlem Heights and Steinhatchee River are **retrospective external-region protocol extensions**. Both CRASAR regions and early exploratory outputs have previously been inspected. No result in this extension is prospective, blind, or pristine external confirmation. Steinhatchee additionally has uncontrolled temporal and disaster-related change.

A new method or a favourable result is not guaranteed. All registered cells and all positive, null, and negative results must be retained.

## 2. Scope

- Regions: SCAU, Beigen, Harlem Heights, and Steinhatchee River.
- Input settings: observed satellite input and controlled area-averaged input. Internal legacy keys may remain `real` and `controlled`/`synthetic` where required for compatibility.
- Supervision budget: 32 buildings.
- Sampling permutations: 20261113, 20261114, and 20261115.
- Final optimisation seeds: 42, 43, and 44.
- Selection optimisation seed: 42 only.
- Total registered cells: 4 regions × 2 inputs × 3 sampling permutations = 24.
- Existing 4/8/16-building results remain in the frozen study; this extension does not claim to repeat the full budget curve.
- No buffered building is accessed for fitting, selection, evaluation, registration fitting, or geometry scoring.

## 3. Data and splits

### 3.1 SCAU and Beigen

Use the existing verified 32-building nested sampling lists and the existing development-evaluation identifiers. Inputs, targets, masks, and building counts are read without alteration. Existing frozen model outputs are not imported as new extension scores.

### 3.2 Harlem Heights

Recreate pairs from the preserved raw satellite/UAV rasters and annotations using the earlier spatial protocol: unique identifiers, `no damage` in both annotation sources, projected valid polygons, median-easting west/east split, 55 m buffer, 32 m context, 0.25 m target grid, 0.5 m satellite grid, 128×128 target and 64×64 low-resolution arrays, valid opaque UAV pixels, one-pixel mask erosion, and at least 64 supported pixels. The newly written observed bicubic input, UAV target, and mask must be exactly compared with the preserved earlier pairs. Differences are implementation/data audits, not grounds for selecting a preferable version.

### 3.3 Steinhatchee River

Recreate pairs from the preserved raw rasters using the earlier exploratory rules: `no damage` UAV annotation, valid projected polygons, median-easting west/east split, 55 m buffer, 39.04 m context, 0.305 m target grid, 0.61 m satellite grid, 128×128 target and 64×64 low-resolution arrays, valid opaque UAV pixels, one-pixel mask erosion, and at least 64 supported pixels. The pre-event satellite/post-event UAV condition remains a limitation, not a reason to remove unfavourable buildings after scoring.

### 3.4 External budgets and inner validation

For each external region, sort eligible training identifiers and permute them independently with each registered sampling seed. The first 32 identifiers are the budget. The ordered budget is divided into the first 24 for candidate fitting and the final 8 for inner validation. Final refitting uses all 32. Evaluation uses the complete east-side evaluation set. The split is fixed before extension scoring and cannot be changed because of results.

Controlled input is obtained only by 2×2 area averaging of that building's UAV target followed by bicubic upsampling. Observed input uses the preserved satellite raster.

## 4. Models and the compute-matched comparison

All neural models predict an additive correction to the same per-cell global RGB affine prediction and use bicubic-upsampled 128×128 RGB input. The final output is clamped to [0,1] only for prediction/scoring, as in the frozen study.

### 4.1 Affine

An unregularised global RGB affine transformation with intercept is fitted by least squares over supported pixels, with equal building weighting. It is the reference for the primary paired contrast.

### 4.2 CM-CNN

Three 3×3 convolutions with 32 intermediate channels and ReLU after the first two layers. The final correction layer is zero-initialised. Expected trainable parameters: 11,011. Expected convolution multiply–accumulates for one 128×128 output, excluding bias and activation: 179,306,496.

### 4.3 CM-RRDB

A full-resolution residual-in-residual dense model with one RRDB, five feature channels, five growth channels, three dense blocks inside the RRDB, residual scaling 0.2, and no resolution-changing layer. It receives the same bicubic 128×128 input as CM-CNN. The final correction layer is zero-initialised. Expected trainable parameters: 10,938. Expected convolution multiply–accumulates for one 128×128 output, excluding bias and activation: 177,684,480.

The corrected prespecified CM-CNN/CM-RRDB MAC ratio is 1.0091. This is a closely matched comparison, not exact equality and not a claim about every possible SR architecture. Actual parameter and hook-based MAC counts must be recorded before evaluation. Architecture may not be adjusted after seeing evaluation scores.

### 4.4 Frequency-separated gated residual (FSGR)

FSGR uses the exact CM-CNN trunk and checkpoint. Let `r` be its predicted correction. A fixed symmetric 5×5 Gaussian kernel with sigma = 1 pixel, reflect padding, and depthwise application to RGB gives `L(r)`. The prediction is

`base + g_low × L(r) + g_high × (r − L(r))`.

Each gate is selected from `{0, 0.25, 0.5, 0.75, 1}`. All 25 combinations are evaluated only on the eight inner-validation buildings using the already selected CM-CNN candidate checkpoint. Selection maximises inner-validation macro PSNR. Ties are resolved by smaller `g_low + g_high`, then smaller `g_high`, then smaller `g_low`. The gates are frozen before final refitting and applied identically to all three final optimisation seeds and all evaluation buildings. FSGR adds no trainable parameters; its fixed filtering cost is reported separately. It is a residual risk-control mechanism, not a claim of a new general-purpose SR architecture.

## 5. Training and selection order

For every cell and each of CM-CNN and CM-RRDB independently:

1. Fit affine and candidate neural models on the 24 inner-fitting buildings.
2. Candidate learning rates: 0.0001, 0.0003, 0.001.
3. Candidate checkpoints: 500, 1000, and 2000 steps.
4. Adam uses its recorded defaults; batch size is 8; masked RGB MSE is normalised per building and averaged over the batch. No cosine schedule, perceptual loss, adversarial loss, augmentation, or development-evaluation feedback is used.
5. Select learning rate/checkpoint by inner-validation macro PSNR; ties use earlier checkpoint and then lower learning rate.
6. Select FSGR gates from the selected CM-CNN candidate checkpoint using Section 4.4.
7. Record all candidate and gate scores before final refitting.
8. Refit affine and each neural family on all 32 buildings with the selected learning rate/checkpoint for seeds 42, 43, and 44.
9. Only after all 24 cells have all required final checkpoints and coefficients may development/external evaluation or output-geometry scoring begin.

Training uses deterministic PyTorch algorithms in the recorded environment. Determinism claims are limited to that environment. An incomplete run directory cannot be silently overwritten. Any implementation correction requires a dated audit record and recomputation of every affected output.

## 6. Evaluation endpoints

The primary endpoint remains building-macro PSNR. Secondary endpoints are pooled PSNR and building-macro gradient MSE. The primary paired contrast is FSGR minus the affine model from the same region, input setting, and sampling permutation. CM-CNN minus affine, CM-RRDB minus affine, FSGR minus CM-CNN, and CM-RRDB minus CM-CNN are secondary paired contrasts.

Runs are not independent regional replicates. Summaries must retain the three sampling permutations and three optimisation seeds. No new population probability, significance claim, or best-of-N selection is introduced. Per-building rows and run-level summaries are retained. No cell, seed, building, metric, or region may be removed because its result is unfavourable.

## 7. Output-geometry evaluation, separate from model selection

For every final affine, CM-CNN, CM-RRDB, and FSGR prediction, report image-derived structural agreement with the UAV target:

- **Edge symmetric Chamfer distance**, in target pixels, between Canny edge sets inside the supported roof domain. Canny thresholds are fixed at 50 and 150 on 8-bit luminance; both images use the same procedure. Empty-edge cases remain explicit and are not silently scored as zero error.
- **Boundary-band edge Chamfer distance**, restricted to a three-pixel interior band around the annotated roof mask, to focus on roof outlines while recognising annotation misregistration.
- **Corner symmetric nearest-neighbour distance**, in target pixels, using Shi–Tomasi corners (`qualityLevel=0.01`, `minDistance=3`, fixed maximum 100) within the supported domain. Empty-corner cases remain explicit.
- **Target-edge gradient-orientation agreement**, reported separately where valid target edges exist.

These are image-derived agreement metrics, not surveyed building-corner accuracy. They do not establish independent absolute geolocation accuracy and do not participate in fitting, hyperparameter/gate selection, or model selection. Both improvement and deterioration relative to affine must be reported.

## 8. Raw-image registration diagnostic

A separate diagnostic may use raw satellite/UAV feature correspondences or template matching. It must be spatially separated from any fitting of a registration transform, with matching thresholds fixed before held-out residuals are computed. Held-out matches may not be filtered using their own displacement distribution. Report uncorrected and transform-fitted residual distributions and match counts by region.

Such correspondences are **image-derived tie-point residuals**, not surveyed ground-control points. Roof parallax, temporal change, repeated texture, descriptor error, and annotation error remain possible. No measurement-grade or absolute registration accuracy claim is permitted. If a defensible implementation cannot be completed for all regions, the limitation must remain rather than substituting model PSNR as registration evidence.

## 9. Output protection and reproducibility

- New code: `code/competitiveness_extension_20261124/`.
- New records: `runs/competitiveness_extension_20261124/`.
- New reports: `paper/competitiveness_extension_20261124/`.
- The existing frozen directories and submission package are read-only inputs.
- Every prepared dataset, checkpoint, candidate table, evaluation table, geometry table, and summary receives SHA-256 provenance.
- A machine-readable manifest records code, protocol, raw-data hashes, software, hardware, row counts, and evaluation-gate status.
- No third-party imagery or model weights are uploaded. No manuscript language is changed until extension outputs have been independently checked.

## 10. Interpretation limits retained regardless of outcome

Four regions do not establish universal geographic generalisation. Three permutations and three seeds do not replace independent regions. The two CRASAR extensions are retrospective. Compute matching at one small scale does not establish a general architecture ranking. FSGR is a constrained residual-control method. Image-derived edges, corners, and tie points are not independent surveyed ground truth. All these limits remain in any subsequent manuscript revision.
