# Extension implementation log — 2026-11-24

## Scope protection

This extension is separate from `final_uav_budget_20261116`. No frozen scientific code, selection, checkpoint, result, manuscript candidate, or submission hash has been intentionally modified. The old candidate package is checked again by the independent extension verifier after the new evaluation.

## Protocol and pre-result corrections

1. `EXTENSION_PROTOCOL_v1.md` was written before extension model selection, final training, model evaluation, or output-geometry scoring.
2. The first hand calculation omitted two of the three dense blocks in the RRDB trunk. The executable self-check failed before any scientific run. CM-CNN was changed from width 30 to 32 and CM-RRDB from nf/gc 8/8 to 5/5. The final self-check gives 11,011 versus 10,938 trainable parameters and 179,306,496 versus 177,684,480 convolution MACs (CNN/RRDB = 1.0091286). FSGR unit gates reproduce CM-CNN; zero gates reproduce affine.
3. A GPU forward/backward/optimiser smoke test passed for both model families without accessing scientific data or computing evaluation scores.
4. The first training command stopped before its first training run because JSON-loaded lists were compared directly with in-memory tuples. The comparison was canonicalised. A pre-result correction receipt records the old and new manifests and confirms that no scientific output directory or evaluation result existed. A repeated manifest check then passed.

## Prepared external data

- Harlem Heights: 165 training-pool and 176 evaluation buildings. All 341 newly rebuilt observed bicubic inputs, UAV targets, and masks exactly match the preserved earlier pairs. Minimum context-window distance across the split: 98.9575 m.
- Steinhatchee River: 237 training-pool and 246 evaluation buildings. Minimum context-window distance: 119.2257 m. Satellite/UAV dates remain 2022-05-12/2023-08-30 and span Hurricane Idalia; temporal/disaster change is uncontrolled.
- Both regions remain retrospective external-region extensions because early exploratory results were previously inspected.

## Registration diagnostic

A fixed OpenCV SIFT reciprocal-ratio diagnostic was run on the observed paired images. The affine transform was fitted only on training-side matches. All fixed-threshold evaluation-side candidates enter the residual distributions; evaluation matches were not filtered using their own displacement distribution.

| Region | Training/test matches | Training RANSAC inlier fraction | Uncorrected test median (px) | Fitted test median (px) |
|---|---:|---:|---:|---:|
| SCAU | 107/42 | 0.1589 | 3.5417 | 4.1384 |
| Beigen | 148/85 | 0.2432 | 2.6975 | 2.7046 |
| Harlem | 237/131 | 0.1477 | 16.4378 | 11.9174 |
| Steinhatchee | 82/60 | 0.1341 | 9.6388 | 9.4233 |

These are image-derived tie-point residuals, not surveyed ground-control or absolute registration accuracy. The low inlier fractions and large tails are negative/limiting evidence and must not be hidden by selecting only consistent matches.

## Remaining evidence chain

The registered model pipeline runs selection, final refitting, and evaluation only through the all-cell gate. Geometry scoring and complete-case summaries follow. All negative results remain included. No manuscript claim is changed by this log alone.
