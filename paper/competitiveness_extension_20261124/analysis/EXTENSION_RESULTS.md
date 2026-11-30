# Competitiveness Extension — Complete Results

This report is generated from all 24 registered cells. SCAU/Beigen are method-development evaluations; Harlem/Steinhatchee are retrospective external-region protocol extensions. No prospective or blind claim is made.

## Compute-matched models

CM-CNN: 11,011 parameters, 179,306,496 convolution MACs.  
CM-RRDB: 10,938 parameters, 177,684,480 convolution MACs.  
CNN/RRDB MAC ratio: 1.0091. FSGR adds 1,228,800 fixed filtering MACs and no trainable parameters.

## Primary contrast: FSGR minus same-cell affine

| Region | Input | Runs | Δ macro PSNR mean | Range | Δ pooled PSNR mean | Δ gradient MSE mean | Jointly favourable |
|---|---|---:|---:|---:|---:|---:|---:|
| Beigen | controlled | 9 | 0.3913 | 0.3299 to 0.4722 | 0.3676 | -8.9442e-05 | 9/9 |
| Beigen | real | 9 | 0.0277 | -0.0833 to 0.1323 | 0.0139 | -6.29453e-06 | 5/9 |
| Harlem | controlled | 9 | 0.6222 | 0.4686 to 0.7743 | 0.5668 | -0.000352655 | 9/9 |
| Harlem | real | 9 | -0.0681 | -0.4360 to 0.1681 | -0.1128 | 0.000103827 | 0/9 |
| SCAU | controlled | 9 | 0.3349 | 0.2891 to 0.3854 | 0.2997 | -0.00021436 | 9/9 |
| SCAU | real | 9 | 0.1142 | -0.0076 to 0.2764 | 0.0268 | 2.43169e-05 | 1/9 |
| Steinhatchee | controlled | 9 | 1.1395 | 1.0186 to 1.2059 | 0.9889 | -0.00061588 | 9/9 |
| Steinhatchee | real | 9 | 0.2561 | 0.1069 to 0.5011 | 0.2521 | 8.57777e-05 | 3/9 |

All other registered contrasts are in `paired_radiometric_summary.csv`; no cells or seeds are omitted.

## FSGR gate selections

- low=0.5, high=0.75: 1 cells
- low=0.5, high=1.0: 1 cells
- low=0.75, high=0.0: 2 cells
- low=0.75, high=0.5: 1 cells
- low=0.75, high=0.75: 3 cells
- low=0.75, high=1.0: 4 cells
- low=1.0, high=0.0: 6 cells
- low=1.0, high=0.75: 3 cells
- low=1.0, high=1.0: 3 cells

## Registration diagnostic

Image-derived tie-point residuals are not surveyed ground-control or absolute accuracy measurements.

| Region | Train/test matches | Uncorrected median (px) | Fitted median (px) | Status |
|---|---:|---:|---:|---|
| SCAU | 107/42 | 3.5417 | 4.1384 | PASS |
| Beigen | 148/85 | 2.6975 | 2.7046 | PASS |
| Harlem | 237/131 | 16.4378 | 11.9174 | PASS |
| Steinhatchee | 82/60 | 9.6388 | 9.4233 | PASS |

## Structural outputs

Geometry paired rows: 360. Every delta joins per-building IDs before averaging over shared valid cases; empty cases remain null and per-metric paired-building counts are retained.

Negative and null results remain in the machine-readable outputs. This completeness report does not claim author approval, external validation independence, or publication readiness.
