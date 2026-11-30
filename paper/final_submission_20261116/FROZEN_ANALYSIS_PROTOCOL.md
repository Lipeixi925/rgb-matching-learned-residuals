# Frozen analysis protocol — deterministic supervision-budget study

Date: 2026-11-16. This is a locally frozen analysis protocol, not an external preregistration. Both primary regions are used for the first time in this study. The frozen comparison separates model selection, final refitting and evaluation to improve internal control and reproducibility.

Terminology revision: 2026-11-19. Region-use descriptions were corrected to reflect first use of both study regions. No dataset, split, model, selection rule, evaluation order or result was changed.

## 1. Frozen data and inferential scope

- Region A uses `runs/uav_budget_pilot_20261113/dataset.json`; Region B uses `runs/beigen_budget_pilot_20261113/dataset.json`. Every source-pair hash is checked when arrays are loaded.
- The training pools and development-evaluation buildings are retained. The 93 Region-B `test` buildings are evaluated only after all new fitting and model selection is frozen and are termed a frozen within-region check. The 54 `buffer` buildings remain untouched.
- The real task uses the observed 0.5 m satellite input. The controlled task uses 2×2 area averaging of the 0.25 m UAV target. The latter is not real-satellite performance.
- All fitting, validation and scoring use the same eroded building supports as the frozen datasets. The budget is a number of annotated buildings, not a controlled pixel count, UAV acquisition cost, complete-roof coverage or independent geographic sample size.

## 2. Budgets and validation within the supervision budget

- The three original sampling permutations are 20261113, 20261114 and 20261115. Total budgets are nested prefixes of 4, 8, 16 and 32 buildings.
- For a budget of N buildings, the final max(1, N/4) buildings in that prefix form an inner-validation set; the preceding buildings form the selection-fit set. Thus fit/validation counts are 3/1, 6/2, 12/4 and 24/8.
- Selection-fit and validation buildings are used only for hyperparameter/checkpoint selection. Development-evaluation and the 93-building frozen check are never used for selection.
- After selection, every method is refitted on all N buildings in the budget using the selected configuration. No building outside the stated budget is used for fitting or selection. Final learned models are trained independently with optimisation seeds 42, 43 and 44.

## 3. Compared methods and equalised inputs

- Bicubic: no fitted parameters.
- Affine RGB: 3×3 colour matrix and intercept, equal building weight, no regularisation.
- Local ridge: the 3×3 interpolated neighbourhood (27 terms plus intercept), equal building weight, unpenalised intercept.
- Quadratic RGB: three linear, three squared and three cross-channel terms plus intercept; no spatial input.
- Affine + small CNN: the existing 6,531-parameter three-layer residual CNN operating on bicubic-upsampled input.
- Affine + RRDB: the existing 569,507-parameter RRDBNet (`scale=2,nf=32,nb=3,gc=16`) operating on the 64×64 low-resolution input and predicting a residual over the same clipped affine base. Its last layer is zero-initialised so, like the small CNN, it starts exactly at the affine prediction. This is an initialisation control, not a new architecture.
- Affine outputs are clipped to [0,1] before either residual model. Final predictions are clipped only for scoring. Training uses the same per-building-normalised masked RGB MSE for both neural models.

## 4. Frozen hyperparameter grids and selection rule

- Small CNN: Adam, batch 8, learning rate {0.0001, 0.0003, 0.001}; checkpoints {500, 1000, 2000} updates; no scheduler.
- RRDB: Adam, batch 4, learning rate {0.00005, 0.0002}; cosine decay over a 4,000-update trajectory to 0.000002; checkpoints {500, 2000, 4000}. A final refit stops at the selected checkpoint while retaining the same 4,000-step scheduler trajectory.
- Local ridge and quadratic RGB: penalty {0.000001, 0.0001, 0.001, 0.01, 0.1}, with an unpenalised intercept.
- Selection uses optimisation seed 42 and the highest inner-validation macro PSNR. Exact ties are resolved by fewer updates, then lower learning rate; for analytic ridge models, by the listed lower penalty. No development-evaluation score is used.
- The small-CNN grid is evaluated in both regions, both tasks, all four budgets and all three sampling permutations.
- RRDB is evaluated on the real task at budgets 4 and 32 in both regions and all three sampling permutations, plus the controlled task at budget 32 in both regions and all three sampling permutations. RRDB is therefore a targeted capacity comparator, not a complete budget curve.
- All final configurations, including negative results, are retained. No candidate is removed because of its development-evaluation result.

## 5. Deterministic execution and evaluation

- PyTorch deterministic algorithms are enabled; cuDNN benchmarking is disabled and deterministic mode is enabled. Sampling uses torch generators seeded by the stated optimisation seed. Data order and building identifiers are sorted or explicitly frozen.
- Each selected final neural model is refitted on all N budget buildings with seeds 42, 43 and 44. Model tensors, selected configurations, source hashes, software versions and runtime are saved before development evaluation.
- One prespecified final small-CNN configuration (SCAU, real task, sampling 20261113, budget 32, seed 42) is trained twice. The two final state dicts must match tensor-for-tensor exactly in the recorded environment. This is same-environment determinism, not cross-hardware bitwise reproducibility.
- Primary metric: macro PSNR (equal building weight). Secondary metrics: support-pixel-weighted pooled PSNR and macro gradient MSE. Gradient MSE is not a radiometrically invariant measure of structure. No metric is described as a physical decomposition of radiometric and structural recovery.
- Development-evaluation starts only after all required final models are present. Results are written per cell without score-based pruning, then aggregated. The 93-building Region-B check uses the frozen 32-building configurations without refitting.

## 6. Reporting and uncertainty

- Analytic methods are summarised over three sampling permutations. Neural methods are summarised over the 3×3 sampling–optimisation combinations. Report means, standard deviations and observed ranges; these runs are not independent regions.
- Paired per-building differences and macro/pooled/gradient results are reported together. Spatial-block intervals, if shown, are explicitly conditional on the fitted models and observed evaluation areas and are not equivalence tests or new-region confidence intervals.
- The principal claim is restricted to the two study regions, the stated budgets and the tested model configurations. No universal supervision threshold, physical radiometric calibration fraction, causal registration threshold or claim of recovered roof structure is permitted.
- The two existing CRASAR cases remain exploratory supplementary records only. They are not used to choose models, support external validity or change the primary endpoints.

## 7. Manuscript and release control

- New tables, figures, abstract and conclusions are generated from the new frozen result files only. Old non-deterministic values remain archived and are not mixed into the new primary tables.
- The final manuscript will emphasise RGB matching as a necessary comparator and the stability of additional learned residuals under this protocol. It will not require a positive CNN result.
- A path-independent code and minimal-results package will be prepared locally. No imagery, code or manuscript will be uploaded publicly without separate author confirmation. Third-party permissions, final all-author approval and formal funding names remain author actions.
