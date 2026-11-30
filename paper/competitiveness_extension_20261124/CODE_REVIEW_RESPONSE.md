# Independent code-review response — 2026-11-24

A read-only independent review inspected the registered protocol and extension source without inspecting experiment outputs. It found no direct evaluation-data leakage in the normal 24/8 fitting/selection path and confirmed the registered counts. The following dispositions distinguish corrections to not-yet-run analysis code from protections for the already-running scientific pipeline.

## Scientific pipeline protections

### Artifact identity and seed labels

The executed training function returns an existing `result.json` without itself revalidating every identity field. The normal run uses newly created, cell-specific directories, but copied or misplaced artifacts could be dangerous. The independent verifier now checks every candidate and final result against its region, input, sampling seed, budget, family, fit/validation IDs, learning rate, checkpoint, optimisation seed, and recorded metrics. Evaluation records are also matched back to the corresponding final run and checkpoint. Any mismatch prevents a PASS.

### FSGR freeze order

A direct call to the original `final` command could train final models before raising for missing FSGR gates. The actually launched pipeline explicitly runs `select-fsgr` before `final`. The independent verifier additionally requires every FSGR selection file's modification time to precede all six final neural result files in that cell, and checks the gate values used during evaluation. This validates the actual run; it does not disguise the latent direct-command hazard. `guarded_execution.py` now blocks final refitting until all 24 FSGR selections exist and validates every pre-existing candidate/final artifact before reuse.

### Interrupted evaluation

The original aggregate `evaluate` command can encounter an existing gate after an interrupted evaluation. No overwrite or silent deletion is permitted. `guarded_execution.py evaluate` now validates the existing gate, completed-cell summaries and final-run links before resuming. The final verifier checks final-run times ≤ gate time ≤ evaluation-file times and the gate hash embedded in every evaluation.

## Corrections to post-evaluation geometry and summaries

These modules had not produced scientific outputs when corrected.

1. Geometry now creates its output directory before CSV export.
2. Existing per-cell geometry is reused only if source-evaluation, protocol, aggregate-results, and geometry-code hashes all match. Aggregate export repeats those checks. CSV outputs are no-clobber.
3. Geometry contrasts join left/right **building IDs** before computing means. For each metric, only buildings valid on both sides enter the paired difference; paired-building counts are retained. A targeted test with disjoint additional valid cases gives the correct zero paired difference instead of the erroneous −45 example identified in review.
4. The complete-results generator requires all geometry outputs and all four registration diagnostics before writing a PASS receipt. It requires 264 run records, 360 radiometric contrasts, and 360 geometry contrasts.
5. Registration statuses with no percentile arrays render as `NA`, not a formatting exception.
6. Final verification requires both geometry and analysis receipts rather than treating them as optional.

## Non-vacuous FSGR arithmetic test

The original unit-gate self-check used a newly initialised CM-CNN whose zero final layer makes its correction zero. The executed model file was not changed during training. A separate test instead fills all model parameters with non-zero random values and checks:

- non-zero correction: true;
- unit gates versus direct CM-CNN: maximum absolute error 1.1921×10⁻⁷;
- zero gates versus affine base: exact zero error;
- low=0.25/high=0.75 versus the explicit formula: exact zero error.

Receipt: `model_nonzero_gate_test.json`.

## Geometry metric smoke test

Identical synthetic images produce zero whole-support edge and corner distances and zero orientation error; a known two-pixel shift produces positive edge/corner distances; blank images produce explicit null edge/corner distances. The boundary band can legitimately have no edges and remains null rather than zero.

## Current boundary

The review and these corrections do not establish model effectiveness. All numerical outputs must still pass the strengthened independent verifier. No old frozen file is changed by this response.
