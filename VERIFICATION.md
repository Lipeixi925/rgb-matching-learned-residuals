# Local verification receipts

- `smoke_test_result.json`: no-data synthetic smoke test; analytic shapes, finite predictions, metrics, both parameter counts and exact zero-residual identity.
- `adapter_equivalence.json`: isolated portable adapters compared with the frozen legacy interfaces on all 174 SCAU and 321 Beigen real-task development arrays. LR, bicubic-upsampled input, target and masks matched exactly; scoring matched exactly for every building.
- `runs/final_uav_budget_20261116/verification.json`: packaging requires a sanitised copy of the final PASS receipt, including 390 development records, 60 frozen-check records and exact repeated-training state-dict tensors. Its local repeat-run path is relative; the original receipt hash is retained in `SOURCE_PROVENANCE.json`.
- The no-data and adapter checks complement, rather than replace, the final run receipt. None of these checks promises cross-hardware bitwise reproducibility.
