# Authorised frozen-check data placement

Place the 93 within-region frozen-check NPZ files under `pairs/` after permission is confirmed. They are evaluated only after all final models are fitted and are never used for hyperparameter or checkpoint selection. The evaluation uses configurations frozen before this within-region check.
