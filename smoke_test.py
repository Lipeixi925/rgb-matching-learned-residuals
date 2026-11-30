"""No-data smoke test for the portable final-experiment package."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code/final_uav_budget_20261116"))
import final_experiment as ex


def main():
    ex.set_deterministic()
    rng = np.random.default_rng(20261116)
    lr = rng.random((3, 64, 64), dtype=np.float32)
    x = ex.scau.up(lr)
    y = rng.random((3, 128, 128), dtype=np.float32)
    mask = np.zeros((128, 128), dtype=bool); mask[8:120, 8:120] = True
    arrays = {"A": dict(l=lr, x=x, y=y, m=mask),
              "B": dict(l=lr, x=x, y=np.clip(y * .9 + .05, 0, 1), m=mask)}
    checks = {}
    for kind, width in (("affine", 4), ("local_ridge", 28), ("quadratic_rgb", 10)):
        coef = ex.fit_analytic(arrays, ["A", "B"], kind, .001 if kind != "affine" else 0)
        pred = ex.predict_analytic(x, coef, kind)
        assert coef.shape == (width, 3) and pred.shape == (3, 128, 128) and np.isfinite(pred).all()
        checks[kind] = ex.score_one(pred, arrays["A"])
    for family, parameters in (("tiny", 6531), ("rrdb", 569507)):
        model = ex.make_model(family).eval()
        assert ex.model_parameters(family) == parameters
        base = torch.rand(1, 3, 128, 128)
        source = torch.rand(1, 3, 128, 128) if family == "tiny" else torch.rand(1, 3, 64, 64)
        with torch.inference_mode():
            output = model(source, base)
        assert torch.equal(output, base), "Zero-initialised residual must start at the affine base"
        checks[family] = {"parameters": parameters, "zero_residual_exact": True}
    rows, summary = ex.score_ids([x, x], arrays, ["A", "B"])
    assert len(rows) == 2 and set(summary) == {"macro_psnr", "pooled_psnr", "macro_gradient_mse"}
    print(json.dumps({"status": "PASS", "checks": checks, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
