"""Minimal, path-independent frozen-data interface for the final experiment.

Only functions used by final_experiment.py are retained. Numerical operations
match paper/research_reset_20261113/run_building_pilot.py. No image preparation,
project-specific absolute path, or third-party imagery is included.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(os.environ.get("BUILDING_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "runs/uav_budget_pilot_20261113"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pair_path(row):
    original = Path(row["path"])
    if original.exists():
        return original
    return OUT / "pairs" / original.name


def pool(x, s):
    return x.reshape(*x.shape[:-2], x.shape[-2] // s, s, x.shape[-1] // s, s).mean((-1, -3))


def up(x):
    return F.interpolate(torch.from_numpy(x)[None], scale_factor=2, mode="bicubic",
                         align_corners=False)[0].numpy().clip(0, 1)


def arrays_at(out, task):
    data = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    arrays = {}
    for row in data["rows"]:
        original = Path(row["path"])
        path = original if original.exists() else out / "pairs" / original.name
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed or missing dataset pair: {path}")
        with np.load(path) as z:
            target = z["hr"].copy()
            lr = z["lr"].copy() if task == "real" else pool(target, 2)
            arrays[row["id"]] = dict(x=up(lr), y=target, m=z["mask"].copy())
    return data, arrays


def arrays(task):
    return arrays_at(OUT, task)


def score(pred, r):
    d = (pred.astype("float64") - r["y"])[:, r["m"]]
    mse = float(np.mean(d * d)); ge = 0.0; gn = 0
    for axis in (1, 2):
        m = r["m"][1:] & r["m"][:-1] if axis == 1 else r["m"][:, 1:] & r["m"][:, :-1]
        e = np.diff(pred.astype("float64"), axis=axis) - np.diff(r["y"].astype("float64"), axis=axis)
        ge += float(np.square(e[:, m]).sum()); gn += int(m.sum()) * 3
    return dict(psnr=float(-10 * np.log10(max(mse, 1e-12))), mse=mse,
                mae=float(np.abs(d).mean()), pixels=int(r["m"].sum()), gradient_mse=ge / max(gn, 1))


def summarize(rows):
    return dict(macro_psnr=float(np.mean([r["psnr"] for r in rows])),
                pooled_psnr=float(-10 * np.log10(sum(r["mse"] * r["pixels"] for r in rows) /
                                                 sum(r["pixels"] for r in rows))),
                macro_gradient_mse=float(np.mean([r["gradient_mse"] for r in rows])))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(24, 3, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, base):
        return base + self.net(x)
