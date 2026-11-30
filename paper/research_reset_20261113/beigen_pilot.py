"""Minimal Beigen interface; numerical routines are shared with the SCAU adapter."""
from pathlib import Path
import os

import run_building_pilot as p

ROOT = Path(os.environ.get("BUILDING_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "runs/beigen_budget_pilot_20261113"


def pair_path(row):
    original = Path(row["path"])
    if original.exists():
        return original
    return OUT / "pairs" / original.name


def arrays(task):
    return p.arrays_at(OUT, task)
