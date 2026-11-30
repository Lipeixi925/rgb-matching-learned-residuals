"""Compute a post hoc joint-sign diagnostic from frozen run metrics only.

No imagery, checkpoints, model training or inference are used. The diagnostic is
 descriptive and is not a new primary endpoint or a population-level test.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "paper/final_submission_20261116/tables"
METHODS = ("tiny_affine_residual", "rrdb_affine_residual")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    output_rows = []
    inputs = {}
    for evaluation, filename, expected_count in (
        ("development", "run_metrics_development.csv", 390),
        ("frozen_check", "run_metrics_locked93.csv", 60),
    ):
        path = TABLES / filename
        rows = read_rows(filename)
        if len(rows) != expected_count:
            raise RuntimeError(f"Unexpected source row count for {filename}: {len(rows)}")
        inputs[filename] = sha(path)
        affine = {
            (r["region"], r["task"], r["sampling_seed"], r["budget"]): r
            for r in rows if r["method"] == "affine"
        }
        groups = defaultdict(list)
        for row in rows:
            if row["method"] in METHODS and row["budget"] == "32":
                groups[(row["region"], row["task"], row["method"])].append(row)
        for (region, task, method), runs in sorted(groups.items()):
            if len(runs) != 9:
                raise RuntimeError(f"Expected nine frozen runs for {evaluation}/{region}/{task}/{method}")
            counts = dict(macro_positive=0, pooled_positive=0, gradient_lower=0, jointly_favourable=0)
            for run in runs:
                key = (region, task, run["sampling_seed"], run["budget"])
                base = affine.get(key)
                if base is None:
                    raise RuntimeError(f"Missing paired affine run: {key}")
                macro = float(run["macro_psnr"]) - float(base["macro_psnr"])
                pooled = float(run["pooled_psnr"]) - float(base["pooled_psnr"])
                gradient = float(run["macro_gradient_mse"]) - float(base["macro_gradient_mse"])
                counts["macro_positive"] += int(macro > 0)
                counts["pooled_positive"] += int(pooled > 0)
                counts["gradient_lower"] += int(gradient < 0)
                counts["jointly_favourable"] += int(macro > 0 and pooled > 0 and gradient < 0)
            output_rows.append(dict(
                evaluation=evaluation, region=region, task=task, budget=32, method=method,
                runs=len(runs), **counts,
            ))
    if len(output_rows) != 12:
        raise RuntimeError(f"Unexpected diagnostic row count: {len(output_rows)}")
    csv_path = TABLES / "metric_concordance.csv"
    fieldnames = ["evaluation", "region", "task", "budget", "method", "runs",
                  "macro_positive", "pooled_positive", "gradient_lower", "jointly_favourable"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    receipt = {
        "status": "PASS",
        "diagnostic": "A jointly favourable run has macro PSNR delta > 0, pooled PSNR delta > 0 and macro gradient MSE delta < 0 against the same sampling permutation's affine model.",
        "scope": "Post hoc descriptive diagnostic over the frozen 32-building runs; not used for selection and not a population-level probability or significance test.",
        "source_inputs": inputs,
        "rows": len(output_rows),
        "runs_per_group": 9,
        "new_primary_endpoint": False,
        "new_training_or_inference": False,
        "output_sha256": sha(csv_path),
    }
    (TABLES / "metric_concordance_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
