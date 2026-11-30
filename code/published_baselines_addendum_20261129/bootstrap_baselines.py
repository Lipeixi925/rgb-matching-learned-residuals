"""Paired building-level bootstrap for the published-baseline-minus-affine contrast.

Reads stored v1 evaluation rows only; no training, inference or rescoring.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OUT = ROOT / "runs/published_baselines_20261127"
EXT_OUT = ROOT / "runs/competitiveness_extension_20261124"
DOC = ROOT / "paper/published_baselines_addendum_20261129"
RESAMPLES = 5000
SEED = 20261129
REGIONS = ("SCAU", "Beigen", "Harlem", "Steinhatchee")
TASKS = ("real", "controlled")
FAMILIES = ("edsr", "srcnn")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    results = read(OUT / "results.json")["results"]
    records = {}
    for record in results:
        cell = (record["region"], record["task"], record["sampling_seed"], record["method"])
        records.setdefault(cell, []).append(record)
    rng = np.random.default_rng(SEED)
    rows, receipt_rows = [], []
    for cell_key in sorted(records, key=lambda key: (REGIONS.index(key[0]), TASKS.index(key[1]), key[2], FAMILIES.index(key[3]))):
        region, task, seed, family = cell_key
        runs = sorted(records[cell_key], key=lambda item: item["optimisation_seed"])
        if len(runs) != 3:
            raise RuntimeError(f"Expected three runs: {cell_key}")
        extension = read(EXT_OUT / f"{region}_{task}_s{seed}_n32/evaluation.json")["results"]
        affine = next(row for row in extension if row["method"] == "affine")
        paired = {row["id"]: row["psnr"] for row in affine["rows"]}
        per_seed = []
        for run in runs:
            values = {row["id"]: row["psnr"] - paired[row["id"]] for row in run["rows"]}
            per_seed.append(values)
        ids = sorted(per_seed[0])
        for values in per_seed:
            if sorted(values) != ids:
                raise RuntimeError(f"Building identities differ: {cell_key}")
        differences = np.array([np.mean([values[bid] for values in per_seed]) for bid in ids], dtype="float64")
        samples = rng.choice(differences, size=(RESAMPLES, differences.size), replace=True).mean(axis=1)
        low, high = np.percentile(samples, [2.5, 97.5])
        rows.append(dict(region=region, task=task, sampling_seed=seed, family=family,
                         buildings=differences.size, mean=float(differences.mean()),
                         ci_low=float(low), ci_high=float(high)))
        receipt_rows.append(dict(region=region, task=task, sampling_seed=seed, family=family,
                                 buildings=differences.size, mean=float(differences.mean()),
                                 ci_low=float(low), ci_high=float(high)))
    analysis = DOC / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    with (analysis / "bootstrap_affine.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    receipt = dict(status="PASS", rows=len(rows), resamples=RESAMPLES, seed=SEED,
                   method="paired building-level percentile bootstrap; per-building differences averaged over three optimisation seeds",
                   source_results_sha256=sha(OUT / "results.json"),
                   extension_results_sha256=sha(EXT_OUT / "results.json"),
                   new_training_or_inference=False, output_sha256=sha(analysis / "bootstrap_affine.csv"))
    (analysis / "bootstrap_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
