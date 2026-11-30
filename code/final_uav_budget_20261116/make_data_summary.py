"""Describe frozen building supports without reading model outcomes."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/final_submission_20261116/tables"
SOURCES = {"SCAU": ROOT / "runs/uav_budget_pilot_20261113/dataset.json",
           "Beigen": ROOT / "runs/beigen_budget_pilot_20261113/dataset.json"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distance(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)
    return float(np.hypot(dx, dy))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, budget_rows = {}, []
    for region, source in SOURCES.items():
        data = json.loads(source.read_text(encoding="utf-8"))
        rows = data["rows"]
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "val"]
        minimum = min(distance(t["bounds"], v["bounds"]) for t in train for v in val)
        item = {"train_buildings": len(train), "development_buildings": len(val),
                "minimum_train_development_context_distance_m": minimum,
                "source_sha256": sha(source)}
        for role, selected in (("train", train), ("development", val)):
            fractions = np.asarray([r["supervised_fraction_of_geometry"] for r in selected])
            pixels = np.asarray([r["pixels"] for r in selected])
            item[role] = {"median_supervised_fraction": float(np.median(fractions)),
                          "q25_supervised_fraction": float(np.quantile(fractions, .25)),
                          "q75_supervised_fraction": float(np.quantile(fractions, .75)),
                          "median_supported_area_m2": float(np.median(pixels) * .0625),
                          "total_supported_area_m2": float(pixels.sum() * .0625)}
        if region == "Beigen":
            item["frozen_check_buildings"] = 93
            item["untouched_buffer_buildings"] = 54
        summary[region] = item
        for sampling_seed, budgets in data["budgets"].items():
            by_id = {r["id"]: r for r in rows}
            for budget in (4, 32):
                ids = budgets[str(budget)][:budget]
                pixels = sum(by_id[b]["pixels"] for b in ids)
                budget_rows.append(dict(region=region, sampling_seed=sampling_seed, budget=budget,
                                        supported_pixels=pixels, supported_area_m2=pixels * .0625,
                                        building_ids=";".join(ids)))
    payload = dict(regions=summary, budget_support=budget_rows,
                   interpretation="Supported pixels on the 0.25 m working grid; not full-roof area, flight cost or independent geographic sample size.")
    (OUT / "dataset_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = []
    for region, item in summary.items():
        flat.append(dict(region=region, train_buildings=item["train_buildings"],
                         development_buildings=item["development_buildings"],
                         frozen_check_buildings=item.get("frozen_check_buildings", 0),
                         untouched_buffer_buildings=item.get("untouched_buffer_buildings", 0),
                         minimum_train_development_context_distance_m=item["minimum_train_development_context_distance_m"],
                         train_median_supervised_fraction=item["train"]["median_supervised_fraction"],
                         development_median_supervised_fraction=item["development"]["median_supervised_fraction"],
                         train_median_supported_area_m2=item["train"]["median_supported_area_m2"],
                         development_median_supported_area_m2=item["development"]["median_supported_area_m2"]))
    write_csv(OUT / "dataset_summary.csv", flat)
    write_csv(OUT / "budget_support_areas.csv", budget_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
