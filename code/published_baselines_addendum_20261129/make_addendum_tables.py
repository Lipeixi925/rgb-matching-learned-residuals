"""Build Supplementary Tables S13-S15 from the verified addendum outputs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OUT = ROOT / "runs/published_baselines_addendum_20261129"
DOC = ROOT / "paper/published_baselines_addendum_20261129"
REGIONS = ("SCAU", "Beigen", "Harlem", "Steinhatchee")
TASKS = ("real", "controlled")
LABEL = {"real": "Observed satellite", "controlled": "Controlled"}
NAME = {"edsr": "EDSR", "srcnn": "SRCNN"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def interval(mean: float, low: float, high: float, digits: int = 3) -> str:
    return f"{number(mean, digits)} ({number(low, digits)} to {number(high, digits)})"


def main() -> None:
    verification = json.loads((DOC / "verification.json").read_text(encoding="utf-8"))
    if verification["status"] != "PASS":
        raise RuntimeError("Addendum table gate: verification is not PASS")
    if verification["results_sha256"] != sha(OUT / "results.json"):
        raise RuntimeError("Addendum results changed after verification")
    bootstrap = list(csv.DictReader((DOC / "analysis/bootstrap_affine.csv").open(encoding="utf-8")))
    deltas = list(csv.DictReader((DOC / "analysis/addendum_paired_deltas.csv").open(encoding="utf-8")))
    rcan_runs = list(csv.DictReader((DOC / "analysis/rcan_run_metrics.csv").open(encoding="utf-8")))

    prior = {"Observed satellite": "Observed satellite", "real": "Observed satellite",
             "Controlled": "Controlled", "controlled": "Controlled"}

    bootstrap_rows = []
    for row in bootstrap:
        bootstrap_rows.append([row["region"], LABEL[row["task"]], row["sampling_seed"],
                               NAME[row["family"]], number(float(row["mean"])),
                               f"{number(float(row['ci_low']))} to {number(float(row['ci_high']))}"])

    long_rows = []
    index = {(row["region"], row["task"], row["optimisation_seed"], row["contrast"]): row for row in deltas
             if row["kind"] == "long"}
    for region in ("SCAU", "Beigen"):
        for seed in ("42", "43", "44"):
            run = next(item for item in csv.DictReader((DOC / "analysis/long_schedule_metrics.csv").open(encoding="utf-8"))
                       if item["region"] == region and item["optimisation_seed"] == seed)
            long_rows.append([region, "Observed satellite", seed, f"{float(run['macro_psnr']):.4f}",
                              number(float(index[(region, "real", seed, "affine")]["delta_macro_psnr"])),
                              number(float(index[(region, "real", seed, "cmcnn")]["delta_macro_psnr"]))])

    rcan_rows = []
    for region in REGIONS:
        for task in TASKS:
            members = [row for row in deltas if row["kind"] == "rcan" and row["region"] == region
                       and row["task"] == task]
            affine = [float(row["delta_macro_psnr"]) for row in members if row["contrast"] == "affine"]
            cmcnn = [float(row["delta_macro_psnr"]) for row in members if row["contrast"] == "cmcnn"]
            runs = [float(row["macro_psnr"]) for row in rcan_runs if row["region"] == region and row["task"] == task]
            rcan_rows.append([region, LABEL[task], f"{sum(runs) / len(runs):.4f}",
                              interval(sum(affine) / 3, min(affine), max(affine)),
                              interval(sum(cmcnn) / 3, min(cmcnn), max(cmcnn))])

    tables = {
        "baseline_bootstrap": {
            "caption": ("Table S13. Paired building-level bootstrap intervals for the "
                        "published-baseline-minus-affine contrast."),
            "columns": ["Region", "Input", "Sampling", "Baseline", "Δ macro PSNR (dB)",
                        "95% bootstrap interval"],
            "rows": bootstrap_rows,
            "footer": ("Per-building differences were averaged over the three optimisation "
                       "seeds of each sampling permutation and resampled over evaluation "
                       "buildings 5,000 times (seed 20261129). Intervals are percentile "
                       "2.5th-97.5th ranges conditional on the fitted runs; they are not "
                       "population intervals. No training or inference was performed for "
                       "this table."),
        },
        "baseline_long_schedule": {
            "caption": ("Table S14. Long-schedule EDSR control at the two development cells "
                        "(20,000 updates available, sampling 20261113)."),
            "columns": ["Region", "Input", "Optimisation seed", "Macro PSNR (dB)",
                        "Δ vs affine (dB)", "Δ vs CM-CNN (dB)"],
            "rows": long_rows,
            "footer": ("Inner validation selected the 1,000-update checkpoint in both cells. "
                       "The control tests whether the 4,000-update cap of the main baseline "
                       "grid drives the negative result; it does not replace the 24-cell grid."),
        },
        "baseline_rcan": {
            "caption": ("Table S15. RCAN-style modern baseline at sampling 20261113: paired "
                        "changes from affine and from CM-CNN."),
            "columns": ["Region", "Input", "RCAN macro PSNR (dB)", "RCAN − affine (dB)",
                        "RCAN − CM-CNN (dB)"],
            "rows": rcan_rows,
            "footer": ("RCAN uses 10 residual groups of five blocks, 64 features and channel "
                       "attention (4,136,724 parameters, 16,795,853,824 convolution MACs); "
                       "this is a reduced-depth variant of the published 20-block groups. "
                       "Values are means over three seeds; parentheses give the observed "
                       "range. Only the 20261113 sampling permutation was run for this "
                       "baseline."),
        },
    }
    (DOC / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8")
    receipt = dict(status="PASS", bootstrap_rows=len(bootstrap_rows), long_rows=len(long_rows),
                   rcan_rows=len(rcan_rows), source_results_sha256=sha(OUT / "results.json"),
                   verification_sha256=sha(DOC / "verification.json"),
                   tables_sha256=sha(DOC / "tables.json"),
                   scientific_values_recalculated=False)
    (DOC / "table_build_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
