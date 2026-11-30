"""Build Table 10 and Supplementary Tables S11-S12 from verified baseline outputs.

Reads only stored result and summary tables; does not retrain, rescore or filter.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OUT = ROOT / "runs/published_baselines_20261127"
DOC = ROOT / "paper/published_baselines_20261127"
ANALYSIS = DOC / "analysis"
REGIONS = ("SCAU", "Beigen", "Harlem", "Steinhatchee")
TASKS = ("real", "controlled")
FAMILIES = ("edsr", "srcnn")
LABEL = {"real": "Observed satellite", "controlled": "Controlled"}
NAME = {"edsr": "EDSR", "srcnn": "SRCNN"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value: float, digits: int = 4) -> str:
    text = f"{value:+.{digits}f}"
    return text.replace("-", "−")


def interval(mean: float, low: float, high: float, digits: int = 4) -> str:
    return f"{number(mean, digits)} ({number(low, digits)} to {number(high, digits)})"


def main() -> None:
    verification = read(DOC / "verification.json")
    if verification["status"] != "PASS":
        raise RuntimeError("Baseline table gate: verification is not PASS")
    if verification["results_sha256"] != sha(OUT / "results.json"):
        raise RuntimeError("Baseline results changed after verification")

    runs = list(csv.DictReader((ANALYSIS / "baseline_run_metrics.csv").open(encoding="utf-8")))
    deltas = list(csv.DictReader((ANALYSIS / "paired_deltas.csv").open(encoding="utf-8")))
    selections = []
    for region in REGIONS:
        for task in TASKS:
            for seed in (20261113, 20261114, 20261115):
                for family in FAMILIES:
                    path = OUT / f"{region}_{task}_s{seed}_n32" / f"selection_{family}.json"
                    selections.append(read(path))

    delta_index = defaultdict(list)
    for row in deltas:
        delta_index[(row["region"], row["task"], row["family"], row["contrast"])].append(row)
    run_index = defaultdict(list)
    for row in runs:
        run_index[(row["region"], row["task"], row["family"])].append(row)

    aggregate = {}
    for region in REGIONS:
        for task in TASKS:
            for family in FAMILIES:
                for contrast in ("affine", "cmcnn"):
                    block = delta_index[(region, task, family, contrast)]
                    macro = [float(row["delta_macro_psnr"]) for row in block]
                    pooled = [float(row["delta_pooled_psnr"]) for row in block]
                    gradient = [float(row["delta_macro_gradient_mse"]) for row in block]
                    aggregate[f"{region}|{task}|{family}|{contrast}"] = dict(
                        macro_mean=sum(macro) / len(macro), macro_min=min(macro), macro_max=max(macro),
                        pooled_mean=sum(pooled) / len(pooled), gradient_mean=sum(gradient) / len(gradient),
                        joint=sum(1 for m, p, g in zip(macro, pooled, gradient) if m > 0 and p > 0 and g < 0),
                        positive_macro=sum(1 for m in macro if m > 0), runs=len(block))

    main_rows = []
    for region in REGIONS:
        for task in TASKS:
            cells = [aggregate[f"{region}|{task}|{family}|{contrast}"]
                     for family in FAMILIES for contrast in ("affine", "cmcnn")]
            main_rows.append([
                region, LABEL[task],
                number(cells[0]["macro_mean"]), number(cells[2]["macro_mean"]),
                number(cells[1]["macro_mean"]), number(cells[3]["macro_mean"]),
            ])

    supplement_rows = []
    for region in REGIONS:
        for task in TASKS:
            for seed in (20261113, 20261114, 20261115):
                block = [row for row in runs if row["region"] == region and row["task"] == task
                         and row["sampling_seed"] == str(seed)]
                values = []
                for family in FAMILIES:
                    family_rows = [row for row in block if row["family"] == family]
                    if len(family_rows) != 3:
                        raise RuntimeError(f"Expected three baseline runs: {region} {task} {seed} {family}")
                    delta = delta_index[(region, task, family, "affine")]
                    seed_delta = [row for row in delta if row["sampling_seed"] == str(seed)]
                    joint = sum(1 for row in seed_delta
                                if float(row["delta_macro_psnr"]) > 0 and float(row["delta_pooled_psnr"]) > 0
                                and float(row["delta_macro_gradient_mse"]) < 0)
                    psnr = sum(float(row["macro_psnr"]) for row in family_rows) / 3
                    delta_mean = sum(float(row["delta_macro_psnr"]) for row in seed_delta) / 3
                    values.append(f"{psnr:.4f}")
                    values.append(f"{number(delta_mean)} ({joint}/3)")
                supplement_rows.append([region, LABEL[task], str(seed), *values])

    selection_rows = []
    for selection in sorted(selections, key=lambda item: (REGIONS.index(item["region"]), TASKS.index(item["task"]),
                                                          item["sampling_seed"], FAMILIES.index(item["family"]))):
        chosen = selection["selected"]
        selection_rows.append([selection["region"], LABEL[selection["task"]],
                               str(selection["sampling_seed"]), NAME[selection["family"]],
                               f"{chosen['learning_rate']:g}", str(chosen["step"]),
                               f"{chosen['macro_psnr']:.4f}"])

    tables = {
        "baseline_main": {
            "caption": ("Table 10. Published super-resolution baselines under the same "
                        "32-building supervision budget: paired changes from the RGB affine "
                        "baseline and from CM-CNN."),
            "columns": ["Region", "Input", NAME["edsr"] + " − affine",
                        NAME["srcnn"] + " − affine", NAME["edsr"] + " − CM-CNN",
                        NAME["srcnn"] + " − CM-CNN"],
            "rows": main_rows,
            "footer": ("EDSR is the EDSR-baseline (64 features, 16 residual blocks, ×2 "
                       "pixel shuffle; 1,227,340 parameters, 5.02 × 10⁹ convolution MACs). "
                       "SRCNN uses 9-5-5 kernels (69,251 parameters, 1.13 × 10⁹ MACs). Both "
                       "are used as published, without the affine base, and receive up to "
                       "4,000 updates, twice the residual models' maximum. The comparison is "
                       "matched in supervision, not in compute. Values are means over nine "
                       "sampling–optimisation runs; per-seed values and observed ranges are in "
                       "Table S11 and the accompanying CSV files. Only macro PSNR is tabulated "
                       "here; lower gradient MSE is better."),
        },
        "baseline_supplement": {
            "caption": ("Table S11. Per-cell absolute accuracy and joint-favourable counts "
                        "for the published baselines."),
            "columns": ["Region", "Input", "Sampling", "EDSR macro PSNR (dB)",
                        "EDSR vs affine: Δ macro PSNR (joint)", "SRCNN macro PSNR (dB)",
                        "SRCNN vs affine: Δ macro PSNR (joint)"],
            "rows": supplement_rows,
            "footer": ("Each value aggregates the three optimisation seeds of one cell; "
                       "joint counts are over those three runs and require Δ macro PSNR > 0, "
                       "Δ pooled PSNR > 0 and Δ gradient MSE < 0 against the same-cell affine "
                       "model. Full per-run values and ranges are in the accompanying CSV files."),
        },
        "baseline_selection": {
            "caption": ("Table S12. Selected learning rate, update count and inner-validation "
                        "macro PSNR for each baseline cell."),
            "columns": ["Region", "Input", "Sampling", "Baseline", "Learning rate", "Updates",
                        "Inner-validation macro PSNR (dB)"],
            "rows": selection_rows,
            "footer": ("Selection uses optimisation seed 42 and the eight inner-validation "
                       "buildings; ties choose fewer updates and then the lower learning rate. "
                       "Evaluation buildings never enter selection."),
        },
    }
    (DOC / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8")
    (DOC / "aggregates.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")
    receipt = dict(
        status="PASS", main_rows=len(main_rows), supplement_rows=len(supplement_rows),
        selection_rows=len(selection_rows), source_results_sha256=sha(OUT / "results.json"),
        verification_sha256=sha(DOC / "verification.json"),
        tables_sha256=sha(DOC / "tables.json"), aggregates_sha256=sha(DOC / "aggregates.json"),
        scientific_values_recalculated=False)
    (DOC / "table_build_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
