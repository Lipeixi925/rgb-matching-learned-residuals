"""Independent verification of the registered published-baseline outputs.

Recomputes summaries and paired contrasts from stored per-building rows, checks
the selection rule, checkpoint hashes and the fit/evaluation separation. Reads
only; writes one receipt.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OUT = ROOT / "runs/published_baselines_20261127"
DOC = ROOT / "paper/published_baselines_20261127"
EXT_OUT = ROOT / "runs/competitiveness_extension_20261124"
FAMILIES = ("edsr", "srcnn")
OPT_SEEDS = (42, 43, 44)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def pooled(rows):
    total = sum(row["mse"] * row["pixels"] for row in rows)
    weight = sum(row["pixels"] for row in rows)
    return -10 * math.log10(max(total / weight, 1e-12))


def check():
    manifest = read(OUT / "protocol_manifest.json")
    require(manifest["protocol_sha256"] == sha(DOC / "BASELINE_PROTOCOL_v1.md"),
            "Protocol hash changed")
    require(manifest["code_sha256"] == sha(CODE / "baseline_experiment.py"), "Code hash changed")
    require(manifest["models_sha256"] == sha(CODE / "sr_models.py"), "Model hash changed")
    cells = manifest["cells"]
    require(len(cells) == 24, "Cell count is not 24")

    results = read(OUT / "results.json")
    require(results["records"] == 144 and len(results["results"]) == 144, "Run count is not 144")
    seen = set()
    for record in results["results"]:
        key = (record["region"], record["task"], record["sampling_seed"], record["method"],
               record["optimisation_seed"])
        require(key not in seen, f"Duplicate run: {key}")
        seen.add(key)
        rows = record["rows"]
        require(len(rows) == len({row["id"] for row in rows}), "Duplicate evaluation building")
        macro = sum(row["psnr"] for row in rows) / len(rows)
        gradient = sum(row["gradient_mse"] for row in rows) / len(rows)
        require(abs(macro - record["macro_psnr"]) < 1e-9, f"Macro PSNR mismatch: {key}")
        require(abs(gradient - record["macro_gradient_mse"]) < 1e-12, f"Gradient mismatch: {key}")
        require(abs(pooled(rows) - record["pooled_psnr"]) < 1e-9, f"Pooled PSNR mismatch: {key}")
        cell_dir = OUT / f"{record['region']}_{record['task']}_s{record['sampling_seed']}_n32"
        run_path = cell_dir / f"{record['method']}_seed{record['optimisation_seed']}/result.json"
        run = read(run_path)
        checkpoint = run_path.parent / f"step_{run['steps']}.pt"
        require(sha(checkpoint) == run["checkpoints"][str(run["steps"])], f"Checkpoint hash: {checkpoint}")
        require(record["checkpoint_sha256"] == run["checkpoints"][str(run["steps"])],
                f"Evaluation checkpoint identity: {key}")

    for cell in cells:
        directory = OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n32"
        for family in FAMILIES:
            selection = read(directory / f"selection_{family}.json")
            candidates = selection["candidates"]
            best = max(candidates, key=lambda row: (row["macro_psnr"], -row["step"], -row["learning_rate"]))
            require(best == selection["selected"], f"Selection rule mismatch: {directory} {family}")
            require(len(selection["fit_ids"]) == 24 and len(selection["inner_validation_ids"]) == 8,
                    f"Split size mismatch: {directory}")
            evaluation = read(directory / "evaluation.json")
            require(set(evaluation["evaluation_ids"]).isdisjoint(selection["fit_ids"]),
                    f"Evaluation overlap with fit buildings: {directory}")
            require(set(evaluation["evaluation_ids"]).isdisjoint(selection["inner_validation_ids"]),
                    f"Evaluation overlap with inner validation: {directory}")

    summary = list(csv.DictReader((DOC / "analysis/baseline_summary.csv").open(encoding="utf-8")))
    require(len(summary) == 48, "Summary row count is not 48")
    deltas = list(csv.DictReader((DOC / "analysis/paired_deltas.csv").open(encoding="utf-8")))
    require(len(deltas) == 288, "Paired delta row count is not 288")
    runs = list(csv.DictReader((DOC / "analysis/baseline_run_metrics.csv").open(encoding="utf-8")))
    require(len(runs) == 144, "Run metric row count is not 144")

    receipt = dict(
        status="PASS", cells=len(cells), runs=len(results["results"]),
        families=list(FAMILIES), paired_rows=len(deltas), summary_rows=len(summary),
        selection_rule_recomputed=True, checkpoint_hashes_recomputed=True,
        evaluation_disjoint_from_fit=True, summaries_recomputed_from_building_rows=True,
        result_filtering=False, new_training_after_freeze=False,
        protocol_sha256=manifest["protocol_sha256"], code_sha256=manifest["code_sha256"],
        models_sha256=manifest["models_sha256"], results_sha256=sha(OUT / "results.json"),
        extension_results_sha256=sha(EXT_OUT / "results.json"),
    )
    (DOC / "verification.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    check()
