"""Independent verification of the published-baseline addendum."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OUT = ROOT / "runs/published_baselines_addendum_20261129"
DOC = ROOT / "paper/published_baselines_addendum_20261129"
V1_OUT = ROOT / "runs/published_baselines_20261127"
EXT_OUT = ROOT / "runs/competitiveness_extension_20261124"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def pooled(rows):
    total = sum(row["mse"] * row["pixels"] for row in rows)
    weight = sum(row["pixels"] for row in rows)
    return -10 * math.log10(max(total / weight, 1e-12))


def check() -> None:
    manifest = read(OUT / "protocol_manifest.json")
    require(manifest["protocol_sha256"] == sha(DOC / "ADDENDUM_PROTOCOL_v2.md"), "Protocol hash changed")
    require(manifest["code_sha256"] == sha(CODE / "addendum_experiment.py"), "Code hash changed")
    require(manifest["models_sha256"] == sha(CODE / "addendum_models.py"), "Model hash changed")
    require(manifest["v1_results_sha256"] == sha(V1_OUT / "results.json"), "v1 results changed")

    results = read(OUT / "results.json")["results"]
    require(len(results) == 30, "Addendum record count is not 30")
    long_records = [row for row in results if row["kind"] == "long"]
    rcan_records = [row for row in results if row["kind"] == "rcan"]
    require(len(long_records) == 6 and len(rcan_records) == 24, "Long/RCAN record split is wrong")
    seen = set()
    for record in results:
        key = (record["kind"], record["region"], record["task"], record["sampling_seed"],
               record["optimisation_seed"])
        require(key not in seen, f"Duplicate record: {key}")
        seen.add(key)
        rows = record["rows"]
        require(abs(sum(row["psnr"] for row in rows) / len(rows) - record["macro_psnr"]) < 1e-9,
                f"Macro mismatch: {key}")
        require(abs(pooled(rows) - record["pooled_psnr"]) < 1e-9, f"Pooled mismatch: {key}")
        cell_dir = OUT / f"{record['region']}_{record['task']}_s{record['sampling_seed']}_n32"
        name = "edsr_long_seed" if record["kind"] == "long" else "rcan_seed"
        run_path = cell_dir / f"{name}{record['optimisation_seed']}/result.json"
        run = read(run_path)
        checkpoint = run_path.parent / f"step_{run['steps']}.pt"
        require(sha(checkpoint) == run["checkpoints"][str(run["steps"])], f"Checkpoint hash: {checkpoint}")
        require(record["checkpoint_sha256"] == run["checkpoints"][str(run["steps"])],
                f"Checkpoint identity: {key}")
        fit = set(read(run_path.parent.parent / ("selection_edsr_long.json" if record["kind"] == "long"
                                                  else "selection_rcan.json"))["fit_ids"])
        require(fit.isdisjoint(record["evaluation_ids"]), f"Evaluation overlaps fit: {key}")

    for cell in (row for row in read(OUT / "protocol_manifest.json")["long_cells"]):
        directory = OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n32"
        selection = read(directory / "selection_edsr_long.json")
        best = max(selection["candidates"], key=lambda row: (row["macro_psnr"], -row["step"]))
        chosen = selection["selected"]
        require(best["step"] == chosen["step"]
                and abs(best["macro_psnr"] - chosen["macro_psnr"]) < 1e-12,
                f"Long selection rule: {directory}")
    for cell in read(OUT / "protocol_manifest.json")["rcan_cells"]:
        directory = OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n32"
        selection = read(directory / "selection_rcan.json")
        best = max(selection["candidates"], key=lambda row: (row["macro_psnr"], -row["step"], -row["learning_rate"]))
        require(best == selection["selected"], f"RCAN selection rule: {directory}")

    bootstrap = read(DOC / "analysis/bootstrap_receipt.json")
    require(bootstrap["status"] == "PASS" and bootstrap["rows"] == 48, "Bootstrap receipt is not PASS with 48 rows")
    require(bootstrap["output_sha256"] == sha(DOC / "analysis/bootstrap_affine.csv"), "Bootstrap output changed")
    require(not bootstrap["new_training_or_inference"], "Bootstrap used training or inference")
    rows = list(csv.DictReader((DOC / "analysis/bootstrap_affine.csv").open(encoding="utf-8")))
    require(len(rows) == 48, "Bootstrap CSV row count differs")
    for row in rows:
        require(float(row["ci_low"]) <= float(row["mean"]) <= float(row["ci_high"]),
                f"Bootstrap interval does not contain mean: {row}")

    receipt = dict(status="PASS", records=len(results), long_records=len(long_records),
                   rcan_records=len(rcan_records), bootstrap_rows=len(rows),
                   selection_rule_recomputed=True, checkpoint_hashes_recomputed=True,
                   evaluation_disjoint_from_fit=True, result_filtering=False,
                   protocol_sha256=manifest["protocol_sha256"], code_sha256=manifest["code_sha256"],
                   models_sha256=manifest["models_sha256"], results_sha256=sha(OUT / "results.json"),
                   bootstrap_sha256=sha(DOC / "analysis/bootstrap_affine.csv"))
    (DOC / "verification.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    check()
