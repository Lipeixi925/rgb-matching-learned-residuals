"""Complete-case summaries for the registered extension; no result-based filtering."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
RUNS = ROOT / "runs/competitiveness_extension_20261124"
DOC = ROOT / "paper/competitiveness_extension_20261124"
OUT = DOC / "analysis"
REGIONS = ("SCAU", "Beigen", "Harlem", "Steinhatchee")
TASKS = ("real", "controlled")
METHODS = ("bicubic", "affine", "cmcnn", "cmrrdb", "fsgr")
NEURAL = ("cmcnn", "cmrrdb", "fsgr")
RADIOMETRIC = ("macro_psnr", "pooled_psnr", "macro_gradient_mse")
GEOMETRY = ("edge_chamfer_px", "boundary_edge_chamfer_px", "corner_chamfer_px",
            "target_edge_orientation_mae_deg")


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if fields is None:
        fields = list(rows[0]) if rows else []
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def cell_key(row: dict) -> tuple:
    return row["region"], row["task"], int(row["sampling_seed"]), int(row["budget"])


def run_key(row: dict) -> tuple:
    seed = row.get("optimisation_seed")
    return (*cell_key(row), row["method"], None if seed in (None, "") else int(seed))


def group_summary(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    output = []
    for key, members in sorted(groups.items(), key=lambda item: str(item[0])):
        row = dict(zip(fields, key))
        row["runs"] = len(members)
        for metric in RADIOMETRIC:
            values = np.array([float(member[metric]) for member in members], dtype="float64")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())
        output.append(row)
    return output


def paired_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["region"], row["task"], row["contrast"])].append(row)
    output = []
    for (region, task, contrast), members in sorted(groups.items()):
        row = dict(region=region, task=task, contrast=contrast, runs=len(members))
        for metric in RADIOMETRIC:
            values = np.array([float(member[f"delta_{metric}"]) for member in members], dtype="float64")
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_min"] = float(values.min())
            row[f"delta_{metric}_max"] = float(values.max())
        row["macro_positive"] = sum(float(member["delta_macro_psnr"]) > 0 for member in members)
        row["pooled_positive"] = sum(float(member["delta_pooled_psnr"]) > 0 for member in members)
        row["gradient_lower"] = sum(float(member["delta_macro_gradient_mse"]) < 0 for member in members)
        row["jointly_favourable"] = sum(float(member["delta_macro_psnr"]) > 0
                                        and float(member["delta_pooled_psnr"]) > 0
                                        and float(member["delta_macro_gradient_mse"]) < 0
                                        for member in members)
        output.append(row)
    return output


def geometry_pairs(radiometric_pairs: list[dict], geometry_building_rows: list[dict]) -> list[dict]:
    """Join per-building IDs before averaging; never subtract different support sets."""
    lookup = defaultdict(dict)
    for building_row in geometry_building_rows:
        identity = run_key(building_row)
        if building_row["id"] in lookup[identity]:
            raise RuntimeError(f"Duplicate geometry building row: {identity} {building_row['id']}")
        lookup[identity][building_row["id"]] = building_row
    output = []
    for pair in radiometric_pairs:
        left = lookup[run_key(pair["left_identity"])]
        right = lookup[run_key(pair["right_identity"])]
        if set(left) != set(right) or not left:
            raise RuntimeError(f"Geometry building identities differ: {pair['contrast']}")
        row = {key: pair[key] for key in ("region", "task", "sampling_seed", "budget", "evaluation",
                                          "contrast", "optimisation_seed")}
        for metric in GEOMETRY:
            shared = [bid for bid in sorted(left)
                      if left[bid].get(metric) not in (None, "") and right[bid].get(metric) not in (None, "")]
            if shared:
                first_values = np.array([float(left[bid][metric]) for bid in shared], dtype="float64")
                second_values = np.array([float(right[bid][metric]) for bid in shared], dtype="float64")
                differences = first_values - second_values
                row[f"left_{metric}"] = float(first_values.mean())
                row[f"right_{metric}"] = float(second_values.mean())
                row[f"delta_{metric}"] = float(differences.mean())
            else:
                row[f"left_{metric}"] = None
                row[f"right_{metric}"] = None
                row[f"delta_{metric}"] = None
            row[f"{metric}_paired_buildings"] = len(shared)
        output.append(row)
    return output


def main() -> None:
    result_path = RUNS / "results.json"
    results_payload = read_json(result_path)
    results = results_payload["results"]
    if len(results) != 264 or results_payload["cells"] != 24:
        raise RuntimeError("Incomplete registered radiometric results")
    geometry_run_path = DOC / "geometry/geometry_run_metrics.csv"
    geometry_building_path = DOC / "geometry/geometry_building_metrics.csv"
    geometry_receipt_path = DOC / "geometry/geometry_receipt.json"
    registration_paths = [DOC / f"registration/{region}_registration.json" for region in REGIONS]
    required = [geometry_run_path, geometry_building_path, geometry_receipt_path,
                DOC / "registration/registration_receipt.json", *registration_paths]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Complete report requires geometry and all registration diagnostics: {missing}")
    with geometry_run_path.open(encoding="utf-8-sig", newline="") as handle:
        geometry_run_rows = list(csv.DictReader(handle))
    with geometry_building_path.open(encoding="utf-8-sig", newline="") as handle:
        geometry_building_rows = list(csv.DictReader(handle))
    if len(geometry_run_rows) != 264 or not geometry_building_rows:
        raise RuntimeError("Incomplete geometry outputs")
    geometry_receipt = read_json(geometry_receipt_path)
    if geometry_receipt["status"] != "PASS" or geometry_receipt["building_rows"] != len(geometry_building_rows):
        raise RuntimeError("Geometry receipt is not complete")
    registration_payloads = {region: read_json(DOC / f"registration/{region}_registration.json") for region in REGIONS}
    run_fields = ["region", "task", "sampling_seed", "budget", "evaluation", "method", "optimisation_seed",
                  "learning_rate", "steps", "checkpoint_sha256", "gate_low", "gate_high", "macro_psnr",
                  "pooled_psnr", "macro_gradient_mse"]
    write_csv(OUT / "extension_run_metrics.csv", results, run_fields)
    method_summary = group_summary(results, ("region", "task", "method"))
    if len(method_summary) != 40:
        raise RuntimeError("Expected 40 region/input/method summaries")
    write_csv(OUT / "region_method_summary.csv", method_summary)
    by_cell = defaultdict(list)
    for result in results:
        by_cell[cell_key(result)].append(result)
    if len(by_cell) != 24:
        raise RuntimeError("Expected 24 cells")
    pairs = []
    for key, members in sorted(by_cell.items(), key=lambda item: str(item[0])):
        affine = next(member for member in members if member["method"] == "affine")
        for result in members:
            if result["method"] not in NEURAL:
                continue
            references = [("affine", affine)]
            if result["method"] == "fsgr":
                references.append(("cmcnn", next(member for member in members if member["method"] == "cmcnn"
                                                 and member["optimisation_seed"] == result["optimisation_seed"])))
            if result["method"] == "cmrrdb":
                references.append(("cmcnn", next(member for member in members if member["method"] == "cmcnn"
                                                 and member["optimisation_seed"] == result["optimisation_seed"])))
            for reference_name, reference in references:
                if result["method"] == "cmrrdb" and reference_name == "affine":
                    pass
                # Keep the five registered contrasts, without duplicate affine rows.
                if reference_name == "affine" and result["method"] not in NEURAL:
                    continue
                row = {field: result.get(field) for field in ("region", "task", "sampling_seed", "budget",
                                                              "evaluation", "optimisation_seed")}
                row["contrast"] = f"{result['method']}-{reference_name}"
                row["left_identity"] = {field: result.get(field) for field in
                                        ("region", "task", "sampling_seed", "budget", "method", "optimisation_seed")}
                row["right_identity"] = {field: reference.get(field) for field in
                                         ("region", "task", "sampling_seed", "budget", "method", "optimisation_seed")}
                for metric in RADIOMETRIC:
                    row[f"delta_{metric}"] = float(result[metric]) - float(reference[metric])
                pairs.append(row)
    # The loop creates exactly FSGR-affine, CM-CNN-affine, CM-RRDB-affine,
    # FSGR-CM-CNN, and CM-RRDB-CM-CNN for every neural run.
    if len(pairs) != 360:
        raise RuntimeError(f"Expected 360 paired contrasts, found {len(pairs)}")
    pair_fields = ["region", "task", "sampling_seed", "budget", "evaluation", "contrast", "optimisation_seed",
                   *[f"delta_{metric}" for metric in RADIOMETRIC]]
    write_csv(OUT / "paired_radiometric_deltas.csv", pairs, pair_fields)
    radiometric_summary = paired_summary(pairs)
    if len(radiometric_summary) != 40:
        raise RuntimeError("Expected 40 paired radiometric summaries")
    write_csv(OUT / "paired_radiometric_summary.csv", radiometric_summary)

    selections = []
    for cell_key_value in sorted(by_cell, key=str):
        region, task, sampling_seed, budget = cell_key_value
        directory = RUNS / f"{region}_{task}_s{sampling_seed}_n{budget}"
        cnn = read_json(directory / "selection_cmcnn.json")
        rrdb = read_json(directory / "selection_cmrrdb.json")
        fsgr = read_json(directory / "selection_fsgr.json")
        selections.append(dict(region=region, task=task, sampling_seed=sampling_seed, budget=budget,
                               cmcnn_learning_rate=cnn["selected"]["learning_rate"],
                               cmcnn_step=cnn["selected"]["step"],
                               cmrrdb_learning_rate=rrdb["selected"]["learning_rate"],
                               cmrrdb_step=rrdb["selected"]["step"],
                               fsgr_gate_low=fsgr["selected"]["gate_low"],
                               fsgr_gate_high=fsgr["selected"]["gate_high"]))
    write_csv(OUT / "selection_summary.csv", selections)

    geometric_pairs = geometry_pairs(pairs, geometry_building_rows)
    if len(geometric_pairs) != 360:
        raise RuntimeError(f"Expected 360 paired geometry contrasts, found {len(geometric_pairs)}")
    geometry_fields = ["region", "task", "sampling_seed", "budget", "evaluation", "contrast", "optimisation_seed"]
    for metric in GEOMETRY:
        geometry_fields.extend((f"left_{metric}", f"right_{metric}", f"delta_{metric}", f"{metric}_paired_buildings"))
    write_csv(OUT / "paired_geometry_deltas.csv", geometric_pairs, geometry_fields)

    compute = read_json(DOC / "model_and_environment_check.json")["model_check"]
    write_json(OUT / "compute_comparison.json", compute)
    primary = [row for row in radiometric_summary if row["contrast"] == "fsgr-affine"]
    lines = [
        "# Competitiveness Extension — Complete Results", "",
        "This report is generated from all 24 registered cells. SCAU/Beigen are method-development evaluations; Harlem/Steinhatchee are retrospective external-region protocol extensions. No prospective or blind claim is made.", "",
        "## Compute-matched models", "",
        f"CM-CNN: {compute['cmcnn']['parameters']:,} parameters, {compute['cmcnn']['convolution_macs']:,} convolution MACs.  ",
        f"CM-RRDB: {compute['cmrrdb']['parameters']:,} parameters, {compute['cmrrdb']['convolution_macs']:,} convolution MACs.  ",
        f"CNN/RRDB MAC ratio: {compute['fsgr']['cnn_to_rrdb_mac_ratio']:.4f}. FSGR adds {compute['fsgr']['fixed_low_pass_macs']:,} fixed filtering MACs and no trainable parameters.", "",
        "## Primary contrast: FSGR minus same-cell affine", "",
        "| Region | Input | Runs | Δ macro PSNR mean | Range | Δ pooled PSNR mean | Δ gradient MSE mean | Jointly favourable |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary:
        lines.append(f"| {row['region']} | {row['task']} | {row['runs']} | {row['delta_macro_psnr_mean']:.4f} | "
                     f"{row['delta_macro_psnr_min']:.4f} to {row['delta_macro_psnr_max']:.4f} | "
                     f"{row['delta_pooled_psnr_mean']:.4f} | {row['delta_macro_gradient_mse_mean']:.6g} | "
                     f"{row['jointly_favourable']}/{row['runs']} |")
    lines.extend(["", "All other registered contrasts are in `paired_radiometric_summary.csv`; no cells or seeds are omitted.", "",
                  "## FSGR gate selections", ""])
    gate_counts = Counter((row["fsgr_gate_low"], row["fsgr_gate_high"]) for row in selections)
    for gates, count in sorted(gate_counts.items()):
        lines.append(f"- low={gates[0]}, high={gates[1]}: {count} cells")
    lines.extend(["", "## Registration diagnostic", "",
                  "Image-derived tie-point residuals are not surveyed ground-control or absolute accuracy measurements.", "",
                  "| Region | Train/test matches | Uncorrected median (px) | Fitted median (px) | Status |",
                  "|---|---:|---:|---:|---|"])
    for region in REGIONS:
        registration = registration_payloads[region]
        before = registration.get("test_uncorrected_residual_px_percentiles")
        after = registration.get("test_fitted_residual_px_percentiles")
        before_text = f"{before[2]:.4f}" if before else "NA"
        after_text = f"{after[2]:.4f}" if after else "NA"
        lines.append(f"| {region} | {registration['training_matches']}/{registration['testing_matches']} | "
                     f"{before_text} | {after_text} | {registration['status']} |")
    lines.extend(["", "## Structural outputs", "",
                  f"Geometry paired rows: {len(geometric_pairs)}. Every delta joins per-building IDs before averaging over shared valid cases; empty cases remain null and per-metric paired-building counts are retained.", "",
                  "Negative and null results remain in the machine-readable outputs. This completeness report does not claim author approval, external validation independence, or publication readiness."])
    report_path = OUT / "EXTENSION_RESULTS.md"
    if report_path.exists():
        raise FileExistsError(report_path)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs = {path.name: sha(path) for path in sorted(OUT.iterdir()) if path.is_file() and path.name != "analysis_receipt.json"}
    write_json(OUT / "analysis_receipt.json", dict(
        status="PASS", cells=24, method_run_records=len(results), paired_radiometric_rows=len(pairs),
        paired_radiometric_summary_rows=len(radiometric_summary), selection_rows=len(selections),
        paired_geometry_rows=len(geometric_pairs), all_registered_cells_retained=True,
        geometry_complete=True, registration_regions=len(registration_payloads),
        results_sha256=sha(result_path), protocol_sha256=read_json(RUNS / "protocol_manifest.json")["protocol_sha256"],
        code_sha256=sha(__file__), outputs=outputs,
    ))
    print("ANALYSIS COMPLETE", len(results), len(pairs), len(geometric_pairs), flush=True)


if __name__ == "__main__":
    main()
