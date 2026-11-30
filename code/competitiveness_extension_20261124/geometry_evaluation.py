"""Post-evaluation image-derived roof edge/corner agreement.

These metrics describe agreement with the UAV image, not surveyed geometric
accuracy. They never participate in model, checkpoint, or gate selection.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
for trusted in (str(CODE), str(ROOT / "paper/research_reset_20261113"),
                str(ROOT / "code/final_uav_budget_20261116")):
    if trusted not in sys.path:
        sys.path.insert(0, trusted)

import extension_experiment as experiment  # noqa: E402
import run_building_pilot as scau  # noqa: E402
from models import fsgr_prediction, make_model  # noqa: E402

OUT = experiment.OUT
DOC = experiment.DOC
METRICS = ("edge_chamfer_px", "boundary_edge_chamfer_px", "corner_chamfer_px",
           "target_edge_orientation_mae_deg")


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object, *, replace: bool = False) -> None:
    if path.exists() and not replace:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def luminance(image: np.ndarray) -> np.ndarray:
    rgb = np.clip(image.transpose(1, 2, 0), 0, 1)
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    return np.rint(gray * 255).astype("uint8")


def symmetric_distance(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) == 0 or len(second) == 0:
        return None
    forward = cKDTree(second).query(first, k=1)[0]
    backward = cKDTree(first).query(second, k=1)[0]
    return float((forward.sum() + backward.sum()) / (len(forward) + len(backward)))


def geometry_one(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    pred_u8 = luminance(prediction)
    target_u8 = luminance(target)
    mask = mask.astype(bool)
    pred_edges = cv2.Canny(pred_u8, 50, 150) > 0
    target_edges = cv2.Canny(target_u8, 50, 150) > 0
    pred_coordinates = np.column_stack(np.nonzero(pred_edges & mask)).astype("float64")
    target_coordinates = np.column_stack(np.nonzero(target_edges & mask)).astype("float64")
    band = mask & ~binary_erosion(mask, iterations=3)
    pred_band = np.column_stack(np.nonzero(pred_edges & band)).astype("float64")
    target_band = np.column_stack(np.nonzero(target_edges & band)).astype("float64")
    mask_u8 = (mask.astype("uint8") * 255)
    pred_corners_raw = cv2.goodFeaturesToTrack(pred_u8, maxCorners=100, qualityLevel=0.01,
                                               minDistance=3, mask=mask_u8, blockSize=3,
                                               useHarrisDetector=False)
    target_corners_raw = cv2.goodFeaturesToTrack(target_u8, maxCorners=100, qualityLevel=0.01,
                                                 minDistance=3, mask=mask_u8, blockSize=3,
                                                 useHarrisDetector=False)
    # Convert OpenCV x/y to row/column for consistent Euclidean distances.
    pred_corners = (pred_corners_raw[:, 0, ::-1].astype("float64")
                    if pred_corners_raw is not None else np.empty((0, 2), dtype="float64"))
    target_corners = (target_corners_raw[:, 0, ::-1].astype("float64")
                      if target_corners_raw is not None else np.empty((0, 2), dtype="float64"))
    pred_float = pred_u8.astype("float32") / 255
    target_float = target_u8.astype("float32") / 255
    pred_gx = cv2.Sobel(pred_float, cv2.CV_32F, 1, 0, ksize=3)
    pred_gy = cv2.Sobel(pred_float, cv2.CV_32F, 0, 1, ksize=3)
    target_gx = cv2.Sobel(target_float, cv2.CV_32F, 1, 0, ksize=3)
    target_gy = cv2.Sobel(target_float, cv2.CV_32F, 0, 1, ksize=3)
    pred_norm = np.hypot(pred_gx, pred_gy)
    target_norm = np.hypot(target_gx, target_gy)
    orientation_valid = target_edges & mask & (pred_norm > 1e-8) & (target_norm > 1e-8)
    if orientation_valid.any():
        cosine = np.abs((pred_gx[orientation_valid] * target_gx[orientation_valid]
                         + pred_gy[orientation_valid] * target_gy[orientation_valid])
                        / (pred_norm[orientation_valid] * target_norm[orientation_valid]))
        orientation = float(np.degrees(np.arccos(np.clip(cosine, 0, 1))).mean())
        orientation_count = int(orientation_valid.sum())
    else:
        orientation = None
        orientation_count = 0
    return dict(
        edge_chamfer_px=symmetric_distance(target_coordinates, pred_coordinates),
        boundary_edge_chamfer_px=symmetric_distance(target_band, pred_band),
        corner_chamfer_px=symmetric_distance(target_corners, pred_corners),
        target_edge_orientation_mae_deg=orientation,
        target_edge_count=int(len(target_coordinates)), prediction_edge_count=int(len(pred_coordinates)),
        target_boundary_edge_count=int(len(target_band)), prediction_boundary_edge_count=int(len(pred_band)),
        target_corner_count=int(len(target_corners)), prediction_corner_count=int(len(pred_corners)),
        orientation_valid_count=orientation_count,
        supported_pixels=int(mask.sum()),
    )


def predictions_for_result(result: dict, cell: dict, arrays: dict, ids: list[str]) -> list[np.ndarray]:
    directory = experiment.cell_dir(cell)
    method = result["method"]
    if method == "bicubic":
        return [arrays[bid]["x"] for bid in ids]
    coefficients = np.array(experiment.read_json(directory / "analytic_final.json")["coefficients"])
    if method == "affine":
        return [experiment.predict_affine(arrays[bid]["x"], coefficients) for bid in ids]
    family = "cmcnn" if method == "fsgr" else method
    seed = result["optimisation_seed"]
    run_path = directory / f"{family}_seed{seed}/result.json"
    run = experiment.read_json(run_path)
    checkpoint = run_path.parent / f"step_{run['steps']}.pt"
    if sha(checkpoint) != result["checkpoint_sha256"]:
        raise RuntimeError(f"Checkpoint hash mismatch: {checkpoint}")
    model = make_model(family).cuda()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cuda"))
    gates = (result["gate_low"], result["gate_high"]) if method == "fsgr" else None
    predictions = experiment.infer_neural(model, family, arrays, ids, coefficients, gates)
    del model
    torch.cuda.empty_cache()
    return predictions


def evaluate_cell(cell: dict) -> None:
    path = experiment.cell_dir(cell) / "geometry.json"
    evaluation_path = experiment.cell_dir(cell) / "evaluation.json"
    expected_provenance = dict(source_evaluation_sha256=sha(evaluation_path),
                               protocol_sha256=sha(experiment.PROTOCOL), code_sha256=sha(__file__),
                               results_sha256=sha(OUT / "results.json"))
    if path.exists():
        payload = experiment.read_json(path)
        for key, expected in expected_provenance.items():
            if payload.get(key) != expected:
                raise RuntimeError(f"Stale or mixed-version geometry: {path} {key}")
        return
    evaluation = experiment.read_json(evaluation_path)
    _, arrays = experiment.load_region(cell["region"], cell["task"])
    ids = evaluation["evaluation_ids"]
    building_rows = []
    run_rows = []
    for result in evaluation["results"]:
        predictions = predictions_for_result(result, cell, arrays, ids)
        current_rows = []
        for bid, prediction in zip(ids, predictions):
            radiometric = scau.score(prediction, arrays[bid])
            reference = next(row for row in result["rows"] if row["id"] == bid)
            for key in ("psnr", "mse", "mae", "gradient_mse"):
                if abs(radiometric[key] - reference[key]) > 1e-10:
                    raise RuntimeError(f"Recomputed radiometric mismatch: {cell} {result['method']} {bid} {key}")
            row = dict(region=cell["region"], task=cell["task"], sampling_seed=cell["sampling_seed"],
                       budget=cell["budget"], evaluation=result["evaluation"], method=result["method"],
                       optimisation_seed=result["optimisation_seed"], id=bid,
                       **geometry_one(prediction, arrays[bid]["y"], arrays[bid]["m"]))
            current_rows.append(row)
            building_rows.append(row)
        run = {key: result.get(key) for key in ("region", "task", "sampling_seed", "budget", "evaluation",
                                                "method", "optimisation_seed")}
        run["buildings"] = len(current_rows)
        run["macro_psnr"] = result["macro_psnr"]
        run["pooled_psnr"] = result["pooled_psnr"]
        run["macro_gradient_mse"] = result["macro_gradient_mse"]
        for metric in METRICS:
            values = [row[metric] for row in current_rows if row[metric] is not None]
            run[f"{metric}_mean"] = float(np.mean(values)) if values else None
            run[f"{metric}_valid"] = len(values)
        run_rows.append(run)
        print("GEOMETRY RUN", cell["region"], cell["task"], cell["sampling_seed"],
              result["method"], result["optimisation_seed"], flush=True)
    write_json(path, dict(**cell, building_rows=building_rows, run_rows=run_rows,
                          **expected_provenance,
                          interpretation="Image-derived agreement with UAV targets; not surveyed geometric accuracy"))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite unreviewed geometry output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> None:
    gate = experiment.read_json(OUT / "evaluation_gate.json")
    if gate["status"] != "PASS" or not (OUT / "results.json").exists():
        raise RuntimeError("Geometry evaluation requires completed registered evaluation")
    all_buildings, all_runs = [], []
    geometry_dir = DOC / "geometry"
    geometry_dir.mkdir(parents=True, exist_ok=True)
    for cell in experiment.cells():
        evaluate_cell(cell)
        payload = experiment.read_json(experiment.cell_dir(cell) / "geometry.json")
        for key, expected in (("source_evaluation_sha256", sha(experiment.cell_dir(cell) / "evaluation.json")),
                              ("protocol_sha256", sha(experiment.PROTOCOL)),
                              ("code_sha256", sha(__file__)),
                              ("results_sha256", sha(OUT / "results.json"))):
            if payload.get(key) != expected:
                raise RuntimeError(f"Geometry provenance mismatch: {cell} {key}")
        all_buildings.extend(payload["building_rows"])
        all_runs.extend(payload["run_rows"])
    if len(all_runs) != 264:
        raise RuntimeError(f"Expected 264 geometry runs, found {len(all_runs)}")
    building_fields = ["region", "task", "sampling_seed", "budget", "evaluation", "method",
                       "optimisation_seed", "id", *METRICS, "target_edge_count", "prediction_edge_count",
                       "target_boundary_edge_count", "prediction_boundary_edge_count", "target_corner_count",
                       "prediction_corner_count", "orientation_valid_count", "supported_pixels"]
    run_fields = ["region", "task", "sampling_seed", "budget", "evaluation", "method", "optimisation_seed",
                  "buildings", "macro_psnr", "pooled_psnr", "macro_gradient_mse"]
    for metric in METRICS:
        run_fields.extend((f"{metric}_mean", f"{metric}_valid"))
    write_csv(geometry_dir / "geometry_building_metrics.csv", all_buildings, building_fields)
    write_csv(geometry_dir / "geometry_run_metrics.csv", all_runs, run_fields)
    write_json(geometry_dir / "geometry_receipt.json", dict(
        status="PASS", runs=len(all_runs), building_rows=len(all_buildings), metrics=METRICS,
        empty_geometry_cases_are_null=True, used_for_selection=False, surveyed_ground_truth=False,
        source_results_sha256=sha(OUT / "results.json"), protocol_sha256=sha(experiment.PROTOCOL),
        code_sha256=sha(__file__), outputs={name: sha(geometry_dir / name) for name in
                                            ("geometry_building_metrics.csv", "geometry_run_metrics.csv")},
    ))
    print("GEOMETRY COMPLETE", len(all_runs), len(all_buildings), flush=True)


if __name__ == "__main__":
    main()
