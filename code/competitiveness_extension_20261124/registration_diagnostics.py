"""Spatially separated paired-image tie-point registration diagnostics.

The detector and fixed matching thresholds are identical across regions. Test
matches are not filtered using their own displacement distribution. These are
not surveyed ground-control points and do not measure absolute geolocation
accuracy. No model output or evaluation score is used.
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

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
for trusted in (str(CODE), str(ROOT / "paper/research_reset_20261113"),
                str(ROOT / "code/final_uav_budget_20261116")):
    if trusted not in sys.path:
        sys.path.insert(0, trusted)

import extension_experiment as experiment  # noqa: E402

OUT = experiment.DOC / "registration"
RATIO = 0.75
MAX_DISPLACEMENT_PX = 24.0
RANSAC_THRESHOLD_PX = 1.5


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def luminance(image: np.ndarray) -> np.ndarray:
    rgb = np.clip(image.transpose(1, 2, 0), 0, 1)
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    return np.rint(gray * 255).astype("uint8")


def match_building(satellite: np.ndarray, uav: np.ndarray, sift, matcher) -> list[dict]:
    sat_u8, uav_u8 = luminance(satellite), luminance(uav)
    sat_key, sat_descriptors = sift.detectAndCompute(sat_u8, None)
    uav_key, uav_descriptors = sift.detectAndCompute(uav_u8, None)
    if sat_descriptors is None or uav_descriptors is None or len(sat_key) < 2 or len(uav_key) < 2:
        return []
    forward = matcher.knnMatch(uav_descriptors, sat_descriptors, k=2)
    backward = matcher.knnMatch(sat_descriptors, uav_descriptors, k=2)
    reverse = {match.queryIdx: match.trainIdx for match, neighbor in backward
               if match.distance < RATIO * neighbor.distance}
    matches = []
    for match, neighbor in forward:
        if match.distance >= RATIO * neighbor.distance:
            continue
        if reverse.get(match.trainIdx) != match.queryIdx:
            continue
        uav_xy = np.array(uav_key[match.queryIdx].pt, dtype="float64")
        sat_xy = np.array(sat_key[match.trainIdx].pt, dtype="float64")
        if np.linalg.norm(sat_xy - uav_xy) > MAX_DISPLACEMENT_PX:
            continue
        matches.append(dict(uav_x=float(uav_xy[0]), uav_y=float(uav_xy[1]),
                            sat_x=float(sat_xy[0]), sat_y=float(sat_xy[1]),
                            descriptor_distance=float(match.distance)))
    return matches


def percentiles(values: np.ndarray) -> list[float] | None:
    if not len(values):
        return None
    return np.percentile(values, [0, 25, 50, 75, 90, 95, 100]).tolist()


def run_region(region: str, sift, matcher) -> dict:
    data, arrays = experiment.load_region(region, "real")
    rows = []
    building_counts = []
    for record in data["rows"]:
        if record["split"] not in ("train", "val"):
            continue
        bid = record["id"]
        matches = match_building(arrays[bid]["x"], arrays[bid]["y"], sift, matcher)
        building_counts.append(dict(id=bid, split=record["split"], matches=len(matches)))
        for match in matches:
            rows.append(dict(region=region, split=record["split"], id=bid, **match))
    training = [row for row in rows if row["split"] == "train"]
    testing = [row for row in rows if row["split"] == "val"]
    if len(training) < 3 or len(testing) < 1:
        return dict(region=region, status="INSUFFICIENT_MATCHES", training_matches=len(training),
                    testing_matches=len(testing), building_counts=building_counts, tie_points=rows)
    train_uav = np.float32([[row["uav_x"], row["uav_y"]] for row in training])
    train_sat = np.float32([[row["sat_x"], row["sat_y"]] for row in training])
    cv2.setRNGSeed(20261124)
    transform, inliers = cv2.estimateAffine2D(train_uav, train_sat, method=cv2.RANSAC,
                                              ransacReprojThreshold=RANSAC_THRESHOLD_PX,
                                              maxIters=10000, confidence=0.999, refineIters=10)
    if transform is None or inliers is None:
        return dict(region=region, status="TRANSFORM_FIT_FAILED", training_matches=len(training),
                    testing_matches=len(testing), building_counts=building_counts, tie_points=rows)
    test_uav = np.array([[row["uav_x"], row["uav_y"]] for row in testing], dtype="float64")
    test_sat = np.array([[row["sat_x"], row["sat_y"]] for row in testing], dtype="float64")
    predicted = np.column_stack([test_uav, np.ones(len(test_uav))]) @ transform.T
    uncorrected = np.linalg.norm(test_sat - test_uav, axis=1)
    fitted = np.linalg.norm(test_sat - predicted, axis=1)
    for row, before, after in zip(testing, uncorrected, fitted):
        row["uncorrected_residual_px"] = float(before)
        row["fitted_residual_px"] = float(after)
    resolution = data.get("target_resolution_m") if region in experiment.EXTERNAL else None
    result = dict(
        region=region, status="PASS", training_matches=len(training), testing_matches=len(testing),
        training_buildings=sum(row["split"] == "train" for row in building_counts),
        testing_buildings=sum(row["split"] == "val" for row in building_counts),
        training_buildings_with_matches=sum(row["split"] == "train" and row["matches"] > 0 for row in building_counts),
        testing_buildings_with_matches=sum(row["split"] == "val" and row["matches"] > 0 for row in building_counts),
        training_ransac_inliers=int(inliers.sum()),
        training_ransac_inlier_fraction=float(inliers.mean()),
        transform_uav_to_satellite_pixel=transform.tolist(),
        test_uncorrected_residual_px_percentiles=percentiles(uncorrected),
        test_fitted_residual_px_percentiles=percentiles(fitted),
        test_fitted_within_training_tolerance_fraction=float((fitted <= RANSAC_THRESHOLD_PX).mean()),
        target_resolution_m=resolution,
        test_uncorrected_residual_m_percentiles=(percentiles(uncorrected * resolution) if resolution else None),
        test_fitted_residual_m_percentiles=(percentiles(fitted * resolution) if resolution else None),
        building_counts=building_counts, tie_points=rows,
        method=dict(detector="OpenCV SIFT", nfeatures=1000, contrastThreshold=0.01, edgeThreshold=10,
                    reciprocal_ratio=RATIO, maximum_raw_displacement_px=MAX_DISPLACEMENT_PX,
                    fit="affine UAV-to-satellite pixel transform, RANSAC on training buildings only",
                    ransac_threshold_px=RANSAC_THRESHOLD_PX, ransac_seed=20261124,
                    test_self_distribution_filter=False),
        interpretation=("Spatially separated image-derived tie-point residuals on geospatially resampled paired "
                        "satellite/UAV images. Not surveyed ground control or absolute registration accuracy. "
                        "All fixed-threshold test candidates are included in residual percentiles."),
    )
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["region", "split", "id", "uav_x", "uav_y", "sat_x", "sat_y", "descriptor_distance",
              "uncorrected_residual_px", "fitted_residual_px"]
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=0.01, edgeThreshold=10)
    matcher = cv2.BFMatcher()
    summaries = []
    for region in experiment.REGIONS:
        json_path = OUT / f"{region}_registration.json"
        csv_path = OUT / f"{region}_tie_points.csv"
        if json_path.exists() or csv_path.exists():
            raise FileExistsError(f"Registration output already exists for {region}")
        result = run_region(region, sift, matcher)
        tie_points = result.pop("tie_points")
        write_csv(csv_path, tie_points)
        result["tie_point_csv_sha256"] = sha(csv_path)
        result["protocol_sha256"] = sha(experiment.PROTOCOL)
        result["code_sha256"] = sha(__file__)
        result["model_outputs_used"] = False
        result["evaluation_scores_used"] = False
        write_json(json_path, result)
        summaries.append({key: value for key, value in result.items() if key != "building_counts"})
        print("REGISTRATION", region, result["status"], result["training_matches"],
              result["testing_matches"], result.get("test_fitted_residual_px_percentiles"), flush=True)
    write_json(OUT / "registration_receipt.json", dict(
        status="PASS", regions=summaries, surveyed_ground_control=False,
        absolute_registration_accuracy_claim=False, used_for_model_or_gate_selection=False,
        protocol_sha256=sha(experiment.PROTOCOL), code_sha256=sha(__file__),
        outputs={path.name: sha(path) for path in sorted(OUT.iterdir()) if path.is_file()},
    ))
    print("REGISTRATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
