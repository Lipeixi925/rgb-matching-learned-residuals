"""Registered four-region, compute-matched residual extension.

Stages: prepare-external -> manifest -> select -> final -> evaluate.
No evaluation is permitted until every registered final artefact exists.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
import torch
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_erosion
from shapely.geometry import box, mapping, shape
from shapely.ops import transform

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
LEGACY = ROOT / "paper/research_reset_20261113"
FROZEN_CODE = ROOT / "code/final_uav_budget_20261116"
for trusted in (str(CODE), str(LEGACY), str(FROZEN_CODE)):
    if trusted not in sys.path:
        sys.path.insert(0, trusted)

import beigen_pilot as beigen  # noqa: E402
import final_experiment as frozen  # noqa: E402
import run_building_pilot as scau  # noqa: E402
from models import EXPECTED, fsgr_prediction, make_model, parameter_count, self_check  # noqa: E402

OUT = ROOT / "runs/competitiveness_extension_20261124"
DOC = ROOT / "paper/competitiveness_extension_20261124"
PROTOCOL = DOC / "EXTENSION_PROTOCOL_v1.md"
DATA = OUT / "data"
SEEDS = (20261113, 20261114, 20261115)
OPT_SEEDS = (42, 43, 44)
SELECTION_SEED = 42
BUDGET = 32
FIT_COUNT = 24
REGIONS = ("SCAU", "Beigen", "Harlem", "Steinhatchee")
EXTERNAL = ("Harlem", "Steinhatchee")
TASKS = ("real", "controlled")
FAMILIES = ("cmcnn", "cmrrdb")
LRS = (0.0001, 0.0003, 0.001)
STEPS = (500, 1000, 2000)
GATES = (0.0, 0.25, 0.5, 0.75, 1.0)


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


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def cells() -> list[dict]:
    return [dict(region=region, task=task, sampling_seed=seed, budget=BUDGET)
            for region in REGIONS for task in TASKS for seed in SEEDS]


def cell_dir(cell: dict) -> Path:
    return OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n{BUDGET}"


def set_deterministic() -> None:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_all(seed: int) -> None:
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_external(region: str) -> None:
    """Recreate preserved exploratory pairs without reading exploratory scores."""
    if region not in EXTERNAL:
        raise ValueError(region)
    destination = DATA / region
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Prepared manifest already exists: {manifest_path}")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Non-empty incomplete preparation requires review: {destination}")
    (destination / "pairs").mkdir(parents=True, exist_ok=True)
    source = ROOT / ("datasets/external_crasar_harlem_20261114" if region == "Harlem"
                     else "datasets/external_crasar_steinhatchee")
    annotations = read_json(source / "buildings.json")
    project = Transformer.from_crs("EPSG:4326", "EPSG:32617", always_xy=True).transform
    excluded = Counter()
    records = []
    satellite_annotations = None
    if region == "Harlem":
        satellite_annotations = read_json(source / "satellite_buildings.json")
        counts_uav = Counter(row["building_id"] for row in annotations)
        counts_sat = Counter(row["building_id"] for row in satellite_annotations)
        satellite_by_id = {row["building_id"]: row for row in satellite_annotations
                           if counts_sat[row["building_id"]] == 1}
    for row in annotations:
        bid = row["building_id"]
        if region == "Harlem":
            other = satellite_by_id.get(bid)
            if counts_uav[bid] != 1 or other is None:
                excluded["duplicate_or_missing_id"] += 1
                continue
            if row.get("label") != "no damage" or other.get("label") != "no damage":
                excluded["not_no_damage_in_both"] += 1
                continue
        elif row.get("label") != "no damage":
            excluded["not_no_damage"] += 1
            continue
        coordinates = row.get("EPSG:4326", [])
        if len(coordinates) < 4:
            excluded["invalid_geometry"] += 1
            continue
        polygon = transform(project, shape({"type": "Polygon", "coordinates": [
            [[point["lon"], point["lat"]] for point in coordinates]
        ]}))
        if not polygon.is_valid or polygon.area <= 0:
            excluded["invalid_geometry"] += 1
            continue
        records.append((bid, polygon))
    records.sort(key=lambda item: (item[1].centroid.x, item[0]))
    median = float(np.median([polygon.centroid.x for _, polygon in records]))
    side, resolution = (32.0, 0.25) if region == "Harlem" else (39.04, 0.305)
    rows = []
    with rasterio.open(source / "uav.tif") as uav, rasterio.open(source / "satellite.tif") as satellite:
        metadata = dict(uav_crs=str(uav.crs), satellite_crs=str(satellite.crs),
                        uav_bands=uav.count, satellite_bands=satellite.count,
                        uav_dtypes=list(uav.dtypes), satellite_dtypes=list(satellite.dtypes))
        for bid, polygon in records:
            center = polygon.centroid
            split = "train" if center.x < median - 55 else ("val" if center.x > median + 55 else "buffer")
            if split == "buffer":
                excluded["spatial_buffer"] += 1
                continue
            transform_128 = from_origin(center.x - side / 2, center.y + side / 2, resolution, resolution)
            hr = np.zeros((3, 128, 128), np.float32)
            lr = np.zeros((3, 64, 64), np.float32)
            alpha = np.zeros((128, 128), np.float32)
            for src, dst, dst_transform in (
                (uav, hr, transform_128),
                (satellite, lr, transform_128 * rasterio.Affine.scale(2)),
            ):
                for band in range(3):
                    reproject(rasterio.band(src, band + 1), dst[band],
                              src_transform=src.transform, src_crs=src.crs,
                              dst_transform=dst_transform, dst_crs="EPSG:32617",
                              resampling=Resampling.average, src_nodata=src.nodata, dst_nodata=0)
            reproject(rasterio.band(uav, 4), alpha, src_transform=uav.transform, src_crs=uav.crs,
                      dst_transform=transform_128, dst_crs="EPSG:32617",
                      resampling=Resampling.average, src_nodata=None, dst_nodata=0)
            instance = rasterize([(mapping(polygon), 1)], out_shape=(128, 128), transform=transform_128) > 0
            valid = (np.all(hr > 0, axis=0) & (alpha >= 254.99)
                     & np.repeat(np.repeat(np.all(lr > 0, axis=0), 2, axis=0), 2, axis=1))
            mask = binary_erosion(instance & valid, iterations=1)
            if mask.sum() < 64:
                excluded["support_lt_64"] += 1
                continue
            if hr.max() > 255 or lr.max() > 255:
                raise ValueError(f"Non-8-bit range: {bid}")
            pair = dict(l=(lr / 255).astype("float32"), y=(hr / 255).astype("float32"), m=mask)
            path = destination / "pairs" / f"{bid}.npz"
            np.savez_compressed(path, **pair)
            row = dict(id=bid, split=split, center_x=float(center.x), center_y=float(center.y),
                       pixels=int(mask.sum()), sha256=sha(path))
            if region == "Harlem":
                old_path = ROOT / "runs/independent_harlem_20261114/pairs" / f"{bid}.npz"
                with np.load(old_path) as old, np.load(path) as new:
                    exact = (np.array_equal(old["x"], scau.up(new["l"]))
                             and np.array_equal(old["y"], new["y"])
                             and np.array_equal(old["mask"], new["m"]))
                if not exact:
                    raise RuntimeError(f"Harlem preserved-pair mismatch: {bid}")
                row["legacy_pair_exact"] = True
            rows.append(row)
    train = sorted(row["id"] for row in rows if row["split"] == "train")
    val = sorted(row["id"] for row in rows if row["split"] == "val")
    if len(train) < 32 or len(val) < 20:
        raise RuntimeError(f"Insufficient {region} buildings: {len(train)}, {len(val)}")
    budgets = {str(seed): np.random.default_rng(seed).permutation(train)[:32].tolist() for seed in SEEDS}
    context = side / 2
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    gap = min(box(a["center_x"] - context, a["center_y"] - context,
                  a["center_x"] + context, a["center_y"] + context).distance(
                  box(b["center_x"] - context, b["center_y"] - context,
                      b["center_x"] + context, b["center_y"] + context))
              for a in train_rows for b in val_rows)
    counts = dict(annotations=len(annotations), eligible=len(records), train=len(train), val=len(val),
                  excluded=dict(excluded))
    if region == "Harlem":
        counts["satellite_annotations"] = len(satellite_annotations)
        counts["legacy_pairs_exact"] = sum(row.get("legacy_pair_exact", False) for row in rows)
    manifest = dict(
        region=region, protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
        source_hashes={name: sha(source / name) for name in
                       (["uav.tif", "satellite.tif", "buildings.json", "satellite_buildings.json"]
                        if region == "Harlem" else ["uav.tif", "satellite.tif", "buildings.json"])},
        source_metadata=metadata, median_easting=median, minimum_context_distance_m=float(gap),
        side_m=side, target_resolution_m=resolution, counts=counts, rows=rows, budgets=budgets,
        acquisition=(dict(satellite="2022-09-30", uav="2022-10-01") if region == "Harlem"
                     else dict(satellite="2022-05-12", uav="2023-08-30")),
        retrospective_external_region=True,
        steinhatchee_temporal_disaster_change_uncontrolled=(region == "Steinhatchee"),
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    write_json(manifest_path, manifest)
    print("PREPARED", region, counts, "minimum_context_gap_m", gap, flush=True)


@functools.lru_cache(maxsize=8)
def load_region(region: str, task: str):
    if task not in TASKS:
        raise ValueError(task)
    if region in ("SCAU", "Beigen"):
        data, arrays = frozen.load_region(region, task)
        return data, arrays
    if region not in EXTERNAL:
        raise ValueError(region)
    data = read_json(DATA / region / "manifest.json")
    arrays = {}
    for row in data["rows"]:
        path = DATA / region / "pairs" / f"{row['id']}.npz"
        if sha(path) != row["sha256"]:
            raise RuntimeError(f"Prepared pair hash changed: {path}")
        with np.load(path) as pair:
            target = pair["y"].copy()
            low = pair["l"].copy() if task == "real" else scau.pool(target, 2)
            arrays[row["id"]] = dict(l=low, x=scau.up(low), y=target, m=pair["m"].astype(bool))
    return data, arrays


def budget_ids(data: dict, region: str, sampling_seed: int) -> list[str]:
    if region in ("SCAU", "Beigen"):
        ids = list(data["budgets"][str(sampling_seed)]["32"])
    else:
        ids = list(data["budgets"][str(sampling_seed)])
    if len(ids) != 32 or len(set(ids)) != 32:
        raise RuntimeError("Invalid registered budget")
    return ids


def evaluation_ids(data: dict) -> list[str]:
    return [row["id"] for row in data["rows"] if row["split"] == "val"]


def fit_affine(arrays: dict, ids: list[str]) -> np.ndarray:
    return frozen.fit_analytic(arrays, ids, "affine")


def predict_affine(x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return frozen.predict_analytic(x, coefficients, "affine")


def score_ids(predictions: list[np.ndarray], arrays: dict, ids: list[str]) -> tuple[list[dict], dict]:
    rows = [dict(id=bid, **scau.score(prediction, arrays[bid])) for bid, prediction in zip(ids, predictions)]
    return rows, scau.summarize(rows)


def infer_neural(model, family: str, arrays: dict, ids: list[str], coefficients: np.ndarray,
                 gates: tuple[float, float] | None = None) -> list[np.ndarray]:
    predictions = []
    model.eval()
    with torch.inference_mode():
        for bid in ids:
            record = arrays[bid]
            x = torch.tensor(record["x"][None], device="cuda")
            base = torch.tensor(predict_affine(record["x"], coefficients)[None], device="cuda")
            if gates is None:
                prediction = model(x, base)
            else:
                if family != "cmcnn":
                    raise ValueError("FSGR requires the CM-CNN trunk")
                prediction = fsgr_prediction(model, x, base, *gates)
            predictions.append(prediction[0].clamp(0, 1).cpu().numpy())
    return predictions


def train_neural(family: str, cell: dict, ids: list[str], validation_ids: list[str] | None,
                 learning_rate: float, steps: int, checkpoints: tuple[int, ...],
                 optimisation_seed: int, destination: Path) -> dict:
    result_path = destination / "result.json"
    if result_path.exists():
        return read_json(result_path)
    if destination.exists():
        raise FileExistsError(f"Incomplete run requires manual review: {destination}")
    destination.mkdir(parents=True)
    _, arrays = load_region(cell["region"], cell["task"])
    coefficients = fit_affine(arrays, ids)
    set_deterministic()
    seed_all(optimisation_seed)
    model = make_model(family).cuda()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    X = torch.tensor(np.stack([arrays[bid]["x"] for bid in ids]), device="cuda")
    Y = torch.tensor(np.stack([arrays[bid]["y"] for bid in ids]), device="cuda")
    M = torch.tensor(np.stack([arrays[bid]["m"] for bid in ids])[:, None], device="cuda")
    B = torch.tensor(np.stack([predict_affine(arrays[bid]["x"], coefficients) for bid in ids]), device="cuda")
    history, validation, checkpoint_hashes = [], [], {}
    start = time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        model.train()
        indices = torch.randint(len(ids), (8,), device="cuda")
        optimiser.zero_grad(set_to_none=True)
        prediction = model(X[indices], B[indices])
        loss = (((prediction - Y[indices]).square() * M[indices]).sum((1, 2, 3))
                / (3 * M[indices].sum((1, 2, 3)))).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss: {destination} step {step}")
        loss.backward()
        optimiser.step()
        if step % 500 == 0 or step == steps:
            history.append(dict(step=step, batch_loss=float(loss.detach()), seconds=time.time() - start))
        if step in checkpoints:
            model.eval()
            checkpoint = destination / f"step_{step}.pt"
            torch.save(model.state_dict(), checkpoint)
            checkpoint_hashes[str(step)] = sha(checkpoint)
            if validation_ids is not None:
                predictions = infer_neural(model, family, arrays, validation_ids, coefficients)
                rows, summary = score_ids(predictions, arrays, validation_ids)
                validation.append(dict(step=step, rows=rows, **summary))
    result = dict(family=family, **cell, fit_ids=ids, inner_validation_ids=validation_ids,
                  learning_rate=learning_rate, steps=steps, optimisation_seed=optimisation_seed,
                  batch_size=8, affine_coefficients=coefficients.tolist(), history=history,
                  validation=validation, checkpoints=checkpoint_hashes,
                  parameters=parameter_count(model), expected_parameters=EXPECTED[family]["parameters"],
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), seconds=time.time() - start,
                  torch=torch.__version__, cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(),
                  deterministic=True, protocol_sha256=sha(PROTOCOL),
                  code_sha256=sha(__file__), models_sha256=sha(CODE / "models.py"))
    write_json(result_path, result)
    print("TRAINED", family, cell["region"], cell["task"], cell["sampling_seed"],
          optimisation_seed, learning_rate, steps, round(result["seconds"], 2), flush=True)
    return result


def init_manifest() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for region in EXTERNAL:
        if not (DATA / region / "manifest.json").exists():
            raise FileNotFoundError(f"Prepare {region} before registering the execution manifest")
    check = self_check()
    value = dict(
        protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__), models_sha256=sha(CODE / "models.py"),
        frozen_code_sha256=sha(FROZEN_CODE / "final_experiment.py"),
        legacy_scau_code_sha256=sha(LEGACY / "run_building_pilot.py"),
        legacy_beigen_code_sha256=sha(LEGACY / "beigen_pilot.py"),
        main_dataset_sha256={region: sha((scau.OUT if region == "SCAU" else beigen.OUT) / "dataset.json")
                             for region in ("SCAU", "Beigen")},
        external_manifest_sha256={region: sha(DATA / region / "manifest.json") for region in EXTERNAL},
        regions=REGIONS, tasks=TASKS, sampling_seeds=SEEDS, optimisation_seeds=OPT_SEEDS,
        selection_seed=SELECTION_SEED, budget=BUDGET, fit_count=FIT_COUNT,
        learning_rates=LRS, checkpoints=STEPS, gates=GATES, cells=cells(), model_check=check,
        evaluation_gate="all 24 cells require analytic coefficients and both families' three final checkpoints",
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    path = OUT / "protocol_manifest.json"
    if path.exists():
        old = read_json(path)
        dynamic = ("created_utc",)
        canonical = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        old_comparable = {key: val for key, val in old.items() if key not in dynamic}
        new_comparable = {key: val for key, val in canonical.items() if key not in dynamic}
        if old_comparable != new_comparable:
            scientific_outputs = [cell_dir(cell) for cell in cells() if cell_dir(cell).exists()]
            if scientific_outputs or (OUT / "results.json").exists():
                raise RuntimeError("Extension protocol/code/data manifest mismatch; do not mix versions")
            correction = dict(reason="Pre-result execution-layer correction: canonical JSON list/tuple comparison",
                              old_manifest=old, new_manifest=canonical,
                              scientific_output_directories=scientific_outputs,
                              evaluation_results_exist=False,
                              corrected_utc=value["created_utc"])
            correction_path = DOC / f"preresult_manifest_correction_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
            write_json(correction_path, correction)
            write_json(path, canonical, replace=True)
    else:
        write_json(path, value)
    write_json(DOC / "model_and_environment_check.json", value, replace=True)
    print("MANIFEST PASS", len(cells()), "cells", flush=True)


def select_family(family: str) -> None:
    if family not in FAMILIES:
        raise ValueError(family)
    init_manifest()
    for cell in cells():
        data, arrays = load_region(cell["region"], cell["task"])
        ids = budget_ids(data, cell["region"], cell["sampling_seed"])
        fit_ids, validation_ids = ids[:FIT_COUNT], ids[FIT_COUNT:]
        candidates = []
        for learning_rate in LRS:
            destination = cell_dir(cell) / f"{family}_select_lr{learning_rate:g}"
            result = train_neural(family, cell, fit_ids, validation_ids, learning_rate,
                                  max(STEPS), STEPS, SELECTION_SEED, destination)
            for row in result["validation"]:
                candidates.append(dict(learning_rate=learning_rate, step=row["step"],
                                       macro_psnr=row["macro_psnr"], pooled_psnr=row["pooled_psnr"],
                                       macro_gradient_mse=row["macro_gradient_mse"],
                                       run=str(destination.relative_to(OUT)),
                                       checkpoint_sha256=result["checkpoints"][str(row["step"])]))
        best = max(candidates, key=lambda row: (row["macro_psnr"], -row["step"], -row["learning_rate"]))
        path = cell_dir(cell) / f"selection_{family}.json"
        if path.exists():
            old = read_json(path)
            if old["candidates"] != candidates or old["selected"] != best:
                raise RuntimeError(f"Existing selection differs: {path}")
            continue
        write_json(path, dict(family=family, **cell, fit_ids=fit_ids, inner_validation_ids=validation_ids,
                              candidates=candidates, selected=best,
                              selection_metric="inner_validation_macro_psnr",
                              selection_optimisation_seed=SELECTION_SEED,
                              protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                              models_sha256=sha(CODE / "models.py")))
        print("SELECTED", family, cell["region"], cell["task"], cell["sampling_seed"],
              best["learning_rate"], best["step"], best["macro_psnr"], flush=True)


def select_fsgr() -> None:
    init_manifest()
    for cell in cells():
        path = cell_dir(cell) / "selection_fsgr.json"
        if path.exists():
            continue
        selection = read_json(cell_dir(cell) / "selection_cmcnn.json")
        chosen = selection["selected"]
        run = read_json(OUT / chosen["run"] / "result.json")
        checkpoint = OUT / chosen["run"] / f"step_{chosen['step']}.pt"
        if sha(checkpoint) != chosen["checkpoint_sha256"]:
            raise RuntimeError(f"Selection checkpoint changed: {checkpoint}")
        _, arrays = load_region(cell["region"], cell["task"])
        ids = selection["inner_validation_ids"]
        coefficients = np.array(run["affine_coefficients"])
        model = make_model("cmcnn").cuda()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cuda"))
        model.eval()
        candidates = []
        with torch.inference_mode():
            corrections, bases, lows = [], [], []
            for bid in ids:
                record = arrays[bid]
                x = torch.tensor(record["x"][None], device="cuda")
                base = torch.tensor(predict_affine(record["x"], coefficients)[None], device="cuda")
                correction = model.correction(x)
                low = __import__("models").low_pass(correction)
                corrections.append(correction)
                lows.append(low)
                bases.append(base)
            for gate_low in GATES:
                for gate_high in GATES:
                    predictions = [(bases[index] + gate_low * lows[index]
                                    + gate_high * (corrections[index] - lows[index]))[0]
                                   .clamp(0, 1).cpu().numpy() for index in range(len(ids))]
                    rows, summary = score_ids(predictions, arrays, ids)
                    candidates.append(dict(gate_low=gate_low, gate_high=gate_high, rows=rows, **summary))
        best = max(candidates, key=lambda row: (row["macro_psnr"], -(row["gate_low"] + row["gate_high"]),
                                                -row["gate_high"], -row["gate_low"]))
        write_json(path, dict(method="fsgr", **cell, source_selection=str((cell_dir(cell) / "selection_cmcnn.json").relative_to(OUT)),
                              source_checkpoint_sha256=chosen["checkpoint_sha256"],
                              inner_validation_ids=ids, candidates=candidates,
                              selected=dict(gate_low=best["gate_low"], gate_high=best["gate_high"]),
                              selection_metric="inner_validation_macro_psnr",
                              protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                              models_sha256=sha(CODE / "models.py")))
        print("FSGR GATES", cell["region"], cell["task"], cell["sampling_seed"],
              best["gate_low"], best["gate_high"], best["macro_psnr"], flush=True)
        del model
        torch.cuda.empty_cache()


def final_training() -> None:
    init_manifest()
    for cell in cells():
        data, arrays = load_region(cell["region"], cell["task"])
        ids = budget_ids(data, cell["region"], cell["sampling_seed"])
        analytic_path = cell_dir(cell) / "analytic_final.json"
        coefficients = fit_affine(arrays, ids)
        if analytic_path.exists():
            old = read_json(analytic_path)
            if old["fit_ids"] != ids or not np.allclose(old["coefficients"], coefficients, rtol=0, atol=1e-12):
                raise RuntimeError(f"Existing analytic final differs: {analytic_path}")
        else:
            write_json(analytic_path, dict(**cell, fit_ids=ids, coefficients=coefficients.tolist(),
                                           protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                                           models_sha256=sha(CODE / "models.py")))
        for family in FAMILIES:
            selection = read_json(cell_dir(cell) / f"selection_{family}.json")
            chosen = selection["selected"]
            for seed in OPT_SEEDS:
                destination = cell_dir(cell) / f"{family}_seed{seed}"
                train_neural(family, cell, ids, None, chosen["learning_rate"], chosen["step"],
                             (chosen["step"],), seed, destination)
        if not (cell_dir(cell) / "selection_fsgr.json").exists():
            raise FileNotFoundError(f"Missing frozen FSGR gates: {cell_dir(cell)}")


def assert_complete() -> None:
    missing = []
    for cell in cells():
        directory = cell_dir(cell)
        for name in ("selection_cmcnn.json", "selection_cmrrdb.json", "selection_fsgr.json", "analytic_final.json"):
            if not (directory / name).exists():
                missing.append(str(directory / name))
        for family in FAMILIES:
            for seed in OPT_SEEDS:
                result_path = directory / f"{family}_seed{seed}/result.json"
                if not result_path.exists():
                    missing.append(str(result_path))
                    continue
                result = read_json(result_path)
                checkpoint = result_path.parent / f"step_{result['steps']}.pt"
                if not checkpoint.exists():
                    missing.append(str(checkpoint))
    if missing:
        raise RuntimeError(f"Evaluation gate: {len(missing)} required artefacts missing; first: {missing[0]}")
    write_json(OUT / "evaluation_gate.json", dict(status="PASS", cells=len(cells()), final_neural_runs=144,
                                                   evaluation_not_started_before_gate=True,
                                                   protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                                                   models_sha256=sha(CODE / "models.py")))


def evaluate_cell(cell: dict) -> None:
    output = cell_dir(cell) / "evaluation.json"
    if output.exists():
        return
    data, arrays = load_region(cell["region"], cell["task"])
    ids = evaluation_ids(data)
    directory = cell_dir(cell)
    analytic = read_json(directory / "analytic_final.json")
    coefficients = np.array(analytic["coefficients"])
    results = []
    for method in ("bicubic", "affine"):
        predictions = ([arrays[bid]["x"] for bid in ids] if method == "bicubic"
                       else [predict_affine(arrays[bid]["x"], coefficients) for bid in ids])
        rows, summary = score_ids(predictions, arrays, ids)
        results.append(dict(**cell, evaluation="development" if cell["region"] in ("SCAU", "Beigen")
                            else "retrospective_external", method=method, optimisation_seed=None,
                            evaluation_ids=ids, rows=rows, **summary))
    gates_record = read_json(directory / "selection_fsgr.json")["selected"]
    gates = (gates_record["gate_low"], gates_record["gate_high"])
    for family in FAMILIES:
        model = make_model(family).cuda()
        for seed in OPT_SEEDS:
            run_path = directory / f"{family}_seed{seed}/result.json"
            run = read_json(run_path)
            checkpoint = run_path.parent / f"step_{run['steps']}.pt"
            if sha(checkpoint) != run["checkpoints"][str(run["steps"])]:
                raise RuntimeError(f"Final checkpoint changed: {checkpoint}")
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cuda"))
            predictions = infer_neural(model, family, arrays, ids, coefficients)
            rows, summary = score_ids(predictions, arrays, ids)
            results.append(dict(**cell, evaluation="development" if cell["region"] in ("SCAU", "Beigen")
                                else "retrospective_external", method=family, optimisation_seed=seed,
                                learning_rate=run["learning_rate"], steps=run["steps"],
                                checkpoint_sha256=run["checkpoints"][str(run["steps"])],
                                evaluation_ids=ids, rows=rows, **summary))
            if family == "cmcnn":
                predictions = infer_neural(model, family, arrays, ids, coefficients, gates)
                rows, summary = score_ids(predictions, arrays, ids)
                results.append(dict(**cell, evaluation="development" if cell["region"] in ("SCAU", "Beigen")
                                    else "retrospective_external", method="fsgr", optimisation_seed=seed,
                                    learning_rate=run["learning_rate"], steps=run["steps"],
                                    checkpoint_sha256=run["checkpoints"][str(run["steps"])],
                                    gate_low=gates[0], gate_high=gates[1], evaluation_ids=ids, rows=rows, **summary))
        del model
        torch.cuda.empty_cache()
    write_json(output, dict(**cell, evaluation_ids=ids, results=results,
                            protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                            models_sha256=sha(CODE / "models.py"), evaluation_gate_sha256=sha(OUT / "evaluation_gate.json")))
    print("EVALUATED", cell["region"], cell["task"], cell["sampling_seed"], len(ids), len(results), flush=True)


def evaluate() -> None:
    init_manifest()
    assert_complete()
    for cell in cells():
        evaluate_cell(cell)
    records = []
    for cell in cells():
        records.extend(read_json(cell_dir(cell) / "evaluation.json")["results"])
    if len(records) != 264:
        raise RuntimeError(f"Expected 264 method-run records, found {len(records)}")
    write_json(OUT / "results.json", dict(results=records, cells=24, records=264,
                                          protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                                          models_sha256=sha(CODE / "models.py"),
                                          manifest_sha256=sha(OUT / "protocol_manifest.json"),
                                          evaluation_gate_sha256=sha(OUT / "evaluation_gate.json")))
    print("EVALUATION COMPLETE", len(records), flush=True)


def smoke() -> None:
    check = self_check()
    set_deterministic()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the registered training environment")
    records = {}
    for family in FAMILIES:
        seed_all(123)
        model = make_model(family).cuda()
        x = torch.rand(2, 3, 128, 128, device="cuda")
        base = torch.rand_like(x)
        target = torch.rand_like(x)
        mask = torch.ones(2, 1, 128, 128, device="cuda")
        optimiser = torch.optim.Adam(model.parameters(), lr=0.0001)
        prediction = model(x, base)
        loss = ((prediction - target).square() * mask).mean()
        loss.backward()
        optimiser.step()
        if not torch.isfinite(loss):
            raise RuntimeError("Smoke loss is not finite")
        records[family] = dict(output_shape=list(prediction.shape), finite_loss=True,
                               backward_and_optimizer_step=True)
        del model, x, base, target, mask, prediction, loss, optimiser
        torch.cuda.empty_cache()
    receipt = dict(status="PASS", model_check=check, training_smoke=records,
                   scientific_data_accessed=False, evaluation_scores_computed=False,
                   protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__), models_sha256=sha(CODE / "models.py"))
    write_json(DOC / "model_smoke_receipt.json", receipt, replace=True)
    print(json.dumps(receipt, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "manifest", "select", "select-fsgr", "final", "evaluate", "smoke"))
    parser.add_argument("argument", nargs="?")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_external(args.argument)
    elif args.command == "manifest":
        init_manifest()
    elif args.command == "select":
        select_family(args.argument)
    elif args.command == "select-fsgr":
        select_fsgr()
    elif args.command == "final":
        final_training()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "smoke":
        smoke()


if __name__ == "__main__":
    main()
