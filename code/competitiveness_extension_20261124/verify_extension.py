"""Independent completeness and provenance verification for the extension."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
for trusted in (str(CODE), str(ROOT / "paper/research_reset_20261113"),
                str(ROOT / "code/final_uav_budget_20261116")):
    if trusted not in sys.path:
        sys.path.insert(0, trusted)

import extension_experiment as experiment  # noqa: E402
import run_building_pilot as scau  # noqa: E402
from models import self_check  # noqa: E402

OUT = experiment.OUT
DOC = experiment.DOC


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(first: float, second: float, tolerance: float = 1e-10) -> bool:
    return math.isfinite(first) and math.isfinite(second) and abs(first - second) <= tolerance


def assert_cell_identity(record: dict, cell: dict, source: Path) -> None:
    for key, expected in cell.items():
        if record.get(key) != expected:
            raise RuntimeError(f"Run cell identity mismatch: {source} {key}")


def verify_models_and_data() -> dict:
    manifest = read_json(OUT / "protocol_manifest.json")
    if sha(experiment.PROTOCOL) != manifest["protocol_sha256"]:
        raise RuntimeError("Protocol hash changed")
    if sha(experiment.__file__) != manifest["code_sha256"] or sha(CODE / "models.py") != manifest["models_sha256"]:
        raise RuntimeError("Experiment/model code differs from execution manifest")
    if self_check() != manifest["model_check"]:
        raise RuntimeError("Model self-check differs")
    for region, expected in manifest["main_dataset_sha256"].items():
        source = scau.OUT if region == "SCAU" else __import__("beigen_pilot").OUT
        if sha(source / "dataset.json") != expected:
            raise RuntimeError(f"Main dataset changed: {region}")
    external_counts = {}
    for region in experiment.EXTERNAL:
        path = experiment.DATA / region / "manifest.json"
        data = read_json(path)
        if sha(path) != manifest["external_manifest_sha256"][region]:
            raise RuntimeError(f"External manifest changed: {region}")
        for name, expected in data["source_hashes"].items():
            source = ROOT / ("datasets/external_crasar_harlem_20261114" if region == "Harlem"
                             else "datasets/external_crasar_steinhatchee")
            if sha(source / name) != expected:
                raise RuntimeError(f"Raw source changed: {region} {name}")
        for row in data["rows"]:
            pair = experiment.DATA / region / "pairs" / f"{row['id']}.npz"
            if sha(pair) != row["sha256"]:
                raise RuntimeError(f"Pair hash changed: {pair}")
        external_counts[region] = data["counts"]
    return dict(model_check=manifest["model_check"], external_counts=external_counts)


def verify_selection_and_final() -> dict:
    candidate_rows = 0
    gate_rows = 0
    final_runs = 0
    for cell in experiment.cells():
        directory = experiment.cell_dir(cell)
        data, _ = experiment.load_region(cell["region"], cell["task"])
        ids = experiment.budget_ids(data, cell["region"], cell["sampling_seed"])
        fit_ids, validation_ids = ids[:24], ids[24:]
        evaluation_ids = set(experiment.evaluation_ids(data))
        if evaluation_ids.intersection(ids):
            raise RuntimeError(f"Evaluation leakage into budget: {cell}")
        for family in experiment.FAMILIES:
            selection_path = directory / f"selection_{family}.json"
            selection = read_json(selection_path)
            if selection["fit_ids"] != fit_ids or selection["inner_validation_ids"] != validation_ids:
                raise RuntimeError(f"Selection split mismatch: {selection_path}")
            if len(selection["candidates"]) != 9:
                raise RuntimeError(f"Candidate count mismatch: {selection_path}")
            candidate_rows += len(selection["candidates"])
            selected = max(selection["candidates"], key=lambda row: (row["macro_psnr"], -row["step"], -row["learning_rate"]))
            if selected != selection["selected"]:
                raise RuntimeError(f"Selection rule mismatch: {selection_path}")
            for candidate in selection["candidates"]:
                candidate_result_path = OUT / candidate["run"] / "result.json"
                candidate_result = read_json(candidate_result_path)
                assert_cell_identity(candidate_result, cell, candidate_result_path)
                if (candidate_result["family"] != family or candidate_result["fit_ids"] != fit_ids
                        or candidate_result["inner_validation_ids"] != validation_ids
                        or candidate_result["learning_rate"] != candidate["learning_rate"]
                        or candidate_result["optimisation_seed"] != experiment.SELECTION_SEED):
                    raise RuntimeError(f"Candidate identity/configuration mismatch: {candidate_result_path}")
                checkpoint = candidate_result_path.parent / f"step_{candidate['step']}.pt"
                if sha(checkpoint) != candidate["checkpoint_sha256"]:
                    raise RuntimeError(f"Candidate checkpoint mismatch: {checkpoint}")
                validation = next(row for row in candidate_result["validation"] if row["step"] == candidate["step"])
                for metric in ("macro_psnr", "pooled_psnr", "macro_gradient_mse"):
                    if not close(validation[metric], candidate[metric]):
                        raise RuntimeError(f"Candidate metric mismatch: {candidate_result_path} {metric}")
            if selection_path.stat().st_mtime_ns > min((directory / f"{family}_seed{seed}/result.json").stat().st_mtime_ns
                                                       for seed in experiment.OPT_SEEDS):
                raise RuntimeError(f"Selection was not frozen before final runs: {selection_path}")
            for seed in experiment.OPT_SEEDS:
                result_path = directory / f"{family}_seed{seed}/result.json"
                result = read_json(result_path)
                assert_cell_identity(result, cell, result_path)
                if (result["family"] != family or result["fit_ids"] != ids or result["inner_validation_ids"] is not None
                        or result["learning_rate"] != selected["learning_rate"] or result["steps"] != selected["step"]
                        or result["optimisation_seed"] != seed):
                    raise RuntimeError(f"Final configuration mismatch: {result_path}")
                checkpoint = result_path.parent / f"step_{result['steps']}.pt"
                if sha(checkpoint) != result["checkpoints"][str(result["steps"])]:
                    raise RuntimeError(f"Checkpoint hash mismatch: {checkpoint}")
                if result["protocol_sha256"] != sha(experiment.PROTOCOL):
                    raise RuntimeError(f"Final protocol mismatch: {result_path}")
                final_runs += 1
        fsgr_path = directory / "selection_fsgr.json"
        fsgr = read_json(fsgr_path)
        final_mtimes = [(directory / f"{family}_seed{seed}/result.json").stat().st_mtime_ns
                        for family in experiment.FAMILIES for seed in experiment.OPT_SEEDS]
        if fsgr_path.stat().st_mtime_ns > min(final_mtimes):
            raise RuntimeError(f"FSGR gates were not frozen before final refitting: {fsgr_path}")
        if len(fsgr["candidates"]) != 25 or fsgr["inner_validation_ids"] != validation_ids:
            raise RuntimeError(f"FSGR gate candidates/split mismatch: {directory}")
        gate_rows += len(fsgr["candidates"])
        selected_gate = max(fsgr["candidates"], key=lambda row: (row["macro_psnr"], -(row["gate_low"] + row["gate_high"]),
                                                                  -row["gate_high"], -row["gate_low"]))
        if fsgr["selected"] != dict(gate_low=selected_gate["gate_low"], gate_high=selected_gate["gate_high"]):
            raise RuntimeError(f"FSGR selection rule mismatch: {directory}")
        analytic = read_json(directory / "analytic_final.json")
        if analytic["fit_ids"] != ids:
            raise RuntimeError(f"Analytic final IDs mismatch: {directory}")
    return dict(candidate_rows=candidate_rows, gate_candidate_rows=gate_rows, final_neural_runs=final_runs)


def verify_evaluation() -> dict:
    gate_path = OUT / "evaluation_gate.json"
    gate = read_json(gate_path)
    if gate["status"] != "PASS" or gate["cells"] != 24 or gate["final_neural_runs"] != 144:
        raise RuntimeError("Evaluation gate is not complete")
    final_mtimes = [(experiment.cell_dir(cell) / f"{family}_seed{seed}/result.json").stat().st_mtime_ns
                    for cell in experiment.cells() for family in experiment.FAMILIES for seed in experiment.OPT_SEEDS]
    if max(final_mtimes) > gate_path.stat().st_mtime_ns:
        raise RuntimeError("Evaluation gate predates at least one final neural run")
    aggregate = []
    building_rows = 0
    for cell in experiment.cells():
        path = experiment.cell_dir(cell) / "evaluation.json"
        payload = read_json(path)
        if payload["evaluation_gate_sha256"] != sha(gate_path) or len(payload["results"]) != 11:
            raise RuntimeError(f"Evaluation gate/count mismatch: {path}")
        if path.stat().st_mtime_ns < gate_path.stat().st_mtime_ns:
            raise RuntimeError(f"Evaluation file predates the evaluation gate: {path}")
        ids = payload["evaluation_ids"]
        for result in payload["results"]:
            if len(result["rows"]) != len(ids) or result["evaluation_ids"] != ids:
                raise RuntimeError(f"Evaluation building coverage mismatch: {path}")
            summary = scau.summarize(result["rows"])
            for key, value in summary.items():
                if not close(value, result[key]):
                    raise RuntimeError(f"Evaluation summary mismatch: {path} {key}")
            if result["evaluation"] != ("development" if cell["region"] in ("SCAU", "Beigen")
                                        else "retrospective_external"):
                raise RuntimeError("Evaluation evidence label mismatch")
            assert_cell_identity(result, cell, path)
            if result["method"] in ("cmcnn", "cmrrdb", "fsgr"):
                family = "cmcnn" if result["method"] == "fsgr" else result["method"]
                run_path = experiment.cell_dir(cell) / f"{family}_seed{result['optimisation_seed']}/result.json"
                run = read_json(run_path)
                assert_cell_identity(run, cell, run_path)
                if (run["family"] != family or run["optimisation_seed"] != result["optimisation_seed"]
                        or run["learning_rate"] != result["learning_rate"] or run["steps"] != result["steps"]
                        or run["checkpoints"][str(run["steps"])] != result["checkpoint_sha256"]):
                    raise RuntimeError(f"Evaluation/final-run identity mismatch: {path} {result['method']}")
                if result["method"] == "fsgr":
                    gates = read_json(experiment.cell_dir(cell) / "selection_fsgr.json")["selected"]
                    if (result["gate_low"], result["gate_high"]) != (gates["gate_low"], gates["gate_high"]):
                        raise RuntimeError(f"Evaluation gate values differ from frozen FSGR selection: {path}")
            building_rows += len(result["rows"])
        aggregate.extend(payload["results"])
    results_path = OUT / "results.json"
    results = read_json(results_path)
    if results["results"] != aggregate or len(aggregate) != 264:
        raise RuntimeError("Aggregate results differ from per-cell records")
    if results["evaluation_gate_sha256"] != sha(gate_path):
        raise RuntimeError("Aggregate evaluation gate hash mismatch")
    return dict(method_run_records=len(aggregate), building_method_rows=building_rows,
                results_sha256=sha(results_path), evaluation_gate_sha256=sha(gate_path))


def verify_registration() -> dict:
    receipt_path = DOC / "registration/registration_receipt.json"
    receipt = read_json(receipt_path)
    if receipt["surveyed_ground_control"] or receipt["absolute_registration_accuracy_claim"]:
        raise RuntimeError("Registration scope overclaim")
    counts = {}
    for region in experiment.REGIONS:
        result = read_json(DOC / f"registration/{region}_registration.json")
        with (DOC / f"registration/{region}_tie_points.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != result["training_matches"] + result["testing_matches"]:
            raise RuntimeError(f"Tie-point row count mismatch: {region}")
        if result["method"]["test_self_distribution_filter"] or result["model_outputs_used"] or result["evaluation_scores_used"]:
            raise RuntimeError(f"Registration protocol scope mismatch: {region}")
        if sha(DOC / f"registration/{region}_tie_points.csv") != result["tie_point_csv_sha256"]:
            raise RuntimeError(f"Tie-point CSV hash mismatch: {region}")
        counts[region] = dict(training=result["training_matches"], testing=result["testing_matches"])
    for name, expected in receipt["outputs"].items():
        if sha(DOC / "registration" / name) != expected:
            raise RuntimeError(f"Registration receipt output mismatch: {name}")
    return dict(regions=counts, receipt_sha256=sha(receipt_path), not_surveyed_ground_control=True)


def verify_geometry_pairs() -> int:
    with (DOC / "geometry/geometry_building_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        buildings = list(csv.DictReader(handle))
    with (DOC / "analysis/paired_geometry_deltas.csv").open(encoding="utf-8-sig", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    if len(pairs) != 360:
        raise RuntimeError("Paired geometry row count mismatch")
    lookup = {}
    for row in buildings:
        seed = None if row["optimisation_seed"] == "" else int(row["optimisation_seed"])
        key = (row["region"], row["task"], int(row["sampling_seed"]), int(row["budget"]),
               row["method"], seed)
        if (key, row["id"]) in lookup:
            raise RuntimeError("Duplicate geometry building identity")
        lookup[(key, row["id"])] = row
    for pair in pairs:
        left_method, right_method = pair["contrast"].split("-", 1)
        seed = int(pair["optimisation_seed"])
        base = (pair["region"], pair["task"], int(pair["sampling_seed"]), int(pair["budget"]))
        left_key = (*base, left_method, seed)
        right_key = (*base, right_method, seed if right_method != "affine" else None)
        left_ids = {bid for key, bid in lookup if key == left_key}
        right_ids = {bid for key, bid in lookup if key == right_key}
        if not left_ids or left_ids != right_ids:
            raise RuntimeError(f"Paired geometry building identity mismatch: {pair['contrast']}")
        for metric in ("edge_chamfer_px", "boundary_edge_chamfer_px", "corner_chamfer_px",
                       "target_edge_orientation_mae_deg"):
            shared = [bid for bid in sorted(left_ids)
                      if lookup[(left_key, bid)][metric] != "" and lookup[(right_key, bid)][metric] != ""]
            if int(pair[f"{metric}_paired_buildings"]) != len(shared):
                raise RuntimeError(f"Paired geometry coverage mismatch: {pair['contrast']} {metric}")
            if not shared:
                if pair[f"delta_{metric}"] != "":
                    raise RuntimeError("Empty paired geometry must remain null")
                continue
            first = np.array([float(lookup[(left_key, bid)][metric]) for bid in shared])
            second = np.array([float(lookup[(right_key, bid)][metric]) for bid in shared])
            expected = (float(first.mean()), float(second.mean()), float((first - second).mean()))
            actual = (float(pair[f"left_{metric}"]), float(pair[f"right_{metric}"]), float(pair[f"delta_{metric}"]))
            if not np.allclose(expected, actual, rtol=0, atol=1e-10):
                raise RuntimeError(f"Paired geometry arithmetic mismatch: {pair['contrast']} {metric}")
    return len(pairs)


def verify_geometry_and_analysis() -> dict:
    output = {}
    receipt_path = DOC / "geometry/geometry_receipt.json"
    analysis_path = DOC / "analysis/analysis_receipt.json"
    if not receipt_path.exists() or not analysis_path.exists():
        raise RuntimeError("Final extension verification requires both geometry and complete analysis receipts")
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt["runs"] != 264 or receipt["used_for_selection"] or receipt["surveyed_ground_truth"]:
            raise RuntimeError("Geometry receipt scope/count mismatch")
        for name, expected in receipt["outputs"].items():
            if sha(DOC / "geometry" / name) != expected:
                raise RuntimeError(f"Geometry output mismatch: {name}")
        with (DOC / "geometry/geometry_run_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 264:
            raise RuntimeError("Geometry run count mismatch")
        output["geometry"] = dict(runs=len(rows), building_rows=receipt["building_rows"],
                                  receipt_sha256=sha(receipt_path))
    analysis_path = DOC / "analysis/analysis_receipt.json"
    if analysis_path.exists():
        receipt = read_json(analysis_path)
        for name, expected in receipt["outputs"].items():
            if sha(DOC / "analysis" / name) != expected:
                raise RuntimeError(f"Analysis output mismatch: {name}")
        if (receipt["method_run_records"] != 264 or receipt["paired_radiometric_rows"] != 360
                or receipt["paired_geometry_rows"] != 360 or not receipt.get("geometry_complete")):
            raise RuntimeError("Analysis count or geometry-completeness mismatch")
        paired_geometry_rows = verify_geometry_pairs()
        output["analysis"] = dict(receipt_sha256=sha(analysis_path), outputs=len(receipt["outputs"]),
                                  independently_recomputed_geometry_pairs=paired_geometry_rows)
    return output


def verify_old_package() -> dict:
    directory = ROOT / "paper/final_submission_20261116/submission"
    checksums = read_json(directory / "SHA256SUMS.json")
    for name, expected in checksums.items():
        if sha(directory / name) != expected:
            raise RuntimeError(f"Frozen submission candidate changed: {name}")
    return dict(files_verified=len(checksums), unchanged=True)


def main() -> None:
    report = dict(status="PASS", models_and_data=verify_models_and_data())
    report["selection_and_final"] = verify_selection_and_final()
    report["evaluation"] = verify_evaluation()
    report["registration"] = verify_registration()
    report["postevaluation"] = verify_geometry_and_analysis()
    report["frozen_submission_package"] = verify_old_package()
    report["author_approval"] = "NOT_AUTHOR_APPROVED"
    report["prospective_blind_validation"] = False
    report["surveyed_geometric_accuracy"] = False
    path = DOC / "extension_verification.json"
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
