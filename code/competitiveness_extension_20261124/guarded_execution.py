"""Guarded execution/resume wrapper for the already-registered scientific module.

This wrapper adds identity and ordering checks without changing model, data,
optimisation, random-stream, or scoring functions in the executed module.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
for trusted in (str(CODE), str(ROOT / "paper/research_reset_20261113"),
                str(ROOT / "code/final_uav_budget_20261116")):
    if trusted not in sys.path:
        sys.path.insert(0, trusted)

import extension_experiment as experiment  # noqa: E402
import run_building_pilot as scau  # noqa: E402
import verify_extension as verifier  # noqa: E402


def validate_existing() -> dict:
    """Validate every existing training result before any reuse or continuation."""
    candidate_runs = 0
    final_runs = 0
    for cell in experiment.cells():
        directory = experiment.cell_dir(cell)
        if not directory.exists():
            continue
        data, _ = experiment.load_region(cell["region"], cell["task"])
        ids = experiment.budget_ids(data, cell["region"], cell["sampling_seed"])
        for family in experiment.FAMILIES:
            for learning_rate in experiment.LRS:
                path = directory / f"{family}_select_lr{learning_rate:g}/result.json"
                if not path.exists():
                    continue
                result = experiment.read_json(path)
                verifier.assert_cell_identity(result, cell, path)
                if (result["family"] != family or result["fit_ids"] != ids[:24]
                        or result["inner_validation_ids"] != ids[24:]
                        or result["learning_rate"] != learning_rate or result["steps"] != 2000
                        or result["optimisation_seed"] != experiment.SELECTION_SEED
                        or len(result["validation"]) != 3):
                    raise RuntimeError(f"Existing candidate identity mismatch: {path}")
                for step in experiment.STEPS:
                    checkpoint = path.parent / f"step_{step}.pt"
                    if verifier.sha(checkpoint) != result["checkpoints"][str(step)]:
                        raise RuntimeError(f"Existing candidate checkpoint mismatch: {checkpoint}")
                candidate_runs += 1
            for seed in experiment.OPT_SEEDS:
                path = directory / f"{family}_seed{seed}/result.json"
                if not path.exists():
                    continue
                selection_path = directory / f"selection_{family}.json"
                fsgr_path = directory / "selection_fsgr.json"
                if not selection_path.exists() or not fsgr_path.exists():
                    raise RuntimeError(f"Final run predates required selections: {path}")
                if fsgr_path.stat().st_mtime_ns > path.stat().st_mtime_ns:
                    raise RuntimeError(f"Final run predates frozen FSGR gates: {path}")
                selected = experiment.read_json(selection_path)["selected"]
                result = experiment.read_json(path)
                verifier.assert_cell_identity(result, cell, path)
                if (result["family"] != family or result["fit_ids"] != ids
                        or result["inner_validation_ids"] is not None
                        or result["learning_rate"] != selected["learning_rate"]
                        or result["steps"] != selected["step"] or result["optimisation_seed"] != seed):
                    raise RuntimeError(f"Existing final identity mismatch: {path}")
                checkpoint = path.parent / f"step_{result['steps']}.pt"
                if verifier.sha(checkpoint) != result["checkpoints"][str(result["steps"])]:
                    raise RuntimeError(f"Existing final checkpoint mismatch: {checkpoint}")
                final_runs += 1
        allowed = {f"{family}_select_lr{learning_rate:g}" for family in experiment.FAMILIES
                   for learning_rate in experiment.LRS}
        allowed |= {f"{family}_seed{seed}" for family in experiment.FAMILIES for seed in experiment.OPT_SEEDS}
        for path in directory.rglob("result.json"):
            if path.parent.name not in allowed:
                raise RuntimeError(f"Unregistered result location: {path}")
    return dict(candidate_runs=candidate_runs, final_runs=final_runs)


def guarded_final() -> None:
    experiment.init_manifest()
    print("PREEXISTING", validate_existing(), flush=True)
    missing = []
    for cell in experiment.cells():
        for name in ("selection_cmcnn.json", "selection_cmrrdb.json", "selection_fsgr.json"):
            if not (experiment.cell_dir(cell) / name).exists():
                missing.append(str(experiment.cell_dir(cell) / name))
    if missing:
        raise RuntimeError(f"Final refitting is blocked until all gates are frozen: {len(missing)} missing; {missing[0]}")
    experiment.final_training()
    print("VALIDATED FINAL", validate_existing(), flush=True)


def validate_existing_evaluation(cell: dict, gate_path: Path) -> None:
    path = experiment.cell_dir(cell) / "evaluation.json"
    if not path.exists():
        return
    payload = experiment.read_json(path)
    if (payload["evaluation_gate_sha256"] != verifier.sha(gate_path) or len(payload["results"]) != 11
            or path.stat().st_mtime_ns < gate_path.stat().st_mtime_ns):
        raise RuntimeError(f"Existing evaluation provenance mismatch: {path}")
    for result in payload["results"]:
        verifier.assert_cell_identity(result, cell, path)
        summary = scau.summarize(result["rows"])
        for key, value in summary.items():
            if not verifier.close(value, result[key]):
                raise RuntimeError(f"Existing evaluation summary mismatch: {path} {key}")
        if result["method"] in ("cmcnn", "cmrrdb", "fsgr"):
            family = "cmcnn" if result["method"] == "fsgr" else result["method"]
            run_path = experiment.cell_dir(cell) / f"{family}_seed{result['optimisation_seed']}/result.json"
            run = experiment.read_json(run_path)
            if (run["optimisation_seed"] != result["optimisation_seed"]
                    or run["learning_rate"] != result["learning_rate"] or run["steps"] != result["steps"]
                    or run["checkpoints"][str(run["steps"])] != result["checkpoint_sha256"]):
                raise RuntimeError(f"Existing evaluation/run mismatch: {path} {result['method']}")


def guarded_evaluate() -> None:
    experiment.init_manifest()
    counts = validate_existing()
    if counts["final_runs"] != 144:
        raise RuntimeError(f"Expected 144 final runs, found {counts['final_runs']}")
    verifier.verify_selection_and_final()
    gate_path = experiment.OUT / "evaluation_gate.json"
    if gate_path.exists():
        gate = experiment.read_json(gate_path)
        if gate["status"] != "PASS" or gate["cells"] != 24:
            raise RuntimeError("Existing evaluation gate is invalid")
        final_mtimes = [(experiment.cell_dir(cell) / f"{family}_seed{seed}/result.json").stat().st_mtime_ns
                        for cell in experiment.cells() for family in experiment.FAMILIES
                        for seed in experiment.OPT_SEEDS]
        if max(final_mtimes) > gate_path.stat().st_mtime_ns:
            raise RuntimeError("Existing gate predates final training")
    else:
        preexisting = [experiment.cell_dir(cell) / "evaluation.json" for cell in experiment.cells()
                       if (experiment.cell_dir(cell) / "evaluation.json").exists()]
        if preexisting:
            raise RuntimeError(f"Evaluation exists before its gate: {preexisting[0]}")
        experiment.assert_complete()
    for cell in experiment.cells():
        validate_existing_evaluation(cell, gate_path)
    for cell in experiment.cells():
        experiment.evaluate_cell(cell)
        validate_existing_evaluation(cell, gate_path)
    records = []
    for cell in experiment.cells():
        records.extend(experiment.read_json(experiment.cell_dir(cell) / "evaluation.json")["results"])
    if len(records) != 264:
        raise RuntimeError("Evaluation count mismatch")
    result_path = experiment.OUT / "results.json"
    if result_path.exists():
        existing = experiment.read_json(result_path)
        if existing["results"] != records or existing["evaluation_gate_sha256"] != verifier.sha(gate_path):
            raise RuntimeError("Existing aggregate result mismatch")
    else:
        experiment.write_json(result_path, dict(results=records, cells=24, records=264,
                                               protocol_sha256=verifier.sha(experiment.PROTOCOL),
                                               code_sha256=verifier.sha(Path(experiment.__file__)),
                                               models_sha256=verifier.sha(CODE / "models.py"),
                                               manifest_sha256=verifier.sha(experiment.OUT / "protocol_manifest.json"),
                                               evaluation_gate_sha256=verifier.sha(gate_path)))
    verifier.verify_evaluation()
    print("GUARDED EVALUATION COMPLETE", len(records), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("validate", "final", "evaluate"))
    args = parser.parse_args()
    if args.command == "validate":
        print(json.dumps(validate_existing(), indent=2))
    elif args.command == "final":
        guarded_final()
    else:
        guarded_evaluate()


if __name__ == "__main__":
    main()
