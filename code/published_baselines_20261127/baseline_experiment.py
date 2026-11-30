"""Registered published-baseline comparison on the four-region extension cells.

Stages: manifest -> select -> final -> evaluate -> summarize.
The evaluation gate forbids scoring until every registered selection and final
checkpoint exists. Frozen extension results are read for pairing only; they are
never rewritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
EXT_CODE = ROOT / "code/competitiveness_extension_20261124"
for trusted in (str(CODE), str(EXT_CODE)):
    if trusted not in sys.path:
        sys.path.insert(0, trusted)

import extension_experiment as ext  # noqa: E402
from sr_models import (EXPECTED, INPUT_SHAPE, convolution_macs, make_model,  # noqa: E402
                       parameter_count, self_check)

OUT = ROOT / "runs/published_baselines_20261127"
DOC = ROOT / "paper/published_baselines_20261127"
PROTOCOL = DOC / "BASELINE_PROTOCOL_v1.md"
EXT_OUT = ROOT / "runs/competitiveness_extension_20261124"
FAMILIES = ("edsr", "srcnn")
LRS = (0.0001, 0.0003, 0.001)
CHECKPOINTS = (500, 1000, 2000, 4000)
MAX_STEPS = max(CHECKPOINTS)
OPT_SEEDS = (42, 43, 44)
SELECTION_SEED = 42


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
    return ext.cells()


def cell_dir(cell: dict) -> Path:
    return OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n{cell['budget']}"


def set_deterministic() -> None:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_all(seed: int) -> None:
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def baseline_input(family: str, record: dict) -> np.ndarray:
    return record["l"] if family == "edsr" else record["x"]


def infer(model, family: str, arrays: dict, ids: list[str]) -> list[np.ndarray]:
    predictions = []
    model.eval()
    with torch.inference_mode():
        for bid in ids:
            x = torch.tensor(baseline_input(family, arrays[bid])[None], device="cuda")
            predictions.append(model(x)[0].clamp(0, 1).cpu().numpy())
    return predictions


def train_baseline(family: str, cell: dict, ids: list[str], validation_ids: list[str] | None,
                   learning_rate: float, steps: int, checkpoints: tuple[int, ...],
                   optimisation_seed: int, destination: Path) -> dict:
    result_path = destination / "result.json"
    if result_path.exists():
        return read_json(result_path)
    if destination.exists():
        raise FileExistsError(f"Incomplete run requires manual review: {destination}")
    destination.mkdir(parents=True)
    _, arrays = ext.load_region(cell["region"], cell["task"])
    set_deterministic()
    seed_all(optimisation_seed)
    model = make_model(family).cuda()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    X = torch.tensor(np.stack([baseline_input(family, arrays[bid]) for bid in ids]), device="cuda")
    Y = torch.tensor(np.stack([arrays[bid]["y"] for bid in ids]), device="cuda")
    M = torch.tensor(np.stack([arrays[bid]["m"] for bid in ids])[:, None], device="cuda")
    history, validation, checkpoint_hashes = [], [], {}
    start = time.time()
    torch.cuda.reset_peak_memory_stats()
    status, error = "PASS", None
    try:
        for step in range(1, steps + 1):
            model.train()
            indices = torch.randint(len(ids), (8,), device="cuda")
            optimiser.zero_grad(set_to_none=True)
            prediction = model(X[indices])
            loss = (((prediction - Y[indices]).square() * M[indices]).sum((1, 2, 3))
                    / (3 * M[indices].sum((1, 2, 3)))).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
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
                    predictions = infer(model, family, arrays, validation_ids)
                    rows, summary = ext.score_ids(predictions, arrays, validation_ids)
                    validation.append(dict(step=step, rows=rows, **summary))
    except RuntimeError as failure:
        status, error = "FAILED_NONFINITE_OR_RUNTIME", str(failure)
    result = dict(family=family, **cell, fit_ids=ids, inner_validation_ids=validation_ids,
                  learning_rate=learning_rate, steps=steps, optimisation_seed=optimisation_seed,
                  batch_size=8, history=history, validation=validation, checkpoints=checkpoint_hashes,
                  status=status, error=error,
                  parameters=parameter_count(model), expected_parameters=EXPECTED[family]["parameters"],
                  convolution_macs=convolution_macs(model, family),
                  expected_convolution_macs=EXPECTED[family]["convolution_macs"],
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), seconds=time.time() - start,
                  torch=torch.__version__, cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(),
                  deterministic=True, protocol_sha256=sha(PROTOCOL),
                  code_sha256=sha(__file__), models_sha256=sha(CODE / "sr_models.py"))
    write_json(result_path, result)
    print("TRAINED", family, cell["region"], cell["task"], cell["sampling_seed"],
          optimisation_seed, learning_rate, steps, status, round(result["seconds"], 2), flush=True)
    del model, optimiser, X, Y, M
    torch.cuda.empty_cache()
    return result


def init_manifest() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    extension_manifest = EXT_OUT / "protocol_manifest.json"
    if not extension_manifest.exists():
        raise FileNotFoundError("The four-region extension manifest is required for pairing identity")
    check = self_check()
    value = dict(
        protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
        models_sha256=sha(CODE / "sr_models.py"),
        extension_manifest_sha256=sha(extension_manifest),
        extension_protocol_sha256=sha(ROOT / "paper/competitiveness_extension_20261124/EXTENSION_PROTOCOL_v1.md"),
        extension_results_sha256=(sha(EXT_OUT / "results.json") if (EXT_OUT / "results.json").exists() else None),
        cells=cells(), families=FAMILIES, learning_rates=LRS, checkpoints=CHECKPOINTS,
        optimisation_seeds=OPT_SEEDS, selection_seed=SELECTION_SEED,
        comparison_basis="matched supervision budget, not matched compute",
        model_check=check, python=platform.python_version(), torch=torch.__version__,
        cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    path = OUT / "protocol_manifest.json"
    if path.exists():
        old = read_json(path)
        dynamic = ("created_utc",)
        canonical = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        if {k: v for k, v in old.items() if k not in dynamic} != {k: v for k, v in canonical.items() if k not in dynamic}:
            raise RuntimeError("Baseline protocol/code/manifest mismatch; do not mix versions")
    else:
        write_json(path, value)
    write_json(DOC / "model_and_environment_check.json", value, replace=True)
    print("MANIFEST PASS", len(cells()), "cells", flush=True)


def select_family(family: str) -> None:
    if family not in FAMILIES:
        raise ValueError(family)
    init_manifest()
    for cell in cells():
        data, arrays = ext.load_region(cell["region"], cell["task"])
        ids = ext.budget_ids(data, cell["region"], cell["sampling_seed"])
        fit_ids, validation_ids = ids[:24], ids[24:]
        candidates, failures = [], []
        for learning_rate in LRS:
            destination = cell_dir(cell) / f"{family}_select_lr{learning_rate:g}"
            result = train_baseline(family, cell, fit_ids, validation_ids, learning_rate,
                                    MAX_STEPS, CHECKPOINTS, SELECTION_SEED, destination)
            if result["status"] != "PASS":
                failures.append(dict(learning_rate=learning_rate, error=result["error"],
                                     run=str(destination.relative_to(OUT))))
                continue
            for row in result["validation"]:
                candidates.append(dict(learning_rate=learning_rate, step=row["step"],
                                       macro_psnr=row["macro_psnr"], pooled_psnr=row["pooled_psnr"],
                                       macro_gradient_mse=row["macro_gradient_mse"],
                                       run=str(destination.relative_to(OUT)),
                                       checkpoint_sha256=result["checkpoints"][str(row["step"])]))
        best = (max(candidates, key=lambda row: (row["macro_psnr"], -row["step"], -row["learning_rate"]))
                if candidates else None)
        path = cell_dir(cell) / f"selection_{family}.json"
        if path.exists():
            old = read_json(path)
            if old["candidates"] != candidates or old["selected"] != best or old.get("failures") != failures:
                raise RuntimeError(f"Existing selection differs: {path}")
            continue
        write_json(path, dict(family=family, **cell, fit_ids=fit_ids, inner_validation_ids=validation_ids,
                              candidates=candidates, failures=failures, selected=best,
                              selection_metric="inner_validation_macro_psnr",
                              selection_optimisation_seed=SELECTION_SEED,
                              protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                              models_sha256=sha(CODE / "sr_models.py")))
        print("SELECTED", family, cell["region"], cell["task"], cell["sampling_seed"],
              best["learning_rate"] if best else None, best["step"] if best else None,
              best["macro_psnr"] if best else None, flush=True)


def final_training() -> None:
    init_manifest()
    for cell in cells():
        data, arrays = ext.load_region(cell["region"], cell["task"])
        ids = ext.budget_ids(data, cell["region"], cell["sampling_seed"])
        for family in FAMILIES:
            selection = read_json(cell_dir(cell) / f"selection_{family}.json")
            chosen = selection["selected"]
            if chosen is None:
                raise RuntimeError(f"No selected configuration to refit: {cell_dir(cell)} {family}")
            for seed in OPT_SEEDS:
                destination = cell_dir(cell) / f"{family}_seed{seed}"
                train_baseline(family, cell, ids, None, chosen["learning_rate"], chosen["step"],
                               (chosen["step"],), seed, destination)


def assert_complete() -> None:
    missing, failed = [], []
    for cell in cells():
        directory = cell_dir(cell)
        for family in FAMILIES:
            selection_path = directory / f"selection_{family}.json"
            if not selection_path.exists():
                missing.append(str(selection_path))
                continue
            if read_json(selection_path)["selected"] is None:
                failed.append(str(selection_path))
                continue
            for seed in OPT_SEEDS:
                result_path = directory / f"{family}_seed{seed}/result.json"
                if not result_path.exists():
                    missing.append(str(result_path))
                    continue
                result = read_json(result_path)
                if result["status"] != "PASS":
                    failed.append(str(result_path))
                    continue
                checkpoint = result_path.parent / f"step_{result['steps']}.pt"
                if not checkpoint.exists():
                    missing.append(str(checkpoint))
    if missing or failed:
        raise RuntimeError(f"Evaluation gate: {len(missing)} missing, {len(failed)} failed; "
                           f"first: {(missing + failed)[0]}")
    write_json(OUT / "evaluation_gate.json", dict(
        status="PASS", cells=len(cells()), families=list(FAMILIES), final_runs=len(cells()) * len(FAMILIES) * len(OPT_SEEDS),
        evaluation_not_started_before_gate=True, protocol_sha256=sha(PROTOCOL),
        code_sha256=sha(__file__), models_sha256=sha(CODE / "sr_models.py")))


def evaluate_cell(cell: dict) -> None:
    output = cell_dir(cell) / "evaluation.json"
    if output.exists():
        return
    data, arrays = ext.load_region(cell["region"], cell["task"])
    ids = ext.evaluation_ids(data)
    results = []
    for family in FAMILIES:
        model = make_model(family).cuda()
        for seed in OPT_SEEDS:
            run_path = cell_dir(cell) / f"{family}_seed{seed}/result.json"
            run = read_json(run_path)
            checkpoint = run_path.parent / f"step_{run['steps']}.pt"
            if sha(checkpoint) != run["checkpoints"][str(run["steps"])]:
                raise RuntimeError(f"Final checkpoint changed: {checkpoint}")
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cuda"))
            predictions = infer(model, family, arrays, ids)
            rows, summary = ext.score_ids(predictions, arrays, ids)
            results.append(dict(**cell, method=family, optimisation_seed=seed,
                                learning_rate=run["learning_rate"], steps=run["steps"],
                                checkpoint_sha256=run["checkpoints"][str(run["steps"])],
                                evaluation=("development" if cell["region"] in ("SCAU", "Beigen")
                                            else "retrospective_external"),
                                evaluation_ids=ids, rows=rows, **summary))
        del model
        torch.cuda.empty_cache()
    write_json(output, dict(**cell, evaluation_ids=ids, results=results,
                            protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                            models_sha256=sha(CODE / "sr_models.py"),
                            evaluation_gate_sha256=sha(OUT / "evaluation_gate.json")))
    print("EVALUATED", cell["region"], cell["task"], cell["sampling_seed"], len(ids), len(results), flush=True)


def evaluate() -> None:
    init_manifest()
    assert_complete()
    for cell in cells():
        evaluate_cell(cell)
    records = []
    for cell in cells():
        records.extend(read_json(cell_dir(cell) / "evaluation.json")["results"])
    if len(records) != 144:
        raise RuntimeError(f"Expected 144 baseline run records, found {len(records)}")
    write_json(OUT / "results.json", dict(results=records, cells=24, records=144,
                                          protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                                          models_sha256=sha(CODE / "sr_models.py"),
                                          manifest_sha256=sha(OUT / "protocol_manifest.json"),
                                          evaluation_gate_sha256=sha(OUT / "evaluation_gate.json")))
    print("EVALUATION COMPLETE", len(records), flush=True)


SUMMARY_METRICS = ("macro_psnr", "pooled_psnr", "macro_gradient_mse")


def _extension_rows(cell: dict) -> dict:
    path = EXT_OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n{cell['budget']}/evaluation.json"
    results = read_json(path)["results"]
    affine = next(row for row in results if row["method"] == "affine")
    cmcnn = {row["optimisation_seed"]: row for row in results if row["method"] == "cmcnn"}
    return dict(affine=affine, cmcnn=cmcnn)


def summarize() -> None:
    records = read_json(OUT / "results.json")["results"]
    if len(records) != 144:
        raise RuntimeError("results.json is not complete")
    analysis = DOC / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    run_rows, delta_rows, summary_rows = [], [], []
    for record in records:
        cell = {key: record[key] for key in ("region", "task", "sampling_seed", "budget")}
        source = _extension_rows(cell)
        run_rows.append(dict(region=record["region"], task=record["task"],
                             sampling_seed=record["sampling_seed"], family=record["method"],
                             optimisation_seed=record["optimisation_seed"], evaluation=record["evaluation"],
                             learning_rate=record["learning_rate"], steps=record["steps"],
                             macro_psnr=record["macro_psnr"], pooled_psnr=record["pooled_psnr"],
                             macro_gradient_mse=record["macro_gradient_mse"]))
        baseline = {row["id"]: row for row in record["rows"]}
        for contrast, reference in (("affine", source["affine"]),
                                    ("cmcnn", source["cmcnn"][record["optimisation_seed"]])):
            paired = {row["id"]: row for row in reference["rows"]}
            deltas = []
            for bid in baseline:
                deltas.append(dict(
                    macro_psnr=baseline[bid]["psnr"] - paired[bid]["psnr"],
                    pooled_weight=baseline[bid]["pixels"],
                    gradient_mse=baseline[bid]["gradient_mse"] - paired[bid]["gradient_mse"]))
            macro = float(np.mean([row["macro_psnr"] for row in deltas]))
            gradient = float(np.mean([row["gradient_mse"] for row in deltas]))

            def pooled(rows: dict) -> float:
                total = sum(row["mse"] * row["pixels"] for row in rows.values())
                weight = sum(row["pixels"] for row in rows.values())
                return float(-10 * np.log10(max(total / weight, 1e-12)))

            delta_rows.append(dict(region=record["region"], task=record["task"],
                                   sampling_seed=record["sampling_seed"], family=record["method"],
                                   optimisation_seed=record["optimisation_seed"], contrast=contrast,
                                   delta_macro_psnr=macro,
                                   delta_pooled_psnr=pooled(baseline) - pooled(paired),
                                   delta_macro_gradient_mse=gradient))
    for cell in cells():
        for family in FAMILIES:
            block = [row for row in delta_rows if row["region"] == cell["region"] and row["task"] == cell["task"]
                     and row["sampling_seed"] == cell["sampling_seed"] and row["family"] == family]
            run_block = [row for row in run_rows if row["region"] == cell["region"] and row["task"] == cell["task"]
                         and row["sampling_seed"] == cell["sampling_seed"] and row["family"] == family]
            macro_values = [row["delta_macro_psnr"] for row in block if row["contrast"] == "affine"]
            run_macro = [row["macro_psnr"] for row in run_block]

            def joint(contrast: str) -> int:
                return int(sum(1 for row in block if row["contrast"] == contrast
                               and row["delta_macro_psnr"] > 0 and row["delta_pooled_psnr"] > 0
                               and row["delta_macro_gradient_mse"] < 0))

            summary_rows.append(dict(
                region=cell["region"], task=cell["task"], sampling_seed=cell["sampling_seed"], family=family,
                runs=len(run_block), macro_psnr_mean=float(np.mean(run_macro)),
                macro_psnr_min=float(np.min(run_macro)), macro_psnr_max=float(np.max(run_macro)),
                delta_affine_mean=float(np.mean(macro_values)),
                delta_affine_min=float(np.min(macro_values)), delta_affine_max=float(np.max(macro_values)),
                joint_favourable_affine=joint("affine"), joint_favourable_cmcnn=joint("cmcnn")))
    with (analysis / "baseline_run_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run_rows[0]))
        writer.writeheader(); writer.writerows(run_rows)
    with (analysis / "paired_deltas.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(delta_rows[0]))
        writer.writeheader(); writer.writerows(delta_rows)
    with (analysis / "baseline_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)
    write_json(analysis / "compute_comparison.json", dict(
        baselines=EXPECTED, residual_model=read_json(EXT_OUT / "protocol_manifest.json")["model_check"],
        comparison_basis="matched supervision budget, not matched compute",
        input_shapes={key: list(value) for key, value in INPUT_SHAPE.items()}))
    write_json(DOC / "analysis_receipt.json", dict(
        status="PASS", runs=len(run_rows), paired_rows=len(delta_rows), summary_rows=len(summary_rows),
        source_results_sha256=sha(OUT / "results.json"),
        extension_results_sha256=sha(EXT_OUT / "results.json"),
        protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
        no_result_filtering=True, new_training_after_freeze=False))
    print("SUMMARIZED", len(run_rows), len(delta_rows), len(summary_rows), flush=True)


def smoke() -> None:
    check = self_check()
    set_deterministic()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the registered training environment")
    records = {}
    for family in FAMILIES:
        seed_all(123)
        model = make_model(family).cuda()
        x = torch.rand(2, 3, 64, 64, device="cuda") if family == "edsr" else torch.rand(2, 3, 128, 128, device="cuda")
        target = torch.rand(2, 3, 128, 128, device="cuda")
        mask = torch.ones(2, 1, 128, 128, device="cuda")
        optimiser = torch.optim.Adam(model.parameters(), lr=0.0001)
        prediction = model(x)
        loss = ((prediction - target).square() * mask).mean()
        loss.backward()
        optimiser.step()
        records[family] = dict(output_shape=list(prediction.shape), finite_loss=bool(torch.isfinite(loss)),
                               backward_and_optimizer_step=True)
        del model, x, target, mask, prediction, loss, optimiser
        torch.cuda.empty_cache()
    receipt = dict(status="PASS", model_check=check, training_smoke=records,
                   scientific_data_accessed=False, evaluation_scores_computed=False,
                   protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                   models_sha256=sha(CODE / "sr_models.py"))
    write_json(DOC / "model_smoke_receipt.json", receipt, replace=True)
    print(json.dumps(receipt, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("manifest", "select", "final", "evaluate", "summarize", "smoke"))
    parser.add_argument("argument", nargs="?")
    args = parser.parse_args()
    if args.command == "manifest":
        init_manifest()
    elif args.command == "select":
        select_family(args.argument)
    elif args.command == "final":
        final_training()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "summarize":
        summarize()
    elif args.command == "smoke":
        smoke()


if __name__ == "__main__":
    main()
