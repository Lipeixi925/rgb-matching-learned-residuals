"""Addendum: long-schedule EDSR control, RCAN baseline, bootstrap inputs.

Runs only new addendum cells. Existing v1 baseline and four-region extension
outputs are read-only.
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

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
V1_CODE = ROOT / "code/published_baselines_20261127"
for trusted in (str(CODE), str(V1_CODE)):
    if trusted not in sys.path:
        sys.path.insert(0, trusted)

import baseline_experiment as v1  # noqa: E402
import sr_models  # noqa: E402
import addendum_models  # noqa: E402

OUT = ROOT / "runs/published_baselines_addendum_20261129"
DOC = ROOT / "paper/published_baselines_addendum_20261129"
PROTOCOL = DOC / "ADDENDUM_PROTOCOL_v2.md"
V1_OUT = ROOT / "runs/published_baselines_20261127"
V1_DOC = ROOT / "paper/published_baselines_20261127"
EXT_OUT = ROOT / "runs/competitiveness_extension_20261124"
LONG_CELLS = [dict(region="SCAU", task="real", sampling_seed=20261113, budget=32),
              dict(region="Beigen", task="real", sampling_seed=20261113, budget=32)]
RCAN_CELLS = [dict(region=region, task=task, sampling_seed=20261113, budget=32)
              for region in ("SCAU", "Beigen", "Harlem", "Steinhatchee")
              for task in ("real", "controlled")]
LRS = (0.0001, 0.0003, 0.001)
CHECKPOINTS = (500, 1000, 2000, 4000)
LONG_LR = 0.0001
LONG_CHECKPOINTS = (1000, 2000, 4000, 8000, 12000, 16000, 20000)
LONG_STEPS = 20000
OPT_SEEDS = (42, 43, 44)
SELECTION_SEED = 42


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object, *, replace: bool = False) -> None:
    if path.exists() and not replace:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def set_deterministic() -> None:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_all(seed: int) -> None:
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cell_dir(cell: dict) -> Path:
    return OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n{cell['budget']}"


def make_family(family: str) -> torch.nn.Module:
    if family == "edsr":
        return sr_models.make_model("edsr")
    if family == "rcan":
        return addendum_models.make_model()
    raise ValueError(family)


def family_counts(family: str, model: torch.nn.Module) -> dict:
    if family == "edsr":
        return dict(parameters=sr_models.parameter_count(model),
                    convolution_macs=sr_models.convolution_macs(model, "edsr"))
    return dict(parameters=addendum_models.parameter_count(model),
                convolution_macs=addendum_models.convolution_macs(model))


def infer(model, arrays: dict, ids: list[str]) -> list[np.ndarray]:
    predictions = []
    model.eval()
    with torch.inference_mode():
        for bid in ids:
            x = torch.tensor(arrays[bid]["l"][None], device="cuda")
            predictions.append(model(x)[0].clamp(0, 1).cpu().numpy())
    return predictions


def train(family: str, cell: dict, ids: list[str], validation_ids: list[str] | None,
          learning_rate: float, steps: int, checkpoints: tuple[int, ...],
          optimisation_seed: int, destination: Path) -> dict:
    result_path = destination / "result.json"
    if result_path.exists():
        return read_json(result_path)
    if destination.exists():
        raise FileExistsError(f"Incomplete run requires manual review: {destination}")
    destination.mkdir(parents=True)
    _, arrays = v1.ext.load_region(cell["region"], cell["task"])
    set_deterministic()
    seed_all(optimisation_seed)
    model = make_family(family).cuda()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    X = torch.tensor(np.stack([arrays[bid]["l"] for bid in ids]), device="cuda")
    Y = torch.tensor(np.stack([arrays[bid]["y"] for bid in ids]), device="cuda")
    M = torch.tensor(np.stack([arrays[bid]["m"] for bid in ids])[:, None], device="cuda")
    history, validation, hashes = [], [], {}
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
            if step % 1000 == 0 or step == steps:
                history.append(dict(step=step, batch_loss=float(loss.detach()), seconds=time.time() - start))
            if step in checkpoints:
                model.eval()
                checkpoint = destination / f"step_{step}.pt"
                torch.save(model.state_dict(), checkpoint)
                hashes[str(step)] = sha(checkpoint)
                if validation_ids is not None:
                    predictions = infer(model, arrays, validation_ids)
                    rows, summary = v1.ext.score_ids(predictions, arrays, validation_ids)
                    validation.append(dict(step=step, rows=rows, **summary))
    except RuntimeError as failure:
        status, error = "FAILED_NONFINITE_OR_RUNTIME", str(failure)
    counts = family_counts(family, model)
    result = dict(family=family, **cell, fit_ids=ids, inner_validation_ids=validation_ids,
                  learning_rate=learning_rate, steps=steps, optimisation_seed=optimisation_seed,
                  batch_size=8, history=history, validation=validation, checkpoints=hashes,
                  status=status, error=error, **counts,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), seconds=time.time() - start,
                  torch=torch.__version__, cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(),
                  deterministic=True, protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                  models_sha256=sha(CODE / "addendum_models.py"))
    write_json(result_path, result)
    print("TRAINED", family, cell["region"], cell["task"], optimisation_seed,
          learning_rate, steps, status, round(result["seconds"], 2), flush=True)
    del model, optimiser, X, Y, M
    torch.cuda.empty_cache()
    return result


def init_manifest() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for required in (V1_DOC / "verification.json", V1_OUT / "results.json", EXT_OUT / "results.json"):
        if not required.exists():
            raise FileNotFoundError(required)
    value = dict(
        protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
        models_sha256=sha(CODE / "addendum_models.py"),
        v1_protocol_sha256=sha(V1_DOC / "BASELINE_PROTOCOL_v1.md"),
        v1_verification_sha256=sha(V1_DOC / "verification.json"),
        v1_results_sha256=sha(V1_OUT / "results.json"),
        extension_results_sha256=sha(EXT_OUT / "results.json"),
        long_cells=LONG_CELLS, rcan_cells=RCAN_CELLS,
        long_schedule=dict(learning_rate=LONG_LR, steps=LONG_STEPS, checkpoints=list(LONG_CHECKPOINTS)),
        rcan_schedule=dict(learning_rates=list(LRS), checkpoints=list(CHECKPOINTS)),
        optimisation_seeds=list(OPT_SEEDS), selection_seed=SELECTION_SEED,
        model_check={"rcan": addendum_models.self_check()["rcan"]},
        model_check_edsr={"parameters": sr_models.EXPECTED["edsr"]["parameters"],
                          "convolution_macs": sr_models.EXPECTED["edsr"]["convolution_macs"]},
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    path = OUT / "protocol_manifest.json"
    if path.exists():
        old = read_json(path)
        dynamic = ("created_utc",)
        canonical = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        if {k: v for k, v in old.items() if k not in dynamic} != {k: v for k, v in canonical.items() if k not in dynamic}:
            raise RuntimeError("Addendum protocol/code/model mismatch; do not mix versions")
    else:
        write_json(path, value)
    write_json(DOC / "model_and_environment_check.json", value, replace=True)
    print("MANIFEST PASS", len(LONG_CELLS), "long cells", len(RCAN_CELLS), "RCAN cells", flush=True)


def select_long() -> None:
    init_manifest()
    for cell in LONG_CELLS:
        data, arrays = v1.ext.load_region(cell["region"], cell["task"])
        ids = v1.ext.budget_ids(data, cell["region"], cell["sampling_seed"])
        fit_ids, validation_ids = ids[:24], ids[24:]
        destination = cell_dir(cell) / "edsr_long_select"
        result = train("edsr", cell, fit_ids, validation_ids, LONG_LR, LONG_STEPS,
                       LONG_CHECKPOINTS, SELECTION_SEED, destination)
        if result["status"] != "PASS":
            raise RuntimeError(result["error"])
        best = max(result["validation"], key=lambda row: (row["macro_psnr"], -row["step"], -LONG_LR))
        path = cell_dir(cell) / "selection_edsr_long.json"
        if path.exists():
            old = read_json(path)
            if old["selected"] != best:
                raise RuntimeError(f"Existing long selection differs: {path}")
            continue
        write_json(path, dict(family="edsr", kind="long_schedule", **cell, fit_ids=fit_ids,
                              inner_validation_ids=validation_ids,
                              candidates=[dict(step=row["step"], macro_psnr=row["macro_psnr"],
                                               pooled_psnr=row["pooled_psnr"],
                                               macro_gradient_mse=row["macro_gradient_mse"],
                                               checkpoint_sha256=result["checkpoints"][str(row["step"])])
                                          for row in result["validation"]],
                              selected=dict(step=best["step"], macro_psnr=best["macro_psnr"]),
                              learning_rate=LONG_LR, selection_metric="inner_validation_macro_psnr",
                              protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                              models_sha256=sha(CODE / "addendum_models.py")))
        print("LONG SELECTED", cell["region"], best["step"], best["macro_psnr"], flush=True)


def final_long() -> None:
    init_manifest()
    for cell in LONG_CELLS:
        data, arrays = v1.ext.load_region(cell["region"], cell["task"])
        ids = v1.ext.budget_ids(data, cell["region"], cell["sampling_seed"])
        selection = read_json(cell_dir(cell) / "selection_edsr_long.json")
        step = selection["selected"]["step"]
        for seed in OPT_SEEDS:
            train("edsr", cell, ids, None, LONG_LR, step, (step,), seed, cell_dir(cell) / f"edsr_long_seed{seed}")


def select_rcan() -> None:
    init_manifest()
    for cell in RCAN_CELLS:
        data, arrays = v1.ext.load_region(cell["region"], cell["task"])
        ids = v1.ext.budget_ids(data, cell["region"], cell["sampling_seed"])
        fit_ids, validation_ids = ids[:24], ids[24:]
        candidates, failures = [], []
        for learning_rate in LRS:
            destination = cell_dir(cell) / f"rcan_select_lr{learning_rate:g}"
            result = train("rcan", cell, fit_ids, validation_ids, learning_rate, max(CHECKPOINTS),
                           CHECKPOINTS, SELECTION_SEED, destination)
            if result["status"] != "PASS":
                failures.append(dict(learning_rate=learning_rate, error=result["error"]))
                continue
            for row in result["validation"]:
                candidates.append(dict(learning_rate=learning_rate, step=row["step"],
                                       macro_psnr=row["macro_psnr"], pooled_psnr=row["pooled_psnr"],
                                       macro_gradient_mse=row["macro_gradient_mse"],
                                       checkpoint_sha256=result["checkpoints"][str(row["step"])]))
        best = (max(candidates, key=lambda row: (row["macro_psnr"], -row["step"], -row["learning_rate"]))
                if candidates else None)
        path = cell_dir(cell) / "selection_rcan.json"
        if path.exists():
            old = read_json(path)
            if old["candidates"] != candidates or old["selected"] != best:
                raise RuntimeError(f"Existing RCAN selection differs: {path}")
            continue
        write_json(path, dict(family="rcan", kind="modern_baseline", **cell, fit_ids=fit_ids,
                              inner_validation_ids=validation_ids, candidates=candidates,
                              failures=failures, selected=best,
                              selection_metric="inner_validation_macro_psnr",
                              protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                              models_sha256=sha(CODE / "addendum_models.py")))
        print("RCAN SELECTED", cell["region"], cell["task"], best["learning_rate"] if best else None,
              best["step"] if best else None, flush=True)


def final_rcan() -> None:
    init_manifest()
    for cell in RCAN_CELLS:
        data, arrays = v1.ext.load_region(cell["region"], cell["task"])
        ids = v1.ext.budget_ids(data, cell["region"], cell["sampling_seed"])
        selection = read_json(cell_dir(cell) / "selection_rcan.json")
        chosen = selection["selected"]
        if chosen is None:
            raise RuntimeError(f"No RCAN selection: {cell_dir(cell)}")
        for seed in OPT_SEEDS:
            train("rcan", cell, ids, None, chosen["learning_rate"], chosen["step"],
                  (chosen["step"],), seed, cell_dir(cell) / f"rcan_seed{seed}")


def assert_complete() -> None:
    missing = []
    for cell in LONG_CELLS:
        directory = cell_dir(cell)
        selection = directory / "selection_edsr_long.json"
        if not selection.exists():
            missing.append(str(selection)); continue
        step = read_json(selection)["selected"]["step"]
        for seed in OPT_SEEDS:
            result = directory / f"edsr_long_seed{seed}" / "result.json"
            if not result.exists():
                missing.append(str(result)); continue
            run = read_json(result)
            if run["status"] != "PASS" or not (result.parent / f"step_{step}.pt").exists():
                missing.append(str(result))
    for cell in RCAN_CELLS:
        directory = cell_dir(cell)
        selection = directory / "selection_rcan.json"
        if not selection.exists() or read_json(selection)["selected"] is None:
            missing.append(str(selection)); continue
        step = read_json(selection)["selected"]["step"]
        for seed in OPT_SEEDS:
            result = directory / f"rcan_seed{seed}" / "result.json"
            if not result.exists():
                missing.append(str(result)); continue
            run = read_json(result)
            if run["status"] != "PASS" or not (result.parent / f"step_{step}.pt").exists():
                missing.append(str(result))
    if missing:
        raise RuntimeError(f"Addendum evaluation gate: {len(missing)} missing; first: {missing[0]}")
    write_json(OUT / "evaluation_gate.json", dict(status="PASS", long_cells=len(LONG_CELLS),
                                                  rcan_cells=len(RCAN_CELLS), protocol_sha256=sha(PROTOCOL)))


def evaluate_cell(cell: dict, kind: str) -> dict:
    data, arrays = v1.ext.load_region(cell["region"], cell["task"])
    ids = v1.ext.evaluation_ids(data)
    if kind == "long":
        selection = read_json(cell_dir(cell) / "selection_edsr_long.json")
        step = selection["selected"]["step"]
        runs = [(seed, f"edsr_long_seed{seed}") for seed in OPT_SEEDS]
        family = "edsr"
    else:
        selection = read_json(cell_dir(cell) / "selection_rcan.json")
        step = selection["selected"]["step"]
        runs = [(seed, f"rcan_seed{seed}") for seed in OPT_SEEDS]
        family = "rcan"
    model = make_family(family).cuda()
    records = []
    for seed, name in runs:
        run_path = cell_dir(cell) / name / "result.json"
        run = read_json(run_path)
        checkpoint = run_path.parent / f"step_{step}.pt"
        if sha(checkpoint) != run["checkpoints"][str(run["steps"])]:
            raise RuntimeError(f"Checkpoint changed: {checkpoint}")
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cuda"))
        predictions = infer(model, arrays, ids)
        rows, summary = v1.ext.score_ids(predictions, arrays, ids)
        records.append(dict(kind=kind, family=family, **cell, method=family,
                            optimisation_seed=seed, learning_rate=run["learning_rate"],
                            steps=run["steps"], checkpoint_sha256=run["checkpoints"][str(run["steps"])],
                            evaluation=("development" if cell["region"] in ("SCAU", "Beigen")
                                        else "retrospective_external"),
                            evaluation_ids=ids, rows=rows, **summary))
    del model
    torch.cuda.empty_cache()
    return dict(**cell, kind=kind, evaluation_ids=ids, results=records)


def evaluate() -> None:
    init_manifest()
    assert_complete()
    all_records = []
    for cell in LONG_CELLS:
        output = cell_dir(cell) / "evaluation_long.json"
        if not output.exists():
            write_json(output, evaluate_cell(cell, "long"))
        all_records.extend(read_json(output)["results"])
    for cell in RCAN_CELLS:
        output = cell_dir(cell) / "evaluation_rcan.json"
        if not output.exists():
            write_json(output, evaluate_cell(cell, "rcan"))
        all_records.extend(read_json(output)["results"])
    if len(all_records) != 30:
        raise RuntimeError(f"Expected 30 addendum records, found {len(all_records)}")
    write_json(OUT / "results.json", dict(results=all_records, records=30,
                                          protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                                          manifest_sha256=sha(OUT / "protocol_manifest.json"),
                                          evaluation_gate_sha256=sha(OUT / "evaluation_gate.json")))
    print("ADDENDUM EVALUATION COMPLETE", len(all_records), flush=True)


def extension_rows(cell: dict) -> dict:
    path = EXT_OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n{cell['budget']}/evaluation.json"
    results = read_json(path)["results"]
    affine = next(row for row in results if row["method"] == "affine")
    cmcnn = {row["optimisation_seed"]: row for row in results if row["method"] == "cmcnn"}
    return dict(affine=affine, cmcnn=cmcnn)


def summarize() -> None:
    records = read_json(OUT / "results.json")["results"]
    analysis = DOC / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    long_rows, rcan_rows, delta_rows = [], [], []
    for record in records:
        cell = {key: record[key] for key in ("region", "task", "sampling_seed", "budget")}
        source = extension_rows(cell)
        row = dict(kind=record["kind"], region=record["region"], task=record["task"],
                   sampling_seed=record["sampling_seed"], family=record["family"],
                   optimisation_seed=record["optimisation_seed"], macro_psnr=record["macro_psnr"],
                   pooled_psnr=record["pooled_psnr"], macro_gradient_mse=record["macro_gradient_mse"])
        (long_rows if record["kind"] == "long" else rcan_rows).append(row)
        baseline = {item["id"]: item for item in record["rows"]}
        for contrast, reference in (("affine", source["affine"]),
                                    ("cmcnn", source["cmcnn"][record["optimisation_seed"]])):
            paired = {item["id"]: item for item in reference["rows"]}
            macro = [baseline[bid]["psnr"] - paired[bid]["psnr"] for bid in baseline]
            gradient = [baseline[bid]["gradient_mse"] - paired[bid]["gradient_mse"] for bid in baseline]
            total_b = sum(baseline[bid]["mse"] * baseline[bid]["pixels"] for bid in baseline)
            total_p = sum(paired[bid]["mse"] * paired[bid]["pixels"] for bid in baseline)
            weight = sum(baseline[bid]["pixels"] for bid in baseline)
            delta_rows.append(dict(kind=record["kind"], region=record["region"], task=record["task"],
                                   sampling_seed=record["sampling_seed"], family=record["family"],
                                   optimisation_seed=record["optimisation_seed"], contrast=contrast,
                                   delta_macro_psnr=float(np.mean(macro)),
                                   delta_pooled_psnr=float(-10 * np.log10(max(total_b / weight, 1e-12))
                                                           + 10 * np.log10(max(total_p / weight, 1e-12))),
                                   delta_macro_gradient_mse=float(np.mean(gradient))))
    def dump(path, rows):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    dump(analysis / "long_schedule_metrics.csv", long_rows)
    dump(analysis / "rcan_run_metrics.csv", rcan_rows)
    dump(analysis / "addendum_paired_deltas.csv", delta_rows)
    summary_rows = []
    for cell in RCAN_CELLS:
        members = [row for row in delta_rows if row["kind"] == "rcan"
                   and row["region"] == cell["region"] and row["task"] == cell["task"]]
        for contrast in ("affine", "cmcnn"):
            block = [row for row in members if row["contrast"] == contrast]
            values = [row["delta_macro_psnr"] for row in block]
            summary_rows.append(dict(region=cell["region"], task=cell["task"], contrast=contrast,
                                     runs=len(block), mean=float(np.mean(values)),
                                     min=float(np.min(values)), max=float(np.max(values)),
                                     joint=int(sum(1 for row in block if row["delta_macro_psnr"] > 0
                                                   and row["delta_pooled_psnr"] > 0
                                                   and row["delta_macro_gradient_mse"] < 0))))
    dump(analysis / "rcan_summary.csv", summary_rows)
    write_json(DOC / "analysis_receipt.json", dict(
        status="PASS", long_rows=len(long_rows), rcan_rows=len(rcan_rows),
        paired_rows=len(delta_rows), summary_rows=len(summary_rows),
        source_results_sha256=sha(OUT / "results.json"),
        v1_results_sha256=sha(V1_OUT / "results.json"),
        extension_results_sha256=sha(EXT_OUT / "results.json"),
        protocol_sha256=sha(PROTOCOL), no_result_filtering=True))
    print("SUMMARIZED", len(long_rows), len(rcan_rows), len(delta_rows), flush=True)


def smoke() -> None:
    check = addendum_models.self_check()
    set_deterministic()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    seed_all(123)
    model = addendum_models.make_model().cuda()
    x = torch.rand(2, 3, 64, 64, device="cuda")
    target = torch.rand(2, 3, 128, 128, device="cuda")
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-4)
    prediction = model(x)
    loss = (prediction - target).square().mean()
    loss.backward(); optimiser.step()
    receipt = dict(status="PASS", model_check=check, finite_loss=bool(torch.isfinite(loss)),
                   output_shape=list(prediction.shape), scientific_data_accessed=False,
                   evaluation_scores_computed=False, protocol_sha256=sha(PROTOCOL),
                   code_sha256=sha(__file__), models_sha256=sha(CODE / "addendum_models.py"))
    write_json(DOC / "model_smoke_receipt.json", receipt, replace=True)
    print(json.dumps(receipt, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("manifest", "long-select", "long-final", "rcan-select",
                                            "rcan-final", "evaluate", "summarize", "smoke"))
    args = parser.parse_args()
    if args.command == "manifest":
        init_manifest()
    elif args.command == "long-select":
        select_long()
    elif args.command == "long-final":
        final_long()
    elif args.command == "rcan-select":
        select_rcan()
    elif args.command == "rcan-final":
        final_rcan()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "summarize":
        summarize()
    elif args.command == "smoke":
        smoke()


if __name__ == "__main__":
    main()
