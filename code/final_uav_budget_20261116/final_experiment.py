"""Deterministic, budget-internal model selection for the final UAV/SR study.

Stages are deliberately separated: select -> final -> evaluate -> verify.
No development-evaluation or locked-test score is computed before `evaluate`.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("BUILDING_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
LEGACY = ROOT / "paper/research_reset_20261113"
sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(ROOT / "code/M2_roof_sr"))
import run_building_pilot as scau  # noqa: E402
import beigen_pilot as beigen  # noqa: E402
from network_rrdb import RRDBNet  # noqa: E402

OUT = ROOT / "runs/final_uav_budget_20261116"
DOC = ROOT / "paper/final_submission_20261116"
PROTOCOL = DOC / "FROZEN_ANALYSIS_PROTOCOL.md"
SEEDS = (20261113, 20261114, 20261115)
OPT_SEEDS = (42, 43, 44)
BUDGETS = (4, 8, 16, 32)
REGIONS = ("SCAU", "Beigen")
TASKS = ("real", "controlled")
TINY_LRS = (0.0001, 0.0003, 0.001)
TINY_STEPS = (500, 1000, 2000)
RRDB_LRS = (0.00005, 0.0002)
RRDB_STEPS = (500, 2000, 4000)
RIDGE_LAMBDAS = (0.000001, 0.0001, 0.001, 0.01, 0.1)


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object, *, replace: bool = False) -> None:
    if path.exists() and not replace:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> object:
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


def cells() -> list[dict]:
    return [dict(region=region, task=task, sampling_seed=seed, budget=n)
            for region in REGIONS for task in TASKS for seed in SEEDS for n in BUDGETS]


def has_rrdb(cell: dict) -> bool:
    return ((cell["task"] == "real" and cell["budget"] in (4, 32))
            or (cell["task"] == "controlled" and cell["budget"] == 32))


def cell_dir(cell: dict) -> Path:
    return OUT / f"{cell['region']}_{cell['task']}_s{cell['sampling_seed']}_n{cell['budget']}"


@functools.lru_cache(maxsize=4)
def load_region(region: str, task: str):
    loader = scau.arrays if region == "SCAU" else beigen.arrays
    resolver = scau.pair_path if region == "SCAU" else beigen.pair_path
    data, a = loader("real" if task == "real" else "synthetic")
    for row in data["rows"]:
        with np.load(resolver(row)) as z:
            target = z["hr"].copy()
            a[row["id"]]["l"] = z["lr"].copy() if task == "real" else scau.pool(target, 2)
            a[row["id"]]["m"] = a[row["id"]]["m"].astype(bool)
    return data, a


def budget_ids(data: dict, sampling_seed: int, n: int) -> list[str]:
    ids = list(data["budgets"][str(sampling_seed)]["32"][:n])
    assert len(ids) == n and len(set(ids)) == n
    return ids


def split_ids(ids: list[str]) -> tuple[list[str], list[str]]:
    nval = max(1, len(ids) // 4)
    return ids[:-nval], ids[-nval:]


def design(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "local_ridge":
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="reflect")
        x = np.concatenate([padded[:, dy:dy + x.shape[1], dx:dx + x.shape[2]]
                            for dy in range(3) for dx in range(3)], axis=0)
    flat = x.transpose(1, 2, 0).reshape(-1, x.shape[0])
    if kind == "quadratic_rgb":
        r, g, b = flat.T
        flat = np.stack([r, g, b, r*r, g*g, b*b, r*g, r*b, g*b], axis=1)
    return np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1).astype("float64")


def fit_analytic(a: dict, ids: list[str], kind: str, penalty: float = 0.0) -> np.ndarray:
    if kind == "affine":
        k = 4
    elif kind == "local_ridge":
        k = 28
    elif kind == "quadratic_rgb":
        k = 10
    else:
        raise ValueError(kind)
    gram = np.zeros((k, k)); cross = np.zeros((k, 3))
    for bid in ids:
        r = a[bid]; m = r["m"].ravel()
        x = design(r["x"], kind)[m]
        y = r["y"].transpose(1, 2, 0).reshape(-1, 3)[m]
        if not len(x):
            raise ValueError(f"Empty support: {bid}")
        gram += x.T @ x / len(x) / len(ids)
        cross += x.T @ y / len(x) / len(ids)
    reg = np.eye(k) * penalty; reg[-1, -1] = 0
    return np.linalg.lstsq(gram + reg, cross, rcond=None)[0]


def predict_analytic(x: np.ndarray, coef: np.ndarray, kind: str) -> np.ndarray:
    return (design(x, kind) @ coef).reshape(x.shape[1], x.shape[2], 3).transpose(2, 0, 1).clip(0, 1).astype("float32")


def score_one(pred: np.ndarray, r: dict) -> dict:
    return scau.score(pred, r)


def score_ids(preds: list[np.ndarray], a: dict, ids: list[str]) -> tuple[list[dict], dict]:
    rows = [dict(id=bid, **score_one(pred, a[bid])) for bid, pred in zip(ids, preds)]
    return rows, scau.summarize(rows)


class AffineRRDB(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.generator = RRDBNet(scale=2, nf=32, nb=3, gc=16)
        torch.nn.init.zeros_(self.generator.conv_last.weight)
        torch.nn.init.zeros_(self.generator.conv_last.bias)

    def forward(self, lr, base):
        return base + self.generator(lr)


def make_model(family: str):
    return scau.Residual() if family == "tiny" else AffineRRDB()


def model_parameters(family: str) -> int:
    return sum(p.numel() for p in make_model(family).parameters())


def infer_neural(model, family: str, a: dict, ids: list[str], coef: np.ndarray) -> list[np.ndarray]:
    preds = []
    model.eval()
    with torch.inference_mode():
        for bid in ids:
            r = a[bid]
            base = torch.tensor(predict_analytic(r["x"], coef, "affine")[None], device="cuda")
            if family == "tiny":
                x = torch.tensor(r["x"][None], device="cuda")
                pred = model(x, base)
            else:
                x = torch.tensor(r["l"][None], device="cuda")
                pred = model(x, base)
            preds.append(pred[0].clamp(0, 1).cpu().numpy())
    return preds


def train_neural(family: str, cell: dict, ids: list[str], validation_ids: list[str] | None,
                 lr: float, steps: int, checkpoints: tuple[int, ...], optimization_seed: int,
                 dest: Path) -> dict:
    """Train one trajectory. Validation IDs must be inner-validation or None."""
    result_path = dest / "result.json"
    if result_path.exists():
        return read_json(result_path)
    if dest.exists():
        raise FileExistsError(f"Incomplete run requires manual review: {dest}")
    dest.mkdir(parents=True)
    region, task = cell["region"], cell["task"]
    _, a = load_region(region, task)
    coef = fit_analytic(a, ids, "affine")
    set_deterministic(); seed_all(optimization_seed)
    model = make_model(family).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000, eta_min=0.000002)
                 if family == "rrdb" else None)
    batch = 8 if family == "tiny" else 4
    key = "x" if family == "tiny" else "l"
    X = torch.tensor(np.stack([a[b][key] for b in ids]), device="cuda")
    Y = torch.tensor(np.stack([a[b]["y"] for b in ids]), device="cuda")
    M = torch.tensor(np.stack([a[b]["m"] for b in ids])[:, None], device="cuda")
    B = torch.tensor(np.stack([predict_analytic(a[b]["x"], coef, "affine") for b in ids]), device="cuda")
    history, validation, checkpoint_hashes = [], [], {}
    start = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(len(ids), (batch,), device="cuda")
        opt.zero_grad(set_to_none=True)
        pred = model(X[idx], B[idx])
        loss = (((pred - Y[idx]).square() * M[idx]).sum((1, 2, 3))
                / (3 * M[idx].sum((1, 2, 3)))).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss: {dest} step {step}")
        loss.backward(); opt.step()
        if scheduler is not None:
            scheduler.step()
        if step % 500 == 0 or step == steps:
            history.append(dict(step=step, batch_loss=float(loss.detach()),
                                seconds=time.time() - start, lr=opt.param_groups[0]["lr"]))
        if step in checkpoints:
            model.eval()
            checkpoint = dest / f"step_{step}.pt"
            torch.save(model.state_dict(), checkpoint)
            checkpoint_hashes[str(step)] = sha(checkpoint)
            if validation_ids is not None:
                preds = infer_neural(model, family, a, validation_ids, coef)
                rows, summary = score_ids(preds, a, validation_ids)
                validation.append(dict(step=step, rows=rows, **summary))
    result = dict(family=family, **cell, fit_ids=ids, inner_validation_ids=validation_ids,
                  learning_rate=lr, steps=steps, optimization_seed=optimization_seed,
                  batch_size=batch, affine_coefficients=coef.tolist(), history=history,
                  validation=validation, checkpoints=checkpoint_hashes,
                  parameters=model_parameters(family),
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), seconds=time.time() - start,
                  torch=torch.__version__, cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(),
                  deterministic=True, protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__))
    write_json(result_path, result)
    print("TRAINED", family, region, task, cell["sampling_seed"], cell["budget"],
          optimization_seed, lr, steps, round(result["seconds"], 2), flush=True)
    return result


def init_manifest() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    value = dict(
        protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
        legacy_scau_code_sha256=sha(LEGACY / "run_building_pilot.py"),
        legacy_beigen_code_sha256=sha(LEGACY / "beigen_pilot.py"),
        rrdb_code_sha256=sha(ROOT / "code/M2_roof_sr/network_rrdb.py"),
        dataset_sha256={r: sha((scau.OUT if r == "SCAU" else beigen.OUT) / "dataset.json") for r in REGIONS},
        sampling_seeds=SEEDS, optimisation_seeds=OPT_SEEDS, budgets=BUDGETS,
        tiny_lrs=TINY_LRS, tiny_steps=TINY_STEPS, rrdb_lrs=RRDB_LRS, rrdb_steps=RRDB_STEPS,
        ridge_lambdas=RIDGE_LAMBDAS, cells=cells(),
        rrdb_cells=[c for c in cells() if has_rrdb(c)],
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    path = OUT / "protocol_manifest.json"
    if path.exists():
        old = read_json(path)
        comparable = {k: v for k, v in old.items() if k not in ("created_utc", "python", "torch", "cuda", "device")}
        new = {k: v for k, v in value.items() if k not in ("created_utc", "python", "torch", "cuda", "device")}
        if comparable != new:
            raise RuntimeError("Frozen protocol/code/data manifest mismatch; do not mix experiment versions")
        if old["torch"] != value["torch"] or old["device"] != value["device"]:
            raise RuntimeError("Software/device changed; same-environment determinism no longer applies")
    else:
        write_json(path, value)


def select_analytic(cell: dict) -> None:
    data, a = load_region(cell["region"], cell["task"])
    ids = budget_ids(data, cell["sampling_seed"], cell["budget"])
    fit_ids, val_ids = split_ids(ids)
    selected = {}
    for kind in ("local_ridge", "quadratic_rgb"):
        path = cell_dir(cell) / f"selection_{kind}.json"
        if path.exists():
            continue
        candidates = []
        for penalty in RIDGE_LAMBDAS:
            coef = fit_analytic(a, fit_ids, kind, penalty)
            preds = [predict_analytic(a[b]["x"], coef, kind) for b in val_ids]
            rows, summary = score_ids(preds, a, val_ids)
            candidates.append(dict(penalty=penalty, rows=rows, **summary))
        best = max(candidates, key=lambda r: (r["macro_psnr"], -r["penalty"]))
        write_json(path, dict(kind=kind, **cell, fit_ids=fit_ids, inner_validation_ids=val_ids,
                              candidates=candidates, selected_penalty=best["penalty"],
                              selection_metric="inner_validation_macro_psnr",
                              protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__)))


def select_neural(family: str) -> None:
    init_manifest()
    lrs = TINY_LRS if family == "tiny" else RRDB_LRS
    checkpoints = TINY_STEPS if family == "tiny" else RRDB_STEPS
    for cell in cells():
        if family == "rrdb" and not has_rrdb(cell):
            continue
        select_analytic(cell)
        selection_path = cell_dir(cell) / f"selection_{family}.json"
        if selection_path.exists():
            continue
        data, _ = load_region(cell["region"], cell["task"])
        ids = budget_ids(data, cell["sampling_seed"], cell["budget"])
        fit_ids, val_ids = split_ids(ids)
        candidates = []
        for lr in lrs:
            dest = cell_dir(cell) / f"{family}_select_lr{lr:g}"
            result = train_neural(family, cell, fit_ids, val_ids, lr, max(checkpoints), checkpoints, 42, dest)
            for row in result["validation"]:
                candidates.append(dict(learning_rate=lr, step=row["step"], macro_psnr=row["macro_psnr"],
                                       pooled_psnr=row["pooled_psnr"], macro_gradient_mse=row["macro_gradient_mse"],
                                       run=str(dest.relative_to(OUT)), checkpoint_sha256=result["checkpoints"][str(row["step"])]))
        best = max(candidates, key=lambda r: (r["macro_psnr"], -r["step"], -r["learning_rate"]))
        write_json(selection_path, dict(family=family, **cell, fit_ids=fit_ids, inner_validation_ids=val_ids,
                                        candidates=candidates, selected=best,
                                        selection_metric="inner_validation_macro_psnr",
                                        selection_optimisation_seed=42,
                                        protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__)))
        print("SELECTED", family, cell, best["learning_rate"], best["step"], best["macro_psnr"], flush=True)


def final_analytic(cell: dict) -> None:
    path = cell_dir(cell) / "analytic_final.json"
    if path.exists():
        return
    data, a = load_region(cell["region"], cell["task"])
    ids = budget_ids(data, cell["sampling_seed"], cell["budget"])
    coefficients = {"affine": fit_analytic(a, ids, "affine").tolist()}
    selected = {}
    for kind in ("local_ridge", "quadratic_rgb"):
        selection = read_json(cell_dir(cell) / f"selection_{kind}.json")
        penalty = selection["selected_penalty"]
        selected[kind] = penalty
        coefficients[kind] = fit_analytic(a, ids, kind, penalty).tolist()
    write_json(path, dict(**cell, fit_ids=ids, selected_penalties=selected,
                          coefficients=coefficients, protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__)))


def final_neural(family: str) -> None:
    init_manifest()
    for cell in cells():
        if family == "rrdb" and not has_rrdb(cell):
            continue
        select_analytic(cell)
        selection = read_json(cell_dir(cell) / f"selection_{family}.json")
        data, _ = load_region(cell["region"], cell["task"])
        ids = budget_ids(data, cell["sampling_seed"], cell["budget"])
        chosen = selection["selected"]
        for seed in OPT_SEEDS:
            dest = cell_dir(cell) / f"{family}_seed{seed}"
            train_neural(family, cell, ids, None, chosen["learning_rate"], chosen["step"],
                         (chosen["step"],), seed, dest)


def assert_complete() -> None:
    missing = []
    for cell in cells():
        d = cell_dir(cell)
        for name in ("selection_local_ridge.json", "selection_quadratic_rgb.json", "selection_tiny.json",
                     "analytic_final.json"):
            if not (d / name).exists():
                missing.append(str(d / name))
        for seed in OPT_SEEDS:
            if not (d / f"tiny_seed{seed}/result.json").exists():
                missing.append(str(d / f"tiny_seed{seed}/result.json"))
        if has_rrdb(cell):
            if not (d / "selection_rrdb.json").exists():
                missing.append(str(d / "selection_rrdb.json"))
            for seed in OPT_SEEDS:
                if not (d / f"rrdb_seed{seed}/result.json").exists():
                    missing.append(str(d / f"rrdb_seed{seed}/result.json"))
    if missing:
        raise RuntimeError(f"Evaluation gate: {len(missing)} required final artefacts are missing; first: {missing[0]}")


def locked_arrays(task: str) -> dict:
    source = ROOT / "runs/beigen_locked_test_20261113/pairs"
    a = {}
    for path in sorted(source.glob("*.npz")):
        with np.load(path) as z:
            target = z["hr"].copy()
            lr = z["lr"].copy() if task == "real" else scau.pool(target, 2)
            a[path.stem] = dict(l=lr, x=scau.up(lr), y=target, m=z["mask"].astype(bool))
    if len(a) != 93:
        raise RuntimeError(f"Expected 93 locked pairs, found {len(a)}")
    return a


def evaluate_cell(cell: dict, locked: bool = False) -> None:
    output = cell_dir(cell) / ("locked93.json" if locked else "development.json")
    if output.exists():
        return
    if locked and not (cell["region"] == "Beigen" and cell["budget"] == 32):
        return
    data, a = load_region(cell["region"], cell["task"])
    if locked:
        a = locked_arrays(cell["task"])
        eval_ids = sorted(a)
    else:
        eval_ids = [r["id"] for r in data["rows"] if r["split"] == "val"]
    d = cell_dir(cell); results = []
    analytic = read_json(d / "analytic_final.json")
    for kind in ("bicubic", "affine", "local_ridge", "quadratic_rgb"):
        if kind == "bicubic":
            preds = [a[b]["x"] for b in eval_ids]
        else:
            coef = np.array(analytic["coefficients"][kind])
            preds = [predict_analytic(a[b]["x"], coef, kind) for b in eval_ids]
        rows, summary = score_ids(preds, a, eval_ids)
        results.append(dict(method=kind, optimisation_seed=None, rows=rows, **summary))
    families = ["tiny"] + (["rrdb"] if has_rrdb(cell) else [])
    for family in families:
        model = make_model(family).cuda()
        for seed in OPT_SEEDS:
            run = read_json(d / f"{family}_seed{seed}/result.json")
            checkpoint = d / f"{family}_seed{seed}/step_{run['steps']}.pt"
            if sha(checkpoint) != run["checkpoints"][str(run["steps"])]:
                raise RuntimeError(f"Checkpoint hash mismatch: {checkpoint}")
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cuda"))
            preds = infer_neural(model, family, a, eval_ids, np.array(run["affine_coefficients"]))
            rows, summary = score_ids(preds, a, eval_ids)
            results.append(dict(method=f"{family}_affine_residual", optimisation_seed=seed,
                                learning_rate=run["learning_rate"], steps=run["steps"],
                                checkpoint_sha256=run["checkpoints"][str(run["steps"])], rows=rows, **summary))
        del model; torch.cuda.empty_cache()
    write_json(output, dict(**cell, evaluation="locked93_historically_reused" if locked else "development",
                            evaluation_ids=eval_ids, results=results,
                            protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__)))
    print("EVALUATED", "locked" if locked else "development", cell, flush=True)


def evaluate() -> None:
    init_manifest(); assert_complete()
    for cell in cells():
        evaluate_cell(cell)
    for cell in cells():
        if cell["region"] == "Beigen" and cell["budget"] == 32:
            evaluate_cell(cell, locked=True)
    for name, locked in (("results_development.json", False), ("results_locked93.json", True)):
        records = []
        for cell in cells():
            path = cell_dir(cell) / ("locked93.json" if locked else "development.json")
            if path.exists():
                payload = read_json(path)
                records.extend(payload["results"])
        write_json(OUT / name, dict(results=records, protocol_sha256=sha(PROTOCOL),
                                    code_sha256=sha(__file__), manifest_sha256=sha(OUT / "protocol_manifest.json")))


def verify() -> None:
    init_manifest(); assert_complete()
    cell = dict(region="SCAU", task="real", sampling_seed=20261113, budget=32)
    original_path = cell_dir(cell) / "tiny_seed42/result.json"
    original = read_json(original_path)
    repeat = train_neural("tiny", cell, original["fit_ids"], None, original["learning_rate"],
                          original["steps"], (original["steps"],), 42,
                          cell_dir(cell) / "determinism_repeat_tiny_seed42")
    m1 = make_model("tiny"); m2 = make_model("tiny")
    p1 = cell_dir(cell) / f"tiny_seed42/step_{original['steps']}.pt"
    p2 = cell_dir(cell) / f"determinism_repeat_tiny_seed42/step_{original['steps']}.pt"
    m1.load_state_dict(torch.load(p1, weights_only=True)); m2.load_state_dict(torch.load(p2, weights_only=True))
    exact = all(torch.equal(v1, v2) for (_, v1), (_, v2) in zip(m1.state_dict().items(), m2.state_dict().items()))
    expected_development = sum(4 + 3 + (3 if has_rrdb(c) else 0) for c in cells())
    expected_locked = sum(4 + 3 + 3 for c in cells() if c["region"] == "Beigen" and c["budget"] == 32)
    counts = {}
    for name, expected in (("results_development.json", expected_development), ("results_locked93.json", expected_locked)):
        payload = read_json(OUT / name)
        counts[name] = len(payload["results"])
        if counts[name] != expected:
            raise RuntimeError(f"Result count mismatch {name}: {counts[name]} != {expected}")
        for result in payload["results"]:
            rows = result["rows"]
            summary = scau.summarize(rows)
            for key, value in summary.items():
                if abs(value - result[key]) > 1e-12:
                    raise RuntimeError(f"Summary mismatch: {name} {key}")
    report = dict(status="PASS" if exact else "FAIL", deterministic_tensors_exact=exact,
                  repeat_run=str(cell_dir(cell) / "determinism_repeat_tiny_seed42"),
                  result_counts=counts, expected_development=expected_development,
                  expected_locked=expected_locked, protocol_sha256=sha(PROTOCOL), code_sha256=sha(__file__),
                  result_hashes={name: sha(OUT / name) for name in counts})
    write_json(OUT / "verification.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not exact:
        raise RuntimeError("Deterministic tensor comparison failed")


def self_test() -> None:
    set_deterministic()
    assert len(cells()) == 48 and sum(has_rrdb(c) for c in cells()) == 18
    assert model_parameters("tiny") == 6531 and model_parameters("rrdb") == 569507
    data, a = load_region("SCAU", "real")
    ids = budget_ids(data, 20261113, 4); fit_ids, val_ids = split_ids(ids)
    assert (len(fit_ids), len(val_ids)) == (3, 1)
    for kind, width in (("affine", 4), ("local_ridge", 28), ("quadratic_rgb", 10)):
        coef = fit_analytic(a, fit_ids, kind, 0.001 if kind != "affine" else 0)
        assert design(a[fit_ids[0]]["x"], kind).shape[1] == width
        pred = predict_analytic(a[val_ids[0]]["x"], coef, kind)
        assert pred.shape == (3, 128, 128) and np.isfinite(pred).all()
    cell = dict(region="SCAU", task="real", sampling_seed=20261113, budget=4)
    with tempfile.TemporaryDirectory(prefix="selftest-", dir=OUT) as tmp:
        for family in ("tiny", "rrdb"):
            runs = []
            for repeat in (1, 2):
                dest = Path(tmp) / family / str(repeat)
                runs.append(train_neural(family, cell, fit_ids, val_ids, 0.0001, 2, (2,), 42, dest))
            s1 = torch.load(Path(tmp) / family / "1/step_2.pt", weights_only=True)
            s2 = torch.load(Path(tmp) / family / "2/step_2.pt", weights_only=True)
            assert all(torch.equal(s1[k], s2[k]) for k in s1)
            assert len(runs[0]["validation"]) == 1
        print("SELF-TEST PASS: grids, analytic shapes, both neural paths, validation and exact two-step repeats", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["self-test", "select", "final", "evaluate", "verify"])
    parser.add_argument("--family", choices=["analytic", "tiny", "rrdb"])
    args = parser.parse_args()
    set_deterministic()
    if args.stage == "self-test":
        self_test(); return
    if args.stage == "evaluate":
        evaluate(); return
    if args.stage == "verify":
        verify(); return
    if not args.family:
        parser.error("--family is required for select/final")
    if args.family == "analytic":
        init_manifest()
        for cell in cells():
            select_analytic(cell)
            if args.stage == "final":
                final_analytic(cell)
    elif args.stage == "select":
        select_neural(args.family)
    else:
        final_neural(args.family)


if __name__ == "__main__":
    main()
