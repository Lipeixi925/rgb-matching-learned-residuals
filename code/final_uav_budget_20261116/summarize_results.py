"""Create enriched records and deterministic summary tables from frozen final runs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from final_experiment import (ROOT, OUT, DOC, OPT_SEEDS, cells, cell_dir, has_rrdb,
                              load_region, read_json, sha)

TABLES = DOC / "tables"
METHODS = ("bicubic", "affine", "local_ridge", "quadratic_rgb", "tiny_affine_residual", "rrdb_affine_residual")
METRICS = ("macro_psnr", "pooled_psnr", "macro_gradient_mse")


def values(records, key):
    x = np.asarray([r[key] for r in records], dtype=float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                min=float(x.min()), max=float(x.max()), n=int(len(x)))


def load_records(evaluation="development"):
    records = []
    for cell in cells():
        path = cell_dir(cell) / ("locked93.json" if evaluation == "locked93" else "development.json")
        if evaluation == "locked93" and not path.exists():
            continue
        payload = read_json(path)
        for result in payload["results"]:
            records.append(dict(**cell, evaluation=evaluation, **result))
    return records


def paired_delta(record, affine):
    if record["sampling_seed"] != affine["sampling_seed"] or record["budget"] != affine["budget"]:
        raise ValueError("Unpaired records")
    a1 = {r["id"]: r for r in record["rows"]}; a0 = {r["id"]: r for r in affine["rows"]}
    if set(a1) != set(a0):
        raise ValueError("Evaluation IDs differ")
    ids = sorted(a1)
    return dict(macro_psnr=record["macro_psnr"] - affine["macro_psnr"],
                pooled_psnr=record["pooled_psnr"] - affine["pooled_psnr"],
                macro_gradient_mse=record["macro_gradient_mse"] - affine["macro_gradient_mse"],
                building_psnr=np.asarray([a1[b]["psnr"] - a0[b]["psnr"] for b in ids]),
                ids=ids)


def summarize(records):
    affine = {(r["region"], r["task"], r["sampling_seed"], r["budget"]): r
              for r in records if r["method"] == "affine"}
    grouped = {}
    for r in records:
        grouped.setdefault((r["region"], r["task"], r["budget"], r["method"]), []).append(r)
    output = {}
    paired_store = []
    for key, runs in sorted(grouped.items()):
        region, task, budget, method = key
        runs = sorted(runs, key=lambda r: (r["sampling_seed"], r["optimisation_seed"] or -1))
        deltas = [paired_delta(r, affine[(region, task, r["sampling_seed"], budget)]) for r in runs]
        item = dict(region=region, task=task, budget=budget, method=method, runs=len(runs),
                    run_identifiers=[dict(sampling_seed=r["sampling_seed"], optimisation_seed=r["optimisation_seed"]) for r in runs])
        for metric in METRICS:
            item[metric] = values(runs, metric)
            item["delta_affine_" + metric] = values([dict(value=d[metric]) for d in deltas], "value")
        sampling_means = []
        within_sampling_sd = []
        for sampling in sorted({r["sampling_seed"] for r in runs}):
            selected = [r["macro_psnr"] for r in runs if r["sampling_seed"] == sampling]
            sampling_means.append(float(np.mean(selected)))
            within_sampling_sd.append(float(np.std(selected, ddof=1)) if len(selected) > 1 else 0.0)
        item["between_sampling_sd_of_sampling_means"] = float(np.std(sampling_means, ddof=1)) if len(sampling_means) > 1 else 0.0
        item["mean_within_sampling_optimisation_sd"] = float(np.mean(within_sampling_sd))
        flat = np.concatenate([d["building_psnr"] for d in deltas])
        item["paired_building_psnr_delta"] = dict(mean=float(flat.mean()), median=float(np.median(flat)),
                                                   q25=float(np.quantile(flat, .25)), q75=float(np.quantile(flat, .75)),
                                                   positive_fraction=float(np.mean(flat > 0)), n=int(len(flat)))
        output["|".join(map(str, key))] = item
        for r, d in zip(runs, deltas):
            for bid, delta in zip(d["ids"], d["building_psnr"]):
                paired_store.append(dict(region=region, task=task, budget=budget, method=method,
                                         sampling_seed=r["sampling_seed"], optimisation_seed=r["optimisation_seed"],
                                         building_id=bid, psnr_delta=float(delta)))
    return output, paired_store


def selection_rows():
    rows = []
    for cell in cells():
        d = cell_dir(cell)
        for family in ("tiny", "rrdb"):
            if family == "rrdb" and not has_rrdb(cell):
                continue
            s = read_json(d / f"selection_{family}.json")
            rows.append(dict(**cell, method=family, selected_learning_rate=s["selected"]["learning_rate"],
                             selected_steps=s["selected"]["step"],
                             inner_validation_macro_psnr=s["selected"]["macro_psnr"],
                             n_candidates=len(s["candidates"])))
        for kind in ("local_ridge", "quadratic_rgb"):
            s = read_json(d / f"selection_{kind}.json")
            best = max(s["candidates"], key=lambda r: (r["macro_psnr"], -r["penalty"]))
            rows.append(dict(**cell, method=kind, selected_learning_rate="",
                             selected_steps="", selected_penalty=s["selected_penalty"],
                             inner_validation_macro_psnr=best["macro_psnr"], n_candidates=len(s["candidates"])))
    return rows


def selection_candidate_rows():
    rows = []
    for cell in cells():
        d = cell_dir(cell)
        for family in ("tiny", "rrdb"):
            if family == "rrdb" and not has_rrdb(cell):
                continue
            selection = read_json(d / f"selection_{family}.json")
            selected = selection["selected"]
            for candidate in selection["candidates"]:
                rows.append(dict(**cell, method=family, learning_rate=candidate["learning_rate"],
                                 steps=candidate["step"], penalty="",
                                 selected=(candidate["learning_rate"] == selected["learning_rate"]
                                           and candidate["step"] == selected["step"]),
                                 inner_validation_macro_psnr=candidate["macro_psnr"],
                                 inner_validation_pooled_psnr=candidate["pooled_psnr"],
                                 inner_validation_macro_gradient_mse=candidate["macro_gradient_mse"],
                                 checkpoint_sha256=candidate["checkpoint_sha256"]))
        for kind in ("local_ridge", "quadratic_rgb"):
            selection = read_json(d / f"selection_{kind}.json")
            for candidate in selection["candidates"]:
                rows.append(dict(**cell, method=kind, learning_rate="", steps="",
                                 penalty=candidate["penalty"],
                                 selected=candidate["penalty"] == selection["selected_penalty"],
                                 inner_validation_macro_psnr=candidate["macro_psnr"],
                                 inner_validation_pooled_psnr=candidate["pooled_psnr"],
                                 inner_validation_macro_gradient_mse=candidate["macro_gradient_mse"],
                                 checkpoint_sha256=""))
    return rows


def run_metric_rows(records):
    return [{k: v for k, v in r.items()
             if k in ("region", "task", "sampling_seed", "budget", "method", "optimisation_seed",
                      "learning_rate", "steps", "macro_psnr", "pooled_psnr", "macro_gradient_mse")}
            for r in records]


def spatial_bootstrap(records, replicates=5000):
    rng = np.random.default_rng(20261116)
    output = []
    for region in ("SCAU", "Beigen"):
        data, _ = load_region(region, "real")
        eval_rows = [r for r in data["rows"] if r["split"] == "val"]
        ids = [r["id"] for r in eval_rows]
        centres = np.asarray([[(r["bounds"][0] + r["bounds"][2]) / 2,
                               (r["bounds"][1] + r["bounds"][3]) / 2] for r in eval_rows])
        for method in ("tiny_affine_residual", "rrdb_affine_residual"):
            selected = [r for r in records if r["region"] == region and r["task"] == "real"
                        and r["budget"] == 32 and r["method"] == method]
            if not selected:
                continue
            affine = {(r["sampling_seed"]): r for r in records if r["region"] == region and r["task"] == "real"
                      and r["budget"] == 32 and r["method"] == "affine"}
            matrices, run_labels = [], []
            for r in sorted(selected, key=lambda x: (x["sampling_seed"], x["optimisation_seed"])):
                d = paired_delta(r, affine[r["sampling_seed"]])
                if d["ids"] != sorted(ids):
                    raise ValueError("Spatial bootstrap IDs differ")
                by_id = dict(zip(d["ids"], d["building_psnr"]))
                matrices.append([by_id[b] for b in ids])
                run_labels.append((r["sampling_seed"], r["optimisation_seed"]))
            delta = np.asarray(matrices)
            for block_size in (64, 128):
                origin = centres.min(axis=0)
                block_coords = np.floor((centres - origin) / block_size).astype(int)
                labels = [f"{x},{y}" for x, y in block_coords]
                unique = sorted(set(labels)); groups = [np.where(np.asarray(labels) == b)[0] for b in unique]
                estimate = float(delta.mean())
                draws = np.empty(replicates)
                for i in range(replicates):
                    chosen = rng.integers(0, len(groups), len(groups))
                    idx = np.concatenate([groups[j] for j in chosen])
                    draws[i] = delta[:, idx].mean()
                output.append(dict(region=region, task="real", budget=32, method=method,
                                   block_size_m=block_size, nonempty_blocks=len(groups), replicates=replicates,
                                   runs=len(selected), run_labels=run_labels, estimate_delta_db=estimate,
                                   percentile_95=[float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
                                   interpretation="Conditional on the fitted runs, block grid and observed evaluation area; not training/new-region uncertainty or an equivalence test."))
    return output


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def flatten_summary(summary):
    rows = []
    for key, item in summary.items():
        row = {k: v for k, v in item.items() if not isinstance(v, (dict, list))}
        for metric in METRICS:
            for agg in ("mean", "sd", "min", "max", "n"):
                row[f"{metric}_{agg}"] = item[metric][agg]
                row[f"delta_affine_{metric}_{agg}"] = item["delta_affine_" + metric][agg]
        for agg in ("mean", "median", "q25", "q75", "positive_fraction", "n"):
            row[f"paired_building_delta_{agg}"] = item["paired_building_psnr_delta"][agg]
        rows.append(row)
    return rows


def validate_against_frozen_outputs(evaluation, records):
    verification = read_json(OUT / "verification.json")
    if verification["status"] != "PASS" or not verification["deterministic_tensors_exact"]:
        raise RuntimeError("Analysis gate: deterministic verification has not passed")
    original = read_json(OUT / f"results_{evaluation}.json")["results"]
    added = {"region", "task", "sampling_seed", "budget", "evaluation"}
    stripped = [{k: v for k, v in record.items() if k not in added} for record in records]
    if stripped != original:
        raise RuntimeError(f"Metadata enrichment changed {evaluation} result records")
    expected = 390 if evaluation == "development" else 60
    if len(records) != expected:
        raise RuntimeError(f"Unexpected {evaluation} record count: {len(records)} != {expected}")
    run_keys = [(r["region"], r["task"], r["sampling_seed"], r["budget"], r["method"], r["optimisation_seed"])
                for r in records]
    if len(run_keys) != len(set(run_keys)):
        raise RuntimeError(f"Duplicate {evaluation} run identifiers")
    for cell in cells():
        path = cell_dir(cell) / ("locked93.json" if evaluation == "locked93" else "development.json")
        if not path.exists():
            continue
        payload = read_json(path)
        if payload["protocol_sha256"] != sha(DOC / "FROZEN_ANALYSIS_PROTOCOL.md"):
            raise RuntimeError(f"Protocol hash mismatch: {path}")
        if payload["code_sha256"] != verification["code_sha256"]:
            raise RuntimeError(f"Training-code hash mismatch: {path}")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    all_summaries = {}
    for evaluation, filename in (("development", "results_development_enriched.json"),
                                 ("locked93", "results_locked93_enriched.json")):
        records = load_records(evaluation)
        validate_against_frozen_outputs(evaluation, records)
        summary, paired = summarize(records)
        all_summaries[evaluation] = summary
        write_json = lambda p, value: p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        write_json(OUT / filename, dict(results=records))
        write_json(TABLES / f"summary_{evaluation}.json", summary)
        write_csv(TABLES / f"summary_{evaluation}.csv", flatten_summary(summary))
        write_csv(TABLES / f"paired_building_deltas_{evaluation}.csv", paired)
        write_csv(TABLES / f"run_metrics_{evaluation}.csv", run_metric_rows(records))
    selections = selection_rows()
    if len(selections) != 162:
        raise RuntimeError(f"Unexpected selection row count: {len(selections)} != 162")
    write_csv(TABLES / "selected_configurations.csv", selections)
    candidates = selection_candidate_rows()
    if len(candidates) != 1020:
        raise RuntimeError(f"Unexpected selection candidate count: {len(candidates)} != 1020")
    write_csv(TABLES / "selection_candidates.csv", candidates)
    counter = Counter((r["method"], r.get("selected_learning_rate", ""), r.get("selected_steps", ""),
                       r.get("selected_penalty", "")) for r in selections)
    write_csv(TABLES / "selected_configuration_frequencies.csv",
              [dict(method=k[0], learning_rate=k[1], steps=k[2], penalty=k[3], count=v)
               for k, v in sorted(counter.items(), key=lambda x: (x[0][0], str(x[0][1]), str(x[0][2])))])
    development = load_records("development")
    spatial = spatial_bootstrap(development)
    (TABLES / "conditional_spatial_bootstrap.json").write_text(json.dumps(spatial, indent=2), encoding="utf-8")
    write_csv(TABLES / "conditional_spatial_bootstrap.csv", spatial)
    manifest = dict(status="PASS", development_records=len(development),
                    locked_records=len(load_records("locked93")), selection_rows=len(selections),
                    selection_candidate_rows=len(candidates), spatial_rows=len(spatial), code_sha256=sha(__file__),
                    final_protocol_sha256=sha(DOC / "FROZEN_ANALYSIS_PROTOCOL.md"),
                    inputs={name: sha(OUT / name) for name in ("results_development_enriched.json", "results_locked93_enriched.json")},
                    outputs={p.name: sha(p) for p in sorted(TABLES.glob("*"))
                             if p.is_file() and p.name != "analysis_manifest.json"})
    (TABLES / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("inputs", "outputs")}, indent=2))


if __name__ == "__main__":
    main()
