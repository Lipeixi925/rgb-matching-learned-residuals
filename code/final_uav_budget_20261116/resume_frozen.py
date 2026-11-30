"""Resume frozen stages without changing the frozen experiment module.

The original init_manifest compared JSON-decoded lists with new Python tuples,
so every fresh process after the first rejected an unchanged manifest. This
driver canonicalises both sides through JSON before comparison. It does not
modify or replace any data, model, training, selection, evaluation or verification
function in final_experiment.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import final_experiment as frozen


def canonical(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def fixed_init_manifest() -> None:
    frozen.OUT.mkdir(parents=True, exist_ok=True)
    value = dict(
        protocol_sha256=frozen.sha(frozen.PROTOCOL), code_sha256=frozen.sha(frozen.__file__),
        legacy_scau_code_sha256=frozen.sha(frozen.LEGACY / "run_building_pilot.py"),
        legacy_beigen_code_sha256=frozen.sha(frozen.LEGACY / "beigen_pilot.py"),
        rrdb_code_sha256=frozen.sha(frozen.ROOT / "code/M2_roof_sr/network_rrdb.py"),
        dataset_sha256={r: frozen.sha((frozen.scau.OUT if r == "SCAU" else frozen.beigen.OUT) / "dataset.json")
                        for r in frozen.REGIONS},
        sampling_seeds=frozen.SEEDS, optimisation_seeds=frozen.OPT_SEEDS, budgets=frozen.BUDGETS,
        tiny_lrs=frozen.TINY_LRS, tiny_steps=frozen.TINY_STEPS,
        rrdb_lrs=frozen.RRDB_LRS, rrdb_steps=frozen.RRDB_STEPS,
        ridge_lambdas=frozen.RIDGE_LAMBDAS, cells=frozen.cells(),
        rrdb_cells=[c for c in frozen.cells() if frozen.has_rrdb(c)],
        python=frozen.platform.python_version(), torch=frozen.torch.__version__,
        cuda=frozen.torch.version.cuda, device=frozen.torch.cuda.get_device_name(),
        created_utc=frozen.time.strftime("%Y-%m-%dT%H:%M:%SZ", frozen.time.gmtime()),
    )
    path = frozen.OUT / "protocol_manifest.json"
    ignored = ("created_utc", "python", "torch", "cuda", "device")
    if path.exists():
        old = frozen.read_json(path)
        comparable = canonical({k: v for k, v in old.items() if k not in ignored})
        new = canonical({k: v for k, v in value.items() if k not in ignored})
        if comparable != new:
            changed = sorted(k for k in new if comparable.get(k) != new[k])
            raise RuntimeError(f"Frozen manifest mismatch after JSON canonicalisation: {changed}")
        if old["torch"] != value["torch"] or old["device"] != value["device"]:
            raise RuntimeError("Software/device changed; same-environment determinism no longer applies")
    else:
        frozen.write_json(path, value)
    driver_path = frozen.OUT / "execution_driver_manifest.json"
    driver_value = dict(driver_sha256=frozen.sha(__file__), frozen_module_sha256=frozen.sha(frozen.__file__),
                        protocol_sha256=frozen.sha(frozen.PROTOCOL),
                        scope="JSON list/tuple canonicalisation in init_manifest only; all scientific functions remain in the frozen module")
    if driver_path.exists():
        if frozen.read_json(driver_path) != driver_value:
            raise RuntimeError("Execution driver changed during the frozen run")
    else:
        frozen.write_json(driver_path, driver_value)


frozen.init_manifest = fixed_init_manifest


if __name__ == "__main__":
    frozen.main()
