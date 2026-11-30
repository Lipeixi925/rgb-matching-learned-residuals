"""Non-vacuous FSGR arithmetic test with non-zero random model weights."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from models import CMCNN, fsgr_prediction, low_pass  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    torch.manual_seed(987654)
    model = CMCNN().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(mean=0.0, std=0.02)
    x = torch.rand(2, 3, 128, 128)
    base = torch.rand_like(x)
    with torch.inference_mode():
        correction = model.correction(x)
        low = low_pass(correction)
        direct = model(x, base)
        unit = fsgr_prediction(model, x, base, 1.0, 1.0)
        zero = fsgr_prediction(model, x, base, 0.0, 0.0)
        mixed = fsgr_prediction(model, x, base, 0.25, 0.75)
        expected = base + 0.25 * low + 0.75 * (correction - low)
    if float(correction.abs().max()) <= 0:
        raise RuntimeError("Non-zero test remained vacuous")
    checks = dict(
        nonzero_correction=bool(correction.abs().max() > 0),
        unit_gates_max_abs_error=float((direct - unit).abs().max()),
        zero_gates_max_abs_error=float((base - zero).abs().max()),
        mixed_gates_max_abs_error=float((expected - mixed).abs().max()),
    )
    if checks["unit_gates_max_abs_error"] > 1e-6 or checks["zero_gates_max_abs_error"] != 0 or checks["mixed_gates_max_abs_error"] > 1e-6:
        raise RuntimeError(f"FSGR arithmetic failed: {checks}")
    receipt = dict(status="PASS", **checks, scientific_data_accessed=False,
                   models_sha256=sha(CODE / "models.py"), code_sha256=sha(Path(__file__).resolve()))
    path = ROOT / "paper/competitiveness_extension_20261124/model_nonzero_gate_test.json"
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
