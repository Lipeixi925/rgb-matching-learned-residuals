"""Published super-resolution baselines used in the registered comparison.

EDSR-baseline (Lim et al., 2017) and SRCNN (Dong et al., 2016) are implemented in
their published forms. Neither receives the RGB affine base used by the residual
models of the four-region extension. No evaluation data are read here.
"""
from __future__ import annotations

import torch
from torch import nn


class EDSRResidualBlock(nn.Module):
    def __init__(self, nf: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(nf, nf, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.body(x)


class EDSRBaseline(nn.Module):
    """EDSR-baseline: nf=64, 16 residual blocks, x2 pixel-shuffle, no batch norm."""

    def __init__(self, nf: int = 64, blocks: int = 16, scale: int = 2) -> None:
        super().__init__()
        self.head = nn.Conv2d(3, nf, 3, padding=1)
        self.body = nn.Sequential(
            *[EDSRResidualBlock(nf) for _ in range(blocks)],
            nn.Conv2d(nf, nf, 3, padding=1),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(nf, 3 * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, low: torch.Tensor) -> torch.Tensor:
        features = self.head(low)
        return self.tail(features + self.body(features))


class SRCNN(nn.Module):
    """SRCNN: 9-5-5 kernels, 64-32-3 channels, applied to the bicubic input."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 9, padding=4), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 5, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 5, padding=2),
        )

    def forward(self, bicubic: torch.Tensor) -> torch.Tensor:
        return self.net(bicubic)


INPUT_SHAPE = {"edsr": (1, 3, 64, 64), "srcnn": (1, 3, 128, 128)}
EXPECTED = {
    "edsr": {"parameters": 1227340, "convolution_macs": 5018222592},
    "srcnn": {"parameters": 69251, "convolution_macs": 1132986368},
}


def make_model(family: str) -> nn.Module:
    if family == "edsr":
        return EDSRBaseline()
    if family == "srcnn":
        return SRCNN()
    raise ValueError(family)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def convolution_macs(model: nn.Module, family: str) -> int:
    total = 0
    handles = []

    def hook(module: nn.Conv2d, inputs, output: torch.Tensor) -> None:
        nonlocal total
        batch, out_channels, out_h, out_w = output.shape
        kernel_h, kernel_w = module.kernel_size
        per_output = (module.in_channels // module.groups) * kernel_h * kernel_w
        total += int(batch * out_channels * out_h * out_w * per_output)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook))
    device = next(model.parameters()).device
    try:
        with torch.inference_mode():
            model(torch.zeros(INPUT_SHAPE[family], device=device))
    finally:
        for handle in handles:
            handle.remove()
    return total


def self_check() -> dict:
    report = {}
    for family, expected in EXPECTED.items():
        model = make_model(family).eval()
        actual = {"parameters": parameter_count(model), "convolution_macs": convolution_macs(model, family)}
        if actual != expected:
            raise RuntimeError(f"{family} registered count mismatch: {actual} != {expected}")
        low = torch.zeros(INPUT_SHAPE[family])
        if model(low).shape != (1, 3, 128, 128):
            raise RuntimeError(f"Bad output shape for {family}")
        report[family] = actual
    report["comparison_basis"] = "matched supervision budget, not matched compute"
    return report


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), indent=2))
