"""RCAN-style modern baseline for the published-baseline addendum.

Reduced-depth variant: 10 residual groups of 5 blocks, 64 features, channel
attention (reduction 16), residual scaling 0.1, x2 pixel shuffle. Used as a
targeted architecture check, not as the exact published 20-block configuration.
"""
from __future__ import annotations

import torch
from torch import nn


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.body = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.body(self.pool(x))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1), ChannelAttention(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.body(x)


class ResidualGroup(nn.Module):
    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(blocks)],
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class RCAN(nn.Module):
    def __init__(self, features: int = 64, groups: int = 10, blocks: int = 5,
                 scale: int = 2) -> None:
        super().__init__()
        self.head = nn.Conv2d(3, features, 3, padding=1)
        self.body = nn.Sequential(
            *[ResidualGroup(features, blocks) for _ in range(groups)],
            nn.Conv2d(features, features, 3, padding=1),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(features, 3 * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, low: torch.Tensor) -> torch.Tensor:
        features = self.head(low)
        return self.tail(features + self.body(features))


EXPECTED = {"rcan": {"parameters": 4136724, "convolution_macs": 16795853824}}


def make_model() -> nn.Module:
    return RCAN()


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def convolution_macs(model: nn.Module) -> int:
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
            model(torch.zeros(1, 3, 64, 64, device=device))
    finally:
        for handle in handles:
            handle.remove()
    return total


def self_check() -> dict:
    model = make_model().eval()
    actual = {"parameters": parameter_count(model), "convolution_macs": convolution_macs(model)}
    expected = EXPECTED["rcan"]
    if actual["parameters"] != expected["parameters"]:
        raise RuntimeError(f"RCAN parameter mismatch: {actual} != {expected}")
    if expected["convolution_macs"] is not None and actual["convolution_macs"] != expected["convolution_macs"]:
        raise RuntimeError(f"RCAN MAC mismatch: {actual} != {expected}")
    if model(torch.zeros(1, 3, 64, 64)).shape != (1, 3, 128, 128):
        raise RuntimeError("Bad RCAN output shape")
    return {"rcan": actual, "comparison_basis": "matched supervision budget, not matched compute",
            "depth_note": "10 groups x 5 blocks; reduced from the published 20-block groups"}


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), indent=2))
