"""Models for the registered competitiveness extension.

All networks operate on bicubic 128x128 input and predict an additive correction
 to a supplied RGB affine baseline. No evaluation data are used in this module.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CMCNN(nn.Module):
    """Three-layer full-resolution residual CNN, registered width 32."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def correction(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward(self, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        return base + self.correction(x)


class ResidualDenseBlock(nn.Module):
    def __init__(self, nf: int = 5, gc: int = 5) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, padding=1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, padding=1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, padding=1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, padding=1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, padding=1)
        self.activation = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.activation(self.conv1(x))
        x2 = self.activation(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.activation(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.activation(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))
        return x + 0.2 * x5


class RRDBTrunk(nn.Module):
    def __init__(self, nf: int = 5, gc: int = 5) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class CMRRDB(nn.Module):
    """Full-resolution one-RRDB residual model; no resolution-changing layer."""

    def __init__(self) -> None:
        super().__init__()
        nf, gc = 5, 5
        self.conv_first = nn.Conv2d(3, nf, 3, padding=1)
        self.body = RRDBTrunk(nf, gc)
        self.conv_body = nn.Conv2d(nf, nf, 3, padding=1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, padding=1)
        self.conv_last = nn.Conv2d(nf, 3, 3, padding=1)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
        nn.init.zeros_(self.conv_last.weight)
        nn.init.zeros_(self.conv_last.bias)

    def correction(self, x: torch.Tensor) -> torch.Tensor:
        f0 = self.conv_first(x)
        features = f0 + self.conv_body(self.body(f0))
        return self.conv_last(self.activation(self.conv_hr(features)))

    def forward(self, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        return base + self.correction(x)


def gaussian_kernel_5x5(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coordinates = torch.arange(-2, 3, device=device, dtype=dtype)
    one_d = torch.exp(-(coordinates ** 2) / 2.0)
    one_d = one_d / one_d.sum()
    kernel = torch.outer(one_d, one_d)
    return kernel.expand(3, 1, 5, 5)


def low_pass(correction: torch.Tensor) -> torch.Tensor:
    """Fixed reflect-padded depthwise Gaussian filtering, sigma one pixel."""
    kernel = gaussian_kernel_5x5(correction.device, correction.dtype)
    padded = F.pad(correction, (2, 2, 2, 2), mode="reflect")
    return F.conv2d(padded, kernel, groups=3)


def fsgr_prediction(
    model: CMCNN,
    x: torch.Tensor,
    base: torch.Tensor,
    gate_low: float,
    gate_high: float,
) -> torch.Tensor:
    correction = model.correction(x)
    low = low_pass(correction)
    high = correction - low
    return base + gate_low * low + gate_high * high


def make_model(family: str) -> nn.Module:
    if family == "cmcnn":
        return CMCNN()
    if family == "cmrrdb":
        return CMRRDB()
    raise ValueError(family)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def convolution_macs(model: nn.Module, input_shape: tuple[int, int, int, int] = (1, 3, 128, 128)) -> int:
    """Count multiply-accumulates at convolution outputs; bias/activation excluded."""
    total = 0
    handles = []

    def hook(module: nn.Conv2d, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        nonlocal total
        batch, out_channels, out_h, out_w = output.shape
        kernel_h, kernel_w = module.kernel_size
        per_output = (module.in_channels // module.groups) * kernel_h * kernel_w
        total += int(batch * out_channels * out_h * out_w * per_output)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            x = torch.zeros(input_shape)
            base = torch.zeros_like(x)
            model(x, base)
    finally:
        for handle in handles:
            handle.remove()
    return total


EXPECTED = {
    "cmcnn": {"parameters": 11011, "convolution_macs": 179306496},
    "cmrrdb": {"parameters": 10938, "convolution_macs": 177684480},
}


def self_check() -> dict:
    output = {}
    for family, expected in EXPECTED.items():
        model = make_model(family).eval()
        actual = {"parameters": parameter_count(model), "convolution_macs": convolution_macs(model)}
        if actual != expected:
            raise RuntimeError(f"{family} registered model mismatch: {actual} != {expected}")
        x = torch.rand(2, 3, 128, 128)
        base = torch.rand_like(x)
        if model(x, base).shape != x.shape:
            raise RuntimeError(f"Bad output shape for {family}")
        output[family] = actual
    cnn = CMCNN().eval()
    x, base = torch.rand(1, 3, 128, 128), torch.rand(1, 3, 128, 128)
    with torch.inference_mode():
        direct = cnn(x, base)
        gated = fsgr_prediction(cnn, x, base, 1.0, 1.0)
        zero = fsgr_prediction(cnn, x, base, 0.0, 0.0)
    if not torch.allclose(direct, gated, atol=1e-6, rtol=1e-6):
        raise RuntimeError("FSGR unit gates do not reproduce CM-CNN")
    if not torch.equal(zero, base):
        raise RuntimeError("FSGR zero gates do not reproduce affine base")
    output["fsgr"] = {
        "trainable_parameters": parameter_count(cnn),
        "fixed_low_pass_macs": 3 * 25 * 128 * 128,
        "unit_gates_equal_cmcnn": True,
        "zero_gates_equal_affine": True,
        "cnn_to_rrdb_mac_ratio": output["cmcnn"]["convolution_macs"] / output["cmrrdb"]["convolution_macs"],
        "fsgr_to_rrdb_mac_ratio": (output["cmcnn"]["convolution_macs"] + 3 * 25 * 128 * 128) / output["cmrrdb"]["convolution_macs"],
    }
    return output


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), indent=2))
