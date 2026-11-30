"""
M2 roof SR — RRDB(ESRGAN 生成器) 8× baseline(论文 Table 5.4 对比行)

官方 ESRGAN 生成器架构(Residual-in-Residual Dense Block),8× 用 3 级 ×2 上采样。
容量与 SwinIR-light 对齐(nf=32, nb=6 ≈ 1.0M 参数,ours 1.38M),
保证"架构对比"在同参数量级下成立;用与 ours 相同的 Charbonnier 配方训练。

参考: Xintao Wang et al., ESRGAN, ECCVW 2018 (官方 RRDBNet 结构)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    """ESRGAN 的 RDB: 5 层 dense 连接,残差缩放 0.2。"""

    def __init__(self, nf: int = 32, gc: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf + 0 * gc, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + 1 * gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x + 0.2 * x5


class RRDB(nn.Module):
    """3 个 RDB 串联 + 残差缩放。"""

    def __init__(self, nf: int = 32, gc: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDBNet(nn.Module):
    """RRDB 生成器,scale=8 (3 级 nearest+conv ×2)。

    与 RoofSRNet 接口一致: 输入 (B,3,64,64) [0,1] → 输出 (B,3,512,512)。
    """

    def __init__(self, in_nc: int = 3, out_nc: int = 3, nf: int = 32,
                 nb: int = 6, gc: int = 32, scale: int = 8):
        super().__init__()
        assert scale in (2, 4, 8), "仅支持 2^n"
        self.n_up = {2: 1, 4: 2, 8: 3}[scale]
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        # 上采样
        self.upconvs = nn.ModuleList([nn.Conv2d(nf, nf, 3, 1, 1) for _ in range(self.n_up)])
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 官方结构: fea = conv_first(x) + conv_body(body(conv_first(x)))
        f0 = self.conv_first(x)
        fea = f0 + self.conv_body(self.body(f0))
        for up in self.upconvs:
            fea = self.lrelu(up(F.interpolate(fea, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(fea)))


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = RRDBNet().to(dev)
    n = sum(p.numel() for p in m.parameters())
    x = torch.rand(1, 3, 64, 64, device=dev)
    y = m(x)
    print(f"RRDBNet 8×: params={n/1e6:.2f}M, in {tuple(x.shape)} → out {tuple(y.shape)}")
    assert y.shape == (1, 3, 512, 512), y.shape
    y.mean().backward()
    g = m.body[0].rdb1.conv1.weight.grad
    assert g is not None and torch.isfinite(g).all()
    print("grad ok")
    if dev == "cuda":
        print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
    print("[PASS] RRDBNet 自检通过")
