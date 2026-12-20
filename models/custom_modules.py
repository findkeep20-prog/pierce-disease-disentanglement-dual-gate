# -*- coding: utf-8 -*-
"""Custom PyTorch attention modules for YOLOv8n-CA-ECA-LSK (3,089,399 params).

Modules:
  - ECA, SPPF_ECA: Efficient Channel Attention applied after SPPF cv2.
  - CoordAttention, C2fCA: Coordinate Attention appended to C2f output.
  - LSKBlock, LSK: Large Selective Kernel block with outer BN + residual wrapper.

Ultralytics Registration (``ultralytics/nn/tasks.py``):
  1. Place these classes in ``ultralytics/nn/modules/block.py`` and re-export
     ``C2fCA``, ``SPPF_ECA``, ``LSK`` from ``ultralytics/nn/modules/__init__.py``.
  2. Import ``C2fCA``, ``SPPF_ECA``, ``LSK`` in ``ultralytics/nn/tasks.py``.
  3. Inside ``parse_model()``, add ``C2fCA``, ``SPPF_ECA``, ``LSK`` to
     ``base_modules`` and ``C2fCA`` to ``repeat_modules``.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.conv import Conv
    from ultralytics.nn.modules.block import Bottleneck, SPPF
except ImportError:  # Standalone PyTorch fallback for unit tests without ultralytics
    def _autopad(k, p=None, d=1):
        if d > 1:
            k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
        if p is None:
            p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
        return p

    class Conv(nn.Module):
        default_act = nn.SiLU()

        def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p=None, g: int = 1, d: int = 1, act=True):
            super().__init__()
            self.conv = nn.Conv2d(c1, c2, k, s, _autopad(k, p, d), groups=g, dilation=d, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.bn(self.conv(x)))

    class Bottleneck(nn.Module):
        def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k=(3, 3), e: float = 0.5):
            super().__init__()
            c_ = int(c2 * e)
            self.cv1 = Conv(c1, c_, k[0], 1)
            self.cv2 = Conv(c_, c2, k[1], 1, g=g)
            self.add = shortcut and c1 == c2

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

    class SPPF(nn.Module):
        def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
            super().__init__()
            c_ = c1 // 2
            self.cv1 = Conv(c1, c_, 1, 1, act=False)
            self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
            self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
            self.n = n
            self.add = shortcut and c1 == c2

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = [self.cv1(x)]
            y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
            y = self.cv2(torch.cat(y, 1))
            return y + x if getattr(self, "add", False) else y


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020) via adaptive 1D conv."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)


class SPPF_ECA(SPPF):
    """SPPF with ECA recalibration applied after cv2 (set shortcut=False for SPPF-ECA)."""

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = True):
        super().__init__(c1, c2, k, n, shortcut)
        self.eca = ECA(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
        y = self.cv2(torch.cat(y, 1))
        y = self.eca(y)
        return y + x if getattr(self, "add", False) else y


class CoordAttention(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) factorized along H and W axes."""

    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.fc1 = nn.Conv2d(channels, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU()
        self.fc_h = nn.Conv2d(mid, channels, 1, bias=False)
        self.fc_w = nn.Conv2d(mid, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, _ = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.fc1(torch.cat([x_h, x_w], dim=2))))
        x_h = self.fc_h(y[:, :, :h, :]).sigmoid()
        x_w = self.fc_w(y[:, :, h:, :]).sigmoid().permute(0, 1, 3, 2)
        return x * x_h * x_w


class C2fCA(nn.Module):
    """CSP Bottleneck (C2f) enhanced with output Coordinate Attention."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
        ca_reduction: int = 32,
    ):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0)
            for _ in range(n)
        )
        self.ca = CoordAttention(c2, reduction=ca_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.ca(self.cv2(torch.cat(y, 1)))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.ca(self.cv2(torch.cat(y, 1)))


class LSKBlock(nn.Module):
    """Large Selective Kernel block (5x5 DWConv + dilated 7x7 d=3 DWConv with spatial gating)."""

    def __init__(self, c1: int):
        super().__init__()
        self.conv0 = nn.Conv2d(c1, c1, 1)
        self.bn0 = nn.BatchNorm2d(c1)
        self.conv1 = nn.Conv2d(c1, c1, 5, padding=2, groups=c1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c1, 7, stride=1, padding=9, groups=c1, dilation=3)
        self.bn2 = nn.BatchNorm2d(c1)
        self.conv3 = nn.Conv2d(c1, c1 // 2, 1)
        self.conv4 = nn.Conv2d(c1, c1 // 2, 1)
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv5 = nn.Conv2d(c1 // 2, c1, 1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.act(self.bn0(self.conv0(x)))
        attn1 = self.act(self.bn1(self.conv1(attn)))
        attn2 = self.act(self.bn2(self.conv2(attn1)))

        s1 = self.conv3(attn1)
        s2 = self.conv4(attn2)
        s_cat = torch.cat([s1, s2], dim=1)

        sel = torch.cat([s_cat.mean(dim=1, keepdim=True), s_cat.max(dim=1, keepdim=True)[0]], dim=1)
        sel = self.conv_squeeze(sel).softmax(dim=1)
        fused = s1 * sel[:, 0:1] + s2 * sel[:, 1:2]
        return self.conv5(fused)


class LSK(nn.Module):
    """YOLO-YAML wrapper around LSKBlock with BN, additive residual, and SiLU."""

    def __init__(self, c1: int, c2: int | None = None):
        super().__init__()
        c2 = c1 if c2 is None else c2
        self.lsk = LSKBlock(c1)
        self.proj = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn(self.proj(self.lsk(x)))
        if x.shape == out.shape:
            out = out + x
        return self.act(out)


def register_in_ultralytics() -> None:
    """Attach custom modules to ``ultralytics.nn`` namespaces at runtime.

    For YAML model construction, also register ``C2fCA``, ``SPPF_ECA``, and
    ``LSK`` in ``base_modules`` (and ``C2fCA`` in ``repeat_modules``) inside
    ``ultralytics/nn/tasks.py::parse_model``.
    """
    import ultralytics.nn.modules as umod
    import ultralytics.nn.modules.block as ublock
    import ultralytics.nn.tasks as utasks

    for name, cls in (
        ("ECA", ECA),
        ("SPPF_ECA", SPPF_ECA),
        ("CoordAttention", CoordAttention),
        ("C2fCA", C2fCA),
        ("LSKBlock", LSKBlock),
        ("LSK", LSK),
    ):
        setattr(ublock, name, cls)
        setattr(umod, name, cls)
        setattr(utasks, name, cls)


__all__ = [
    "ECA",
    "SPPF_ECA",
    "CoordAttention",
    "C2fCA",
    "LSKBlock",
    "LSK",
    "register_in_ultralytics",
]
