"""Feature fusion modules for dual-stream models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelSE(nn.Module):
    """Squeeze-excitation block for channel attention."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attn(x)


class ConcatSEFusion(nn.Module):
    """Concat two feature maps then apply channel attention."""

    def __init__(
        self,
        rgb_channels: int,
        ms_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.ms_proj = nn.Conv2d(ms_channels, rgb_channels, kernel_size=1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(rgb_channels * 2, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.se = ChannelSE(out_channels)

    def forward(self, rgb_feat: torch.Tensor, ms_feat: torch.Tensor) -> torch.Tensor:
        ms_feat = F.interpolate(ms_feat, size=rgb_feat.shape[-2:], mode="bilinear", align_corners=False)
        ms_feat = self.ms_proj(ms_feat)
        fused = self.fuse(torch.cat([rgb_feat, ms_feat], dim=1))
        return self.se(fused)

