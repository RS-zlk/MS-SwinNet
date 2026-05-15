"""CFFormer aligned MLP decoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MLP(nn.Module):
    """Linear embedding over per-pixel tokens."""

    def __init__(self, input_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(2).transpose(1, 2)
        return self.proj(x)


class AlignedModule(nn.Module):
    """Learned flow-based alignment from high- to low-resolution features."""

    def __init__(self, inplane: int, outplane: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.down_h = nn.Conv2d(inplane, outplane, 1, bias=False)
        self.down_l = nn.Conv2d(inplane, outplane, 1, bias=False)
        self.flow_make = nn.Conv2d(outplane * 2, 2, kernel_size=kernel_size, padding=1, bias=False)

    def forward(self, low_feature: torch.Tensor, high_feature: torch.Tensor) -> torch.Tensor:
        high_feature_origin = high_feature
        height, width = low_feature.shape[2:]
        size = (height, width)
        low_feature = self.down_l(low_feature)
        high_feature = self.down_h(high_feature)
        high_feature = F.interpolate(high_feature, size=size, mode="bilinear", align_corners=True)
        flow = self.flow_make(torch.cat([high_feature, low_feature], dim=1))
        return self.flow_warp(high_feature_origin, flow, size=size)

    def flow_warp(self, x: torch.Tensor, flow: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        out_h, out_w = size
        batch_size = x.size(0)
        norm = torch.tensor([[[[out_w, out_h]]]], dtype=x.dtype, device=x.device)
        h = (
            torch.linspace(-1.0, 1.0, out_h, dtype=x.dtype, device=x.device)
            .view(-1, 1)
            .repeat(1, out_w)
        )
        w = torch.linspace(-1.0, 1.0, out_w, dtype=x.dtype, device=x.device).repeat(out_h, 1)
        grid = torch.cat((w.unsqueeze(2), h.unsqueeze(2)), dim=2)
        grid = grid.repeat(batch_size, 1, 1, 1)
        grid = grid + flow.permute(0, 2, 3, 1) / norm
        return F.grid_sample(x, grid, align_corners=True)


class MLPAlignDecoder(nn.Module):
    """Multi-scale aligned decoder used by CFFormer."""

    def __init__(
        self,
        in_channels: list[int] | tuple[int, int, int, int],
        num_classes: int,
        embed_dim: int = 256,
        dropout_ratio: float = 0.1,
        norm_layer: type[nn.BatchNorm2d] = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        c1_in, c2_in, c3_in, c4_in = in_channels
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else nn.Identity()

        self.linear_c4 = MLP(input_dim=c4_in, embed_dim=embed_dim)
        self.linear_c3 = MLP(input_dim=c3_in, embed_dim=embed_dim)
        self.linear_c2 = MLP(input_dim=c2_in, embed_dim=embed_dim)
        self.linear_c1 = MLP(input_dim=c1_in, embed_dim=embed_dim)

        self.aligned_c4 = AlignedModule(embed_dim, embed_dim // 2)
        self.aligned_c3 = AlignedModule(embed_dim, embed_dim // 2)
        self.aligned_c2 = AlignedModule(embed_dim, embed_dim // 2)

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=1),
            norm_layer(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.linear_pred = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(
        self, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        c1, c2, c3, c4 = inputs
        batch_size = c4.shape[0]

        c1_proj = (
            self.linear_c1(c1).permute(0, 2, 1).reshape(batch_size, -1, c1.shape[2], c1.shape[3])
        )
        c2_proj = (
            self.linear_c2(c2).permute(0, 2, 1).reshape(batch_size, -1, c2.shape[2], c2.shape[3])
        )
        c3_proj = (
            self.linear_c3(c3).permute(0, 2, 1).reshape(batch_size, -1, c3.shape[2], c3.shape[3])
        )
        c4_proj = (
            self.linear_c4(c4).permute(0, 2, 1).reshape(batch_size, -1, c4.shape[2], c4.shape[3])
        )

        c2_proj = self.aligned_c2(c1_proj, c2_proj)
        c3_proj = self.aligned_c3(c1_proj, c3_proj)
        c4_proj = self.aligned_c4(c1_proj, c4_proj)

        fused = self.linear_fuse(torch.cat([c4_proj, c3_proj, c2_proj, c1_proj], dim=1))
        fused = self.dropout(fused)
        return self.linear_pred(fused)
