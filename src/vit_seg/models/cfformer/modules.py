"""Core CFFormer fusion modules adapted for this codebase."""

from __future__ import annotations

import math

import torch
from timm.models.layers import trunc_normal_
from torch import nn


class ChannelWeights(nn.Module):
    """Estimate cross-branch channel reweighting terms."""

    def __init__(self, dim: int, reduction: int = 1) -> None:
        super().__init__()
        hidden_dim = max(1, dim * 6 // reduction)
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim * 6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, self.dim * 2),
            nn.Sigmoid(),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch_size = x1.shape[0]
        x = torch.cat((x1, x2), dim=1)
        avg = self.avg_pool(x).view(batch_size, self.dim * 2)
        std = torch.std(x, dim=(2, 3), keepdim=True).view(batch_size, self.dim * 2)
        max_value = self.max_pool(x).view(batch_size, self.dim * 2)
        y = torch.cat((avg, std, max_value), dim=1)
        y = self.mlp(y).view(batch_size, self.dim * 2, 1)
        return y.reshape(batch_size, 2, self.dim, 1, 1).permute(1, 0, 2, 3, 4)


class SpatialWeights(nn.Module):
    """Estimate cross-branch spatial reweighting terms."""

    def __init__(self, dim: int, reduction: int = 1) -> None:
        super().__init__()
        hidden_dim = max(1, dim // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim * 2, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = x1.shape
        x = torch.cat((x1, x2), dim=1)
        return self.mlp(x).reshape(batch_size, 2, 1, height, width).permute(1, 0, 2, 3, 4)


class FeatureCorrectionS2C(nn.Module):
    """Spatial-first then channel-wise feature correction."""

    def __init__(self, dim: int, reduction: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.eps = eps
        self.spatial_weights = SpatialWeights(dim=dim, reduction=reduction)
        self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)

        spatial_weights = self.spatial_weights(x1, x2)
        x1_1 = x1 + fuse_weights[0] * spatial_weights[1] * x2
        x2_1 = x2 + fuse_weights[0] * spatial_weights[0] * x1

        channel_weights = self.channel_weights(x1_1, x2_1)
        main_out = x1_1 + fuse_weights[1] * channel_weights[1] * x2_1
        aux_out = x2_1 + fuse_weights[1] * channel_weights[0] * x1_1
        return main_out, aux_out


class CrossAttention(nn.Module):
    """Bidirectional cross-attention over flattened spatial tokens."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        sr_ratio: int = 1,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.q1 = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv1 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q2 = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            kernel_size = sr_ratio + 1
            padding = sr_ratio // 2
            self.sr1 = nn.Conv2d(
                dim,
                dim,
                kernel_size=kernel_size,
                stride=sr_ratio,
                padding=padding,
                groups=dim,
            )
            self.norm1 = nn.LayerNorm(dim)
            self.sr2 = nn.Conv2d(
                dim,
                dim,
                kernel_size=kernel_size,
                stride=sr_ratio,
                padding=padding,
                groups=dim,
            )
            self.norm2 = nn.LayerNorm(dim)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, height: int, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, channels = x1.shape
        q1 = self.q1(x1).reshape(batch_size, -1, self.num_heads, channels // self.num_heads)
        q2 = self.q2(x2).reshape(batch_size, -1, self.num_heads, channels // self.num_heads)
        q1 = q1.permute(0, 2, 1, 3).contiguous()
        q2 = q2.permute(0, 2, 1, 3).contiguous()

        if self.sr_ratio > 1:
            x1_down = x1.permute(0, 2, 1).reshape(batch_size, channels, height, width)
            x1_down = self.sr1(x1_down).reshape(batch_size, channels, -1).permute(0, 2, 1)
            x1_down = self.norm1(x1_down)
            kv1 = self.kv1(x1_down).reshape(
                batch_size, -1, 2, self.num_heads, channels // self.num_heads
            )
            kv1 = kv1.permute(2, 0, 3, 1, 4)

            x2_down = x2.permute(0, 2, 1).reshape(batch_size, channels, height, width)
            x2_down = self.sr2(x2_down).reshape(batch_size, channels, -1).permute(0, 2, 1)
            x2_down = self.norm2(x2_down)
            kv2 = self.kv2(x2_down).reshape(
                batch_size, -1, 2, self.num_heads, channels // self.num_heads
            )
            kv2 = kv2.permute(2, 0, 3, 1, 4)
        else:
            kv1 = self.kv1(x1).reshape(
                batch_size, -1, 2, self.num_heads, channels // self.num_heads
            )
            kv1 = kv1.permute(2, 0, 3, 1, 4)
            kv2 = self.kv2(x2).reshape(
                batch_size, -1, 2, self.num_heads, channels // self.num_heads
            )
            kv2 = kv2.permute(2, 0, 3, 1, 4)

        k1, v1 = kv1[0], kv1[1]
        k2, v2 = kv2[0], kv2[1]

        attn1 = (q1 @ k2.transpose(-2, -1)) * self.scale
        attn1 = attn1.softmax(dim=-1)
        attn2 = (q2 @ k1.transpose(-2, -1)) * self.scale
        attn2 = attn2.softmax(dim=-1)

        main_out = (attn1 @ v2).transpose(1, 2).reshape(batch_size, -1, channels)
        aux_out = (attn2 @ v1).transpose(1, 2).reshape(batch_size, -1, channels)
        return main_out, aux_out


class FeatureInteraction(nn.Module):
    """Cross-attention interaction block used inside FFM."""

    def __init__(
        self,
        dim: int,
        reduction: int = 1,
        num_heads: int | None = None,
        sr_ratio: int | None = None,
        norm_layer: type[nn.LayerNorm] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        reduced_dim = max(1, dim // reduction)
        self.channel_proj1 = nn.Linear(dim, reduced_dim * 2)
        self.channel_proj2 = nn.Linear(dim, reduced_dim * 2)
        self.act1 = nn.ReLU(inplace=True)
        self.act2 = nn.ReLU(inplace=True)
        self.cross_attn = CrossAttention(
            reduced_dim,
            num_heads=num_heads or 1,
            sr_ratio=sr_ratio or 1,
        )
        self.end_proj1 = nn.Linear(reduced_dim * 2, dim)
        self.end_proj2 = nn.Linear(reduced_dim * 2, dim)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, height: int, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y1, z1 = self.act1(self.channel_proj1(x1)).chunk(2, dim=-1)
        y2, z2 = self.act2(self.channel_proj2(x2)).chunk(2, dim=-1)
        c1, c2 = self.cross_attn(z1, z2, height, width)
        y1 = torch.cat((y1, c1), dim=-1)
        y2 = torch.cat((y2, c2), dim=-1)
        main_out = self.norm1(x1 + self.end_proj1(y1))
        aux_out = self.norm2(x2 + self.end_proj2(y2))
        return main_out, aux_out


class ChannelEmbed(nn.Module):
    """Project concatenated token streams back to a fused feature map."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        reduction: int = 1,
        norm_layer: type[nn.BatchNorm2d] = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        mid_channels = max(1, out_channels // reduction)
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.channel_embed = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=True),
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True,
                groups=mid_channels,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=True),
            norm_layer(out_channels),
        )
        self.norm = norm_layer(out_channels)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch_size, num_tokens, channels = x.shape
        x = x.permute(0, 2, 1).reshape(batch_size, channels, height, width).contiguous()
        residual = self.residual(x)
        x = self.channel_embed(x)
        return self.norm(residual + x)


class FeatureFusion(nn.Module):
    """Feature fusion module from CFFormer."""

    def __init__(
        self,
        dim: int,
        reduction: int = 1,
        sr_ratio: int = 1,
        num_heads: int | None = None,
        norm_layer: type[nn.BatchNorm2d] = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        self.cross = FeatureInteraction(
            dim=dim,
            reduction=reduction,
            num_heads=num_heads,
            sr_ratio=sr_ratio,
        )
        self.channel_emb = ChannelEmbed(
            in_channels=dim * 2,
            out_channels=dim,
            reduction=reduction,
            norm_layer=norm_layer,
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x1.shape
        x1 = x1.flatten(2).transpose(1, 2)
        x2 = x2.flatten(2).transpose(1, 2)
        x1, x2 = self.cross(x1, x2, height, width)
        fuse = torch.cat((x1, x2), dim=-1)
        return self.channel_emb(fuse, height, width)
