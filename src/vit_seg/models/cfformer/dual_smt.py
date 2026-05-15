"""Dual-branch SMT backbone with CFFormer fusion blocks."""

from __future__ import annotations

import math
from functools import partial

import torch
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from torch import nn

from .modules import FeatureCorrectionS2C, FeatureFusion


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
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

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x + self.dwconv(x, height, width))
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DWConv(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch_size, num_tokens, channels = x.shape
        x = x.transpose(1, 2).view(batch_size, channels, height, width)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        ca_num_heads: int = 4,
        sa_num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ca_attention: int = 1,
        expand_ratio: int = 2,
    ) -> None:
        super().__init__()
        if dim % ca_num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by ca_num_heads={ca_num_heads}.")
        if dim % sa_num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by sa_num_heads={sa_num_heads}.")

        self.ca_attention = ca_attention
        self.dim = dim
        self.ca_num_heads = ca_num_heads
        self.sa_num_heads = sa_num_heads
        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.split_groups = self.dim // ca_num_heads

        if ca_attention == 1:
            self.v = nn.Linear(dim, dim, bias=qkv_bias)
            self.s = nn.Linear(dim, dim, bias=qkv_bias)
            for i in range(self.ca_num_heads):
                local_conv = nn.Conv2d(
                    dim // self.ca_num_heads,
                    dim // self.ca_num_heads,
                    kernel_size=3 + i * 2,
                    padding=1 + i,
                    stride=1,
                    groups=dim // self.ca_num_heads,
                )
                setattr(self, f"local_conv_{i + 1}", local_conv)
            self.proj0 = nn.Conv2d(
                dim,
                dim * expand_ratio,
                kernel_size=1,
                padding=0,
                stride=1,
                groups=self.split_groups,
            )
            self.bn = nn.BatchNorm2d(dim * expand_ratio)
            self.proj1 = nn.Conv2d(dim * expand_ratio, dim, kernel_size=1, padding=0, stride=1)
        else:
            head_dim = dim // sa_num_heads
            self.scale = qk_scale or head_dim**-0.5
            self.q = nn.Linear(dim, dim, bias=qkv_bias)
            self.attn_drop = nn.Dropout(attn_drop)
            self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
            self.dw_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, stride=1, groups=dim)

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

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch_size, num_tokens, channels = x.shape
        if self.ca_attention == 1:
            v = self.v(x)
            s = self.s(x).reshape(
                batch_size, height, width, self.ca_num_heads, channels // self.ca_num_heads
            )
            s = s.permute(3, 0, 4, 1, 2)
            for i in range(self.ca_num_heads):
                local_conv = getattr(self, f"local_conv_{i + 1}")
                s_i = local_conv(s[i]).reshape(batch_size, self.split_groups, -1, height, width)
                s_out = s_i if i == 0 else torch.cat([s_out, s_i], dim=2)
            s_out = s_out.reshape(batch_size, channels, height, width)
            s_out = self.proj1(self.act(self.bn(self.proj0(s_out)))).reshape(
                batch_size, channels, num_tokens
            )
            s_out = s_out.permute(0, 2, 1)
            x = s_out * v
        else:
            q = self.q(x).reshape(
                batch_size, num_tokens, self.sa_num_heads, channels // self.sa_num_heads
            )
            q = q.permute(0, 2, 1, 3)
            kv = self.kv(x).reshape(
                batch_size, -1, 2, self.sa_num_heads, channels // self.sa_num_heads
            )
            kv = kv.permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            v_reshaped = v.transpose(1, 2).reshape(batch_size, num_tokens, channels)
            v_conv = v_reshaped.transpose(1, 2).view(batch_size, channels, height, width)
            x = (attn @ v).transpose(1, 2).reshape(batch_size, num_tokens, channels)
            x = x + self.dw_conv(v_conv).view(batch_size, channels, num_tokens).transpose(1, 2)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        ca_num_heads: int,
        sa_num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        use_layerscale: bool = False,
        layerscale_value: float = 1e-4,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.LayerNorm] = nn.LayerNorm,
        ca_attention: int = 1,
        expand_ratio: int = 2,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            ca_num_heads=ca_num_heads,
            sa_num_heads=sa_num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            ca_attention=ca_attention,
            expand_ratio=expand_ratio,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.gamma_1: torch.Tensor | float = 1.0
        self.gamma_2: torch.Tensor | float = 1.0
        if use_layerscale:
            self.gamma_1 = nn.Parameter(layerscale_value * torch.ones(dim), requires_grad=True)
            self.gamma_2 = nn.Parameter(layerscale_value * torch.ones(dim), requires_grad=True)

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

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x), height, width))
        x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x), height, width))
        return x


class OverlapPatchEmbed(nn.Module):
    """Image to patch embedding."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 3,
        stride: int = 2,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        patch_size = to_2tuple(patch_size)
        _ = to_2tuple(img_size)
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=(patch_size[0] // 2, patch_size[1] // 2),
        )
        self.norm = nn.LayerNorm(embed_dim)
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, height, width = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, height, width


class Head(nn.Module):
    def __init__(self, head_conv: int, dim: int, in_chans: int) -> None:
        super().__init__()
        stem = [
            nn.Conv2d(
                in_chans,
                dim,
                head_conv,
                2,
                padding=3 if head_conv == 7 else 1,
                bias=False,
            ),
            nn.BatchNorm2d(dim),
            nn.ReLU(True),
            nn.Conv2d(dim, dim, kernel_size=2, stride=2),
        ]
        self.conv = nn.Sequential(*stem)
        self.norm = nn.LayerNorm(dim)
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.conv(x)
        _, _, height, width = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, height, width


class DualSMT(nn.Module):
    def __init__(
        self,
        rgb_in_channels: int = 3,
        ms_in_channels: int = 8,
        img_size: int = 224,
        embed_dims: list[int] | tuple[int, int, int, int] = (64, 128, 256, 512),
        num_heads: list[int] | tuple[int, int, int, int] = (1, 2, 4, 8),
        ca_num_heads: list[int] | tuple[int, int, int, int] = (4, 4, 4, 1),
        sa_num_heads: list[int] | tuple[int, int, int, int] = (1, 1, 8, 16),
        mlp_ratios: list[int] | tuple[int, int, int, int] = (8, 6, 4, 2),
        sr_ratios: list[int] | tuple[int, int, int, int] = (8, 4, 2, 1),
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        use_layerscale: bool = False,
        layerscale_value: float = 1e-4,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: type[nn.LayerNorm] = partial(nn.LayerNorm, eps=1e-6),
        norm_fuse: type[nn.BatchNorm2d] = nn.BatchNorm2d,
        depths: list[int] | tuple[int, int, int, int] = (2, 2, 8, 1),
        ca_attentions: list[int] | tuple[int, int, int, int] = (1, 1, 1, 0),
        num_stages: int = 4,
        head_conv: int = 3,
        expand_ratio: int = 2,
    ) -> None:
        super().__init__()
        self.depths = depths
        self.num_stages = num_stages
        self.out_channels = list(embed_dims)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        self.fcms = nn.ModuleList()
        self.ffms = nn.ModuleList()

        for i in range(num_stages):
            if i == 0:
                patch_embed = Head(head_conv, embed_dims[i], in_chans=rgb_in_channels)
                aux_patch_embed = Head(head_conv, embed_dims[i], in_chans=ms_in_channels)
            else:
                stage_img_size = img_size if i == 0 else img_size // (2 ** (i + 1))
                patch_embed = OverlapPatchEmbed(
                    img_size=stage_img_size,
                    patch_size=3,
                    stride=2,
                    in_chans=embed_dims[i - 1],
                    embed_dim=embed_dims[i],
                )
                aux_patch_embed = OverlapPatchEmbed(
                    img_size=stage_img_size,
                    patch_size=3,
                    stride=2,
                    in_chans=embed_dims[i - 1],
                    embed_dim=embed_dims[i],
                )

            block = nn.ModuleList(
                [
                    Block(
                        dim=embed_dims[i],
                        ca_num_heads=ca_num_heads[i],
                        sa_num_heads=sa_num_heads[i],
                        mlp_ratio=mlp_ratios[i],
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        use_layerscale=use_layerscale,
                        layerscale_value=layerscale_value,
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[cur + j],
                        norm_layer=norm_layer,
                        ca_attention=0 if i == 2 and j % 2 != 0 else ca_attentions[i],
                        expand_ratio=expand_ratio,
                    )
                    for j in range(depths[i])
                ]
            )
            aux_block = nn.ModuleList(
                [
                    Block(
                        dim=embed_dims[i],
                        ca_num_heads=ca_num_heads[i],
                        sa_num_heads=sa_num_heads[i],
                        mlp_ratio=mlp_ratios[i],
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        use_layerscale=use_layerscale,
                        layerscale_value=layerscale_value,
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[cur + j],
                        norm_layer=norm_layer,
                        ca_attention=0 if i == 2 and j % 2 != 0 else ca_attentions[i],
                        expand_ratio=expand_ratio,
                    )
                    for j in range(depths[i])
                ]
            )

            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", block)
            setattr(self, f"norm{i + 1}", norm_layer(embed_dims[i]))
            setattr(self, f"aux_patch_embed{i + 1}", aux_patch_embed)
            setattr(self, f"aux_block{i + 1}", aux_block)
            setattr(self, f"aux_norm{i + 1}", norm_layer(embed_dims[i]))

            self.fcms.append(FeatureCorrectionS2C(dim=embed_dims[i], reduction=1))
            self.ffms.append(
                FeatureFusion(
                    dim=embed_dims[i],
                    reduction=1,
                    num_heads=num_heads[i],
                    norm_layer=norm_fuse,
                    sr_ratio=sr_ratios[i],
                )
            )
            cur += depths[i]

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

    def forward_features(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch_size = x1.shape[0]
        outs: list[torch.Tensor] = []

        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            block = getattr(self, f"block{i + 1}")
            norm = getattr(self, f"norm{i + 1}")
            aux_patch_embed = getattr(self, f"aux_patch_embed{i + 1}")
            aux_block = getattr(self, f"aux_block{i + 1}")
            aux_norm = getattr(self, f"aux_norm{i + 1}")

            x1, height, width = patch_embed(x1)
            x2, _, _ = aux_patch_embed(x2)
            for blk in block:
                x1 = blk(x1, height, width)
            for blk in aux_block:
                x2 = blk(x2, height, width)
            x1 = norm(x1)
            x2 = aux_norm(x2)

            x1 = x1.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
            x2 = x2.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
            x1, x2 = self.fcms[i](x1, x2)
            outs.append(self.ffms[i](x1, x2))

        return tuple(outs)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.forward_features(x1, x2)


class SMTTiny(DualSMT):
    def __init__(self, **kwargs) -> None:
        super().__init__(
            embed_dims=(64, 128, 256, 512),
            ca_num_heads=(4, 4, 4, 1),
            sa_num_heads=(1, 1, 8, 16),
            mlp_ratios=(4, 4, 4, 2),
            qkv_bias=True,
            depths=(2, 2, 8, 1),
            ca_attentions=(1, 1, 1, 0),
            head_conv=3,
            expand_ratio=2,
            **kwargs,
        )


class SMTSmall(DualSMT):
    def __init__(self, **kwargs) -> None:
        super().__init__(
            embed_dims=(64, 128, 256, 512),
            ca_num_heads=(4, 4, 4, 1),
            sa_num_heads=(1, 1, 8, 16),
            mlp_ratios=(4, 4, 4, 2),
            qkv_bias=True,
            depths=(3, 4, 18, 2),
            ca_attentions=(1, 1, 1, 0),
            head_conv=3,
            expand_ratio=2,
            **kwargs,
        )


class SMTBase(DualSMT):
    def __init__(self, **kwargs) -> None:
        super().__init__(
            embed_dims=(64, 128, 256, 512),
            ca_num_heads=(4, 4, 4, 1),
            sa_num_heads=(1, 1, 8, 16),
            mlp_ratios=(8, 6, 4, 2),
            qkv_bias=True,
            depths=(4, 6, 28, 2),
            ca_attentions=(1, 1, 1, 0),
            head_conv=7,
            expand_ratio=2,
            **kwargs,
        )


class SMTLarge(DualSMT):
    def __init__(self, **kwargs) -> None:
        super().__init__(
            embed_dims=(96, 192, 384, 768),
            ca_num_heads=(4, 4, 4, 1),
            sa_num_heads=(1, 1, 8, 16),
            num_heads=(2, 4, 8, 16),
            mlp_ratios=(8, 6, 4, 2),
            qkv_bias=True,
            depths=(4, 6, 28, 4),
            ca_attentions=(1, 1, 1, 0),
            head_conv=7,
            expand_ratio=2,
            **kwargs,
        )


def build_dual_smt(
    variant: str,
    *,
    rgb_in_channels: int,
    ms_in_channels: int,
    image_size: int,
) -> DualSMT:
    key = variant.strip().lower()
    kwargs = {
        "rgb_in_channels": rgb_in_channels,
        "ms_in_channels": ms_in_channels,
        "img_size": image_size,
    }
    if key == "smt_t":
        return SMTTiny(**kwargs)
    if key == "smt_s":
        return SMTSmall(**kwargs)
    if key == "smt_b":
        return SMTBase(**kwargs)
    if key == "smt_l":
        return SMTLarge(**kwargs)
    raise ValueError(f"Unsupported CFFormer backbone variant: {variant}")
