"""Dual-stream feature-fusion model wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..backbones.hf_feature_encoders import EncoderConfig, build_encoder
from ..fusion.concat_se import ConcatSEFusion


@dataclass(slots=True)
class DualStreamConfigArgs:
    """Configuration for dual-stream model."""

    architecture: str = "baseline"
    num_labels: int = 3
    image_size: int = 512
    rgb_encoder: str = "segformer_b0"
    ms_encoder: str = "swin_tiny"
    fusion: str = "concat_se"
    pretrained: bool = True
    disable_rgb: bool = False
    disable_ms: bool = False
    ms_band_mask: Sequence[int] | None = None
    rgb_in_channels: int = 3
    ms_in_channels: int = 8
    backbone_variant: str = "smt_t"
    decoder_name: str = "mlp_align"
    decoder_embed_dim: int = 256


class SimpleDecodeHead(nn.Module):
    """A compact decode head compatible with single-output training."""

    def __init__(self, in_channels: int, num_labels: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_labels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class DualStreamWrapper(nn.Module):
    """Dual-stream asymmetric feature fusion segmentation model."""

    def __init__(self, cfg: DualStreamConfigArgs) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.disable_rgb and cfg.disable_ms:
            raise ValueError("Both RGB and MS branches are disabled.")

        self.rgb_encoder = None
        self.ms_encoder = None
        if not cfg.disable_rgb:
            self.rgb_encoder = build_encoder(
                EncoderConfig(
                    name=cfg.rgb_encoder, in_channels=cfg.rgb_in_channels, pretrained=cfg.pretrained
                )
            )
        if not cfg.disable_ms:
            self.ms_encoder = build_encoder(
                EncoderConfig(
                    name=cfg.ms_encoder, in_channels=cfg.ms_in_channels, pretrained=cfg.pretrained
                )
            )

        if self.rgb_encoder is not None and self.ms_encoder is not None:
            if cfg.fusion != "concat_se":
                raise ValueError(f"Unsupported fusion mode: {cfg.fusion}")
            self.fusion = ConcatSEFusion(
                rgb_channels=self.rgb_encoder.out_channels,
                ms_channels=self.ms_encoder.out_channels,
                out_channels=self.rgb_encoder.out_channels,
            )
            decode_channels = self.rgb_encoder.out_channels
        elif self.rgb_encoder is not None:
            self.fusion = None
            decode_channels = self.rgb_encoder.out_channels
        else:
            self.fusion = None
            decode_channels = self.ms_encoder.out_channels  # type: ignore[union-attr]

        self.decode_head = SimpleDecodeHead(in_channels=decode_channels, num_labels=cfg.num_labels)

    def _apply_ms_band_mask(self, ms: torch.Tensor) -> torch.Tensor:
        if self.cfg.ms_band_mask is None:
            return ms
        if len(self.cfg.ms_band_mask) != ms.shape[1]:
            raise ValueError(
                f"ms_band_mask length mismatch: expected {ms.shape[1]}, got {len(self.cfg.ms_band_mask)}."
            )
        band_mask = torch.tensor(self.cfg.ms_band_mask, device=ms.device, dtype=ms.dtype).view(
            1, -1, 1, 1
        )
        return ms * band_mask

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:  # type: ignore[override]
        if "rgb" not in inputs or "ms" not in inputs:
            raise ValueError("DualStreamWrapper expects input dict with keys: 'rgb', 'ms'.")

        rgb = inputs["rgb"]
        ms = self._apply_ms_band_mask(inputs["ms"])

        rgb_feat = self.rgb_encoder(rgb) if self.rgb_encoder is not None else None
        ms_feat = self.ms_encoder(ms) if self.ms_encoder is not None else None

        if rgb_feat is None and ms_feat is None:
            raise RuntimeError("No active branch to produce features.")
        if rgb_feat is not None and ms_feat is not None:
            fused = self.fusion(rgb_feat, ms_feat)  # type: ignore[misc]
            logits = self.decode_head(fused)
        elif rgb_feat is not None:
            logits = self.decode_head(rgb_feat)
        else:
            # no-rgb ablation fast path:
            # decode at MS feature resolution first, then upsample low-channel logits.
            logits = self.decode_head(ms_feat)  # type: ignore[arg-type]
        if logits.shape[-2:] != rgb.shape[-2:]:
            logits = F.interpolate(
                logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False
            )
        return logits
