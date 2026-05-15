"""CFFormer wrapper aligned to this project's dual-stream interface."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..cfformer.decoder import MLPAlignDecoder
from ..cfformer.dual_smt import build_dual_smt
from .dual_stream_wrapper import DualStreamConfigArgs


class CFFormerWrapper(nn.Module):
    """CFFormer-style dual-stream segmentation model."""

    def __init__(self, cfg: DualStreamConfigArgs) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.disable_rgb or cfg.disable_ms:
            raise ValueError("CFFormer requires both RGB and MS branches to stay enabled.")
        if cfg.pretrained:
            raise ValueError(
                "CFFormer pretrained loading is not wired into this project yet. Set model.pretrained=false."
            )
        if cfg.decoder_name.strip().lower() != "mlp_align":
            raise ValueError(
                f"Unsupported CFFormer decoder: {cfg.decoder_name}. Only `mlp_align` is wired in."
            )

        self.backbone = build_dual_smt(
            cfg.backbone_variant,
            rgb_in_channels=cfg.rgb_in_channels,
            ms_in_channels=cfg.ms_in_channels,
            image_size=cfg.image_size,
        )
        self.decode_head = MLPAlignDecoder(
            in_channels=self.backbone.out_channels,
            num_classes=cfg.num_labels,
            embed_dim=cfg.decoder_embed_dim,
        )

    def _apply_ms_band_mask(self, ms: torch.Tensor) -> torch.Tensor:
        if self.cfg.ms_band_mask is None:
            return ms
        if len(self.cfg.ms_band_mask) != ms.shape[1]:
            raise ValueError(
                f"ms_band_mask length mismatch: expected {ms.shape[1]}, got {len(self.cfg.ms_band_mask)}."
            )
        band_mask = torch.as_tensor(self.cfg.ms_band_mask, device=ms.device, dtype=ms.dtype).view(
            1, -1, 1, 1
        )
        return ms * band_mask

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:  # type: ignore[override]
        if "rgb" not in inputs or "ms" not in inputs:
            raise ValueError("CFFormerWrapper expects input dict with keys: 'rgb' and 'ms'.")

        rgb = inputs["rgb"]
        ms = self._apply_ms_band_mask(inputs["ms"])
        if ms.shape[-2:] != rgb.shape[-2:]:
            ms = F.interpolate(ms, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        features = self.backbone(rgb, ms)
        logits = self.decode_head(features)
        if logits.shape[-2:] != rgb.shape[-2:]:
            logits = F.interpolate(
                logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False
            )
        return logits
