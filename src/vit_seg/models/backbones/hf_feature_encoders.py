"""Backbone feature encoders for dual-stream segmentation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(slots=True)
class EncoderConfig:
    name: str
    in_channels: int
    pretrained: bool = True


class ConvEncoder(nn.Module):
    """Lightweight fallback encoder that returns a single feature map."""

    def __init__(self, in_channels: int, out_channels: int = 256) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.blocks = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class SegFormerEncoder(nn.Module):
    """SegFormer encoder wrapper returning the deepest feature map."""

    def __init__(self, model_id: str, in_channels: int, pretrained: bool) -> None:
        super().__init__()
        try:
            from transformers import SegformerConfig, SegformerModel
        except ImportError as exc:  # pragma: no cover
            raise ImportError("SegFormer encoder requires transformers.") from exc

        if pretrained:
            cfg = SegformerConfig.from_pretrained(model_id, local_files_only=True)
        else:
            cfg = SegformerConfig()
        cfg.num_channels = in_channels
        cfg.output_hidden_states = True

        if pretrained:
            self.model = SegformerModel.from_pretrained(
                model_id,
                config=cfg,
                ignore_mismatched_sizes=True,
                use_safetensors=False,
                local_files_only=True,
            )
        else:
            self.model = SegformerModel(cfg)

        self.out_channels = cfg.hidden_sizes[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=x, output_hidden_states=True, return_dict=True)
        if outputs.hidden_states:
            feat = outputs.hidden_states[-1]
            if feat.ndim == 4:
                return feat
        raise RuntimeError("SegFormer encoder did not return 4D hidden states.")


class SwinEncoder(nn.Module):
    """Swin encoder wrapper returning the deepest feature map."""

    def __init__(self, model_id: str, in_channels: int, pretrained: bool) -> None:
        super().__init__()
        try:
            from transformers import SwinConfig, SwinModel
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Swin encoder requires transformers.") from exc

        if pretrained:
            cfg = SwinConfig.from_pretrained(model_id, local_files_only=True)
        else:
            cfg = SwinConfig()
        cfg.num_channels = in_channels
        cfg.output_hidden_states = True

        if pretrained:
            self.model = SwinModel.from_pretrained(
                model_id,
                config=cfg,
                ignore_mismatched_sizes=True,
                use_safetensors=False,
                local_files_only=True,
            )
        else:
            self.model = SwinModel(cfg)

        self.out_channels = cfg.embed_dim * (2 ** (len(cfg.depths) - 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=x, output_hidden_states=True, return_dict=True)
        reshaped = getattr(outputs, "reshaped_hidden_states", None)
        if reshaped:
            return reshaped[-1]
        raise RuntimeError("Swin encoder did not return reshaped_hidden_states.")


def build_encoder(cfg: EncoderConfig) -> nn.Module:
    key = cfg.name.strip().lower()
    if key == "segformer_b0":
        return SegFormerEncoder("nvidia/mit-b0", cfg.in_channels, cfg.pretrained)
    if key == "segformer_b1":
        return SegFormerEncoder("nvidia/mit-b1", cfg.in_channels, cfg.pretrained)
    if key == "swin_tiny":
        return SwinEncoder("microsoft/swin-tiny-patch4-window7-224", cfg.in_channels, cfg.pretrained)
    if key == "swin_small":
        return SwinEncoder("microsoft/swin-small-patch4-window7-224", cfg.in_channels, cfg.pretrained)
    if key == "conv_small":
        return ConvEncoder(cfg.in_channels, out_channels=256)
    raise ValueError(f"Unsupported encoder name: {cfg.name}")
