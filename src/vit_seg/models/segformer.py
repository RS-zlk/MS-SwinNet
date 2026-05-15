
from __future__ import annotations

from dataclasses import dataclass
import warnings

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "SegFormer requires `transformers`. Install it with: pip install transformers"
    ) from exc

__all__ = [
    "SegFormerConfigArgs",
    "SegFormerSingleOutput",
    "SegFormerCompat4Outputs",
]


@dataclass(slots=True)
class SegFormerConfigArgs:

    backbone: str = "nvidia/mit-b0"
    num_channels: int = 3
    num_labels: int = 3
    reshape_last_stage: bool = True
    use_pretrained: bool = False
    ignore_mismatched_sizes: bool = True


class SegFormerSingleOutput(nn.Module):

    def __init__(self, cfg: SegFormerConfigArgs) -> None:
        super().__init__()

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*unauthenticated requests to the HF Hub.*",
            )
            if cfg.use_pretrained:
                hf_cfg = SegformerConfig.from_pretrained(
                    cfg.backbone,
                    local_files_only=True,
                )
            else:
                hf_cfg = SegformerConfig()

        hf_cfg.num_channels = cfg.num_channels
        hf_cfg.num_labels = cfg.num_labels
        hf_cfg.reshape_last_stage = cfg.reshape_last_stage

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*unauthenticated requests to the HF Hub.*",
            )
            if cfg.use_pretrained:
                self.model = SegformerForSemanticSegmentation.from_pretrained(
                    cfg.backbone,
                    config=hf_cfg,
                    ignore_mismatched_sizes=cfg.ignore_mismatched_sizes,
                    use_safetensors=False,
                    local_files_only=True,
                )
            else:
                self.model = SegformerForSemanticSegmentation(hf_cfg)

    def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
        outputs = self.model(pixel_values=x)
        logits = outputs.logits

        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return logits


class SegFormerCompat4Outputs(nn.Module):

    def __init__(self, cfg: SegFormerConfigArgs) -> None:
        super().__init__()
        self.net = SegFormerSingleOutput(cfg)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:  # type: ignore[override]
        logits = self.net(x)
        return logits, logits, logits, logits
