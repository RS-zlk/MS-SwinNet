
from __future__ import annotations

from dataclasses import dataclass

import torch.nn.functional as F
from torch import Tensor, nn

try:
    from transformers import UperNetConfig, UperNetForSemanticSegmentation
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Swin-UperNet requires `transformers`. Install it with: pip install transformers"
    ) from exc

__all__ = [
    "SwinUperNetConfigArgs",
    "SwinUperNetSingleOutput",
]


def build_label_maps(num_labels: int) -> tuple[dict[int, str], dict[str, int]]:
    id2label = {0: "background", 1: "damaged", 2: "intact"}
    if num_labels != 3:
        id2label = {idx: f"class_{idx}" for idx in range(num_labels)}
    label2id = {name: idx for idx, name in id2label.items()}
    return id2label, label2id


@dataclass(slots=True)
class SwinUperNetConfigArgs:

    variant: str = "tiny"  # "tiny" | "small"
    model_id: str | None = None
    num_labels: int = 3
    num_channels: int = 3
    ignore_mismatched_sizes: bool = True
    use_pretrained: bool = False
    backbone: str = "microsoft/swin-tiny-patch4-window7-224"


class SwinUperNetSingleOutput(nn.Module):

    MODEL_IDS = {
        "tiny": "openmmlab/upernet-swin-tiny",
        "small": "openmmlab/upernet-swin-small",
    }

    def __init__(self, cfg: SwinUperNetConfigArgs) -> None:
        super().__init__()
        if cfg.variant not in self.MODEL_IDS:
            raise ValueError(f"Unsupported Swin-UperNet variant: {cfg.variant}")

        model_id = cfg.model_id or self.MODEL_IDS[cfg.variant]
        id2label, label2id = build_label_maps(cfg.num_labels)

        if cfg.use_pretrained:
            hf_cfg = UperNetConfig.from_pretrained(model_id, local_files_only=True)
        else:
            hf_cfg = UperNetConfig()
        hf_cfg.num_labels = cfg.num_labels
        if hasattr(hf_cfg, "num_channels"):
            hf_cfg.num_channels = cfg.num_channels
        hf_cfg.id2label = id2label
        hf_cfg.label2id = label2id
        if hasattr(hf_cfg, "backbone"):
            hf_cfg.backbone = cfg.backbone
        if hasattr(hf_cfg, "backbone_config") and hasattr(hf_cfg.backbone_config, "num_channels"):
            hf_cfg.backbone_config.num_channels = cfg.num_channels

        if cfg.use_pretrained:
            self.model = UperNetForSemanticSegmentation.from_pretrained(
                model_id,
                config=hf_cfg,
                ignore_mismatched_sizes=cfg.ignore_mismatched_sizes,
                use_safetensors=False,
                local_files_only=True,
            )
        else:
            self.model = UperNetForSemanticSegmentation(hf_cfg)

    def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
        if x.ndim != 4:
            raise ValueError(f"Expected a 4D input tensor, got shape {tuple(x.shape)}.")
        expected_channels = int(getattr(self.model.config, "num_channels", x.shape[1]))
        if x.shape[1] != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} input channels, got {x.shape[1]} "
                f"for input shape {tuple(x.shape)}."
            )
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
