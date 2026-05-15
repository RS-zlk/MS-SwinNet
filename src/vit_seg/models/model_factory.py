
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .mask2former import Mask2FormerConfigArgs, Mask2FormerSingleOutput
from .segformer import SegFormerConfigArgs, SegFormerSingleOutput
from .setr import SETR
from .swin_upernet import SwinUperNetConfigArgs, SwinUperNetSingleOutput
from .wrappers.cfformer_wrapper import CFFormerWrapper
from .wrappers.dual_stream_wrapper import DualStreamConfigArgs, DualStreamWrapper

__all__ = ["get_model", "get_dual_stream_model", "wrap_with_input_band_mask"]


class InputBandMaskWrapper(nn.Module):
    """Apply a fixed per-channel mask on single-stream tensor inputs."""

    def __init__(self, base_model: nn.Module, input_band_mask: Sequence[float]) -> None:
        super().__init__()
        if len(input_band_mask) == 0:
            raise ValueError("input_band_mask must not be empty.")
        self.base_model = base_model
        self.register_buffer(
            "input_band_mask",
            torch.as_tensor(input_band_mask, dtype=torch.float32).view(1, -1, 1, 1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor input [B,C,H,W], got shape={tuple(x.shape)}.")
        if x.shape[1] != int(self.input_band_mask.shape[1]):
            raise ValueError(
                f"input_band_mask length mismatch: expected {x.shape[1]}, "
                f"got {self.input_band_mask.shape[1]}."
            )
        return self.base_model(x * self.input_band_mask.to(device=x.device, dtype=x.dtype))


def get_dual_stream_model(cfg: DualStreamConfigArgs) -> nn.Module:
    if cfg.architecture.strip().lower() == "cfformer":
        return CFFormerWrapper(cfg)
    return DualStreamWrapper(cfg)


def get_model(
    name: str,
    *,
    num_labels: int = 3,
    num_channels: int = 3,
    image_size: int = 512,
    ignore_mismatched_sizes: bool = True,
    use_pretrained: bool = False,
) -> nn.Module:
    key = name.strip().lower()
    if key == "segformer_b0":
        return SegFormerSingleOutput(
            SegFormerConfigArgs(
                backbone="nvidia/mit-b0",
                num_channels=num_channels,
                num_labels=num_labels,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
                use_pretrained=use_pretrained,
            )
        )
    if key == "segformer_b1":
        return SegFormerSingleOutput(
            SegFormerConfigArgs(
                backbone="nvidia/mit-b1",
                num_channels=num_channels,
                num_labels=num_labels,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
                use_pretrained=use_pretrained,
            )
        )
    if key == "swin_upernet_tiny":
        return SwinUperNetSingleOutput(
            SwinUperNetConfigArgs(
                variant="tiny",
                num_labels=num_labels,
                num_channels=num_channels,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
                use_pretrained=use_pretrained,
                backbone="microsoft/swin-tiny-patch4-window7-224",
            )
        )
    if key == "swin_upernet_small":
        return SwinUperNetSingleOutput(
            SwinUperNetConfigArgs(
                variant="small",
                num_labels=num_labels,
                num_channels=num_channels,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
                use_pretrained=use_pretrained,
                backbone="microsoft/swin-small-patch4-window7-224",
            )
        )
    if key == "mask2former_tiny":
        if num_channels != 3:
            raise ValueError(
                "Mask2Former currently supports only 3-channel inputs. Use `rgb_only` mode or SegFormer instead."
            )
        return Mask2FormerSingleOutput(
            Mask2FormerConfigArgs(
                variant="tiny",
                num_labels=num_labels,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
                use_pretrained=use_pretrained,
            )
        )
    if key == "mask2former_small":
        if num_channels != 3:
            raise ValueError(
                "Mask2Former currently supports only 3-channel inputs. Use `rgb_only` mode or SegFormer instead."
            )
        return Mask2FormerSingleOutput(
            Mask2FormerConfigArgs(
                variant="small",
                num_labels=num_labels,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
                use_pretrained=use_pretrained,
            )
        )
    if key in {"setr", "setr_tiny"}:
        # NOTE: SETR currently uses from-scratch training in this codebase.
        return SETR(
            num_classes=num_labels,
            image_size=image_size,
            patch_size=max(1, image_size // 16),
            dim=1024,
            depth=12,
            heads=16,
            mlp_dim=2048,
            channels=num_channels,
            out_indices=(5, 8, 11),
        )
    raise ValueError(
        f"Unknown model name: {name}. "
        "Available options: segformer_b0, segformer_b1, "
        "swin_upernet_tiny, swin_upernet_small, "
        "mask2former_tiny, mask2former_small, "
        "setr_tiny."
    )


def wrap_with_input_band_mask(
    model: nn.Module, input_band_mask: Sequence[float] | None
) -> nn.Module:
    """Wrap single-stream model with optional channel mask."""
    if input_band_mask is None:
        return model
    return InputBandMaskWrapper(model, input_band_mask)
