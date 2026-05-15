"""Dual-stream sliding-window inference for CFFormer."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import rasterio
import torch
from PIL import Image
from torch import nn

from .inference import CLASS_NAMES, COLOR_MAP, _get_gaussian_2d_mask, _load_label, load_pruned_model

__all__ = [
    "RGB_MEAN",
    "RGB_STD",
    "MS_MEAN",
    "MS_STD",
    "prediction_to_color",
    "visualize_results",
    "sliding_window_inference",
    "run_inference",
]

EQ_MEANS = np.array(
    [
        0.46228077,
        0.42474278,
        0.39003485,
        0.03842851,
        0.09769974,
        0.12223809,
        0.13758446,
        0.14578865,
        0.18178815,
        0.19130860,
        0.20767183,
    ],
    dtype=np.float32,
)
EQ_STDS = np.array(
    [
        0.26911613,
        0.24443879,
        0.22566450,
        0.05679060,
        0.07562155,
        0.08540190,
        0.09505997,
        0.10092243,
        0.10541128,
        0.11139709,
        0.12145782,
    ],
    dtype=np.float32,
)
RGB_MEAN = EQ_MEANS[:3]
RGB_STD = EQ_STDS[:3]
MS_MEAN = EQ_MEANS[3:]
MS_STD = EQ_STDS[3:]
MS_SCALE = 10000.0

Image.MAX_IMAGE_PIXELS = 1_000_000_000


def load_dual_inputs(rgb_path: Path, ms_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and normalize RGB / MS inputs for dual-stream inference."""
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
    rgb = (rgb - RGB_MEAN.reshape(1, 1, 3)) / RGB_STD.reshape(1, 1, 3)

    with rasterio.open(ms_path) as src:
        ms = src.read().astype(np.float32)
    ms = np.transpose(ms, (1, 2, 0))
    ms = np.clip(ms / MS_SCALE, 0.0, 1.0)
    ms = (ms - MS_MEAN.reshape(1, 1, 8)) / MS_STD.reshape(1, 1, 8)
    return rgb, ms


def _crop_ms_patch(
    ms_np: np.ndarray,
    *,
    rgb_top: int,
    rgb_left: int,
    rgb_patch_h: int,
    rgb_patch_w: int,
    rgb_height: int,
    rgb_width: int,
) -> np.ndarray:
    """Crop the MS patch that corresponds to the current RGB window."""
    ms_height, ms_width, _ = ms_np.shape
    top = int(np.floor(rgb_top * ms_height / rgb_height))
    left = int(np.floor(rgb_left * ms_width / rgb_width))
    bottom = int(np.ceil((rgb_top + rgb_patch_h) * ms_height / rgb_height))
    right = int(np.ceil((rgb_left + rgb_patch_w) * ms_width / rgb_width))

    bottom = max(bottom, top + 1)
    right = max(right, left + 1)
    bottom = min(bottom, ms_height)
    right = min(right, ms_width)

    return ms_np[top:bottom, left:right, :]


def sliding_window_inference(
    model: nn.Module,
    rgb_np: np.ndarray,
    ms_np: np.ndarray,
    *,
    patch_size: int = 512,
    stride: int = 512,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Sliding-window inference for models that take dict(rgb, ms)."""
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    height, width, _ = rgb_np.shape
    num_classes = len(CLASS_NAMES)
    prob_map = np.zeros((num_classes, height, width), dtype=np.float32)
    count_map = np.zeros((height, width), dtype=np.float32)
    weight_mask = _get_gaussian_2d_mask(patch_size)

    for top in range(0, height, stride):
        for left in range(0, width, stride):
            rgb_patch = rgb_np[top : top + patch_size, left : left + patch_size, :]
            patch_h, patch_w, _ = rgb_patch.shape

            pad_h = patch_size - patch_h
            pad_w = patch_size - patch_w
            if pad_h > 0 or pad_w > 0:
                rgb_patch = np.pad(rgb_patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

            ms_patch = _crop_ms_patch(
                ms_np,
                rgb_top=top,
                rgb_left=left,
                rgb_patch_h=patch_h,
                rgb_patch_w=patch_w,
                rgb_height=height,
                rgb_width=width,
            )

            rgb_tensor = (
                torch.from_numpy(np.transpose(rgb_patch, (2, 0, 1))).unsqueeze(0).float().to(device)
            )
            ms_tensor = (
                torch.from_numpy(np.transpose(ms_patch, (2, 0, 1))).unsqueeze(0).float().to(device)
            )

            with torch.no_grad():
                logits = model({"rgb": rgb_tensor, "ms": ms_tensor})
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            actual_mask = weight_mask[:patch_h, :patch_w]
            prob_map[:, top : top + patch_h, left : left + patch_w] += (
                probs[:, :patch_h, :patch_w] * actual_mask
            )
            count_map[top : top + patch_h, left : left + patch_w] += actual_mask

    count_map[count_map == 0] = 1.0
    final_prob = prob_map / count_map
    return final_prob.argmax(axis=0).astype(np.uint8)


def prediction_to_color(prediction: np.ndarray) -> np.ndarray:
    return COLOR_MAP[prediction]


def visualize_results(
    original: Image.Image,
    label: Optional[np.ndarray],
    prediction: np.ndarray,
    *,
    output_path: Optional[Path] = None,
) -> None:
    color_pred = prediction_to_color(prediction)

    num_cols = 3 if label is not None else 2
    fig, axes = plt.subplots(1, num_cols, figsize=(7 * num_cols, 7), dpi=100)

    axes[0].imshow(original)
    axes[0].set_title("Original RGB")
    axes[0].axis("off")

    if label is not None:
        axes[1].imshow(COLOR_MAP[label])
        axes[1].set_title("True Label")
        axes[1].axis("off")
        axes[2].imshow(color_pred)
        axes[2].set_title("Prediction")
        axes[2].axis("off")
    else:
        axes[1].imshow(color_pred)
        axes[1].set_title("Prediction")
        axes[1].axis("off")

    legend_handles = [
        mpatches.Patch(color=COLOR_MAP[i] / 255.0, label=CLASS_NAMES[i])
        for i in range(len(CLASS_NAMES))
    ]
    fig.legend(handles=legend_handles, loc="center right", title="Classes")
    plt.tight_layout(rect=[0, 0, 0.9, 1])

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_inference(
    rgb_path: Path | str,
    ms_path: Path | str,
    *,
    checkpoint_path: Path | str,
    label_path: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    patch_size: int = 512,
    stride: int = 512,
    device: Optional[torch.device] = None,
) -> Path | None:
    """End-to-end inference for CFFormer dual-stream checkpoints."""
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_pruned_model(checkpoint_path, device=device)

    print(f"   Loading dual-stream inputs: {Path(rgb_path).name}")
    rgb_np, ms_np = load_dual_inputs(Path(rgb_path), Path(ms_path))

    print(f"   Running CFFormer sliding-window inference (patch: {patch_size})...")
    prediction = sliding_window_inference(
        model, rgb_np, ms_np, patch_size=patch_size, stride=stride, device=device
    )

    save_path = None
    if output_dir:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir / f"{Path(rgb_path).stem}_viz.png"
        tiff_path = out_dir / f"{Path(rgb_path).stem}_pred.tif"

        label = _load_label(label_path) if label_path else None
        visualize_results(
            Image.open(rgb_path).convert("RGB"), label, prediction, output_path=save_path
        )

        try:
            with rasterio.open(rgb_path) as src:
                profile = src.profile

            profile.pop("photometric", None)
            profile.update(driver="GTiff", dtype=rasterio.uint8, count=1, compress="lzw")
            with rasterio.open(tiff_path, "w", **profile) as dst:
                dst.write(prediction.astype(rasterio.uint8), 1)

                cmap = {
                    i: tuple(int(x) for x in COLOR_MAP[i]) + (255,) for i in range(len(COLOR_MAP))
                }
                try:
                    dst.write_colormap(1, cmap)
                except Exception:
                    pass
            print(f"   Saved GeoTIFF: {tiff_path}")
        except Exception as e:
            print(f"   [Warning] Failed to save GeoTIFF: {e}")
    else:
        label = _load_label(label_path) if label_path else None
        visualize_results(Image.open(rgb_path).convert("RGB"), label, prediction, output_path=None)

    return save_path
