
from __future__ import annotations

from pathlib import Path
from typing import Optional, Iterable

import albumentations as A
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch import Tensor, nn

__all__ = [
    "EQ_MEANS",
    "EQ_STDS",
    "COLOR_MAP",
    "CLASS_NAMES",
    "create_transform",
    "load_pruned_model",
    "sliding_window_inference",
    "prediction_to_color",
    "visualize_results",
    "run_inference",
]


EQ_MEANS = [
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
]

EQ_STDS = [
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
]


COLOR_MAP = np.array(
    [
        [0, 0, 0],
        [255, 0, 0],
        [0, 255, 0],
    ],
    dtype=np.uint8,
)
CLASS_NAMES = ["none", "Damaged_Building", "Intact_Building"]

Image.MAX_IMAGE_PIXELS = 1_000_000_000


def create_transform(mean: list[float] = EQ_MEANS, std: list[float] = EQ_STDS) -> A.Compose:
    return A.Compose(
        [
            A.Normalize(
                mean=mean,
                std=std,
                max_pixel_value=1.0,
            ),
            ToTensorV2(),
        ]
    )


class PrunedModel(nn.Module):

    def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x: Tensor) -> Tensor:
        features = self.encoder(x)
        logits = self.decoder(features[-1])
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits


def _select_decoder(head_module: nn.Module, head_index: Optional[int]) -> nn.Module:
    children = dict(head_module.named_children())
    index_to_key: dict[int, str] = {}

    for name in children.keys():
        lower_name = name.lower()
        if lower_name.startswith("head"):
            try:
                idx = int(lower_name.replace("head", "", 1))
                index_to_key[idx] = name
            except ValueError:
                continue

    if not index_to_key:
        raise ValueError("No decoder heads were found in `heads` (expected names like `head{index}`).")

    target_index = head_index if head_index is not None else max(index_to_key.keys())
    key = index_to_key.get(target_index)
    if key is None:
        raise KeyError(
            f"Decoder head index {target_index} was not found. "
            f"Available indices: {sorted(index_to_key.keys())}."
        )

    return children[key]


def load_pruned_model(
    checkpoint_path: Path | str,
    *,
    device: Optional[torch.device] = None,
    head_index: Optional[int] = None,
) -> nn.Module:
    """Load model for inference.

    - For legacy SETR checkpoints with `vit` + `heads`, keep head-pruning logic.
    - For current training checkpoints (e.g. SegFormerSingleOutput), use the module directly.
    """
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    module = checkpoint.module if hasattr(checkpoint, "module") else checkpoint

    if hasattr(module, "vit") and hasattr(module, "heads"):
        encoder = module.vit
        decoder = _select_decoder(module.heads, head_index)
        model = PrunedModel(encoder, decoder).to(device)
        model.eval()
        return model

    if head_index is not None:
        raise ValueError(
            "head_index is only supported for checkpoints with `vit` + `heads` structure."
        )

    module = module.to(device)
    module.eval()
    return module


# def sliding_window_inference(
#     model: nn.Module,
#     image_np: np.ndarray,
#     *,
#     patch_size: int = 512,
#     stride: int = 512,
#     device: Optional[torch.device] = None,
# ) -> np.ndarray:

#     device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     transform = create_transform()

#     height, width, _ = image_np.shape
#     full_pred = np.zeros((height, width), dtype=np.uint8)

#     for top in range(0, height, stride):
#         for left in range(0, width, stride):
#             patch = image_np[top : top + patch_size, left : left + patch_size, :]
#             patch_h, patch_w, _ = patch.shape

#             pad_h = patch_size - patch_h
#             pad_w = patch_size - patch_w

#             if pad_h > 0 or pad_w > 0:
#                 patch = np.pad(
#                     patch,
#                     ((0, max(pad_h, 0)), (0, max(pad_w, 0)), (0, 0)),
#                     mode="reflect",
#                 )

#             input_tensor = transform(image=patch)["image"].unsqueeze(0).to(device)

#             with torch.no_grad():
#                 logits = model(input_tensor)
#                 pred_cls = logits.argmax(1).squeeze(0).cpu().numpy()

#             full_pred[top : top + patch_h, left : left + patch_w] = pred_cls[:patch_h, :patch_w]

#     return full_pred


def _get_gaussian_2d_mask(patch_size: int, sigma_scale: float = 0.125) -> np.ndarray:

    tmp = np.arange(patch_size) - (patch_size - 1.0) / 2.0
    sigma = patch_size * sigma_scale
    gauss_1d = np.exp(-0.5 * (tmp / sigma) ** 2)

    gauss_2d = np.outer(gauss_1d, gauss_1d)
    return gauss_2d.astype(np.float32)


def sliding_window_inference(
    model: nn.Module,
    image_np: np.ndarray,
    *,
    patch_size: int = 512,
    stride: int = 512,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    transform = create_transform()  #

    height, width, _ = image_np.shape
    num_classes = len(CLASS_NAMES)  #


    prob_map = np.zeros((num_classes, height, width), dtype=np.float32)
    count_map = np.zeros((height, width), dtype=np.float32)


    weight_mask = _get_gaussian_2d_mask(patch_size)

    for top in range(0, height, stride):
        for left in range(0, width, stride):

            patch = image_np[top : top + patch_size, left : left + patch_size, :]
            patch_h, patch_w, _ = patch.shape


            pad_h, pad_w = patch_size - patch_h, patch_size - patch_w
            if pad_h > 0 or pad_w > 0:
                patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")


            input_tensor = transform(image=patch)["image"].unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(input_tensor)

                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()


            actual_mask = weight_mask[:patch_h, :patch_w]
            prob_map[:, top : top + patch_h, left : left + patch_w] += (
                probs[:, :patch_h, :patch_w] * actual_mask
            )
            count_map[top : top + patch_h, left : left + patch_w] += actual_mask


    count_map[count_map == 0] = 1.0
    final_prob = prob_map / count_map
    full_pred = final_prob.argmax(axis=0).astype(np.uint8)

    return full_pred


def load_and_fuse_high_precision(rgb_path: Path, ms_path: Path) -> np.ndarray:
    rgb_img = np.array(Image.open(rgb_path).convert("RGB")).astype(np.float32) / 255.0

    with rasterio.open(ms_path) as src:
        ms_img = src.read()
        ms_img = np.transpose(ms_img, (1, 2, 0)).astype(np.float32)
        ms_img = np.clip(ms_img / 10000.0, 0, 1.0)

    if rgb_img.shape[:2] != ms_img.shape[:2]:
        raise ValueError(f"Shape mismatch: {rgb_path.name} vs {ms_path.name}")

    return np.concatenate([rgb_img, ms_img], axis=2)


def prediction_to_color(prediction: np.ndarray) -> np.ndarray:
    return COLOR_MAP[prediction]


def _load_label(label_path: Path | str) -> np.ndarray:
    """Load label mask from tif/tiff/png and return 2D int64 array."""
    path = Path(label_path)
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            label = src.read(1)
        return label.astype(np.int64)
    return np.array(Image.open(path)).astype(np.int64)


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
    head_index: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Path | None:
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = load_pruned_model(checkpoint_path, device=device, head_index=head_index)

    print(f"   Loading fused image: {Path(rgb_path).name}")
    fused_image = load_and_fuse_high_precision(Path(rgb_path), Path(ms_path))

    print(f"   Running sliding-window inference (patch: {patch_size})...")
    prediction = sliding_window_inference(
        model, fused_image, patch_size=patch_size, stride=stride, device=device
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
