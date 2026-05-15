"""Unified test entry for segmentation models on fixed test sets.

Usage examples:
  python scripts/test.py \
    --config configs/experiment/exp002_dualstream_feature_fusion.yaml \
    --checkpoint experiments/Exp002_xxx/checkpoints/final_model.pth

  python scripts/test.py \
    --config configs/experiment/exp001_baseline_11ch.yaml \
    --checkpoint experiments/Exp001_xxx/checkpoints/final_model.pth
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from vit_seg.models import (  # noqa: E402
    DualStreamConfigArgs,
    get_dual_stream_model,
    get_model,
    wrap_with_input_band_mask,
)

EQ_MEANS = np.array(
    [0.43923141, 0.40496016, 0.37233677, 0.04193605, 0.09761982, 0.11731505, 0.13014756, 0.14056871, 0.18265560, 0.19756609, 0.21414300],
    dtype=np.float32,
)
EQ_STDS = np.array(
    [0.25363011, 0.22383724, 0.21052199, 0.06667221, 0.08889461, 0.09711252, 0.10549289, 0.11228640, 0.11532568, 0.12080228, 0.12907429],
    dtype=np.float32,
)



RGB_MEAN = EQ_MEANS[:3]
RGB_STD = EQ_STDS[:3]
MS_MEAN = EQ_MEANS[3:]
MS_STD = EQ_STDS[3:]
MS_SCALE = 10000.0

DEFAULT_TEST_PATHS = {
    "dual": {
        "rgb_dir": PROJECT_ROOT / "data/exp_sets/KMaras_v1_gs_256/test_images_RGB",
        "ms_dir": PROJECT_ROOT / "data/exp_sets/KMaras_v1_gs_256/test_images_MS",
        "label_dir": PROJECT_ROOT / "data/exp_sets/KMaras_v1_gs_256/test_labels",
    },
    "early11ch": {
        "rgb_dir": PROJECT_ROOT / "data/exp_sets/KMaras_v1_gs_512/test_images_RGB",
        "ms_dir": PROJECT_ROOT / "data/exp_sets/KMaras_v1_gs_512/test_images_MS",
        "label_dir": PROJECT_ROOT / "data/exp_sets/KMaras_v1_gs_512/test_labels",
    },
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid YAML root object: {path}")
    return obj


def _index_files(dir_path: Path, allowed_suffixes: set[str]) -> dict[str, Path]:
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    out: dict[str, Path] = {}
    for p in sorted(dir_path.iterdir()):
        if p.is_file() and p.suffix.lower() in allowed_suffixes:
            out[p.stem] = p
    if not out:
        raise RuntimeError(f"No matched files found in {dir_path}")
    return out


def _load_rgb(path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    rgb = (rgb - RGB_MEAN.reshape(1, 1, 3)) / RGB_STD.reshape(1, 1, 3)
    return rgb


def _load_ms(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        ms = src.read().astype(np.float32)  # (C,H,W), C=8
    ms = np.transpose(ms, (1, 2, 0))
    ms = np.clip(ms / MS_SCALE, 0.0, 1.0)
    ms = (ms - MS_MEAN.reshape(1, 1, 8)) / MS_STD.reshape(1, 1, 8)
    return ms


def _shift_image(
    image: np.ndarray,
    *,
    shift_x: int = 0,
    shift_y: int = 0,
    fill_mode: str = "edge",
    constant_value: float = 0.0,
) -> np.ndarray:
    """Shift HWC image without wrap-around artifacts."""
    if shift_x == 0 and shift_y == 0:
        return image

    height, width = image.shape[:2]
    out = np.empty_like(image)

    if fill_mode == "constant":
        out.fill(constant_value)
    elif fill_mode == "edge":
        out[...] = image[
            min(max(-shift_y, 0), height - 1),
            min(max(-shift_x, 0), width - 1),
        ]
    else:
        raise ValueError(f"Unsupported fill_mode: {fill_mode}")

    src_y0 = max(0, -shift_y)
    src_y1 = min(height, height - shift_y) if shift_y >= 0 else height
    dst_y0 = max(0, shift_y)
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)

    src_x0 = max(0, -shift_x)
    src_x1 = min(width, width - shift_x) if shift_x >= 0 else width
    dst_x0 = max(0, shift_x)
    dst_x1 = dst_x0 + max(0, src_x1 - src_x0)

    if dst_y1 > dst_y0 and dst_x1 > dst_x0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]

    if fill_mode == "edge":
        if dst_y0 > 0:
            out[:dst_y0, :, :] = out[dst_y0 : dst_y0 + 1, :, :]
        if dst_y1 < height:
            out[dst_y1:, :, :] = out[dst_y1 - 1 : dst_y1, :, :]
        if dst_x0 > 0:
            out[:, :dst_x0, :] = out[:, dst_x0 : dst_x0 + 1, :]
        if dst_x1 < width:
            out[:, dst_x1:, :] = out[:, dst_x1 - 1 : dst_x1, :]

    return out


def _load_label(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            arr = src.read(1)
        return arr.astype(np.int64)
    return np.asarray(Image.open(path), dtype=np.int64)


class SegTestDataset(Dataset):
    def __init__(
        self,
        *,
        mode: str,
        rgb_dir: Path,
        label_dir: Path,
        ms_dir: Path | None = None,
        ms_shift_x: int = 0,
        ms_shift_y: int = 0,
        ms_shift_fill: str = "edge",
    ) -> None:
        self.mode = mode
        self.ms_shift_x = ms_shift_x
        self.ms_shift_y = ms_shift_y
        self.ms_shift_fill = ms_shift_fill
        rgb_map = _index_files(rgb_dir, IMAGE_SUFFIXES)
        label_map = _index_files(label_dir, IMAGE_SUFFIXES)
        requires_ms = mode in {"dual", "early_11ch", "single_11ch"}
        if requires_ms and ms_dir is None:
            raise ValueError(f"Mode `{mode}` requires ms_dir, but got None.")
        ms_map = _index_files(ms_dir, {".tif", ".tiff"}) if requires_ms else {}

        common_keys = sorted(set(rgb_map.keys()) & set(label_map.keys()))
        if mode in {"dual", "early_11ch", "single_11ch"}:
            common_keys = sorted(set(common_keys) & set(ms_map.keys()))
        if not common_keys:
            raise RuntimeError("No paired (rgb, ms, label) samples found.")

        self.samples: list[tuple[Path, Path | None, Path]] = []
        for key in common_keys:
            self.samples.append((rgb_map[key], ms_map.get(key), label_map[key]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        rgb_path, ms_path, label_path = self.samples[index]
        rgb = _load_rgb(rgb_path)
        label = _load_label(label_path)

        if self.mode == "rgb_only":
            feature = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).float()
        else:
            if ms_path is None:
                raise RuntimeError(f"MS file missing for sample: {rgb_path.name}")
            ms = _load_ms(ms_path)
            ms = _shift_image(
                ms,
                shift_x=self.ms_shift_x,
                shift_y=self.ms_shift_y,
                fill_mode=self.ms_shift_fill,
            )
            if self.mode == "dual":
                feature = {
                    "rgb": torch.from_numpy(np.transpose(rgb, (2, 0, 1))).float(),
                    "ms": torch.from_numpy(np.transpose(ms, (2, 0, 1))).float(),
                }
            else:
                eq = np.concatenate([rgb, ms], axis=2)
                feature = torch.from_numpy(np.transpose(eq, (2, 0, 1))).float()

        return feature, torch.from_numpy(label).long()


def _build_model_from_config(cfg: dict[str, Any]) -> nn.Module:
    mode = cfg["data"]["mode"].strip().lower()
    num_classes = int(cfg["data"]["num_classes"])
    if mode == "dual":
        model_cfg = cfg["model"]
        architecture = (
            "cfformer"
            if model_cfg.get("name", "dual_stream").strip().lower() == "cfformer"
            else "baseline"
        )
        dual_cfg = DualStreamConfigArgs(
            architecture=architecture,
            num_labels=num_classes,
            image_size=int(cfg["data"].get("rgb_size", 512)),
            rgb_encoder=model_cfg.get("rgb_encoder", "segformer_b0"),
            ms_encoder=model_cfg.get("ms_encoder", "swin_tiny"),
            fusion=model_cfg.get("fusion", "concat_se"),
            pretrained=bool(model_cfg.get("pretrained", False)),
            disable_rgb=bool(model_cfg.get("disable_rgb", False)),
            disable_ms=bool(model_cfg.get("disable_ms", False)),
            ms_band_mask=model_cfg.get("ms_band_mask"),
            rgb_in_channels=int(model_cfg.get("rgb_in_channels", 3)),
            ms_in_channels=int(model_cfg.get("ms_in_channels", 8)),
            backbone_variant=model_cfg.get("backbone_variant", "smt_t"),
            decoder_name=model_cfg.get("decoder_name", "mlp_align"),
            decoder_embed_dim=int(model_cfg.get("decoder_embed_dim", 256)),
        )
        return get_dual_stream_model(dual_cfg)

    if mode in {"early_11ch", "single_11ch"}:
        num_channels = 11
    elif mode == "rgb_only":
        num_channels = 3
    else:
        num_channels = int(cfg["data"].get("num_channels", 3))

    model = get_model(
        cfg["model"]["name"],
        num_labels=num_classes,
        num_channels=num_channels,
        image_size=int(cfg["data"].get("rgb_size", 512)),
        ignore_mismatched_sizes=bool(cfg["model"].get("ignore_mismatched_sizes", True)),
        use_pretrained=bool(cfg["model"].get("pretrained", False)),
    )
    return wrap_with_input_band_mask(model, cfg["model"].get("input_band_mask"))


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if all(k.startswith("module.") for k in state_dict.keys()):
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def _load_model(checkpoint_path: Path, cfg: dict[str, Any], device: torch.device) -> nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Training in this repo saves full modules by default.
    if isinstance(ckpt, nn.Module):
        model = ckpt.module if hasattr(ckpt, "module") else ckpt
        return model.to(device).eval()

    model = _build_model_from_config(cfg)
    state_dict: dict[str, torch.Tensor] | None = None
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state_dict = ckpt["state_dict"]
        elif "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
            state_dict = ckpt["model_state_dict"]
        elif all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            state_dict = ckpt  # assume raw state_dict
    if state_dict is None:
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    state_dict = _strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[Warn] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[Warn] Unexpected keys: {len(unexpected)}")
    return model.to(device).eval()


def _collect_checkpoints(args) -> list[Path]:
    checkpoints: list[Path] = []
    if args.checkpoint:
        checkpoints.append(Path(args.checkpoint))
    if args.checkpoint_glob:
        checkpoints.extend(sorted(PROJECT_ROOT.glob(args.checkpoint_glob)))
    # deduplicate while preserving order
    out: list[Path] = []
    seen: set[str] = set()
    for p in checkpoints:
        k = str(p)
        if k not in seen:
            out.append(p)
            seen.add(k)
    if not out:
        raise ValueError("Please provide --checkpoint or --checkpoint-glob.")
    missing = [str(p) for p in out if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Checkpoint not found:\n" + "\n".join([f"  - {m}" for m in missing])
        )
    return out


def _infer_dataset_key(data_mode: str, user_dataset: str | None) -> str:
    if user_dataset:
        return user_dataset
    if data_mode == "dual":
        return "dual"
    return "early11ch"


def _candidate_dirs(default_path: Path) -> list[Path]:
    # Keep path resolution repository-local for open-source portability.
    cands = [default_path]

    try:
        rel = default_path.relative_to(PROJECT_ROOT / "data")
    except ValueError:
        rel = None

    if rel is not None:
        cands.append(PROJECT_ROOT / rel)

    dedup: list[Path] = []
    seen: set[str] = set()
    for p in cands:
        key = str(p)
        if key not in seen:
            dedup.append(p)
            seen.add(key)
    return dedup


def _pick_existing_dir(path_arg: str | None, default_path: Path, name: str) -> Path:
    if path_arg:
        p = Path(path_arg)
        if not p.is_dir():
            raise FileNotFoundError(f"{name} not found: {p}")
        return p
    candidates = _candidate_dirs(default_path)
    for p in candidates:
        if p.is_dir():
            return p
    msg = "\n".join([f"  - {p}" for p in candidates])
    raise FileNotFoundError(
        f"{name} not found. Tried:\n{msg}\n"
        f"Pass --{name.replace('_', '-')} explicitly or place the dataset under the repository `data/` directory."
    )


def _resolve_dirs(args, dataset_key: str, data_mode: str) -> tuple[Path, Path | None, Path]:
    defaults = DEFAULT_TEST_PATHS[dataset_key]
    rgb_dir = _pick_existing_dir(args.rgb_dir, defaults["rgb_dir"], "rgb_dir")
    label_dir = _pick_existing_dir(args.label_dir, defaults["label_dir"], "label_dir")
    ms_dir: Path | None = None
    if data_mode in {"dual", "early_11ch", "single_11ch"}:
        ms_dir = _pick_existing_dir(args.ms_dir, defaults["ms_dir"], "ms_dir")
    return rgb_dir, ms_dir, label_dir


def _parse_sweep_values(raw: str | None) -> list[int]:
    if raw is None:
        return []
    values: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        values.append(int(token))
    if not values:
        raise ValueError("--ms-shift-sweep was provided but no valid integers were found.")
    return values


def _build_shift_settings(
    *,
    data_mode: str,
    ms_shift_x: int,
    ms_shift_y: int,
    ms_shift_sweep: list[int],
    ms_shift_axis: str,
) -> list[dict[str, int | str]]:
    if data_mode == "rgb_only":
        return [{"label": "rgb_only_no_shift", "shift_pixels": 0, "ms_shift_x": 0, "ms_shift_y": 0}]

    if not ms_shift_sweep:
        pixels = max(abs(ms_shift_x), abs(ms_shift_y))
        return [
            {
                "label": f"dx{ms_shift_x}_dy{ms_shift_y}",
                "shift_pixels": pixels,
                "ms_shift_x": ms_shift_x,
                "ms_shift_y": ms_shift_y,
            }
        ]

    settings: list[dict[str, int | str]] = []
    for pixels in ms_shift_sweep:
        if ms_shift_axis == "x":
            shift_x, shift_y = pixels, 0
        elif ms_shift_axis == "y":
            shift_x, shift_y = 0, pixels
        else:
            shift_x, shift_y = pixels, pixels
        settings.append(
            {
                "label": f"{ms_shift_axis}_{pixels}px",
                "shift_pixels": pixels,
                "ms_shift_x": shift_x,
                "ms_shift_y": shift_y,
            }
        )
    return settings


def _extract_focus_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    per_class_iou = metrics["per_class_iou"]
    per_class_recall = metrics["per_class_recall"]
    return {
        "damaged_iou": float(per_class_iou[1]),
        "damaged_recall": float(per_class_recall[1]),
        "intact_iou": float(per_class_iou[2]),
        "intact_recall": float(per_class_recall[2]),
    }


def _normalize_outputs(outputs):
    if isinstance(outputs, torch.Tensor):
        return [outputs]
    return list(outputs)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    num_classes: int,
    device: torch.device,
    ignore_index: int = 255,
) -> dict[str, Any]:
    total_correct = 0.0
    total_pixels = 0.0
    conf_total = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    model.eval()
    with torch.no_grad():
        for features, labels in loader:
            labels = labels.to(device)
            if isinstance(features, dict):
                features = {k: v.to(device) for k, v in features.items()}
            else:
                features = features.to(device)

            outputs = model(features)
            logits = _normalize_outputs(outputs)[-1]
            pred = logits.argmax(dim=1)

            valid_mask = labels != ignore_index
            valid_labels = labels[valid_mask]
            valid_pred = pred[valid_mask]

            total_correct += float((valid_pred == valid_labels).sum().item())
            total_pixels += float(valid_labels.numel())

            encoded = valid_labels * num_classes + valid_pred
            conf = torch.bincount(encoded, minlength=num_classes * num_classes).reshape(
                num_classes, num_classes
            )
            conf_total += conf.to(torch.float64).cpu()

    pixel_acc = total_correct / max(1.0, total_pixels)
    tp = torch.diag(conf_total)
    fp = conf_total.sum(dim=0) - tp
    fn = conf_total.sum(dim=1) - tp
    union = conf_total.sum(dim=1) + conf_total.sum(dim=0) - tp

    precision_den = tp + fp
    recall_den = tp + fn
    f1_den = 2.0 * tp + fp + fn

    per_class_precision = torch.zeros((num_classes,), dtype=torch.float64)
    per_class_recall = torch.zeros((num_classes,), dtype=torch.float64)
    per_class_f1 = torch.zeros((num_classes,), dtype=torch.float64)
    precision_valid = precision_den > 0
    recall_valid = recall_den > 0
    f1_valid = f1_den > 0
    per_class_precision[precision_valid] = tp[precision_valid] / precision_den[precision_valid]
    per_class_recall[recall_valid] = tp[recall_valid] / recall_den[recall_valid]
    per_class_f1[f1_valid] = (2.0 * tp[f1_valid]) / f1_den[f1_valid]

    valid_classes = union > 0
    per_class_iou = torch.zeros_like(union, dtype=torch.float64)
    per_class_iou[valid_classes] = tp[valid_classes] / union[valid_classes]
    miou = float(per_class_iou[valid_classes].mean().item()) if bool(valid_classes.any()) else 0.0
    macro_precision = (
        float(per_class_precision[precision_valid].mean().item())
        if bool(precision_valid.any())
        else 0.0
    )
    macro_recall = (
        float(per_class_recall[recall_valid].mean().item()) if bool(recall_valid.any()) else 0.0
    )
    macro_f1 = float(per_class_f1[f1_valid].mean().item()) if bool(f1_valid.any()) else 0.0

    return {
        "pixel_acc": float(pixel_acc),
        "miou": miou,
        "per_class_iou": [float(x) for x in per_class_iou.tolist()],
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class_precision": [float(x) for x in per_class_precision.tolist()],
        "per_class_recall": [float(x) for x in per_class_recall.tolist()],
        "per_class_f1": [float(x) for x in per_class_f1.tolist()],
        "num_images": len(loader.dataset),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified segmentation test script.")
    parser.add_argument("--config", type=str, required=True, help="Experiment config YAML.")
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Single model checkpoint path."
    )
    parser.add_argument(
        "--checkpoint-glob",
        type=str,
        default=None,
        help=(
            "Evaluate multiple checkpoints by glob relative to project root, "
            "e.g. 'experiments/Exp002*/checkpoints/final_model.pth'"
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["dual", "early11ch"],
        default=None,
        help="Use fixed test set key. Default inferred from config data.mode.",
    )
    parser.add_argument("--rgb-dir", type=str, default=None, help="Override RGB test dir.")
    parser.add_argument("--ms-dir", type=str, default=None, help="Override MS test dir.")
    parser.add_argument("--label-dir", type=str, default=None, help="Override label test dir.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None, help="e.g. cuda:0 or cpu")
    parser.add_argument("--output-json", type=str, default=None, help="Optional metrics json path.")
    parser.add_argument(
        "--ms-shift-x",
        type=int,
        default=0,
        help="Shift MS image by N pixels along X at test time. Positive means right.",
    )
    parser.add_argument(
        "--ms-shift-y",
        type=int,
        default=0,
        help="Shift MS image by N pixels along Y at test time. Positive means down.",
    )
    parser.add_argument(
        "--ms-shift-fill",
        type=str,
        choices=["edge", "constant"],
        default="edge",
        help="Boundary fill mode after MS shift.",
    )
    parser.add_argument(
        "--ms-shift-sweep",
        type=str,
        default=None,
        help="Comma-separated shift magnitudes, e.g. 0,1,2,3,4,5.",
    )
    parser.add_argument(
        "--ms-shift-axis",
        type=str,
        choices=["x", "y", "xy"],
        default="x",
        help="Axis used with --ms-shift-sweep.",
    )
    args = parser.parse_args()

    cfg = _load_yaml(Path(args.config))
    data_mode = cfg["data"]["mode"].strip().lower()
    dataset_key = _infer_dataset_key(data_mode, args.dataset)
    rgb_dir, ms_dir, label_dir = _resolve_dirs(args, dataset_key, data_mode)

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    ms_shift_sweep = _parse_sweep_values(args.ms_shift_sweep)
    shift_settings = _build_shift_settings(
        data_mode=data_mode,
        ms_shift_x=args.ms_shift_x,
        ms_shift_y=args.ms_shift_y,
        ms_shift_sweep=ms_shift_sweep,
        ms_shift_axis=args.ms_shift_axis,
    )
    checkpoints = _collect_checkpoints(args)
    all_results: list[dict[str, Any]] = []
    for ckpt in checkpoints:
        model = _load_model(ckpt, cfg, device)
        sweep_results: list[dict[str, Any]] = []
        for shift_cfg in shift_settings:
            dataset = SegTestDataset(
                mode=data_mode,
                rgb_dir=rgb_dir,
                ms_dir=ms_dir,
                label_dir=label_dir,
                ms_shift_x=int(shift_cfg["ms_shift_x"]),
                ms_shift_y=int(shift_cfg["ms_shift_y"]),
                ms_shift_fill=args.ms_shift_fill,
            )
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
            )

            metrics = evaluate(
                model,
                loader,
                num_classes=int(cfg["data"]["num_classes"]),
                device=device,
            )
            sweep_item = {
                "label": shift_cfg["label"],
                "shift_pixels": int(shift_cfg["shift_pixels"]),
                "ms_shift_x": int(shift_cfg["ms_shift_x"]),
                "ms_shift_y": int(shift_cfg["ms_shift_y"]),
                "metrics": metrics,
                "focus_metrics": _extract_focus_metrics(metrics),
            }
            sweep_results.append(sweep_item)

            print("=" * 70)
            print("Test Evaluation")
            print("=" * 70)
            print(f"Config: {args.config}")
            print(f"Checkpoint: {ckpt}")
            print(f"Mode: {data_mode}")
            print(f"Dataset key: {dataset_key}")
            print(f"RGB dir: {rgb_dir}")
            print(f"MS dir: {ms_dir}")
            print(f"Label dir: {label_dir}")
            print(
                "MS shift: "
                f"dx={shift_cfg['ms_shift_x']}, dy={shift_cfg['ms_shift_y']}, fill={args.ms_shift_fill}"
            )
            print(f"Images: {metrics['num_images']}")
            print(f"Pixel Acc: {metrics['pixel_acc']:.6f}")
            print(f"mIoU: {metrics['miou']:.6f}")
            print(f"Macro Precision: {metrics['macro_precision']:.6f}")
            print(f"Macro Recall: {metrics['macro_recall']:.6f}")
            print(f"Macro F1: {metrics['macro_f1']:.6f}")
            print(f"Damaged IoU: {sweep_item['focus_metrics']['damaged_iou']:.6f}")
            print(f"Damaged Recall: {sweep_item['focus_metrics']['damaged_recall']:.6f}")
            for idx, iou in enumerate(metrics["per_class_iou"]):
                print(f"IoU[class_{idx}]: {iou:.6f}")
            for idx, precision in enumerate(metrics["per_class_precision"]):
                print(f"Precision[class_{idx}]: {precision:.6f}")
            for idx, recall in enumerate(metrics["per_class_recall"]):
                print(f"Recall[class_{idx}]: {recall:.6f}")
            for idx, f1 in enumerate(metrics["per_class_f1"]):
                print(f"F1[class_{idx}]: {f1:.6f}")

        all_results.append({"checkpoint": str(ckpt), "sweeps": sweep_results})

    if len(all_results) > 1 and len(shift_settings) == 1:
        keys = ["pixel_acc", "miou", "macro_precision", "macro_recall", "macro_f1"]
        print("=" * 70)
        print("Summary Across Checkpoints")
        print("=" * 70)
        print(f"Num checkpoints: {len(all_results)}")
        for key in keys:
            vals = np.array(
                [item["sweeps"][0]["metrics"][key] for item in all_results],
                dtype=np.float64,
            )
            print(f"{key}: mean={vals.mean():.6f}, std={vals.std(ddof=0):.6f}")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any]
        if len(all_results) == 1 and len(shift_settings) == 1:
            payload = dict(all_results[0]["sweeps"][0]["metrics"])
            payload["checkpoint"] = all_results[0]["checkpoint"]
            payload["ms_shift_x"] = all_results[0]["sweeps"][0]["ms_shift_x"]
            payload["ms_shift_y"] = all_results[0]["sweeps"][0]["ms_shift_y"]
            payload["focus_metrics"] = all_results[0]["sweeps"][0]["focus_metrics"]
        else:
            payload = {
                "config": args.config,
                "dataset_key": dataset_key,
                "mode": data_mode,
                "ms_shift_fill": args.ms_shift_fill,
                "shift_axis": args.ms_shift_axis if ms_shift_sweep else None,
                "shift_values": ms_shift_sweep if ms_shift_sweep else None,
                "results": all_results,
            }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved metrics json: {out_path}")


if __name__ == "__main__":
    main()
