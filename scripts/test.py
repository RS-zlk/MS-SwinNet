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

DEFAULT_TEST_PATHS = {
    "dual": {
        "rgb_dir": PROJECT_ROOT / "data/autodl-tmp/mark/MSDS-Build_v12_dual/test_images_RGB",
        "ms_dir": PROJECT_ROOT / "data/autodl-tmp/mark/MSDS-Build_v12_dual/test_images_MS",
        "label_dir": PROJECT_ROOT / "data/autodl-tmp/mark/MSDS-Build_v12_dual/test_labels",
    },
    "early11ch": {
        "rgb_dir": PROJECT_ROOT / "data/autodl-tmp/mark/MSDS-Build_v12_early11ch/test_images_RGB",
        "ms_dir": PROJECT_ROOT / "data/autodl-tmp/mark/MSDS-Build_v12_early11ch/test_images_MS",
        "label_dir": PROJECT_ROOT / "data/autodl-tmp/mark/MSDS-Build_v12_early11ch/test_labels",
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
    ) -> None:
        self.mode = mode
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
        dual_cfg = DualStreamConfigArgs(
            num_labels=num_classes,
            rgb_encoder=model_cfg.get("rgb_encoder", "segformer_b0"),
            ms_encoder=model_cfg.get("ms_encoder", "swin_tiny"),
            fusion=model_cfg.get("fusion", "concat_se"),
            pretrained=bool(model_cfg.get("pretrained", False)),
            disable_rgb=bool(model_cfg.get("disable_rgb", False)),
            disable_ms=bool(model_cfg.get("disable_ms", False)),
            ms_band_mask=model_cfg.get("ms_band_mask"),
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
            state_dict = ckpt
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
    # Keep the configured default first, then try common deployment layouts.
    rel = default_path.relative_to(PROJECT_ROOT).as_posix()
    # rel like: data/autodl-tmp/mark/... or data/mark/...
    tail = rel.split("data/", 1)[-1]
    cands = [
        default_path,
        PROJECT_ROOT / "data" / "mark" / "/".join(tail.split("/")[2:]),
        Path("/root/autodl-tmp") / "/".join(tail.split("/")[1:]),
        Path("/autodl-tmp") / "/".join(tail.split("/")[1:]),
    ]
    # Deduplicate while preserving order.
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
    raise FileNotFoundError(f"{name} not found. Tried:\n{msg}")


def _resolve_dirs(args, dataset_key: str, data_mode: str) -> tuple[Path, Path | None, Path]:
    defaults = DEFAULT_TEST_PATHS[dataset_key]
    rgb_dir = _pick_existing_dir(args.rgb_dir, defaults["rgb_dir"], "rgb_dir")
    label_dir = _pick_existing_dir(args.label_dir, defaults["label_dir"], "label_dir")
    ms_dir: Path | None = None
    if data_mode in {"dual", "early_11ch", "single_11ch"}:
        ms_dir = _pick_existing_dir(args.ms_dir, defaults["ms_dir"], "ms_dir")
    return rgb_dir, ms_dir, label_dir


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

    dataset = SegTestDataset(
        mode=data_mode,
        rgb_dir=rgb_dir,
        ms_dir=ms_dir,
        label_dir=label_dir,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    checkpoints = _collect_checkpoints(args)
    all_results: list[dict[str, Any]] = []
    for ckpt in checkpoints:
        model = _load_model(ckpt, cfg, device)
        metrics = evaluate(
            model,
            loader,
            num_classes=int(cfg["data"]["num_classes"]),
            device=device,
        )
        all_results.append({"checkpoint": str(ckpt), "metrics": metrics})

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
        print(f"Images: {metrics['num_images']}")
        print(f"Pixel Acc: {metrics['pixel_acc']:.6f}")
        print(f"mIoU: {metrics['miou']:.6f}")
        print(f"Macro Precision: {metrics['macro_precision']:.6f}")
        print(f"Macro Recall: {metrics['macro_recall']:.6f}")
        print(f"Macro F1: {metrics['macro_f1']:.6f}")
        for idx, iou in enumerate(metrics["per_class_iou"]):
            print(f"IoU[class_{idx}]: {iou:.6f}")
        for idx, precision in enumerate(metrics["per_class_precision"]):
            print(f"Precision[class_{idx}]: {precision:.6f}")
        for idx, recall in enumerate(metrics["per_class_recall"]):
            print(f"Recall[class_{idx}]: {recall:.6f}")
        for idx, f1 in enumerate(metrics["per_class_f1"]):
            print(f"F1[class_{idx}]: {f1:.6f}")

    if len(all_results) > 1:
        keys = ["pixel_acc", "miou", "macro_precision", "macro_recall", "macro_f1"]
        print("=" * 70)
        print("Summary Across Checkpoints")
        print("=" * 70)
        print(f"Num checkpoints: {len(all_results)}")
        for key in keys:
            vals = np.array([item["metrics"][key] for item in all_results], dtype=np.float64)
            print(f"{key}: mean={vals.mean():.6f}, std={vals.std(ddof=0):.6f}")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any]
        if len(all_results) == 1:
            payload = all_results[0]["metrics"]
            payload["checkpoint"] = all_results[0]["checkpoint"]
        else:
            keys = ["pixel_acc", "miou", "macro_precision", "macro_recall", "macro_f1"]
            summary: dict[str, dict[str, float]] = {}
            for key in keys:
                vals = np.array([item["metrics"][key] for item in all_results], dtype=np.float64)
                summary[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}
            payload = {"results": all_results, "summary": summary}
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved metrics json: {out_path}")


if __name__ == "__main__":
    main()
