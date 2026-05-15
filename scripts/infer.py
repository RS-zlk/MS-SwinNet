"""Unified inference entry for fusion, dual-stream, CFFormer, and RGB-only modes."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Iterable

import rasterio
import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from vit_seg.pipeline import inference as infer_fusion
from vit_seg.pipeline import inference_3 as infer_rgb
from vit_seg.pipeline import inference_cfformer as infer_cfformer

try:
    from thop import profile as thop_profile
except Exception:
    thop_profile = None


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid YAML root object: {path}")
    return obj


def _iter_items(cfg: dict, mode: str) -> Iterable[dict]:
    section = cfg["inference"]
    if "items" in section and isinstance(section["items"], list):
        for item in section["items"]:
            if not isinstance(item, dict):
                continue
            yield item
        return

    list_path = section.get("list_file")
    if list_path:
        path = Path(list_path)
        if not path.exists():
            raise FileNotFoundError(f"list_file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split(",")]
                if mode == "fusion":
                    if len(parts) == 1:
                        yield {"rgb_path": parts[0]}
                    elif len(parts) == 2:
                        yield {"rgb_path": parts[0], "ms_path": parts[1]}
                    else:
                        yield {"rgb_path": parts[0], "ms_path": parts[1], "label_path": parts[2]}
                elif mode == "rgb":
                    if len(parts) == 1:
                        yield {"rgb_path": parts[0]}
                    else:
                        yield {"rgb_path": parts[0], "label_path": parts[1]}
                elif mode in {"dual", "cfformer"}:
                    if len(parts) == 2:
                        yield {"rgb_path": parts[0], "ms_path": parts[1]}
                    elif len(parts) >= 3:
                        yield {"rgb_path": parts[0], "ms_path": parts[1], "label_path": parts[2]}
                    else:
                        raise ValueError(
                            f"{mode} list_file requires `rgb_path,ms_path[,label_path]` per line."
                        )
                else:
                    raise ValueError(f"Unsupported inference mode in list parsing: {mode}")
        return

    single = {}
    if "rgb_path" in section:
        single["rgb_path"] = section["rgb_path"]
    if "ms_path" in section:
        single["ms_path"] = section["ms_path"]
    if "label_path" in section:
        single["label_path"] = section["label_path"]
    if single:
        yield single


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _append_timing_row(
    csv_path: Path,
    *,
    index: int,
    total: int,
    mode: str,
    rgb_path: Path,
    ms_path: Path | None,
    label_path: Path | None,
    elapsed_seconds: float,
    num_windows: int | None,
    macs_per_window: float | None,
    flops_per_window: float | None,
    estimated_total_flops: float | None,
) -> None:
    file_exists = csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "total",
                "mode",
                "rgb_path",
                "ms_path",
                "label_path",
                "elapsed_seconds",
                "num_windows",
                "macs_per_window",
                "flops_per_window",
                "estimated_total_flops",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "index": index,
                "total": total,
                "mode": mode,
                "rgb_path": str(rgb_path),
                "ms_path": "" if ms_path is None else str(ms_path),
                "label_path": "" if label_path is None else str(label_path),
                "elapsed_seconds": f"{elapsed_seconds:.6f}",
                "num_windows": "" if num_windows is None else num_windows,
                "macs_per_window": "" if macs_per_window is None else f"{macs_per_window:.0f}",
                "flops_per_window": "" if flops_per_window is None else f"{flops_per_window:.0f}",
                "estimated_total_flops": (
                    "" if estimated_total_flops is None else f"{estimated_total_flops:.0f}"
                ),
            }
        )


def _load_spatial_size(path: Path) -> tuple[int, int]:
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            return src.height, src.width
    with Image.open(path) as img:
        width, height = img.size
    return height, width


def _count_windows(height: int, width: int, stride: int) -> int:
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    return len(range(0, height, stride)) * len(range(0, width, stride))


def _to_human_giga(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value / 1e9:.3f} G"


def _build_flops_inputs(
    *,
    mode: str,
    patch_size: int,
    stride: int,
    rgb_path: Path,
    ms_path: Path | None,
) -> tuple[object, int] | tuple[None, None]:
    rgb_height, rgb_width = _load_spatial_size(rgb_path)
    num_windows = _count_windows(rgb_height, rgb_width, stride=stride)

    if mode == "fusion":
        if ms_path is None:
            return None, None
        dummy = torch.randn(1, 11, patch_size, patch_size)
        return dummy, num_windows

    if mode == "rgb":
        dummy = torch.randn(1, 3, patch_size, patch_size)
        return dummy, num_windows

    if mode in {"dual", "cfformer"}:
        if ms_path is None:
            return None, None
        ms_height, ms_width = _load_spatial_size(ms_path)
        ms_patch_h = max(1, int(math.ceil(patch_size * ms_height / max(rgb_height, 1))))
        ms_patch_w = max(1, int(math.ceil(patch_size * ms_width / max(rgb_width, 1))))
        dummy = {
            "rgb": torch.randn(1, 3, patch_size, patch_size),
            "ms": torch.randn(1, 8, ms_patch_h, ms_patch_w),
        }
        num_windows = _count_windows(rgb_height, rgb_width, stride=stride)
        return dummy, num_windows

    return None, None


def _compute_flops_metrics(
    *,
    mode: str,
    checkpoint: Path,
    patch_size: int,
    stride: int,
    head_index: int | None,
    rgb_path: Path,
    ms_path: Path | None,
    device: torch.device,
) -> tuple[float | None, float | None, int | None]:
    if thop_profile is None:
        return None, None, None

    inputs, num_windows = _build_flops_inputs(
        mode=mode,
        patch_size=patch_size,
        stride=stride,
        rgb_path=rgb_path,
        ms_path=ms_path,
    )
    if inputs is None or num_windows is None:
        return None, None, None

    if mode == "fusion":
        model = infer_fusion.load_pruned_model(checkpoint, device=device, head_index=head_index)
    elif mode == "rgb":
        model = infer_rgb.load_pruned_model(checkpoint, device=device, head_index=head_index)
    elif mode in {"dual", "cfformer"}:
        if head_index is not None:
            return None, None, num_windows
        model = infer_cfformer.load_pruned_model(checkpoint, device=device)
    else:
        return None, None, None

    model = model.to(device).eval()
    if isinstance(inputs, dict):
        inputs = {
            key: value.to(device=device, dtype=torch.float32) for key, value in inputs.items()
        }
        macs, _ = thop_profile(model, inputs=(inputs,), verbose=False)
    else:
        tensor = inputs.to(device=device, dtype=torch.float32)
        macs, _ = thop_profile(model, inputs=(tensor,), verbose=False)

    flops = float(macs) * 2.0
    return float(macs), flops, num_windows


def run_from_config(config_path: Path) -> None:
    cfg = _load_yaml(config_path)
    section = cfg["inference"]
    mode = section.get("mode", "fusion").strip().lower()
    checkpoint = Path(section["checkpoint_path"])
    output_dir = Path(section["output_dir"])
    patch_size = int(section.get("patch_size", 512))
    stride = int(section.get("stride", 512))
    head_index = section.get("head_index")

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("Unified Inference")
    print("=" * 70)
    print(f"Config: {config_path}")
    print(f"Mode: {mode}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Output: {output_dir}")

    items = list(_iter_items(cfg, mode))
    if not items:
        raise ValueError("No inference items found in config.")
    timing_csv_path = output_dir / "inference_timing.csv"
    if timing_csv_path.exists():
        timing_csv_path.unlink()
    total_start = time.perf_counter()

    for idx, item in enumerate(items, start=1):
        rgb_path = Path(item["rgb_path"])
        ms_path = Path(item["ms_path"]) if item.get("ms_path") else None
        label_path = Path(item["label_path"]) if item.get("label_path") else None
        label_flag = "with label" if label_path is not None else "without label"
        print(f"[{idx}/{len(items)}] {rgb_path.name} ({label_flag})")
        macs_per_window, flops_per_window, num_windows = _compute_flops_metrics(
            mode=mode,
            checkpoint=checkpoint,
            patch_size=patch_size,
            stride=stride,
            head_index=head_index,
            rgb_path=rgb_path,
            ms_path=ms_path,
            device=device,
        )
        if thop_profile is None and idx == 1:
            print("   FLOPs reporting skipped because `thop` is not installed in the current environment.")
        estimated_total_flops = (
            None
            if flops_per_window is None or num_windows is None
            else flops_per_window * num_windows
        )
        if flops_per_window is not None and num_windows is not None:
            print(
                "   FLOPs: "
                f"per_window={_to_human_giga(flops_per_window)}, "
                f"estimated_total={_to_human_giga(estimated_total_flops)}"
            )
        _sync_device(device)
        item_start = time.perf_counter()

        if mode == "fusion":
            if ms_path is None:
                raise ValueError("Fusion mode requires ms_path for each item.")
            infer_fusion.run_inference(
                rgb_path=rgb_path,
                ms_path=ms_path,
                checkpoint_path=checkpoint,
                label_path=label_path,
                output_dir=output_dir,
                patch_size=patch_size,
                stride=stride,
                head_index=head_index,
                device=device,
            )
        elif mode in {"dual", "cfformer"}:
            if ms_path is None:
                raise ValueError(f"{mode} mode requires ms_path for each item.")
            if head_index is not None:
                raise ValueError(f"head_index is not supported for {mode} inference.")
            infer_cfformer.run_inference(
                rgb_path=rgb_path,
                ms_path=ms_path,
                checkpoint_path=checkpoint,
                label_path=label_path,
                output_dir=output_dir,
                patch_size=patch_size,
                stride=stride,
                device=device,
            )
        elif mode == "rgb":
            infer_rgb.run_inference(
                rgb_path=rgb_path,
                checkpoint_path=checkpoint,
                label_path=label_path,
                output_dir=output_dir,
                patch_size=patch_size,
                stride=stride,
                head_index=head_index,
                device=device,
            )
        else:
            raise ValueError(f"Unsupported inference mode: {mode}")
        _sync_device(device)
        elapsed_seconds = time.perf_counter() - item_start
        print(f"   Inference time: {elapsed_seconds:.3f} s")
        _append_timing_row(
            timing_csv_path,
            index=idx,
            total=len(items),
            mode=mode,
            rgb_path=rgb_path,
            ms_path=ms_path,
            label_path=label_path,
            elapsed_seconds=elapsed_seconds,
            num_windows=num_windows,
            macs_per_window=macs_per_window,
            flops_per_window=flops_per_window,
            estimated_total_flops=estimated_total_flops,
        )

    _sync_device(device)
    total_elapsed_seconds = time.perf_counter() - total_start
    print("-" * 70)
    print(f"Total inference time: {total_elapsed_seconds:.3f} s")
    print(f"Timing log saved to: {timing_csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified inference entry")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "inference" / "fusion_single.yaml"),
    )
    args = parser.parse_args()
    run_from_config(Path(args.config))


if __name__ == "__main__":
    main()
