"""Unified inference entry for fusion and RGB-only modes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from vit_seg.pipeline import inference as infer_fusion
from vit_seg.pipeline import inference_3 as infer_rgb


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

    for idx, item in enumerate(items, start=1):
        rgb_path = Path(item["rgb_path"])
        ms_path = Path(item["ms_path"]) if item.get("ms_path") else None
        label_path = Path(item["label_path"]) if item.get("label_path") else None
        label_flag = "with label" if label_path is not None else "without label"
        print(f"[{idx}/{len(items)}] {rgb_path.name} ({label_flag})")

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
