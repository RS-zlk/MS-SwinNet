"""Unified training entry with YAML config for single/dual-stream experiments."""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torchcontrib.optim import SWA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))


from vit_seg.data import build_dataloaders, build_dual_dataloaders  # noqa: E402
from vit_seg.models import (  # noqa: E402
    DualStreamConfigArgs,
    get_dual_stream_model,
    get_model,
    wrap_with_input_band_mask,
)
from vit_seg.trainers import TrainingArtifacts, train_with_early_stopping  # noqa: E402
from vit_seg.utils.losses import DiceLoss, FocalLoss  # noqa: E402


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid YAML root object: {path}")
    return obj


def _load_runtime_cfg(cfg: dict) -> dict:
    """Load runtime settings from base runtime.yaml and allow experiment override."""
    runtime: dict = {}
    base_runtime_path = PROJECT_ROOT / "configs" / "base" / "runtime.yaml"
    if base_runtime_path.is_file():
        base_cfg = _load_yaml(base_runtime_path)
        base_runtime = base_cfg.get("runtime", {})
        if isinstance(base_runtime, dict):
            runtime.update(base_runtime)

    exp_runtime = cfg.get("runtime", {})
    if exp_runtime is not None and not isinstance(exp_runtime, dict):
        raise ValueError("runtime must be a mapping when provided in experiment config.")
    if isinstance(exp_runtime, dict):
        runtime.update(exp_runtime)
    return runtime


def _setup_reproducibility(runtime_cfg: dict) -> dict:
    """Apply seed and deterministic flags, then return normalized runtime state."""
    seed = runtime_cfg.get("seed")
    deterministic = bool(runtime_cfg.get("deterministic", False))
    amp = bool(runtime_cfg.get("amp", True))

    if seed is not None:
        seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic)

    return {"seed": seed, "deterministic": deterministic, "amp": amp}


def _archive_config(config_path: Path, artifacts: TrainingArtifacts) -> Path:
    """Copy the training config into current experiment save directory."""
    src = config_path.expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Config file not found: {src}")
    dst = artifacts.save_dir / f"config_{src.name}"
    shutil.copy2(src, dst)
    return dst


def _archive_runtime(runtime_cfg: dict, artifacts: TrainingArtifacts) -> Path:
    dst = artifacts.save_dir / "runtime_effective.yaml"
    with dst.open("w", encoding="utf-8") as f:
        yaml.safe_dump({"runtime": runtime_cfg}, f, allow_unicode=True, sort_keys=False)
    return dst


def _build_loaders(cfg: dict):
    mode = cfg["data"]["mode"].strip().lower()
    root = Path(cfg["data"]["root"])
    batch_size = int(cfg["train"]["batch_size"])
    num_workers = int(cfg["train"]["num_workers"])

    if mode == "dual":
        return root, build_dual_dataloaders(root, batch_size=batch_size, num_workers=num_workers)
    if mode in {"early_11ch", "single_11ch"}:
        return root, build_dataloaders(root, batch_size=batch_size, num_workers=num_workers)
    if mode == "rgb_only":
        from vit_seg.data.eq_dataset_3 import build_dataloaders as build_rgb_only_dataloaders

        return root, build_rgb_only_dataloaders(
            root, batch_size=batch_size, num_workers=num_workers
        )
    raise ValueError(f"Unsupported data.mode: {mode}")


def _build_model(cfg: dict) -> nn.Module:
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

    model_name = cfg["model"]["name"]
    input_size = int(cfg["data"].get("rgb_size", 512))
    model = get_model(
        model_name,
        num_labels=num_classes,
        num_channels=num_channels,
        image_size=input_size,
        ignore_mismatched_sizes=bool(cfg["model"].get("ignore_mismatched_sizes", True)),
        use_pretrained=bool(cfg["model"].get("pretrained", False)),
    )
    return wrap_with_input_band_mask(model, cfg["model"].get("input_band_mask"))


def _normalize_class_weights(
    weights: list[float] | tuple[float, ...] | None,
    num_classes: int,
) -> torch.Tensor | None:
    if weights is None:
        return None
    if len(weights) != num_classes:
        raise ValueError(
            f"loss.class_weights length must equal data.num_classes ({num_classes}), got {len(weights)}"
        )
    return torch.tensor(weights, dtype=torch.float32)


def _build_loss_fn(cfg: dict, num_classes: int, device: torch.device) -> nn.Module:
    loss_cfg = cfg.get("loss", {})
    if loss_cfg is not None and not isinstance(loss_cfg, dict):
        raise ValueError("loss must be a mapping when provided in experiment config.")

    loss_cfg = loss_cfg or {}
    loss_name = str(loss_cfg.get("name", "cross_entropy")).strip().lower()
    ignore_index = int(loss_cfg.get("ignore_index", 255))
    class_weights = _normalize_class_weights(loss_cfg.get("class_weights"), num_classes)

    if loss_name in {"ce", "cross_entropy", "crossentropyloss"}:
        loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)
    elif loss_name in {"weighted_ce", "weighted_cross_entropy", "weighted_crossentropyloss"}:
        if class_weights is None:
            raise ValueError("loss.class_weights is required when loss.name is weighted_ce.")
        loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=class_weights)
    elif loss_name in {"dice", "diceloss"}:
        loss_fn = DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            smooth=float(loss_cfg.get("smooth", 1e-6)),
        )
    elif loss_name in {"focal", "focalloss"}:
        loss_fn = FocalLoss(
            num_classes=num_classes,
            alpha=class_weights,
            gamma=float(loss_cfg.get("gamma", 2.0)),
            ignore_index=ignore_index,
        )
    else:
        raise ValueError(f"Unsupported loss.name: {loss_name}")

    return loss_fn.to(device)


def run_from_config(config_path: Path, seed_override: int | None = None) -> None:
    cfg = _load_yaml(config_path)
    runtime_cfg = _load_runtime_cfg(cfg)
    if seed_override is not None:
        runtime_cfg["seed"] = int(seed_override)
    runtime_cfg = _setup_reproducibility(runtime_cfg)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    root, (train_loader, val_loader) = _build_loaders(cfg)
    num_classes = int(cfg["data"]["num_classes"])
    model = _build_model(cfg).to(device)

    learning_rate = float(cfg["train"]["learning_rate"])
    lr_final = float(cfg["train"]["lr_final"])
    epochs = int(cfg["train"]["epochs"])
    max_steps = int(cfg["train"]["max_steps"])
    warmup_steps = int(cfg["train"]["warmup_steps"])
    swa_ratio = float(cfg["train"]["swa_ratio"])
    swa_lr = float(cfg["train"]["swa_lr"])
    weight_decay = float(cfg["train"]["weight_decay"])
    min_lr_ratio = lr_final / learning_rate
    if max_steps <= 0:
        raise ValueError(f"train.max_steps must be > 0, got {max_steps}")
    if warmup_steps < 0 or warmup_steps >= max_steps:
        raise ValueError(
            f"train.warmup_steps must satisfy 0 <= warmup_steps < max_steps, got {warmup_steps} vs {max_steps}"
        )
    if learning_rate <= 0:
        raise ValueError(f"train.learning_rate must be > 0, got {learning_rate}")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(
            f"train.lr_final/train.learning_rate must be in [0, 1], got {min_lr_ratio}"
        )

    base_optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    steps_per_epoch = max(1, len(train_loader))
    swa_start_step = int(max_steps * swa_ratio)
    swa_start_epoch = int(swa_start_step / steps_per_epoch)
    optimizer = SWA(
        base_optimizer,
        swa_start=swa_start_step,
        swa_freq=steps_per_epoch,
        swa_lr=swa_lr,
    )
    if not hasattr(optimizer, "_optimizer_step_pre_hooks"):
        optimizer._optimizer_step_pre_hooks = {}
    if not hasattr(optimizer, "_optimizer_step_post_hooks"):
        optimizer._optimizer_step_post_hooks = {}
    optimizer.defaults = {"foreach": False}

    loss_fn = _build_loss_fn(cfg, num_classes=num_classes, device=device)
    base_exp_name = cfg.get("experiment_name", "Experiment")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{base_exp_name}_{timestamp}"
    artifacts = TrainingArtifacts.from_base_dir(PROJECT_ROOT / "experiments" / exp_name)
    artifacts.ensure()
    archived_config = _archive_config(config_path, artifacts)
    archived_runtime = _archive_runtime(runtime_cfg, artifacts)

    print("=" * 70)
    print("Unified Training")
    print("=" * 70)
    print(f"Config: {config_path}")
    print(f"Data root: {root}")
    print(f"Train size: {len(train_loader.dataset)}")
    print(f"Val size: {len(val_loader.dataset)}")
    print(f"Model mode: {cfg['data']['mode']}")
    print(f"Max steps: {max_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Seed: {runtime_cfg['seed']}")
    print(f"Deterministic: {runtime_cfg['deterministic']}")
    print(f"AMP: {runtime_cfg['amp']}")
    print(f"Experiment name: {exp_name}")
    print(f"Loss: {loss_fn.__class__.__name__}")
    print(f"Archived config: {archived_config}")
    print(f"Archived runtime: {archived_runtime}")

    train_with_early_stopping(
        model,
        train_loader,
        val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        num_epochs=epochs,
        artifacts=artifacts,
        schedule=None,
        swa_start=swa_start_epoch,
        early_patience=int(cfg["train"]["early_patience"]),
        epoch_save=int(cfg["train"]["checkpoint_interval"]),
        accumulation_steps=int(cfg["train"]["grad_accum_steps"]),
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
        use_amp=bool(runtime_cfg["amp"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified training entry")
    parser.add_argument(
        "--config",
        type=str,
        default=str(
            PROJECT_ROOT / "configs" / "experiment" / "exp002_dualstream_feature_fusion.yaml"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override runtime.seed for this run.",
    )
    args = parser.parse_args()
    run_from_config(Path(args.config), seed_override=args.seed)


if __name__ == "__main__":
    main()
