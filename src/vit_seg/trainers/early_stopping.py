
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from d2l import torch as d2l
from torch.amp import autocast, GradScaler

__all__ = [
    "EarlyStopping",
    "TrainingArtifacts",
    "evaluate_accuracy_gpu",
    "evaluate_segmentation_metrics_gpu",
    "train_with_early_stopping",
]


def _normalize_outputs(outputs):
    """Normalize model outputs to list form for single/multi-output models."""
    if isinstance(outputs, torch.Tensor):
        return [outputs]
    return list(outputs)


def _move_features_to_device(features, device: torch.device):
    """Move tensor-like model inputs to the target device."""
    if isinstance(features, dict):
        return {k: v.to(device) for k, v in features.items()}
    if isinstance(features, list):
        return [x.to(device) for x in features]
    if isinstance(features, tuple):
        return tuple(x.to(device) for x in features)
    return features.to(device)


def _infer_batch_size(features) -> int:
    """Infer batch size from tensor-like model inputs."""
    if isinstance(features, dict):
        first = next(iter(features.values()))
        return int(first.size(0))
    if isinstance(features, (list, tuple)):
        return int(features[0].size(0))
    return int(features.size(0))


def _update_bn_stats(data_iter: Iterable, net: nn.Module, device: torch.device) -> None:
    """Recompute BN running statistics for SWA weights with dict/list/tensor inputs."""
    momenta = {}
    for module in net.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            momenta[module] = module.momentum

    if not momenta:
        return

    was_training = net.training
    net.train()
    n = 0

    with torch.no_grad():
        for batch in data_iter:
            features = batch[0] if isinstance(batch, (list, tuple)) else batch
            features = _move_features_to_device(features, device)
            b = _infer_batch_size(features)

            momentum = b / float(n + b)
            for module in momenta:
                module.momentum = momentum

            net(features)
            n += b

    for module, momentum in momenta.items():
        module.momentum = momentum

    if not was_training:
        net.eval()


def _has_swa_buffer(optimizer: torch.optim.Optimizer) -> bool:
    """Return True when SWA has tracked at least one parameter."""
    state = getattr(optimizer, "state", {})
    for value in state.values():
        if isinstance(value, dict) and "swa_buffer" in value:
            return True
    return False


def _compute_grad_norm(optimizer: torch.optim.Optimizer) -> float:
    """Compute global L2 grad norm across all parameters in optimizer."""
    total_norm_sq = 0.0
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is None:
                continue
            grad_norm = float(param.grad.detach().data.norm(2).item())
            total_norm_sq += grad_norm * grad_norm
    if total_norm_sq <= 0.0:
        return 0.0
    return math.sqrt(total_norm_sq)


def _get_gpu_memory_stats(device: torch.device) -> tuple[float, float, float, float]:
    """Return allocated/reserved/current and peak memory in MB for the given CUDA device."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return float("nan"), float("nan"), float("nan"), float("nan")

    allocated_mb = torch.cuda.memory_allocated(device) / (1024**2)
    reserved_mb = torch.cuda.memory_reserved(device) / (1024**2)
    peak_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
    return allocated_mb, reserved_mb, peak_allocated_mb, peak_reserved_mb


def _warmup_cosine_scale(
    step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float
) -> float:
    """Compute lr scale for warmup + cosine schedule at global step (1-based expected)."""
    if step <= warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


class _NullAnimator:
    """Fallback animator used when d2l plotting is unavailable."""

    def add(self, *args, **kwargs) -> None:
        return None


def _create_animator(num_epochs: int):
    """Create a d2l animator, or fall back to a no-op implementation."""
    try:
        return d2l.Animator(
            xlabel="epoch",
            xlim=[1, num_epochs],
            ylim=[0, 1],
            legend=["train loss", "train acc", "val acc"],
            figsize=(10.24, 10.24),
        )
    except AttributeError as exc:
        if "set_matplotlib_formats" not in str(exc):
            raise
        print(
            "Warning: d2l.Animator is unavailable because the installed "
            "IPython/d2l versions are incompatible. Training will continue "
            "without live plots."
        )
        return _NullAnimator()


@dataclass(slots=True)
class TrainingArtifacts:

    save_dir: Path
    checkpoint_dir: Path
    log_file: Path

    @classmethod
    def from_base_dir(cls, base_dir: Path) -> "TrainingArtifacts":
        save_dir = base_dir / "savefile"
        checkpoint_dir = base_dir / "checkpoints"
        log_file = save_dir / "training_log.xlsx"
        return cls(save_dir=save_dir, checkpoint_dir=checkpoint_dir, log_file=log_file)

    def ensure(self) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)


class EarlyStopping:

    def __init__(self, patience: int = 10, mode: str = "max", delta: float = 0.0) -> None:
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.best_score: Optional[float] = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, score: float) -> None:

        if self.best_score is None:
            self.best_score = score
            return


        if (self.mode == "max" and score <= self.best_score + self.delta) or (
            self.mode == "min" and score >= self.best_score - self.delta
        ):

            self.counter += 1
            if self.counter >= self.patience:

                self.early_stop = True
        else:

            self.best_score = score
            self.counter = 0


def evaluate_accuracy_gpu(
    net: nn.Module,
    data_iter: Iterable,
    device: Optional[torch.device] = None,
) -> float:
    if isinstance(net, nn.Module):
        net.eval()
        if device is None:
            device = next(iter(net.parameters())).device

    acc, _ = evaluate_segmentation_metrics_gpu(net, data_iter, device=device)
    return acc


def evaluate_segmentation_metrics_gpu(
    net: nn.Module,
    data_iter: Iterable,
    device: Optional[torch.device] = None,
    ignore_index: int = 255,
) -> tuple[float, float]:
    if isinstance(net, nn.Module):
        net.eval()
        if device is None:
            device = next(iter(net.parameters())).device

    total_correct = 0.0
    total_pixels = 0.0
    total_intersection: Optional[torch.Tensor] = None
    total_union: Optional[torch.Tensor] = None

    with torch.no_grad():
        for features, labels in data_iter:
            features = _move_features_to_device(features, device)
            labels = labels.long().to(device)

            outputs = net(features)
            outputs_list = _normalize_outputs(outputs)
            logits = outputs_list[-1]
            pred = logits.argmax(dim=1)

            valid_mask = labels != ignore_index
            valid_labels = labels[valid_mask]
            valid_pred = pred[valid_mask]
            total_correct += float((valid_pred == valid_labels).sum().item())
            total_pixels += float(valid_labels.numel())

            num_classes = int(logits.shape[1])
            encoded = valid_labels * num_classes + valid_pred
            conf = torch.bincount(encoded, minlength=num_classes * num_classes).reshape(
                num_classes, num_classes
            )
            conf = conf.to(torch.float64)
            intersection = torch.diag(conf)
            union = conf.sum(dim=1) + conf.sum(dim=0) - intersection
            if total_intersection is None:
                total_intersection = intersection
                total_union = union
            else:
                total_intersection += intersection
                total_union += union

    acc = total_correct / max(1.0, total_pixels)
    if total_intersection is None or total_union is None:
        return acc, 0.0

    valid_classes = total_union > 0
    if not bool(valid_classes.any()):
        return acc, 0.0
    iou = total_intersection[valid_classes] / total_union[valid_classes]
    miou = float(iou.mean().item())
    return acc, miou


def train_with_early_stopping(
    net: nn.Module,
    train_iter: Iterable,
    val_iter: Iterable,
    *,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    artifacts: TrainingArtifacts,
    schedule: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    swa_start: int = 0,
    early_patience: int = 10,
    epoch_save: int = 1,
    devices: Optional[Sequence[torch.device]] = None,
    accumulation_steps: int = 4,
    max_steps: int = 0,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
    use_amp: bool = True,
) -> None:

    if devices is None:
        devices = d2l.try_all_gpus()
    if max_steps <= 0:
        raise ValueError(f"max_steps must be > 0, got {max_steps}")
    if warmup_steps < 0 or warmup_steps >= max_steps:
        raise ValueError(
            f"warmup_steps must satisfy 0 <= warmup_steps < max_steps, got {warmup_steps} vs {max_steps}"
        )
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")

    artifacts.ensure()

    timer = d2l.Timer()
    num_batches = len(train_iter)
    animator = _create_animator(num_epochs)

    net = nn.DataParallel(net, device_ids=devices).to(devices[0])

    loss_history: list[float] = []
    train_acc_history: list[float] = []
    val_acc_history: list[float] = []
    val_miou_history: list[float] = []
    train_miou_history: list[float] = []
    epochs_history: list[int] = []
    step_history: list[int] = []
    time_history: list[float] = []
    epoch_time_history: list[float] = []
    lr_history: list[float] = []
    grad_norm_history: list[float] = []
    grad_norm_max_history: list[float] = []
    samples_per_sec_history: list[float] = []
    steps_per_sec_history: list[float] = []
    effective_batch_size_history: list[float] = []
    best_val_miou_history: list[float] = []
    no_improve_count_history: list[int] = []
    swa_active_history: list[bool] = []
    swa_eval_applied_history: list[bool] = []
    gpu_allocated_history: list[float] = []
    gpu_reserved_history: list[float] = []
    gpu_peak_allocated_history: list[float] = []
    gpu_peak_reserved_history: list[float] = []

    early_stopping = EarlyStopping(patience=early_patience, mode="max")
    scaler = GradScaler("cuda", enabled=use_amp)
    global_step = 0
    stop_due_to_max_steps = False
    initial_lrs = [group["lr"] for group in optimizer.param_groups]
    nominal_batch_size = getattr(train_iter, "batch_size", None)
    effective_batch_size = (
        float(nominal_batch_size * accumulation_steps)
        if nominal_batch_size is not None
        else float("nan")
    )

    for epoch in range(num_epochs):
        epoch_time_start = timer.sum()
        epoch_steps_start = global_step
        if devices[0].type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(devices[0])
        metric = d2l.Accumulator(4)
        train_intersection: Optional[torch.Tensor] = None
        train_union: Optional[torch.Tensor] = None
        grad_norm_sum = 0.0
        grad_norm_count = 0
        grad_norm_max = 0.0
        optimizer.zero_grad()
        for batch_idx, (features, labels) in enumerate(train_iter):
            timer.start()
            features = _move_features_to_device(features, devices[0])
            labels = labels.long().to(devices[0])

            net.train()

            with autocast("cuda", enabled=use_amp):
                outputs = net(features)
                outputs_list = _normalize_outputs(outputs)
                main_pred = outputs_list[-1]
                losses = [loss_fn(output, labels) for output in outputs_list]
                if len(losses) >= 4:
                    loss_total = losses[-1] + 0.2 * losses[0] + 0.3 * losses[1] + 0.4 * losses[2]
                else:
                    loss_total = losses[-1]
                loss_mean = loss_total / accumulation_steps

            scaler.scale(loss_mean.sum()).backward()

            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_iter):
                scaler.unscale_(optimizer)
                grad_norm = _compute_grad_norm(optimizer)
                grad_norm_sum += grad_norm
                grad_norm_count += 1
                grad_norm_max = max(grad_norm_max, grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                global_step += 1
                # Use manual warmup+cosine update to avoid SWA/LRScheduler step-order warning.
                lr_scale = _warmup_cosine_scale(global_step, warmup_steps, max_steps, min_lr_ratio)
                for group, init_lr in zip(optimizer.param_groups, initial_lrs):
                    group["lr"] = init_lr * lr_scale
                if schedule is not None:
                    schedule.step()
                if global_step >= max_steps:
                    stop_due_to_max_steps = True

            acc = d2l.accuracy(main_pred, labels)
            metric.add(loss_total.item(), acc, labels.shape[0], labels.numel())
            valid_mask = labels != 255
            valid_labels = labels[valid_mask]
            valid_pred = main_pred.argmax(dim=1)[valid_mask]
            if valid_labels.numel() > 0:
                num_classes = int(main_pred.shape[1])
                encoded = valid_labels * num_classes + valid_pred
                conf = torch.bincount(encoded, minlength=num_classes * num_classes).reshape(
                    num_classes, num_classes
                )
                conf = conf.to(torch.float64)
                intersection = torch.diag(conf)
                union = conf.sum(dim=1) + conf.sum(dim=0) - intersection
                if train_intersection is None:
                    train_intersection = intersection
                    train_union = union
                else:
                    train_intersection += intersection
                    train_union += union
            timer.stop()
            if (batch_idx + 1) % max(1, num_batches // 5) == 0 or batch_idx == num_batches - 1:
                animator.add(
                    epoch + (batch_idx + 1) / num_batches,
                    (metric[0] / metric[2], metric[1] / metric[3], None),
                )
            if stop_due_to_max_steps:
                break

        epoch_time = timer.sum() - epoch_time_start
        epoch_steps = global_step - epoch_steps_start
        samples_per_sec = float(metric[2]) / max(epoch_time, 1e-12)
        steps_per_sec = float(epoch_steps) / max(epoch_time, 1e-12)
        grad_norm_avg = grad_norm_sum / max(1, grad_norm_count)

        if train_intersection is None or train_union is None:
            train_miou = 0.0
        else:
            train_valid = train_union > 0
            if bool(train_valid.any()):
                train_miou = float(
                    (train_intersection[train_valid] / train_union[train_valid]).mean()
                )
            else:
                train_miou = 0.0

        val_acc, val_miou = evaluate_segmentation_metrics_gpu(net, val_iter)

        early_stopping(val_miou)
        swa_eval_applied = False
        swa_active = (epoch + 1) >= swa_start and _has_swa_buffer(optimizer)

        if swa_active:
            if epoch == 0 or (epoch % 5 == 4) or (epoch == num_epochs - 1):
                optimizer._reset_lr_to_swa()
                optimizer.swap_swa_sgd()
                # optimizer.bn_update(train_iter, net, device="cuda")
                val_acc, val_miou = evaluate_segmentation_metrics_gpu(net, val_iter)
                optimizer.swap_swa_sgd()
                swa_eval_applied = True

        animator.add(epoch + 1, (None, None, val_acc))

        current_lr = optimizer.param_groups[0]["lr"]
        mem_alloc_mb, mem_resv_mb, mem_peak_alloc_mb, mem_peak_resv_mb = _get_gpu_memory_stats(
            devices[0]
        )
        print(
            f"Epoch {epoch + 1:>3d}/{num_epochs} --- "
            f"Step: {global_step:>6d}/{max_steps} --- "
            f"Loss: {metric[0] / metric[2]:6.3f} --- "
            f"Train Acc: {metric[1] / metric[3]:5.3f} --- "
            f"Val Acc: {val_acc:5.3f} --- "
            f"Val mIoU: {val_miou:5.3f} --- "
            f"LR: {current_lr:.3e} --- "
            f"PeakMem(MB): {mem_peak_alloc_mb:>8.1f} --- "
            f"Time: {timer.sum():>8.1f}s"
        )

        loss_history.append(metric[0] / metric[2])
        train_acc_history.append(metric[1] / metric[3])
        train_miou_history.append(train_miou)
        val_acc_history.append(val_acc)
        val_miou_history.append(val_miou)
        epochs_history.append(epoch + 1)
        step_history.append(global_step)
        time_history.append(timer.sum())
        epoch_time_history.append(epoch_time)
        lr_history.append(current_lr)
        grad_norm_history.append(grad_norm_avg)
        grad_norm_max_history.append(grad_norm_max)
        samples_per_sec_history.append(samples_per_sec)
        steps_per_sec_history.append(steps_per_sec)
        effective_batch_size_history.append(effective_batch_size)
        best_val_miou_history.append(float(early_stopping.best_score or val_miou))
        no_improve_count_history.append(int(early_stopping.counter))
        swa_active_history.append(bool(swa_active))
        swa_eval_applied_history.append(bool(swa_eval_applied))
        gpu_allocated_history.append(mem_alloc_mb)
        gpu_reserved_history.append(mem_resv_mb)
        gpu_peak_allocated_history.append(mem_peak_alloc_mb)
        gpu_peak_reserved_history.append(mem_peak_resv_mb)

        df = pd.DataFrame(
            {
                "epoch": epochs_history,
                "step": step_history,
                "loss": loss_history,
                "train_acc": train_acc_history,
                "train_miou": train_miou_history,
                "val_acc": val_acc_history,
                "val_miou": val_miou_history,
                "lr": lr_history,
                "time": time_history,
                "epoch_time_sec": epoch_time_history,
                "grad_norm_avg": grad_norm_history,
                "grad_norm_max": grad_norm_max_history,
                "samples_per_sec": samples_per_sec_history,
                "steps_per_sec": steps_per_sec_history,
                "effective_batch_size": effective_batch_size_history,
                "best_val_miou_so_far": best_val_miou_history,
                "early_stop_no_improve_count": no_improve_count_history,
                "swa_active": swa_active_history,
                "swa_eval_applied": swa_eval_applied_history,
                "gpu_mem_allocated_mb": gpu_allocated_history,
                "gpu_mem_reserved_mb": gpu_reserved_history,
                "gpu_mem_peak_allocated_mb": gpu_peak_allocated_history,
                "gpu_mem_peak_reserved_mb": gpu_peak_reserved_history,
            }
        )
        df.to_excel(artifacts.log_file, index=False)

        if ((epoch + 1) % epoch_save) == 0:
            checkpoint_path = artifacts.checkpoint_dir / f"epoch_{epoch + 1}.pth"
            torch.save(net, checkpoint_path)
        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break
        if stop_due_to_max_steps:
            print(f"Reached max_steps={max_steps}, stopping training.")
            break

    final_model_path = artifacts.checkpoint_dir / "final_model.pth"
    torch.save(net, final_model_path)


    if swa_start > 0 and _has_swa_buffer(optimizer):
        print("\nBuilding and saving the final SWA model...")
        optimizer.swap_swa_sgd()
        print("Updating BatchNorm statistics (this may take a few minutes)...")
        _update_bn_stats(train_iter, net, devices[0])
        final_swa_path = artifacts.checkpoint_dir / "final_model_swa.pth"
        torch.save(net, final_swa_path)
        print(f"Saved final SWA model: {final_swa_path}")
        optimizer.swap_swa_sgd()
