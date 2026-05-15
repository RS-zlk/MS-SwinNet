
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FocalLoss",
    "DiceLoss",
    "CombinedCELoss",
    "IoULoss",
    "WeightedIoULoss",
    "TverskyLoss",
]


class FocalLoss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.ignore_index = ignore_index

        if alpha is None:
            self.alpha = None
        else:

            alpha_tensor = (
                alpha.to(dtype=torch.float32)
                if isinstance(alpha, torch.Tensor)
                else torch.tensor(alpha, dtype=torch.float32)
            )
            self.register_buffer("alpha", alpha_tensor)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

        ce_loss = F.cross_entropy(inputs, targets, ignore_index=self.ignore_index, reduction="none")


        p = torch.exp(-ce_loss)

        # Focal Loss = (1-p)^gamma * ce_loss
        focal_loss = ((1 - p) ** self.gamma) * ce_loss


        if self.alpha is not None:


            alpha_t = torch.zeros_like(targets, dtype=torch.float32)
            if self.ignore_index is not None:
                valid_mask = targets != self.ignore_index
                alpha_t[valid_mask] = self.alpha[targets[valid_mask]]
            else:
                alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss


        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            focal_loss = focal_loss[mask]

        if focal_loss.numel() == 0:
            return inputs.new_zeros(())
        return focal_loss.mean()


class DiceLoss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

        inputs_softmax = F.softmax(inputs, dim=1)  # (B, C, H, W)


        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            inputs_softmax = inputs_softmax * mask.unsqueeze(1).float()
            targets_onehot = (
                F.one_hot(targets * mask.long(), num_classes=self.num_classes)
                .permute(0, 3, 1, 2)
                .float()
            )
            targets_onehot = targets_onehot * mask.unsqueeze(1).float()
        else:
            targets_onehot = (
                F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
            )


        dice_losses = []
        for c in range(self.num_classes):
            pred_c = inputs_softmax[:, c, :, :]  # (B, H, W)
            target_c = targets_onehot[:, c, :, :]  # (B, H, W)

            intersection = (pred_c * target_c).sum(dim=(1, 2))  # (B,)
            union = pred_c.sum(dim=(1, 2)) + target_c.sum(dim=(1, 2))  # (B,)

            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_loss = 1.0 - dice
            dice_losses.append(dice_loss)


        return torch.stack(dice_losses).mean()


class CombinedCELoss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        ce_weight: torch.Tensor | None = None,
        dice_weight: float = 0.5,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=ce_weight)
        self.dice_loss = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.dice_weight = dice_weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.ce_loss(inputs, targets)
        dice = self.dice_loss(inputs, targets)
        return (1.0 - self.dice_weight) * ce + self.dice_weight * dice


class IoULoss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

        inputs_softmax = F.softmax(inputs, dim=1)  # (B, C, H, W)


        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            inputs_softmax = inputs_softmax * mask.unsqueeze(1).float()
            targets_onehot = (
                F.one_hot(targets * mask.long(), num_classes=self.num_classes)
                .permute(0, 3, 1, 2)
                .float()
            )
            targets_onehot = targets_onehot * mask.unsqueeze(1).float()
        else:
            targets_onehot = (
                F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
            )


        iou_losses = []
        for c in range(self.num_classes):
            pred_c = inputs_softmax[:, c, :, :]  # (B, H, W)
            target_c = targets_onehot[:, c, :, :]  # (B, H, W)

            intersection = (pred_c * target_c).sum(dim=(1, 2))  # (B,)
            union = pred_c.sum(dim=(1, 2)) + target_c.sum(dim=(1, 2)) - intersection  # (B,)

            iou = (intersection + self.smooth) / (union + self.smooth)
            iou_loss = 1.0 - iou
            iou_losses.append(iou_loss)


        return torch.stack(iou_losses).mean()


class WeightedIoULoss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        class_weights: list[float] | None = None,
        ignore_index: int = 255,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

        if class_weights is None:

            self.class_weights = torch.ones(num_classes)
        else:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)


        self.class_weights = self.class_weights / self.class_weights.sum()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

        inputs_softmax = F.softmax(inputs, dim=1)  # (B, C, H, W)


        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            inputs_softmax = inputs_softmax * mask.unsqueeze(1).float()
            targets_onehot = (
                F.one_hot(targets * mask.long(), num_classes=self.num_classes)
                .permute(0, 3, 1, 2)
                .float()
            )
            targets_onehot = targets_onehot * mask.unsqueeze(1).float()
        else:
            targets_onehot = (
                F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
            )


        class_weights = self.class_weights.to(inputs.device)


        weighted_iou_loss = 0.0
        for c in range(self.num_classes):
            pred_c = inputs_softmax[:, c, :, :]  # (B, H, W)
            target_c = targets_onehot[:, c, :, :]  # (B, H, W)

            intersection = (pred_c * target_c).sum(dim=(1, 2))  # (B,)
            union = pred_c.sum(dim=(1, 2)) + target_c.sum(dim=(1, 2)) - intersection  # (B,)

            iou = (intersection + self.smooth) / (union + self.smooth)
            iou_loss = 1.0 - iou


            weighted_iou_loss += class_weights[c] * iou_loss.mean()

        return weighted_iou_loss


class TverskyLoss(nn.Module):

    def __init__(
        self,
        num_classes: int,
        alpha: float = 0.3,
        beta: float = 0.7,
        class_weights: list[float] | None = None,
        ignore_index: int = 255,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.ignore_index = ignore_index
        self.smooth = smooth

        if class_weights is None:
            self.class_weights = torch.ones(num_classes)
        else:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)

        self.class_weights = self.class_weights / self.class_weights.sum()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

        inputs_softmax = F.softmax(inputs, dim=1)  # (B, C, H, W)


        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            inputs_softmax = inputs_softmax * mask.unsqueeze(1).float()
            targets_onehot = (
                F.one_hot(targets * mask.long(), num_classes=self.num_classes)
                .permute(0, 3, 1, 2)
                .float()
            )
            targets_onehot = targets_onehot * mask.unsqueeze(1).float()
        else:
            targets_onehot = (
                F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
            )


        class_weights = self.class_weights.to(inputs.device)


        weighted_tversky_loss = 0.0
        for c in range(self.num_classes):
            pred_c = inputs_softmax[:, c, :, :]  # (B, H, W)
            target_c = targets_onehot[:, c, :, :]  # (B, H, W)

            # TP, FP, FN
            tp = (pred_c * target_c).sum(dim=(1, 2))  # True Positive
            fp = (pred_c * (1 - target_c)).sum(dim=(1, 2))  # False Positive
            fn = ((1 - pred_c) * target_c).sum(dim=(1, 2))  # False Negative

            # Tversky Index
            tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
            tversky_loss = 1.0 - tversky


            weighted_tversky_loss += class_weights[c] * tversky_loss.mean()

        return weighted_tversky_loss
