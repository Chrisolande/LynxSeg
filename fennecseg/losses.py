"""Loss functions for FennecSeg 3D CT segmentation backed by MONAI DiceLoss."""

from __future__ import annotations

import torch
import torch.nn as nn
from monai.losses import DiceLoss


class PresentClassSoftDiceLoss(nn.Module):
    """Batch-level soft Dice loss averaged over present foreground classes."""

    def __init__(
        self,
        smooth: float = 1e-5,
        include_background: bool = False,
        present_only: bool = True,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.include_background = include_background
        self.present_only = present_only
        self.ignore_index = ignore_index
        self.dice = DiceLoss(
            include_background=include_background,
            to_onehot_y=True,
            softmax=True,
            batch=True,
            smooth_nr=smooth,
            smooth_dr=smooth,
            reduction="none",
            ignore_index=ignore_index if ignore_index >= 0 else None,
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == logits.ndim and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != logits.ndim - 1:
            raise ValueError(
                f"Expected target with {logits.ndim - 1} dims matching logits {tuple(logits.shape)}, "
                f"got target shape {tuple(target.shape)}."
            )

        num_classes = logits.shape[1]
        start_class = 0 if self.include_background else 1
        if start_class >= num_classes:
            return logits.new_zeros((), dtype=torch.float32)

        target_long = target.long()
        per_class = self.dice(logits.float(), target_long.unsqueeze(1)).reshape(-1)
        if not self.present_only:
            return per_class.mean()

        flat = target_long[target_long != self.ignore_index] if self.ignore_index >= 0 else target_long.reshape(-1)
        valid = flat[(flat >= start_class) & (flat < num_classes)]
        if valid.numel() == 0:
            return (logits.float().sum() * 0.0)
        present_mask = torch.bincount(valid, minlength=num_classes)[start_class:num_classes] > 0
        return per_class[present_mask].mean()


class DiceCELoss(nn.Module):
    """Combined Cross-Entropy and Present-Class Batch Soft Dice loss."""

    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1e-5,
        include_background: bool = False,
        present_only: bool = True,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_loss = PresentClassSoftDiceLoss(
            smooth=smooth,
            include_background=include_background,
            present_only=present_only,
            ignore_index=ignore_index,
        )

    def forward_with_components(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if target.ndim == logits.ndim and target.shape[1] == 1:
            target = target[:, 0]
        target_long = target.long()
        ce_val = self.ce_loss(logits.float(), target_long)
        dice_val = self.dice_loss(logits, target_long)
        return self.ce_weight * ce_val + self.dice_weight * dice_val, ce_val, dice_val

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total, _, _ = self.forward_with_components(logits, target)
        return total
