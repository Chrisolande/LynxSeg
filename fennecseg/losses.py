"""Loss functions for FennecSeg 3D CT segmentation.

Implements the combined Present-Class Batch Soft Dice + Cross-Entropy loss
described in the FennecSeg paper. Excluding foreground classes absent from the
current mini-batch prevents empty-prediction collapse on high-class-count tasks
such as ``spine26`` and improves overall convergence on ``abdomen14``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PresentClassSoftDiceLoss(nn.Module):
    """Batch-level soft Dice loss averaged over present foreground classes.

    Args:
        smooth: Smoothing epsilon added to numerator and denominator.
        include_background: If ``True``, include class 0 in the Dice average.
            Defaults to ``False`` (foreground classes ``1..C-1`` only).
        present_only: If ``True`` (default), average Dice only over classes
            that have at least one target voxel in the batch. Setting
            ``present_only=False`` reproduces the all-class Dice ablation
            (e.g., ``abdomen14`` 0.2.0).
        ignore_index: Optional target label index to exclude from loss.
    """

    def __init__(
        self,
        smooth: float = 1e-5,
        include_background: bool = False,
        present_only: bool = True,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background
        self.present_only = present_only
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute soft Dice loss for a batch of 3D logits and integer targets.

        Args:
            logits: Unnormalized class logits of shape ``(B, C, D, H, W)``.
            target: Integer ground-truth labels of shape ``(B, D, H, W)`` or
                ``(B, 1, D, H, W)``.

        Returns:
            Scalar loss tensor on ``logits.device`` in float32.
        """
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

        # Compute in float32 for numerical stability under FP16 AMP.
        probs = F.softmax(logits.float(), dim=1)
        target_long = target.long()

        valid_mask: torch.Tensor | None = None
        if self.ignore_index >= 0:
            valid_mask = target_long != self.ignore_index
            safe_target = torch.where(valid_mask, target_long, torch.zeros_like(target_long))
        else:
            safe_target = target_long

        # Accumulate per-class soft Dice across the entire batch (B, D, H, W).
        dice_scores = []
        present_flags = []

        for class_idx in range(start_class, num_classes):
            prob_c = probs[:, class_idx]
            target_c = (safe_target == class_idx).to(dtype=probs.dtype)

            if valid_mask is not None:
                valid_f = valid_mask.to(dtype=probs.dtype)
                prob_c = prob_c * valid_f
                target_c = target_c * valid_f

            tp_c = (prob_c * target_c).sum()
            fp_plus_tp_c = prob_c.sum()
            fn_plus_tp_c = target_c.sum()

            dice_c = (2.0 * tp_c + self.smooth) / (fp_plus_tp_c + fn_plus_tp_c + self.smooth)
            dice_scores.append(dice_c)
            present_flags.append(fn_plus_tp_c > 0)

        dice_vec = torch.stack(dice_scores)
        present_mask = torch.stack(present_flags)

        if self.present_only:
            if not bool(present_mask.any().item()):
                # Return a zero tensor connected to the graph so backward() is safe.
                return (probs.sum() * 0.0).to(dtype=torch.float32)
            mean_dice = dice_vec[present_mask].mean()
        else:
            mean_dice = dice_vec.mean()

        return 1.0 - mean_dice


class DiceCELoss(nn.Module):
    """Combined Cross-Entropy and Present-Class Batch Soft Dice loss.

    ``L = ce_weight * CrossEntropyLoss(logits, target)
          + dice_weight * PresentClassSoftDiceLoss(logits, target)``

    Args:
        ce_weight: Weight applied to the cross-entropy term.
        dice_weight: Weight applied to the soft Dice term.
        smooth: Smoothing epsilon for soft Dice.
        include_background: Whether to include background class 0 in soft Dice.
        present_only: If ``True``, exclude classes absent from the batch target.
        ignore_index: Optional label index ignored by both loss terms.
    """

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

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute combined CE + soft Dice loss."""
        if target.ndim == logits.ndim and target.shape[1] == 1:
            target = target[:, 0]
        target_long = target.long()
        ce_val = self.ce_loss(logits.float(), target_long)
        dice_val = self.dice_loss(logits, target_long)
        return self.ce_weight * ce_val + self.dice_weight * dice_val

    def forward_with_components(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute combined loss and return ``(total_loss, ce_loss, dice_loss)``."""
        if target.ndim == logits.ndim and target.shape[1] == 1:
            target = target[:, 0]
        target_long = target.long()
        ce_val = self.ce_loss(logits.float(), target_long)
        dice_val = self.dice_loss(logits, target_long)
        total = self.ce_weight * ce_val + self.dice_weight * dice_val
        return total, ce_val, dice_val
