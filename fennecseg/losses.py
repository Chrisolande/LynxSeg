"""Loss functions for FennecSeg 3D CT segmentation (zero-onehot, sync-free, torch.compile-friendly)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PresentClassSoftDiceLoss(nn.Module):
    """Batch-level soft Dice loss averaged over present foreground classes.

    Computes per-class intersections via index gather + scatter_add without
    materializing a full ``(B, C, D, H, W)`` one-hot tensor, supports arbitrary
    ``ignore_index`` values (including negative values such as ``-100``), and
    performs zero GPU-to-CPU synchronizations.
    """

    def __init__(
        self,
        smooth: float = 1e-5,
        include_background: bool = False,
        present_only: bool = True,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.smooth = float(smooth)
        self.include_background = bool(include_background)
        self.present_only = bool(present_only)
        self.ignore_index = int(ignore_index)

    def forward_from_probs(self, probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute batch soft Dice loss from float32 softmax probabilities ``(B, C, ...)``."""
        if target.ndim == probs.ndim and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != probs.ndim - 1:
            raise ValueError(
                f"Expected target with {probs.ndim - 1} dims matching probs {tuple(probs.shape)}, "
                f"got target shape {tuple(target.shape)}."
            )

        batch_size, num_classes = int(probs.shape[0]), int(probs.shape[1])
        start_class = 0 if self.include_background else 1
        if start_class >= num_classes:
            return probs.sum() * 0.0

        probs_flat = probs.float().reshape(batch_size, num_classes, -1)
        tgt_flat = target.long().reshape(batch_size, -1)

        valid_mask = (tgt_flat != self.ignore_index) & (tgt_flat >= 0) & (tgt_flat < num_classes)
        safe_tgt = torch.where(valid_mask, tgt_flat, torch.zeros_like(tgt_flat))
        valid_f = valid_mask.to(dtype=probs_flat.dtype)

        p_at_tgt = probs_flat.gather(1, safe_tgt.unsqueeze(1)).squeeze(1) * valid_f
        safe_tgt_1d = safe_tgt.reshape(-1)
        inter = probs_flat.new_zeros((num_classes,))
        inter.scatter_add_(0, safe_tgt_1d, p_at_tgt.reshape(-1))

        tgt_sum = probs_flat.new_zeros((num_classes,))
        tgt_sum.scatter_add_(0, safe_tgt_1d, valid_f.reshape(-1))

        # Single batched GEMV: (B, C, N) @ (B, N, 1) -> (B, C, 1) with zero (B, C, N) temp copy.
        pred_sum = torch.bmm(probs_flat, valid_f.unsqueeze(-1)).sum(dim=0).squeeze(-1)

        fg_inter = inter[start_class:]
        fg_pred = pred_sum[start_class:]
        fg_tgt = tgt_sum[start_class:]
        per_class = 1.0 - (2.0 * fg_inter + self.smooth) / (fg_pred + fg_tgt + self.smooth)

        if not self.present_only:
            return per_class.mean()

        present = (fg_tgt > 0.0).to(dtype=per_class.dtype)
        present_count = present.sum()
        return (per_class * present).sum() / present_count.clamp_min(1.0)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=1)
        return self.forward_from_probs(probs, target)


class DiceCELoss(nn.Module):
    """Combined Cross-Entropy and Present-Class Batch Soft Dice loss sharing one log_softmax."""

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
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = int(ignore_index)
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
        log_probs = F.log_softmax(logits.float(), dim=1)
        ce_val = F.nll_loss(log_probs, target_long, ignore_index=self.ignore_index)
        dice_val = self.dice_loss.forward_from_probs(log_probs.exp(), target_long)
        return self.ce_weight * ce_val + self.dice_weight * dice_val, ce_val, dice_val

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total, _, _ = self.forward_with_components(logits, target)
        return total
