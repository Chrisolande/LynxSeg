"""Asymmetric Unified Focal Loss (arXiv:2102.04525 Eq. 20-22)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricUnifiedFocalLoss(nn.Module):
    """Zero-onehot, sync-free Asymmetric Unified Focal Loss (arXiv:2102.04525 Eq. 20-22)."""

    def __init__(
        self,
        weight: float = 0.5,
        delta: float = 0.6,
        gamma: float = 0.5,
        smooth: float = 1e-5,
        present_only: bool = True,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.weight = float(weight)
        self.delta = float(delta)
        self.gamma = float(gamma)
        self.smooth = float(smooth)
        self.present_only = bool(present_only)
        self.ignore_index = int(ignore_index)

    def forward_with_components(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if target.ndim == logits.ndim and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != logits.ndim - 1:
            raise ValueError(
                f"Expected target with {logits.ndim - 1} dims matching logits {tuple(logits.shape)}, "
                f"got target shape {tuple(target.shape)}."
            )

        batch_size, num_classes = int(logits.shape[0]), int(logits.shape[1])
        logits_f32 = logits.float()
        log_probs = F.log_softmax(logits_f32, dim=1)
        probs = log_probs.exp()

        log_probs_flat = log_probs.reshape(batch_size, num_classes, -1)
        probs_flat = probs.reshape(batch_size, num_classes, -1)
        tgt_flat = target.long().reshape(batch_size, -1)

        valid_mask = (tgt_flat != self.ignore_index) & (tgt_flat >= 0) & (tgt_flat < num_classes)
        safe_tgt = torch.where(valid_mask, tgt_flat, torch.zeros_like(tgt_flat))
        valid_f = valid_mask.to(dtype=probs_flat.dtype)
        valid_count = valid_f.sum().clamp_min(1.0)

        log_pt = log_probs_flat.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)
        pt = probs_flat.gather(1, safe_tgt.unsqueeze(1)).squeeze(1).clamp(1e-7, 1.0 - 1e-7)
        is_bg = safe_tgt == 0
        bg_mod = (1.0 - self.delta) * torch.pow((1.0 - pt).clamp_min(1e-7), self.gamma)
        fg_mod = torch.full_like(pt, self.delta)
        mod_weight = torch.where(is_bg, bg_mod, fg_mod)
        focal_ce = (-(mod_weight * log_pt) * valid_f).sum() / valid_count

        if num_classes <= 1:
            tversky_loss = logits_f32.sum() * 0.0
        else:
            p_at_tgt = probs_flat.gather(1, safe_tgt.unsqueeze(1)).squeeze(1) * valid_f
            safe_tgt_1d = safe_tgt.reshape(-1)
            tp = probs_flat.new_zeros((num_classes,))
            tp.scatter_add_(0, safe_tgt_1d, p_at_tgt.reshape(-1))

            tgt_sum = probs_flat.new_zeros((num_classes,))
            tgt_sum.scatter_add_(0, safe_tgt_1d, valid_f.reshape(-1))

            with torch.amp.autocast(device_type=probs_flat.device.type, enabled=False):
                pred_sum = (probs_flat.float() * valid_f.float().unsqueeze(1)).sum(dim=(0, 2), dtype=torch.float32)

            fg_tp = tp[1:]
            fg_fp = (pred_sum[1:] - fg_tp).clamp_min(0.0)
            fg_fn = (tgt_sum[1:] - fg_tp).clamp_min(0.0)
            mti = (fg_tp + self.smooth) / (
                fg_tp + self.delta * fg_fp + (1.0 - self.delta) * fg_fn + self.smooth
            )
            per_class = torch.pow((1.0 - mti).clamp(1e-7, 1.0), 1.0 - self.gamma)

            if self.present_only:
                present = (tgt_sum[1:] > 0.0).to(dtype=per_class.dtype)
                tversky_loss = (per_class * present).sum() / present.sum().clamp_min(1.0)
            else:
                tversky_loss = per_class.mean()

        total = self.weight * focal_ce + (1.0 - self.weight) * tversky_loss
        return total, focal_ce, tversky_loss

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total, _, _ = self.forward_with_components(logits, target)
        return total


__all__ = ["AsymmetricUnifiedFocalLoss"]
