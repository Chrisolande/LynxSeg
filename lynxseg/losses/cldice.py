"""Differentiable 3D morphological soft-clDice loss (arXiv:2003.07311)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_erode3d(img: torch.Tensor) -> torch.Tensor:
    """Separable 3D morphological soft erosion via negated 1D max-pooling."""
    p1 = -F.max_pool3d(-img, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0))
    p2 = -F.max_pool3d(-img, kernel_size=(1, 3, 1), stride=1, padding=(0, 1, 0))
    p3 = -F.max_pool3d(-img, kernel_size=(1, 1, 3), stride=1, padding=(0, 0, 1))
    return torch.minimum(torch.minimum(p1, p2), p3)


def soft_dilate3d(img: torch.Tensor) -> torch.Tensor:
    """3D morphological soft dilation via 3x3x3 max-pooling."""
    return F.max_pool3d(img, kernel_size=(3, 3, 3), stride=1, padding=(1, 1, 1))


def soft_skeleton3d(img: torch.Tensor, num_iters: int = 5) -> torch.Tensor:
    """Differentiable 3D soft skeletonization (arXiv:2003.07311 Alg. 1, App. G.3)."""
    opened = soft_dilate3d(soft_erode3d(img))
    skel = F.relu(img - opened)
    cur = img
    for _ in range(int(num_iters)):
        cur = soft_erode3d(cur)
        opened = soft_dilate3d(soft_erode3d(cur))
        delta = F.relu(cur - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftClDice3DLoss(nn.Module):
    """Channel-wise 3D soft-clDice loss applied strictly to tubular classes."""

    def __init__(
        self,
        tubular_classes: Sequence[int] = (),
        num_iters: int = 5,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.tubular_classes = tuple(int(c) for c in tubular_classes if int(c) > 0)
        self.num_iters = int(num_iters)
        self.smooth = float(smooth)

    def forward_from_probs(self, probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.tubular_classes:
            return probs.sum() * 0.0
        if target.ndim == probs.ndim and target.shape[1] == 1:
            target = target[:, 0]

        num_classes = int(probs.shape[1])
        valid_classes = [c for c in self.tubular_classes if c < num_classes]
        if not valid_classes:
            return probs.sum() * 0.0

        cls_idx = torch.tensor(valid_classes, device=probs.device, dtype=torch.long)
        work_dtype = probs.dtype if probs.dtype in (torch.float16, torch.bfloat16) else torch.float32
        pred_tub = probs.index_select(1, cls_idx).to(dtype=work_dtype)
        gt_tub = torch.stack([(target == c).to(dtype=work_dtype) for c in valid_classes], dim=1)

        present = (gt_tub.sum(dim=(0, 2, 3, 4), dtype=torch.float32) > 0.0).to(dtype=torch.float32)
        skel_pred = soft_skeleton3d(pred_tub, num_iters=self.num_iters)
        with torch.no_grad():
            skel_gt = soft_skeleton3d(gt_tub, num_iters=self.num_iters)

        tprec = ((skel_pred * gt_tub).sum(dim=(0, 2, 3, 4), dtype=torch.float32) + self.smooth) / (
            skel_pred.sum(dim=(0, 2, 3, 4), dtype=torch.float32) + self.smooth
        )
        tsens = ((skel_gt * pred_tub).sum(dim=(0, 2, 3, 4), dtype=torch.float32) + self.smooth) / (
            skel_gt.sum(dim=(0, 2, 3, 4), dtype=torch.float32) + self.smooth
        )
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)
        per_class_loss = 1.0 - cl_dice
        return (per_class_loss * present).sum() / present.sum().clamp_min(1.0)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=1).to(dtype=logits.dtype)
        return self.forward_from_probs(probs, target)


__all__ = ["SoftClDice3DLoss", "soft_dilate3d", "soft_erode3d", "soft_skeleton3d"]
