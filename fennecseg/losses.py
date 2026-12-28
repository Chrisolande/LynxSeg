"""Loss functions for FennecSeg 3D CT segmentation (zero-onehot, sync-free, torch.compile-friendly)."""

from __future__ import annotations

from collections.abc import Sequence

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


DEFAULT_DS_WEIGHTS: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)

DEFAULT_TUBULAR_CLASSES_BY_TASK: dict[str, tuple[int, ...]] = {
    "abdomen14": (10, 12, 13, 14),  # esophagus, aorta, IVC, portal & splenic vein
    "thorax7": (6,),                # trachea
    "spine26": (),                  # vertebrae are non-tubular
}


class AsymmetricUnifiedFocalLoss(nn.Module):
    """Zero-onehot, sync-free Asymmetric Unified Focal Loss (arXiv:2102.04525 Eq. 20-22).

    Combines:
    - Modified Asymmetric Focal cross-entropy: suppresses easy background voxels
      with ``(1 - delta) * (1 - p_t)^gamma`` while leaving foreground classes
      un-suppressed with weight ``delta``.
    - Modified Asymmetric Focal Tversky loss over present foreground classes:
      weights FP by ``delta`` and FN by ``(1 - delta)``, with ``(1 - mTI)^(1 - gamma)``
      enhancement on rare/present structures.
    """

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

        # 1. Modified Asymmetric Focal Loss (L_maF) across all valid voxels.
        log_pt = log_probs_flat.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)
        pt = probs_flat.gather(1, safe_tgt.unsqueeze(1)).squeeze(1).clamp(1e-7, 1.0 - 1e-7)
        is_bg = safe_tgt == 0
        bg_mod = (1.0 - self.delta) * torch.pow((1.0 - pt).clamp_min(1e-7), self.gamma)
        fg_mod = torch.full_like(pt, self.delta)
        mod_weight = torch.where(is_bg, bg_mod, fg_mod)
        focal_ce = (-(mod_weight * log_pt) * valid_f).sum() / valid_count

        # 2. Modified Asymmetric Focal Tversky Loss (L_maFT) over foreground classes.
        if num_classes <= 1:
            tversky_loss = logits_f32.sum() * 0.0
        else:
            p_at_tgt = probs_flat.gather(1, safe_tgt.unsqueeze(1)).squeeze(1) * valid_f
            safe_tgt_1d = safe_tgt.reshape(-1)
            tp = probs_flat.new_zeros((num_classes,))
            tp.scatter_add_(0, safe_tgt_1d, p_at_tgt.reshape(-1))

            tgt_sum = probs_flat.new_zeros((num_classes,))
            tgt_sum.scatter_add_(0, safe_tgt_1d, valid_f.reshape(-1))

            pred_sum = torch.bmm(probs_flat, valid_f.unsqueeze(-1)).sum(dim=0).squeeze(-1)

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


def soft_erode3d(img: torch.Tensor) -> torch.Tensor:
    """Separable 3D morphological soft erosion via negated 1D max-pooling (arXiv:2003.07311 App. G.3)."""
    p1 = -F.max_pool3d(-img, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0))
    p2 = -F.max_pool3d(-img, kernel_size=(1, 3, 1), stride=1, padding=(0, 1, 0))
    p3 = -F.max_pool3d(-img, kernel_size=(1, 1, 3), stride=1, padding=(0, 0, 1))
    return torch.minimum(torch.minimum(p1, p2), p3)


def soft_dilate3d(img: torch.Tensor) -> torch.Tensor:
    """3D morphological soft dilation via 3x3x3 max-pooling (arXiv:2003.07311 App. G.3)."""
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
    """Channel-wise 3D soft-clDice loss applied strictly to tubular classes (arXiv:2003.07311)."""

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
        # Run 3D morphological pooling in native probs dtype (FP16 under AMP) to keep VRAM compact.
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


class CWDLoss3D(nn.Module):
    """3D Channel-wise Knowledge Distillation loss (arXiv:2011.13256 Eq. 3-4).

    Normalizes each channel spatially across ``D * H * W`` with temperature ``tau``
    and minimizes asymmetric ``KL(teacher || student)`` with zero inference overhead.
    """

    def __init__(self, temperature: float = 4.0) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"CWDLoss3D expects matching shapes, got student {tuple(student_logits.shape)} "
                f"vs teacher {tuple(teacher_logits.shape)}."
            )
        batch_size, num_classes = int(student_logits.shape[0]), int(student_logits.shape[1])
        tau = self.temperature
        s_flat = student_logits.float().reshape(batch_size, num_classes, -1) / tau
        t_flat = teacher_logits.detach().float().reshape(batch_size, num_classes, -1) / tau

        t_probs = F.softmax(t_flat, dim=-1)
        t_log_probs = F.log_softmax(t_flat, dim=-1)
        s_log_probs = F.log_softmax(s_flat, dim=-1)

        kl_per_bc = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1)
        return (tau * tau) * kl_per_bc.mean()


class LynxSegCompositeLoss(nn.Module):
    """Full LynxSeg multi-scale loss: Unified Focal + Deep Supervision + Presence BCE + tubular clDice."""

    def __init__(
        self,
        uf_weight: float = 0.5,
        uf_delta: float = 0.6,
        uf_gamma: float = 0.5,
        cldice_weight: float = 0.15,
        tubular_classes: Sequence[int] = (),
        cldice_iters: int = 3,
        presence_weight: float = 0.20,
        ds_weights: Sequence[float] = DEFAULT_DS_WEIGHTS,
        cwd_weight: float = 0.0,
        cwd_temperature: float = 4.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        raw_w = [float(w) for w in ds_weights]
        w_sum = sum(raw_w) if sum(raw_w) > 0.0 else 1.0
        self.ds_weights = tuple(w / w_sum for w in raw_w)
        self.cldice_weight = float(cldice_weight)
        self.presence_weight = float(presence_weight)
        self.cwd_weight = float(cwd_weight)

        self.seg_loss = AsymmetricUnifiedFocalLoss(
            weight=uf_weight,
            delta=uf_delta,
            gamma=uf_gamma,
            present_only=True,
            ignore_index=ignore_index,
        )
        self.cldice_loss = SoftClDice3DLoss(
            tubular_classes=tubular_classes,
            num_iters=cldice_iters,
        )
        self.cwd_loss = CWDLoss3D(temperature=cwd_temperature)

    def downsample_target(self, target: torch.Tensor, spatial_size: tuple[int, int, int]) -> torch.Tensor:
        if tuple(target.shape[1:]) == spatial_size:
            return target
        return (
            F.interpolate(target.unsqueeze(1).float(), size=spatial_size, mode="nearest")
            .squeeze(1)
            .long()
        )

    def compute_presence_targets(self, target: torch.Tensor, num_fg_classes: int) -> torch.Tensor:
        """Compute binary ``(B, num_fg_classes)`` ground-truth presence indicator per patch."""
        batch_size = int(target.shape[0])
        flat = target.long().reshape(batch_size, -1)
        pres = target.new_zeros((batch_size, num_fg_classes), dtype=torch.float32)
        for cls_id in range(1, num_fg_classes + 1):
            pres[:, cls_id - 1] = (flat == cls_id).any(dim=1).to(dtype=torch.float32)
        return pres

    def forward_with_components(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        deep_supervision: Sequence[torch.Tensor] = (),
        presence_logits: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(total_loss, focal_ce_fullres, tversky_fullres)`` for unified logging."""
        if target.ndim == logits.ndim and target.shape[1] == 1:
            target = target[:, 0]
        target_long = target.long()

        seg_full, focal_ce, tversky = self.seg_loss.forward_with_components(logits, target_long)
        if deep_supervision:
            total_seg = self.ds_weights[0] * seg_full
            active_w = self.ds_weights[0]
            for idx, ds_logits in enumerate(deep_supervision, start=1):
                if idx >= len(self.ds_weights):
                    break
                w = self.ds_weights[idx]
                ds_target = self.downsample_target(target_long, tuple(int(s) for s in ds_logits.shape[2:]))
                total_seg = total_seg + w * self.seg_loss(ds_logits, ds_target)
                active_w += w
            total_seg = total_seg / max(active_w, 1e-6)
        else:
            total_seg = seg_full

        total = total_seg
        if self.cldice_weight > 0.0 and self.cldice_loss.tubular_classes:
            # Compute 3D soft-clDice at 3 mm (1/2 scale, SegLite-CT App. E3) for 8x lower VRAM & latency.
            if deep_supervision:
                cl_logits = deep_supervision[0]
                cl_target = self.downsample_target(target_long, tuple(int(s) for s in cl_logits.shape[2:]))
            else:
                cl_logits = logits
                cl_target = target_long
            total = total + self.cldice_weight * self.cldice_loss(cl_logits, cl_target)

        if self.presence_weight > 0.0 and presence_logits is not None:
            num_fg = int(presence_logits.shape[1])
            pres_targets = self.compute_presence_targets(target_long, num_fg)
            pres_loss = F.binary_cross_entropy_with_logits(presence_logits.float(), pres_targets)
            total = total + self.presence_weight * pres_loss

        if self.cwd_weight > 0.0 and teacher_logits is not None:
            total = total + self.cwd_weight * self.cwd_loss(logits, teacher_logits)

        return total, focal_ce, tversky

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        deep_supervision: Sequence[torch.Tensor] = (),
        presence_logits: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total, _, _ = self.forward_with_components(
            logits,
            target,
            deep_supervision=deep_supervision,
            presence_logits=presence_logits,
            teacher_logits=teacher_logits,
        )
        return total
