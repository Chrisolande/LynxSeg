"""Multi-scale composite training loss for LynxSeg3D."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from fennecseg.losses.cldice import SoftClDice3DLoss
from fennecseg.losses.distill import CWDLoss3D
from fennecseg.losses.focal import AsymmetricUnifiedFocalLoss

DEFAULT_DS_WEIGHTS: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)

DEFAULT_TUBULAR_CLASSES_BY_TASK: dict[str, tuple[int, ...]] = {
    "abdomen14": (10, 12, 13, 14),  # esophagus, aorta, IVC, portal & splenic vein
    "thorax7": (6,),                # trachea
    "spine26": (),                  # vertebrae are non-tubular
}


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


__all__ = [
    "DEFAULT_DS_WEIGHTS",
    "DEFAULT_TUBULAR_CLASSES_BY_TASK",
    "LynxSegCompositeLoss",
]
