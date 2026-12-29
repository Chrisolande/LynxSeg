"""3D Channel-wise Knowledge Distillation loss (arXiv:2011.13256 Eq. 3-4)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CWDLoss3D(nn.Module):
    """3D Channel-wise Knowledge Distillation loss (arXiv:2011.13256 Eq. 3-4)."""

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


__all__ = ["CWDLoss3D"]
