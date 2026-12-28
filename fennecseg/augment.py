"""Fast batched GPU-resident 3D CT affine and intensity augmentations in pure PyTorch (no flipping)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AugmentConfig:
    """Configuration for GPU-resident 3D CT augmentations."""

    spatial_prob: float = 0.3
    rotation_deg: tuple[float, float] = (-15.0, 15.0)
    scale_range: tuple[float, float] = (0.8, 1.2)
    mult_scale_prob: float = 0.15
    mult_scale_range: tuple[float, float] = (0.75, 1.25)
    shift_prob: float = 0.15
    shift_range: tuple[float, float] = (-0.1, 0.1)
    noise_prob: float = 0.15
    noise_variance_range: tuple[float, float] = (0.0, 0.1)
    fov_trunc_prob: float = 0.0
    fov_trunc_range: tuple[float, float] = (0.4, 1.0)
    fov_air_value: float = -3.0
    thick_slice_prob: float = 0.0
    thick_slice_factor_range: tuple[float, float] = (1.5, 3.0)
    ignore_index: int = -100


def build_affine_theta_batch(
    batch_size: int,
    rotation_deg: tuple[float, float],
    scale_range: tuple[float, float],
    device: torch.device,
) -> torch.Tensor:
    """Sample ``(N, 3, 4)`` proper 3D rotation + isotropic scaling affine matrices (no mirroring)."""
    rot_lo = math.radians(rotation_deg[0])
    rot_hi = math.radians(rotation_deg[1])
    angles = torch.empty((batch_size, 3), device=device, dtype=torch.float32).uniform_(rot_lo, rot_hi)
    az, ay, ax = angles[:, 0], angles[:, 1], angles[:, 2]

    cz, sz = torch.cos(az), torch.sin(az)
    cy, sy = torch.cos(ay), torch.sin(ay)
    cx, sx = torch.cos(ax), torch.sin(ax)

    # Combined intrinsic Euler rotation R = Rz @ Ry @ Rx (det = +1, zero reflection).
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    rot = torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )

    scales = torch.empty((batch_size, 1, 1), device=device, dtype=torch.float32).uniform_(
        float(scale_range[0]), float(scale_range[1])
    )
    theta = torch.zeros((batch_size, 3, 4), device=device, dtype=torch.float32)
    theta[:, :3, :3] = rot / scales
    return theta


class GPUAugmentation3D(nn.Module):
    """Batched GPU-resident 3D CT augmentation pipeline without spatial flipping."""

    def __init__(self, config: AugmentConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else AugmentConfig()
        scale_low, scale_high = self.config.scale_range
        if scale_low <= 0.0 or scale_high <= 0.0:
            raise ValueError(f"scale_range must be strictly positive, got {self.config.scale_range}.")

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Augment a batch of 3D CT patches ``(B, C, D, H, W)`` and optional targets."""
        if images.ndim != 5:
            raise ValueError(f"Expected images with shape (B, C, D, H, W), got {tuple(images.shape)}.")

        cfg = self.config
        device = images.device
        orig_img_dtype = images.dtype
        batch_size = int(images.shape[0])

        squeeze_target = False
        tgt_5d: torch.Tensor | None = None
        orig_tgt_dtype: torch.dtype | None = None
        if targets is not None:
            orig_tgt_dtype = targets.dtype
            if targets.ndim == 4:
                tgt_5d = targets.unsqueeze(1)
                squeeze_target = True
            elif targets.ndim == 5:
                tgt_5d = targets
            else:
                raise ValueError(
                    f"Expected targets (B, D, H, W) or (B, 1, D, H, W), got {tuple(targets.shape)}."
                )

        out_img = images.to(dtype=torch.float32).clone()
        out_tgt = tgt_5d.clone() if tgt_5d is not None else None

        # 1. Batched 3D rotation + isotropic scaling, computed only on triggered batch items.
        # Sample tiny per-item Bernoulli draws on CPU to avoid GPU->CPU sync stalls.
        if cfg.spatial_prob > 0.0:
            spatial_mask_cpu = torch.rand(batch_size) < cfg.spatial_prob
            if bool(spatial_mask_cpu.any()):
                active_idx = spatial_mask_cpu.nonzero(as_tuple=False).squeeze(-1).to(device=device)
                sub_img = out_img.index_select(0, active_idx)
                theta = build_affine_theta_batch(
                    int(active_idx.numel()), cfg.rotation_deg, cfg.scale_range, device=device
                )
                grid = F.affine_grid(theta, list(sub_img.shape), align_corners=False)
                warped_img = F.grid_sample(
                    sub_img, grid, mode="bilinear", padding_mode="border", align_corners=False
                )
                out_img.index_copy_(0, active_idx, warped_img)
                if out_tgt is not None:
                    sub_tgt = out_tgt.index_select(0, active_idx).to(dtype=torch.float32)
                    warped_tgt = F.grid_sample(
                        sub_tgt, grid, mode="nearest", padding_mode="border", align_corners=False
                    )
                    out_tgt.index_copy_(0, active_idx, warped_tgt.to(dtype=orig_tgt_dtype))

        # 2. Vectorized multiplicative intensity scaling.
        if cfg.mult_scale_prob > 0.0:
            mult_mask_cpu = torch.rand(batch_size) < cfg.mult_scale_prob
            if bool(mult_mask_cpu.any()):
                factors = torch.empty(batch_size, dtype=torch.float32).uniform_(
                    float(cfg.mult_scale_range[0]), float(cfg.mult_scale_range[1])
                )
                factors = torch.where(mult_mask_cpu, factors, torch.ones_like(factors))
                out_img.mul_(factors.to(device=device).view(batch_size, 1, 1, 1, 1))

        # 3. Vectorized additive intensity shift.
        if cfg.shift_prob > 0.0:
            shift_mask_cpu = torch.rand(batch_size) < cfg.shift_prob
            if bool(shift_mask_cpu.any()):
                offsets = torch.empty(batch_size, dtype=torch.float32).uniform_(
                    float(cfg.shift_range[0]), float(cfg.shift_range[1])
                )
                offsets = torch.where(shift_mask_cpu, offsets, torch.zeros_like(offsets))
                out_img.add_(offsets.to(device=device).view(batch_size, 1, 1, 1, 1))

        # 4. Vectorized Gaussian noise (only allocates noise tensor when triggered).
        if cfg.noise_prob > 0.0 and cfg.noise_variance_range[1] > 0.0:
            noise_mask_cpu = torch.rand(batch_size) < cfg.noise_prob
            if bool(noise_mask_cpu.any()):
                var_lo = max(0.0, float(cfg.noise_variance_range[0]))
                var_hi = max(var_lo, float(cfg.noise_variance_range[1]))
                stds = torch.empty(batch_size, dtype=torch.float32).uniform_(var_lo, var_hi).sqrt()
                stds = torch.where(noise_mask_cpu, stds, torch.zeros_like(stds))
                out_img.add_(torch.randn_like(out_img) * stds.to(device=device).view(batch_size, 1, 1, 1, 1))

        # 5. SynthSeg-style Z-axis thick-slice simulation (clinical slice-thickness robustness).
        if cfg.thick_slice_prob > 0.0:
            ts_mask_cpu = torch.rand(batch_size) < cfg.thick_slice_prob
            if bool(ts_mask_cpu.any()):
                d_len, h_len, w_len = int(out_img.shape[2]), int(out_img.shape[3]), int(out_img.shape[4])
                lo_f, hi_f = float(cfg.thick_slice_factor_range[0]), float(cfg.thick_slice_factor_range[1])
                for b_idx in ts_mask_cpu.nonzero(as_tuple=False).squeeze(-1).tolist():
                    factor = float(torch.empty(1).uniform_(lo_f, hi_f).item())
                    d_coarse = max(4, int(round(d_len / max(factor, 1.0))))
                    if d_coarse < d_len:
                        sub = out_img[b_idx : b_idx + 1]
                        down = F.interpolate(sub, size=(d_coarse, h_len, w_len), mode="trilinear", align_corners=False)
                        up = F.interpolate(down, size=(d_len, h_len, w_len), mode="trilinear", align_corners=False)
                        out_img[b_idx : b_idx + 1] = up

        # 6. SegLite-CT-style random FOV truncation (trains Organ-Presence Head on partial scans).
        if cfg.fov_trunc_prob > 0.0:
            fov_mask_cpu = torch.rand(batch_size) < cfg.fov_trunc_prob
            if bool(fov_mask_cpu.any()):
                d_len, h_len, w_len = int(out_img.shape[2]), int(out_img.shape[3]), int(out_img.shape[4])
                lo_r, hi_r = float(cfg.fov_trunc_range[0]), float(cfg.fov_trunc_range[1])
                for b_idx in fov_mask_cpu.nonzero(as_tuple=False).squeeze(-1).tolist():
                    ratios = torch.empty(3).uniform_(lo_r, hi_r).tolist()
                    spans = [max(4, min(ax_len, int(round(ax_len * r)))) for ax_len, r in zip((d_len, h_len, w_len), ratios)]
                    starts = [
                        int(torch.randint(0, ax_len - span + 1, (1,)).item()) if ax_len > span else 0
                        for ax_len, span in zip((d_len, h_len, w_len), spans)
                    ]
                    keep = torch.zeros((d_len, h_len, w_len), device=device, dtype=torch.bool)
                    keep[
                        starts[0] : starts[0] + spans[0],
                        starts[1] : starts[1] + spans[1],
                        starts[2] : starts[2] + spans[2],
                    ] = True
                    air_fill = float(out_img[b_idx].min().item()) if cfg.fov_air_value is None else float(cfg.fov_air_value)
                    out_img[b_idx, :, ~keep] = air_fill
                    if out_tgt is not None:
                        out_tgt[b_idx, :, ~keep] = 0

        out_img = out_img.to(dtype=orig_img_dtype)
        if out_tgt is None:
            return out_img, None
        return out_img, out_tgt.squeeze(1) if squeeze_target else out_tgt


__all__ = ["AugmentConfig", "GPUAugmentation3D", "build_affine_theta_batch"]
