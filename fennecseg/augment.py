"""GPU-resident 3D CT affine and intensity augmentations for FennecSeg.

Implements nnU-Net-style 3D spatial and intensity augmentations executed directly
on PyTorch tensors (CPU or CUDA):
- Joint 3D rotation in [-15, +15] deg and isotropic scaling in [0.8, 1.2]
  applied via ``F.affine_grid`` and ``F.grid_sample`` (default p=0.3).
- Multiplicative intensity scaling in [0.75, 1.25] (default p=0.15).
- Additive intensity shift in [-0.1, 0.1] (default p=0.15).
- Additive Gaussian noise with variance in [0.0, 0.1] (default p=0.15).

Spatial flipping/mirroring is strictly disallowed because left/right anatomical
structures have distinct class IDs.
"""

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

    ignore_index: int = -100


def build_rotation_matrix_3d(
    angle_z: float,
    angle_y: float,
    angle_x: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a 3x3 3D rotation matrix from Euler angles in radians (Z, Y, X)."""
    cz = math.cos(angle_z)
    sz = math.sin(angle_z)
    cy = math.cos(angle_y)
    sy = math.sin(angle_y)
    cx = math.cos(angle_x)
    sx = math.sin(angle_x)

    rz = torch.tensor(
        [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    )
    ry = torch.tensor(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]],
        device=device,
        dtype=dtype,
    )
    rx = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]],
        device=device,
        dtype=dtype,
    )
    return rz @ ry @ rx


def sample_affine_theta(
    batch_size: int,
    rotation_deg: tuple[float, float],
    scale_range: tuple[float, float],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample random 3D rotation + isotropic scaling affine matrices (B, 3, 4).

    The matrix is guaranteed to have positive determinant (proper rotation with
    positive isotropic scale), so spatial flipping/mirroring never occurs.
    """
    deg_low, deg_high = rotation_deg
    scale_low, scale_high = scale_range
    if scale_low <= 0.0 or scale_high <= 0.0:
        raise ValueError(f"scale_range must be strictly positive, got {scale_range}.")

    thetas = torch.zeros((batch_size, 3, 4), device=device, dtype=dtype)
    for i in range(batch_size):
        angles_deg = torch.empty(3, device=device, dtype=dtype).uniform_(deg_low, deg_high)
        angles_rad = angles_deg * (math.pi / 180.0)
        rot = build_rotation_matrix_3d(
            float(angles_rad[0].item()),
            float(angles_rad[1].item()),
            float(angles_rad[2].item()),
            device=device,
            dtype=dtype,
        )
        scale = float(
            torch.empty(1, device=device, dtype=dtype).uniform_(scale_low, scale_high).item()
        )
        # F.affine_grid maps output coordinates back to input coordinates,
        # so dividing by scale zooms in by ``scale`` (>1 enlarges anatomy).
        thetas[i, :3, :3] = rot / scale
    return thetas


def apply_random_affine_3d(
    images: torch.Tensor,
    targets: torch.Tensor | None = None,
    rotation_deg: tuple[float, float] = (-15.0, 15.0),
    scale_range: tuple[float, float] = (0.8, 1.2),
    prob: float = 0.3,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply joint 3D rotation and isotropic scaling per sample with probability ``prob``.

    Args:
        images: Float tensor of shape ``(B, C, D, H, W)``.
        targets: Optional integer label tensor of shape ``(B, D, H, W)`` or ``(B, 1, D, H, W)``.
        rotation_deg: Min/max rotation angle in degrees per axis.
        scale_range: Min/max positive isotropic scale factor.
        prob: Per-sample probability of applying the affine transform.
        ignore_index: Unused placeholder retained for API symmetry; out-of-bounds
            label voxels are filled with background ``0``.

    Returns:
        Tuple ``(augmented_images, augmented_targets)``.
    """
    if images.ndim != 5:
        raise ValueError(f"Expected images with shape (B, C, D, H, W), got {tuple(images.shape)}.")
    if prob <= 0.0:
        return images, targets

    batch_size = images.shape[0]
    device = images.device
    img_dtype = images.dtype

    apply_mask = torch.rand(batch_size, device=device) < prob
    if not bool(apply_mask.any().item()):
        return images, targets

    out_images = images.clone()
    out_targets: torch.Tensor | None = None
    squeeze_target = False
    if targets is not None:
        if targets.ndim == 4:
            out_targets = targets.unsqueeze(1).clone()
            squeeze_target = True
        elif targets.ndim == 5:
            out_targets = targets.clone()
        else:
            raise ValueError(
                f"Expected targets with shape (B, D, H, W) or (B, 1, D, H, W), got {tuple(targets.shape)}."
            )

    indices = torch.nonzero(apply_mask, as_tuple=False).squeeze(-1)
    num_apply = int(indices.numel())
    theta = sample_affine_theta(
        batch_size=num_apply,
        rotation_deg=rotation_deg,
        scale_range=scale_range,
        device=device,
        dtype=torch.float32,
    )

    selected_images = images.index_select(0, indices).to(dtype=torch.float32)
    grid = F.affine_grid(theta, size=list(selected_images.shape), align_corners=False)
    warped_images = F.grid_sample(
        selected_images,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    out_images[indices] = warped_images.to(dtype=img_dtype)

    if out_targets is not None:
        target_dtype = out_targets.dtype
        selected_targets = out_targets.index_select(0, indices).to(dtype=torch.float32)
        warped_targets = F.grid_sample(
            selected_targets,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )
        # Guard ignore_index handling if requested in downstream configs.
        _ = ignore_index
        out_targets[indices] = warped_targets.to(dtype=target_dtype)
        if squeeze_target:
            out_targets = out_targets.squeeze(1)

    return out_images, out_targets


def apply_intensity_augmentations(
    images: torch.Tensor,
    mult_scale_prob: float = 0.15,
    mult_scale_range: tuple[float, float] = (0.75, 1.25),
    shift_prob: float = 0.15,
    shift_range: tuple[float, float] = (-0.1, 0.1),
    noise_prob: float = 0.15,
    noise_variance_range: tuple[float, float] = (0.0, 0.1),
) -> torch.Tensor:
    """Apply per-sample multiplicative scaling, additive shift, and Gaussian noise.

    All operations preserve spatial orientation (no flipping).
    """
    if images.ndim != 5:
        raise ValueError(f"Expected images with shape (B, C, D, H, W), got {tuple(images.shape)}.")

    batch_size = images.shape[0]
    device = images.device
    dtype = images.dtype
    out = images.clone()
    view_shape = (batch_size, 1, 1, 1, 1)

    if mult_scale_prob > 0.0:
        mask = torch.rand(batch_size, device=device) < mult_scale_prob
        if bool(mask.any().item()):
            low, high = mult_scale_range
            factors = torch.empty(view_shape, device=device, dtype=dtype).uniform_(low, high)
            out[mask] = out[mask] * factors[mask]

    if shift_prob > 0.0:
        mask = torch.rand(batch_size, device=device) < shift_prob
        if bool(mask.any().item()):
            low, high = shift_range
            shifts = torch.empty(view_shape, device=device, dtype=dtype).uniform_(low, high)
            out[mask] = out[mask] + shifts[mask]

    if noise_prob > 0.0:
        mask = torch.rand(batch_size, device=device) < noise_prob
        if bool(mask.any().item()):
            var_low, var_high = noise_variance_range
            variances = torch.empty(view_shape, device=device, dtype=dtype).uniform_(var_low, var_high)
            stds = torch.sqrt(torch.clamp(variances, min=0.0))
            noise = torch.randn_like(out[mask]) * stds[mask]
            out[mask] = out[mask] + noise

    return out


class GPUAugmentation3D(nn.Module):
    """Callable 3D CT augmentation pipeline powered by MONAI (no flipping)."""

    def __init__(self, config: AugmentConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else AugmentConfig()
        from monai.transforms import (
            Compose,
            RandAffined,
            RandGaussianNoised,
            RandScaleIntensityd,
            RandShiftIntensityd,
        )

        rot_rad = (
            math.radians(abs(self.config.rotation_deg[0])),
            math.radians(abs(self.config.rotation_deg[1])),
        )
        rot_sym = max(rot_rad)
        scale_delta = (
            self.config.scale_range[0] - 1.0,
            self.config.scale_range[1] - 1.0,
        )
        mult_factors = (
            self.config.mult_scale_range[0] - 1.0,
            self.config.mult_scale_range[1] - 1.0,
        )
        noise_std = math.sqrt(max(0.0, self.config.noise_variance_range[1]))

        self.pair_transforms = Compose(
            [
                RandAffined(
                    keys=("image", "label"),
                    prob=self.config.spatial_prob,
                    rotate_range=(rot_sym, rot_sym, rot_sym),
                    scale_range=(scale_delta, scale_delta, scale_delta),
                    mode=("bilinear", "nearest"),
                    padding_mode="border",
                    allow_missing_keys=True,
                ),
                RandScaleIntensityd(
                    keys=("image",),
                    factors=mult_factors,
                    prob=self.config.mult_scale_prob,
                ),
                RandShiftIntensityd(
                    keys=("image",),
                    offsets=self.config.shift_range,
                    prob=self.config.shift_prob,
                ),
                RandGaussianNoised(
                    keys=("image",),
                    prob=self.config.noise_prob,
                    mean=0.0,
                    std=noise_std,
                ),
            ]
        )

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Augment a batch of 3D CT patches and optional segmentation targets."""
        out_images = []
        out_targets = [] if targets is not None else None
        for idx in range(images.shape[0]):
            sample: dict[str, torch.Tensor] = {"image": images[idx]}
            if targets is not None:
                lbl = targets[idx]
                sample["label"] = lbl.unsqueeze(0) if lbl.ndim == 3 else lbl
            transformed = self.pair_transforms(sample)
            out_images.append(torch.as_tensor(transformed["image"], device=images.device, dtype=images.dtype))
            if out_targets is not None:
                lbl_out = torch.as_tensor(transformed["label"], device=targets.device, dtype=targets.dtype)
                out_targets.append(lbl_out.squeeze(0) if targets[idx].ndim == 3 else lbl_out)

        stacked_images = torch.stack(out_images, dim=0)
        stacked_targets = torch.stack(out_targets, dim=0) if out_targets is not None else None
        return stacked_images, stacked_targets


__all__ = [
    "AugmentConfig",
    "GPUAugmentation3D",
    "apply_intensity_augmentations",
    "apply_random_affine_3d",
    "build_rotation_matrix_3d",
    "sample_affine_theta",
]
