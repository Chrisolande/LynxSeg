"""GPU-resident 3D CT affine and intensity augmentations backed by MONAI (no flipping)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
from monai.transforms import (
    Compose,
    RandAffined,
    RandGaussianNoised,
    RandScaleIntensityd,
    RandShiftIntensityd,
)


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


class GPUAugmentation3D(nn.Module):
    """Callable GPU-resident 3D CT augmentation pipeline (no flipping)."""

    def __init__(self, config: AugmentConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else AugmentConfig()
        scale_low, scale_high = self.config.scale_range
        if scale_low <= 0.0 or scale_high <= 0.0:
            raise ValueError(f"scale_range must be strictly positive, got {self.config.scale_range}.")

    def build_pipeline(self, with_target: bool, device: torch.device) -> Compose:
        cfg = self.config
        rot_rad = (math.radians(cfg.rotation_deg[0]), math.radians(cfg.rotation_deg[1]))
        # Sample one shared scale delta per call so 3D scaling is strictly isotropic (Section 3.3).
        iso_scale_delta = random.uniform(cfg.scale_range[0], cfg.scale_range[1]) - 1.0
        keys = ("image", "label") if with_target else ("image",)
        modes = ("bilinear", "nearest") if with_target else ("bilinear",)
        pad_modes = ("border", "zeros") if with_target else ("border",)

        transforms = [
            RandAffined(
                keys=keys,
                prob=cfg.spatial_prob,
                rotate_range=(rot_rad, rot_rad, rot_rad),
                scale_range=((iso_scale_delta, iso_scale_delta),) * 3,
                mode=modes,
                padding_mode=pad_modes,
                device=device,
            ),
            RandScaleIntensityd(
                keys="image",
                factors=(cfg.mult_scale_range[0] - 1.0, cfg.mult_scale_range[1] - 1.0),
                prob=cfg.mult_scale_prob,
            ),
            RandShiftIntensityd(
                keys="image",
                offsets=cfg.shift_range,
                prob=cfg.shift_prob,
            ),
            RandGaussianNoised(
                keys="image",
                prob=cfg.noise_prob,
                mean=0.0,
                std=math.sqrt(max(0.0, cfg.noise_variance_range[1])),
                sample_std=True,
            ),
        ]
        return Compose(transforms)

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Augment a batch of 3D CT patches `(B, C, D, H, W)` and optional targets."""
        if images.ndim != 5:
            raise ValueError(f"Expected images with shape (B, C, D, H, W), got {tuple(images.shape)}.")

        squeeze_target = False
        tgt_5d: torch.Tensor | None = None
        if targets is not None:
            if targets.ndim == 4:
                tgt_5d = targets.unsqueeze(1)
                squeeze_target = True
            elif targets.ndim == 5:
                tgt_5d = targets
            else:
                raise ValueError(f"Expected targets (B, D, H, W) or (B, 1, D, H, W), got {tuple(targets.shape)}.")

        out_imgs: list[torch.Tensor] = []
        out_tgts: list[torch.Tensor] = []

        for idx in range(images.shape[0]):
            pipeline = self.build_pipeline(with_target=tgt_5d is not None, device=images.device)
            sample: dict[str, torch.Tensor] = {"image": images[idx].to(dtype=torch.float32)}
            if tgt_5d is not None:
                sample["label"] = tgt_5d[idx].to(dtype=torch.float32)
            augmented = pipeline(sample)
            out_imgs.append(torch.as_tensor(augmented["image"], device=images.device, dtype=images.dtype))
            if tgt_5d is not None:
                out_tgts.append(torch.as_tensor(augmented["label"], device=targets.device, dtype=targets.dtype))

        stacked_imgs = torch.stack(out_imgs, dim=0)
        if tgt_5d is None:
            return stacked_imgs, None
        stacked_tgts = torch.stack(out_tgts, dim=0)
        return stacked_imgs, stacked_tgts.squeeze(1) if squeeze_target else stacked_tgts


__all__ = ["AugmentConfig", "GPUAugmentation3D"]
