"""Inference configuration, spacing math, body bounding-box crop, and HU normalization."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import torch

from lynxseg.registry import ModelMetadata

DEFAULT_HU_THRESHOLD: float = -500.0
DEFAULT_BODY_MARGIN: int = 8
DEFAULT_RESAMPLE_TOL: float = 0.01
DEFAULT_SLAB_THICKNESS: int = 32
MAX_SLAB_BYTES: int = 512 * 1024 * 1024
GAUSSIAN_MIN_WEIGHT: float = 1e-3


@dataclass
class InferenceConfig:
    """Configuration options controlling GPU-resident inference."""

    window_size: tuple[int, int, int] = (160, 160, 160)
    step_size: float = 0.8
    target_spacing: float = 1.5
    resample_tol: float = DEFAULT_RESAMPLE_TOL
    body_hu_threshold: float = DEFAULT_HU_THRESHOLD
    body_margin: int = DEFAULT_BODY_MARGIN
    slab_thickness: int = DEFAULT_SLAB_THICKNESS
    max_slab_bytes: int = MAX_SLAB_BYTES
    use_amp: bool = True
    use_body_crop: bool = True
    gaussian_sigma_scale: float = 8.0
    sw_batch_size: int = 1
    channels_last_3d: bool = False
    use_feature_ring: bool = True
    presence_threshold: float = 0.0

    @classmethod
    def from_metadata(cls, metadata: ModelMetadata, **overrides: object) -> Self:
        params: dict[str, object] = {
            "window_size": tuple(int(v) for v in metadata.window_size),
            "step_size": float(metadata.step_size),
            "target_spacing": float(metadata.spacing),
            "presence_threshold": float(metadata.extra.get("presence_threshold", 0.0)),
        }
        params.update(overrides)
        return cls(**params)


def as_spacing_triple(spacing: float | Sequence[float]) -> tuple[float, float, float]:
    if isinstance(spacing, (int, float)):
        v = float(spacing)
        return (v, v, v)
    return (float(spacing[0]), float(spacing[1]), float(spacing[2]))


def needs_resampling(
    spacing_zyx: Sequence[float],
    target_spacing: float | Sequence[float] = 1.5,
    tol: float = DEFAULT_RESAMPLE_TOL,
) -> bool:
    """Return True if any axis spacing differs from target by more than ``tol``."""
    return any(abs(float(s) - t) / t > tol for s, t in zip(spacing_zyx, as_spacing_triple(target_spacing), strict=True))


def compute_resampled_shape(
    shape_zyx: Sequence[int],
    src_spacing_zyx: Sequence[float],
    dst_spacing_zyx: float | Sequence[float],
) -> tuple[int, int, int]:
    """Compute integer output shape `(Z, Y, X)` for spacing resampling."""
    out = [
        max(1, int(round(float(size) * float(s_in) / s_out)))
        for size, s_in, s_out in zip(shape_zyx, src_spacing_zyx, as_spacing_triple(dst_spacing_zyx), strict=True)
    ]
    return (out[0], out[1], out[2])


def compute_body_bbox(
    hu_tensor: torch.Tensor,
    threshold: float = DEFAULT_HU_THRESHOLD,
    margin: int = DEFAULT_BODY_MARGIN,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Find tight HU > threshold bounding box expanded by ``margin`` voxels."""
    shape = tuple(int(s) for s in hu_tensor.shape)
    mask = hu_tensor > threshold
    z_any = mask.any(dim=(1, 2))
    z_idx = z_any.nonzero(as_tuple=False)
    if z_idx.numel() == 0:
        return ((0, shape[0]), (0, shape[1]), (0, shape[2]))

    z0 = max(0, int(z_idx[0].item()) - margin)
    z1 = min(shape[0], int(z_idx[-1].item()) + 1 + margin)
    sub_mask = mask[z0:z1]
    y_idx = sub_mask.any(dim=(0, 2)).nonzero(as_tuple=False)
    x_idx = sub_mask.any(dim=(0, 1)).nonzero(as_tuple=False)
    y0 = max(0, int(y_idx[0].item()) - margin)
    y1 = min(shape[1], int(y_idx[-1].item()) + 1 + margin)
    x0 = max(0, int(x_idx[0].item()) - margin)
    x1 = min(shape[2], int(x_idx[-1].item()) + 1 + margin)
    return ((z0, z1), (y0, y1), (x0, x1))


def normalize_hu(
    hu_tensor: torch.Tensor,
    clip_bounds: tuple[float, float],
    mean: float,
    std: float,
) -> torch.Tensor:
    """Clip HU intensities and standardize with task foreground statistics."""
    denom = float(std) if float(std) > 0.0 else 1.0
    return (torch.clamp(hu_tensor, min=float(clip_bounds[0]), max=float(clip_bounds[1])) - float(mean)) / denom


__all__ = [
    "DEFAULT_BODY_MARGIN",
    "DEFAULT_HU_THRESHOLD",
    "DEFAULT_RESAMPLE_TOL",
    "DEFAULT_SLAB_THICKNESS",
    "GAUSSIAN_MIN_WEIGHT",
    "InferenceConfig",
    "MAX_SLAB_BYTES",
    "as_spacing_triple",
    "compute_body_bbox",
    "compute_resampled_shape",
    "needs_resampling",
    "normalize_hu",
]
