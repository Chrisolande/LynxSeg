from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.inferers import sliding_window_inference as monai_sliding_window

from fennecseg.io_utils import VolumeData
from fennecseg.registry import LoadedModel, ModelMetadata

DEFAULT_HU_THRESHOLD: float = -500.0
DEFAULT_BODY_MARGIN: int = 8
DEFAULT_RESAMPLE_TOL: float = 0.01
DEFAULT_SLAB_THICKNESS: int = 32
MAX_SLAB_BYTES: int = 512 * 1024 * 1024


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

    @classmethod
    def from_metadata(cls, metadata: ModelMetadata, **overrides: object) -> InferenceConfig:
        params: dict[str, object] = {
            "window_size": tuple(int(v) for v in metadata.window_size),
            "step_size": float(metadata.step_size),
            "target_spacing": float(metadata.spacing),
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
    return any(abs(float(s) - t) / t > tol for s, t in zip(spacing_zyx, as_spacing_triple(target_spacing)))


def compute_resampled_shape(
    shape_zyx: Sequence[int],
    src_spacing_zyx: Sequence[float],
    dst_spacing_zyx: float | Sequence[float],
) -> tuple[int, int, int]:
    """Compute integer output shape `(Z, Y, X)` for spacing resampling."""
    out = [
        max(1, int(round(float(size) * float(s_in) / s_out)))
        for size, s_in, s_out in zip(shape_zyx, src_spacing_zyx, as_spacing_triple(dst_spacing_zyx))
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
    if not bool(mask.any().item()):
        return ((0, shape[0]), (0, shape[1]), (0, shape[2]))

    bounds: list[tuple[int, int]] = []
    for axis, reduce_dims in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
        idx = mask.any(dim=reduce_dims).nonzero(as_tuple=False)
        lo = max(0, int(idx[0].item()) - margin)
        hi = min(shape[axis], int(idx[-1].item()) + 1 + margin)
        bounds.append((lo, hi))
    return (bounds[0], bounds[1], bounds[2])


def normalize_hu(
    hu_tensor: torch.Tensor,
    clip_bounds: tuple[float, float],
    mean: float,
    std: float,
) -> torch.Tensor:
    """Clip HU intensities and standardize with task foreground statistics."""
    denom = float(std) if float(std) > 0.0 else 1.0
    return (torch.clamp(hu_tensor, min=float(clip_bounds[0]), max=float(clip_bounds[1])) - float(mean)) / denom


def sliding_window_inference(
    model: nn.Module,
    volume_zyx: torch.Tensor,
    num_classes: int,
    window_size: tuple[int, int, int] = (160, 160, 160),
    step_size: float = 0.8,
    use_amp: bool = True,
    sigma_scale: float = 8.0,
) -> torch.Tensor:
    """Run Gaussian-weighted 3D sliding-window inference via MONAI on a `(Z, Y, X)` tensor."""
    _ = num_classes
    device = volume_zyx.device
    amp_enabled = bool(use_amp and device.type == "cuda")
    accum_dtype = torch.float16 if amp_enabled else torch.float32
    pad_val = float(volume_zyx.min().item()) if volume_zyx.numel() > 0 else 0.0
    overlap = max(0.0, min(0.99, 1.0 - float(step_size)))

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        logits = monai_sliding_window(
            inputs=volume_zyx.unsqueeze(0).unsqueeze(0).to(dtype=accum_dtype),
            roi_size=tuple(int(v) for v in window_size),
            sw_batch_size=1,
            predictor=model,
            overlap=overlap,
            mode="gaussian",
            sigma_scale=1.0 / float(sigma_scale),
            padding_mode="constant",
            cval=pad_val,
            sw_device=device,
            device=device,
        )
    return torch.as_tensor(logits).squeeze(0)


def compute_adaptive_slab_thickness(
    num_classes: int,
    height_out: int,
    width_out: int,
    requested_slab: int = DEFAULT_SLAB_THICKNESS,
    max_slab_bytes: int = MAX_SLAB_BYTES,
    bytes_per_elem: int = 2,
) -> int:
    """Choose Z-slab thickness so each slab stays within ``max_slab_bytes``."""
    per_slice = max(1, int(num_classes) * int(height_out) * int(width_out) * int(bytes_per_elem))
    return max(1, min(int(requested_slab), max(1, int(max_slab_bytes) // per_slice)))


def assemble_full_logits_slice(
    crop_logits: torch.Tensor,
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    full_shape_zyx: tuple[int, int, int],
    z_start: int,
    z_end: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a `(C, z_end - z_start, H, W)` slice of full-grid logits."""
    (bz0, bz1), (by0, by1), (bx0, bx1) = bbox
    slab = torch.zeros(
        (int(crop_logits.shape[0]), z_end - z_start, full_shape_zyx[1], full_shape_zyx[2]),
        device=crop_logits.device,
        dtype=dtype,
    )
    slab[0].fill_(1.0)
    ov0, ov1 = max(z_start, bz0), min(z_end, bz1)
    if ov1 > ov0:
        slab[:, ov0 - z_start : ov1 - z_start, by0:by1, bx0:bx1] = crop_logits[:, ov0 - bz0 : ov1 - bz0].to(dtype=dtype)
    return slab


def axis_norm_coords(in_len: int, out_len: int, device: torch.device) -> torch.Tensor:
    if in_len <= 1:
        return torch.zeros(out_len, device=device, dtype=torch.float32)
    src = (torch.arange(out_len, device=device, dtype=torch.float32) + 0.5) * (in_len / out_len) - 0.5
    return (torch.clamp(src, 0.0, float(in_len - 1)) / float(in_len - 1)) * 2.0 - 1.0


def resample_logits_slabwise_to_argmax(
    crop_logits: torch.Tensor,
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    full_resampled_shape: tuple[int, int, int],
    output_shape: tuple[int, int, int],
    slab_thickness: int = DEFAULT_SLAB_THICKNESS,
    max_slab_bytes: int = MAX_SLAB_BYTES,
    use_amp: bool = True,
) -> torch.Tensor:
    """Resample cropped logits to ``output_shape`` slab-by-slab on GPU and return uint8 argmax."""
    device = crop_logits.device
    num_classes = int(crop_logits.shape[0])
    d_in, h_in, w_in = (int(v) for v in full_resampled_shape)
    d_out, h_out, w_out = (int(v) for v in output_shape)

    use_fp16 = bool(use_amp and device.type == "cuda")
    work_dtype = torch.float16 if use_fp16 else torch.float32
    slab_z = compute_adaptive_slab_thickness(
        num_classes, h_out, w_out, slab_thickness, max_slab_bytes, bytes_per_elem=2 if use_fp16 else 4
    )

    out_labels = torch.empty((d_out, h_out, w_out), device=device, dtype=torch.uint8)
    y_norm = axis_norm_coords(h_in, h_out, device)
    x_norm = axis_norm_coords(w_in, w_out, device)

    with torch.inference_mode():
        for z_out0 in range(0, d_out, slab_z):
            z_out1 = min(d_out, z_out0 + slab_z)
            if d_in > 1:
                z_src = torch.clamp(
                    (torch.arange(z_out0, z_out1, device=device, dtype=torch.float32) + 0.5) * (d_in / d_out) - 0.5,
                    0.0,
                    float(d_in - 1),
                )
                z_in0 = max(0, int(math.floor(float(z_src[0].item()))) - 1)
                z_in1 = min(d_in, int(math.ceil(float(z_src[-1].item()))) + 2)
                local_len = z_in1 - z_in0
                z_norm = (
                    ((z_src - float(z_in0)) / float(local_len - 1)) * 2.0 - 1.0
                    if local_len > 1
                    else torch.zeros_like(z_src)
                )
            else:
                z_in0, z_in1 = 0, 1
                z_norm = torch.zeros(z_out1 - z_out0, device=device, dtype=torch.float32)

            src_slab = assemble_full_logits_slice(crop_logits, bbox, (d_in, h_in, w_in), z_in0, z_in1, work_dtype)
            grid_z, grid_y, grid_x = torch.meshgrid(z_norm, y_norm, x_norm, indexing="ij")
            grid = torch.stack((grid_x, grid_y, grid_z), dim=-1).unsqueeze(0).to(dtype=work_dtype)
            resampled = F.grid_sample(src_slab.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)
            out_labels[z_out0:z_out1] = resampled.squeeze(0).argmax(dim=0).to(torch.uint8)

    return out_labels


def argmax_cropped_logits(
    crop_logits: torch.Tensor,
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    full_shape_zyx: tuple[int, int, int],
) -> torch.Tensor:
    """Convert cropped logits directly to a full-grid uint8 label map on GPU."""
    (bz0, bz1), (by0, by1), (bx0, bx1) = bbox
    out_labels = torch.zeros(full_shape_zyx, device=crop_logits.device, dtype=torch.uint8)
    out_labels[bz0:bz1, by0:by1, bx0:bx1] = crop_logits.argmax(dim=0).to(torch.uint8)
    return out_labels


def predict_array(
    loaded_model: LoadedModel,
    volume_ras_zyx: np.ndarray,
    spacing_zyx: Sequence[float],
    config: InferenceConfig | None = None,
) -> np.ndarray:
    """Run end-to-end GPU-resident inference on a canonical RAS float32 `(Z, Y, X)` array."""
    if volume_ras_zyx.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z, Y, X), got shape {volume_ras_zyx.shape}")

    metadata = loaded_model.metadata
    cfg = config if config is not None else InferenceConfig.from_metadata(metadata)
    device = loaded_model.device
    loaded_model.model.eval()

    orig_shape = tuple(int(s) for s in volume_ras_zyx.shape)
    spacing = tuple(float(s) for s in spacing_zyx)

    with torch.inference_mode():
        hu_tensor = torch.as_tensor(np.ascontiguousarray(volume_ras_zyx), dtype=torch.float32, device=device)
        do_resample = needs_resampling(spacing, target_spacing=cfg.target_spacing, tol=cfg.resample_tol)
        if do_resample:
            target_shape = compute_resampled_shape(orig_shape, spacing, cfg.target_spacing)
            hu_work = F.interpolate(
                hu_tensor.unsqueeze(0).unsqueeze(0), size=target_shape, mode="trilinear", align_corners=False
            ).squeeze(0).squeeze(0)
        else:
            target_shape, hu_work = orig_shape, hu_tensor

        bbox = (
            compute_body_bbox(hu_work, threshold=cfg.body_hu_threshold, margin=cfg.body_margin)
            if cfg.use_body_crop
            else ((0, target_shape[0]), (0, target_shape[1]), (0, target_shape[2]))
        )
        (bz0, bz1), (by0, by1), (bx0, bx1) = bbox
        norm_crop = normalize_hu(hu_work[bz0:bz1, by0:by1, bx0:bx1], metadata.clip_bounds, metadata.mean, metadata.std)
        crop_logits = sliding_window_inference(
            model=loaded_model.model,
            volume_zyx=norm_crop,
            num_classes=metadata.num_classes,
            window_size=cfg.window_size,
            step_size=cfg.step_size,
            use_amp=cfg.use_amp,
            sigma_scale=cfg.gaussian_sigma_scale,
        )

        labels_gpu = (
            resample_logits_slabwise_to_argmax(
                crop_logits, bbox, target_shape, orig_shape, cfg.slab_thickness, cfg.max_slab_bytes, cfg.use_amp
            )
            if do_resample
            else argmax_cropped_logits(crop_logits, bbox, orig_shape)
        )
        return labels_gpu.cpu().numpy()


def predict_volume(
    loaded_model: LoadedModel,
    volume: VolumeData,
    config: InferenceConfig | None = None,
) -> np.ndarray:
    """Run end-to-end GPU-resident inference on a loaded `VolumeData` object."""
    return predict_array(loaded_model, volume.array, volume.spacing_zyx, config=config)
