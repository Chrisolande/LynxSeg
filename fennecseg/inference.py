from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fennecseg.io_utils import VolumeData
from fennecseg.registry import LoadedModel, ModelMetadata

DEFAULT_HU_THRESHOLD: float = -500.0
DEFAULT_BODY_MARGIN: int = 8
DEFAULT_RESAMPLE_TOL: float = 0.01
DEFAULT_SLAB_THICKNESS: int = 32
MAX_SLAB_BYTES: int = 512 * 1024 * 1024
GAUSSIAN_MIN_WEIGHT: float = 1e-4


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
        params = {
            "window_size": tuple(int(v) for v in metadata.window_size),
            "step_size": float(metadata.step_size),
            "target_spacing": float(metadata.spacing),
        }
        params.update(overrides)
        return cls(**params)


def needs_resampling(
    spacing_zyx: Sequence[float],
    target_spacing: float | Sequence[float] = 1.5,
    tol: float = DEFAULT_RESAMPLE_TOL,
) -> bool:
    """Return True if any axis spacing differs from target by more than ``tol``."""
    if isinstance(target_spacing, (int, float)):
        targets = (float(target_spacing), float(target_spacing), float(target_spacing))
    else:
        targets = tuple(float(v) for v in target_spacing)
    return any(abs(float(s) - t) / t > tol for s, t in zip(spacing_zyx, targets))


def compute_resampled_shape(
    shape_zyx: Sequence[int],
    src_spacing_zyx: Sequence[float],
    dst_spacing_zyx: float | Sequence[float],
) -> tuple[int, int, int]:
    """Compute integer output shape `(Z, Y, X)` for spacing resampling."""
    if isinstance(dst_spacing_zyx, (int, float)):
        targets = (float(dst_spacing_zyx), float(dst_spacing_zyx), float(dst_spacing_zyx))
    else:
        targets = tuple(float(v) for v in dst_spacing_zyx)
    out = []
    for size, s_in, s_out in zip(shape_zyx, src_spacing_zyx, targets):
        out.append(max(1, int(round(float(size) * float(s_in) / float(s_out)))))
    return (out[0], out[1], out[2])


def compute_body_bbox(
    hu_tensor: torch.Tensor,
    threshold: float = DEFAULT_HU_THRESHOLD,
    margin: int = DEFAULT_BODY_MARGIN,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Find tight HU > threshold bounding box expanded by ``margin`` voxels.

    Args:
        hu_tensor: 3D tensor `(Z, Y, X)` of unnormalized HU values.
        threshold: HU threshold defining body foreground (default -500.0).
        margin: Voxels to expand on each side before clamping to volume bounds.

    Returns:
        Tuple `((z0, z1), (y0, y1), (x0, x1))` with half-open slice bounds.
        Falls back to the full volume if no voxel exceeds ``threshold``.
    """
    shape = tuple(int(s) for s in hu_tensor.shape)
    mask = hu_tensor > threshold
    if not bool(mask.any().item()):
        return ((0, shape[0]), (0, shape[1]), (0, shape[2]))

    z_any = mask.any(dim=(1, 2)).nonzero(as_tuple=False)
    y_any = mask.any(dim=(0, 2)).nonzero(as_tuple=False)
    x_any = mask.any(dim=(0, 1)).nonzero(as_tuple=False)

    z0 = max(0, int(z_any[0].item()) - margin)
    z1 = min(shape[0], int(z_any[-1].item()) + 1 + margin)
    y0 = max(0, int(y_any[0].item()) - margin)
    y1 = min(shape[1], int(y_any[-1].item()) + 1 + margin)
    x0 = max(0, int(x_any[0].item()) - margin)
    x1 = min(shape[2], int(x_any[-1].item()) + 1 + margin)
    return ((z0, z1), (y0, y1), (x0, x1))


def normalize_hu(
    hu_tensor: torch.Tensor,
    clip_bounds: tuple[float, float],
    mean: float,
    std: float,
) -> torch.Tensor:
    """Clip HU intensities and standardize with task foreground statistics."""
    low, high = float(clip_bounds[0]), float(clip_bounds[1])
    denom = float(std) if float(std) > 0.0 else 1.0
    clipped = torch.clamp(hu_tensor, min=low, max=high)
    return (clipped - float(mean)) / denom


def compute_tile_starts(length: int, window: int, step_size: float) -> list[int]:
    """Compute sliding-window start indices with an end-aligned final tile."""
    if length <= window:
        return [0]
    stride = max(1, int(round(window * step_size)))
    starts = list(range(0, length - window + 1, stride))
    last = length - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def pad_to_min_size(
    volume: torch.Tensor,
    min_size: tuple[int, int, int],
    pad_value: float = 0.0,
) -> tuple[torch.Tensor, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]:
    """Pad a 3D `(Z, Y, X)` tensor symmetrically so each axis >= ``min_size``."""
    pads: list[tuple[int, int]] = []
    for size, target in zip(volume.shape, min_size):
        if size < target:
            total = target - int(size)
            before = total // 2
            after = total - before
            pads.append((before, after))
        else:
            pads.append((0, 0))

    if all(b == 0 and a == 0 for b, a in pads):
        return volume, ((0, 0), (0, 0), (0, 0))

    # F.pad expects (x_before, x_after, y_before, y_after, z_before, z_after)
    pad_tuple = (
        pads[2][0],
        pads[2][1],
        pads[1][0],
        pads[1][1],
        pads[0][0],
        pads[0][1],
    )
    padded = F.pad(volume, pad_tuple, mode="constant", value=pad_value)
    return padded, (pads[0], pads[1], pads[2])


def unpad_volume(
    volume: torch.Tensor,
    pads: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> torch.Tensor:
    """Remove symmetric padding from a `(C, Z, Y, X)` tensor."""
    (pz0, pz1), (py0, py1), (px0, px1) = pads
    z_end = volume.shape[1] - pz1 if pz1 > 0 else volume.shape[1]
    y_end = volume.shape[2] - py1 if py1 > 0 else volume.shape[2]
    x_end = volume.shape[3] - px1 if px1 > 0 else volume.shape[3]
    return volume[:, pz0:z_end, py0:y_end, px0:x_end]


def build_gaussian_weight_map(
    window_size: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    sigma_scale: float = 8.0,
    min_weight: float = GAUSSIAN_MIN_WEIGHT,
) -> torch.Tensor:
    """Create a 3D Gaussian importance map normalized to `[min_weight, 1.0]`."""
    axes = []
    for size in window_size:
        coords = torch.arange(size, device=device, dtype=torch.float32)
        center = (size - 1) / 2.0
        sigma = max(1.0, float(size) / float(sigma_scale))
        gauss_1d = torch.exp(-0.5 * ((coords - center) / sigma) ** 2)
        axes.append(gauss_1d)
    weight = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    max_val = weight.max().clamp_min(1e-8)
    weight = torch.clamp(weight / max_val, min=min_weight, max=1.0)
    return weight.to(dtype=dtype)


def sliding_window_inference(
    model: nn.Module,
    volume_zyx: torch.Tensor,
    num_classes: int,
    window_size: tuple[int, int, int] = (160, 160, 160),
    step_size: float = 0.8,
    use_amp: bool = True,
    sigma_scale: float = 8.0,
) -> torch.Tensor:
    """Run Gaussian-weighted 3D sliding-window inference on a single `(Z, Y, X)` tensor.

    Returns logits tensor of shape `(C, Z, Y, X)` on the same device as ``volume_zyx``.
    Uses FP16 accumulation on CUDA when ``use_amp=True`` to match the FennecSeg recipe.
    """
    device = volume_zyx.device
    amp_enabled = bool(use_amp and device.type == "cuda")
    accum_dtype = torch.float16 if amp_enabled else torch.float32

    pad_val = float(volume_zyx.min().item()) if volume_zyx.numel() > 0 else 0.0
    padded, pads = pad_to_min_size(volume_zyx, window_size, pad_value=pad_val)
    d_pad, h_pad, w_pad = (int(s) for s in padded.shape)
    wd, wh, ww = (int(v) for v in window_size)

    z_starts = compute_tile_starts(d_pad, wd, step_size)
    y_starts = compute_tile_starts(h_pad, wh, step_size)
    x_starts = compute_tile_starts(w_pad, ww, step_size)

    weight_map = build_gaussian_weight_map(
        window_size=(wd, wh, ww),
        device=device,
        dtype=accum_dtype,
        sigma_scale=sigma_scale,
    )

    logit_sum = torch.zeros((num_classes, d_pad, h_pad, w_pad), device=device, dtype=accum_dtype)
    weight_sum = torch.zeros((1, d_pad, h_pad, w_pad), device=device, dtype=accum_dtype)

    with torch.inference_mode():
        for z0 in z_starts:
            for y0 in y_starts:
                for x0 in x_starts:
                    patch = padded[z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww]
                    patch_batch = patch.unsqueeze(0).unsqueeze(0)
                    if amp_enabled:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            pred = model(patch_batch)
                    else:
                        pred = model(patch_batch)
                    pred_c = pred.squeeze(0).to(dtype=accum_dtype)
                    logit_sum[:, z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww] += pred_c * weight_map
                    weight_sum[:, z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww] += weight_map

    denom = weight_sum.clamp_min(1e-6)
    logits = logit_sum / denom
    return unpad_volume(logits, pads)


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
    max_slices = max(1, int(max_slab_bytes) // per_slice)
    return max(1, min(int(requested_slab), max_slices))


def assemble_full_logits_slice(
    crop_logits: torch.Tensor,
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    full_shape_zyx: tuple[int, int, int],
    z_start: int,
    z_end: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a `(C, z_end - z_start, H, W)` slice of full-grid logits.

    Voxels outside the body crop receive background logit = 1.0 and foreground logits = 0.0.
    """
    num_classes = int(crop_logits.shape[0])
    _, h_full, w_full = full_shape_zyx
    (bz0, bz1), (by0, by1), (bx0, bx1) = bbox
    slab_len = z_end - z_start

    slab = torch.zeros(
        (num_classes, slab_len, h_full, w_full),
        device=crop_logits.device,
        dtype=dtype,
    )
    slab[0].fill_(1.0)

    ov0 = max(z_start, bz0)
    ov1 = min(z_end, bz1)
    if ov1 > ov0:
        dst0 = ov0 - z_start
        dst1 = ov1 - z_start
        src0 = ov0 - bz0
        src1 = ov1 - bz0
        slab[:, dst0:dst1, by0:by1, bx0:bx1] = crop_logits[:, src0:src1, :, :].to(dtype=dtype)
    return slab


def resample_logits_slabwise_to_argmax(
    crop_logits: torch.Tensor,
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    full_resampled_shape: tuple[int, int, int],
    output_shape: tuple[int, int, int],
    slab_thickness: int = DEFAULT_SLAB_THICKNESS,
    max_slab_bytes: int = MAX_SLAB_BYTES,
    use_amp: bool = True,
) -> torch.Tensor:
    """Resample cropped logits to ``output_shape`` slab-by-slab on GPU and return uint8 argmax.

    Coordinates match ``F.interpolate(..., mode='trilinear', align_corners=False)``
    over the full volume exactly while keeping peak VRAM bounded.
    """
    device = crop_logits.device
    num_classes = int(crop_logits.shape[0])
    d_in, h_in, w_in = (int(v) for v in full_resampled_shape)
    d_out, h_out, w_out = (int(v) for v in output_shape)

    bytes_per_elem = 2 if (use_amp and device.type == "cuda") else 4
    work_dtype = torch.float16 if (use_amp and device.type == "cuda") else torch.float32
    slab_z = compute_adaptive_slab_thickness(
        num_classes=num_classes,
        height_out=h_out,
        width_out=w_out,
        requested_slab=slab_thickness,
        max_slab_bytes=max_slab_bytes,
        bytes_per_elem=bytes_per_elem,
    )

    out_labels = torch.empty((d_out, h_out, w_out), device=device, dtype=torch.uint8)

    # Precompute Y and X normalized grid coordinates for align_corners=False
    if h_in > 1:
        y_src = (torch.arange(h_out, device=device, dtype=torch.float32) + 0.5) * (h_in / h_out) - 0.5
        y_src = torch.clamp(y_src, 0.0, float(h_in - 1))
        y_norm = (y_src / float(h_in - 1)) * 2.0 - 1.0
    else:
        y_norm = torch.zeros(h_out, device=device, dtype=torch.float32)

    if w_in > 1:
        x_src = (torch.arange(w_out, device=device, dtype=torch.float32) + 0.5) * (w_in / w_out) - 0.5
        x_src = torch.clamp(x_src, 0.0, float(w_in - 1))
        x_norm = (x_src / float(w_in - 1)) * 2.0 - 1.0
    else:
        x_norm = torch.zeros(w_out, device=device, dtype=torch.float32)

    with torch.inference_mode():
        for z_out0 in range(0, d_out, slab_z):
            z_out1 = min(d_out, z_out0 + slab_z)
            if d_in > 1:
                z_src = (
                    torch.arange(z_out0, z_out1, device=device, dtype=torch.float32) + 0.5
                ) * (d_in / d_out) - 0.5
                z_src = torch.clamp(z_src, 0.0, float(d_in - 1))
                z_in0 = max(0, int(math.floor(float(z_src[0].item()))) - 1)
                z_in1 = min(d_in, int(math.ceil(float(z_src[-1].item()))) + 2)
                local_len = z_in1 - z_in0
                if local_len > 1:
                    z_local = z_src - float(z_in0)
                    z_norm = (z_local / float(local_len - 1)) * 2.0 - 1.0
                else:
                    z_norm = torch.zeros_like(z_src)
            else:
                z_in0 = 0
                z_in1 = 1
                z_norm = torch.zeros(z_out1 - z_out0, device=device, dtype=torch.float32)

            src_slab = assemble_full_logits_slice(
                crop_logits=crop_logits,
                bbox=bbox,
                full_shape_zyx=(d_in, h_in, w_in),
                z_start=z_in0,
                z_end=z_in1,
                dtype=work_dtype,
            )

            # grid_sample expects float32 or float16 matching input; use float32 if on CPU
            grid_z, grid_y, grid_x = torch.meshgrid(z_norm, y_norm, x_norm, indexing="ij")
            grid = torch.stack((grid_x, grid_y, grid_z), dim=-1).unsqueeze(0).to(dtype=work_dtype)
            resampled = F.grid_sample(
                src_slab.unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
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
    """Run end-to-end GPU-resident inference on a canonical RAS float32 `(Z, Y, X)` array.

    Only the final `uint8` label map is transferred back to CPU.
    """
    if volume_ras_zyx.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z, Y, X), got shape {volume_ras_zyx.shape}")

    metadata = loaded_model.metadata
    cfg = config if config is not None else InferenceConfig.from_metadata(metadata)
    device = loaded_model.device
    model = loaded_model.model
    model.eval()

    orig_shape = tuple(int(s) for s in volume_ras_zyx.shape)
    spacing = tuple(float(s) for s in spacing_zyx)

    with torch.inference_mode():
        hu_tensor = torch.as_tensor(np.ascontiguousarray(volume_ras_zyx), dtype=torch.float32, device=device)
        do_resample = needs_resampling(spacing, target_spacing=cfg.target_spacing, tol=cfg.resample_tol)

        if do_resample:
            target_shape = compute_resampled_shape(orig_shape, spacing, cfg.target_spacing)
            hu_work = F.interpolate(
                hu_tensor.unsqueeze(0).unsqueeze(0),
                size=target_shape,
                mode="trilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)
        else:
            target_shape = orig_shape
            hu_work = hu_tensor

        if cfg.use_body_crop:
            bbox = compute_body_bbox(
                hu_work,
                threshold=cfg.body_hu_threshold,
                margin=cfg.body_margin,
            )
        else:
            bbox = ((0, target_shape[0]), (0, target_shape[1]), (0, target_shape[2]))

        (bz0, bz1), (by0, by1), (bx0, bx1) = bbox
        hu_crop = hu_work[bz0:bz1, by0:by1, bx0:bx1]
        norm_crop = normalize_hu(
            hu_crop,
            clip_bounds=metadata.clip_bounds,
            mean=metadata.mean,
            std=metadata.std,
        )

        crop_logits = sliding_window_inference(
            model=model,
            volume_zyx=norm_crop,
            num_classes=metadata.num_classes,
            window_size=cfg.window_size,
            step_size=cfg.step_size,
            use_amp=cfg.use_amp,
            sigma_scale=cfg.gaussian_sigma_scale,
        )

        if do_resample:
            labels_gpu = resample_logits_slabwise_to_argmax(
                crop_logits=crop_logits,
                bbox=bbox,
                full_resampled_shape=target_shape,
                output_shape=orig_shape,
                slab_thickness=cfg.slab_thickness,
                max_slab_bytes=cfg.max_slab_bytes,
                use_amp=cfg.use_amp,
            )
        else:
            labels_gpu = argmax_cropped_logits(
                crop_logits=crop_logits,
                bbox=bbox,
                full_shape_zyx=orig_shape,
            )

        return labels_gpu.cpu().numpy()


def predict_volume(
    loaded_model: LoadedModel,
    volume: VolumeData,
    config: InferenceConfig | None = None,
) -> np.ndarray:
    """Run end-to-end GPU-resident inference on a loaded `VolumeData` object."""
    return predict_array(
        loaded_model=loaded_model,
        volume_ras_zyx=volume.array,
        spacing_zyx=volume.spacing_zyx,
        config=config,
    )
