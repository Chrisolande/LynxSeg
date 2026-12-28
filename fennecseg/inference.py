from __future__ import annotations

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
GAUSSIAN_MIN_WEIGHT: float = 1e-3

GAUSSIAN_WEIGHT_CACHE: dict[tuple[tuple[int, int, int], float, str, torch.dtype], torch.Tensor] = {}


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
    z_any = mask.any(dim=(1, 2))
    z_idx = z_any.nonzero(as_tuple=False)
    if z_idx.numel() == 0:
        return ((0, shape[0]), (0, shape[1]), (0, shape[2]))

    z0 = max(0, int(z_idx[0].item()) - margin)
    z1 = min(shape[0], int(z_idx[-1].item()) + 1 + margin)
    # Narrow Y/X reduction to active Z range to scan fewer voxels.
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


def compute_tile_starts(length: int, window: int, step_size: float) -> list[int]:
    """Compute end-aligned sliding-window tile start positions along one axis."""
    if length <= window:
        return [0]
    stride = max(1, int(round(float(window) * float(step_size))))
    starts = list(range(0, length - window + 1, stride))
    last = length - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def get_gaussian_weight_map(
    window_size: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
    sigma_scale: float = 8.0,
) -> torch.Tensor:
    """Return a cached separable 3D Gaussian importance map normalized to ``[1e-3, 1.0]``."""
    key = (window_size, float(sigma_scale), str(device), dtype)
    cached = GAUSSIAN_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached

    axes: list[torch.Tensor] = []
    for size in window_size:
        sigma = max(1e-6, float(size) / float(sigma_scale))
        coords = torch.arange(size, device=device, dtype=torch.float32) - (float(size - 1) / 2.0)
        axes.append(torch.exp(-0.5 * (coords / sigma) ** 2))
    weight = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    weight = weight / weight.max().clamp_min(1e-6)
    weight = weight.clamp_min(GAUSSIAN_MIN_WEIGHT).to(dtype=dtype)
    GAUSSIAN_WEIGHT_CACHE[key] = weight
    return weight


def sliding_window_inference(
    model: nn.Module,
    volume_zyx: torch.Tensor,
    num_classes: int,
    window_size: tuple[int, int, int] = (160, 160, 160),
    step_size: float = 0.8,
    use_amp: bool = True,
    sigma_scale: float = 8.0,
    pad_value: float | None = None,
    sw_batch_size: int = 1,
    channels_last_3d: bool = False,
) -> torch.Tensor:
    """Run fast GPU-resident Gaussian-weighted 3D sliding-window inference on ``(Z, Y, X)``."""
    device = volume_zyx.device
    amp_enabled = bool(use_amp and device.type == "cuda")
    use_cl3d = bool(channels_last_3d and device.type == "cuda")
    accum_dtype = torch.float16 if amp_enabled else torch.float32
    wd, wh, ww = (int(window_size[0]), int(window_size[1]), int(window_size[2]))
    d0, h0, w0 = (int(volume_zyx.shape[0]), int(volume_zyx.shape[1]), int(volume_zyx.shape[2]))

    pad_d = max(0, wd - d0)
    pad_h = max(0, wh - h0)
    pad_w = max(0, ww - w0)
    if pad_d or pad_h or pad_w:
        fill_val = (
            float(pad_value)
            if pad_value is not None
            else (float(volume_zyx.min().item()) if volume_zyx.numel() > 0 else 0.0)
        )
        p_d0, p_d1 = pad_d // 2, pad_d - pad_d // 2
        p_h0, p_h1 = pad_h // 2, pad_h - pad_h // 2
        p_w0, p_w1 = pad_w // 2, pad_w - pad_w // 2
        work = F.pad(volume_zyx, (p_w0, p_w1, p_h0, p_h1, p_d0, p_d1), mode="constant", value=fill_val)
    else:
        p_d0 = p_h0 = p_w0 = 0
        work = volume_zyx

    dp, hp, wp = (int(work.shape[0]), int(work.shape[1]), int(work.shape[2]))
    z_starts = compute_tile_starts(dp, wd, step_size)
    y_starts = compute_tile_starts(hp, wh, step_size)
    x_starts = compute_tile_starts(wp, ww, step_size)

    # Single-window fast path: skip Gaussian blending and full-volume accumulators.
    if len(z_starts) == 1 and len(y_starts) == 1 and len(x_starts) == 1:
        patch = work.unsqueeze(0).unsqueeze(0).to(dtype=accum_dtype)
        if use_cl3d:
            patch = patch.to(memory_format=torch.channels_last_3d)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            logits = model(patch).squeeze(0).to(dtype=accum_dtype)
        if pad_d or pad_h or pad_w:
            logits = logits[:, p_d0 : p_d0 + d0, p_h0 : p_h0 + h0, p_w0 : p_w0 + w0]
        return logits

    gauss = get_gaussian_weight_map((wd, wh, ww), device=device, dtype=accum_dtype, sigma_scale=sigma_scale)
    output = torch.zeros((int(num_classes), dp, hp, wp), device=device, dtype=accum_dtype)
    weight_sum = torch.zeros((1, dp, hp, wp), device=device, dtype=accum_dtype)

    coords = [(z0, y0, x0) for z0 in z_starts for y0 in y_starts for x0 in x_starts]
    batch_n = max(1, int(sw_batch_size))
    work_cast = work.to(dtype=accum_dtype)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        for idx in range(0, len(coords), batch_n):
            chunk = coords[idx : idx + batch_n]
            if len(chunk) == 1:
                z0, y0, x0 = chunk[0]
                batch_in = work_cast[z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww].unsqueeze(0).unsqueeze(0)
            else:
                batch_in = torch.stack(
                    [work_cast[z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww] for z0, y0, x0 in chunk],
                    dim=0,
                ).unsqueeze(1)
            if use_cl3d:
                batch_in = batch_in.to(memory_format=torch.channels_last_3d)

            preds = model(batch_in).to(dtype=accum_dtype)
            for b_idx, (z0, y0, x0) in enumerate(chunk):
                output[:, z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww].addcmul_(preds[b_idx], gauss)
                weight_sum[:, z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww].add_(gauss)

    output.div_(weight_sum)
    if pad_d or pad_h or pad_w:
        output = output[:, p_d0 : p_d0 + d0, p_h0 : p_h0 + h0, p_w0 : p_w0 + w0]
    return output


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
    """Build a ``(C, z_end - z_start, H, W)`` slice of full-grid logits."""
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


def resample_logits_slabwise_to_argmax(
    crop_logits: torch.Tensor,
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    full_resampled_shape: tuple[int, int, int],
    output_shape: tuple[int, int, int],
    slab_thickness: int = DEFAULT_SLAB_THICKNESS,
    max_slab_bytes: int = MAX_SLAB_BYTES,
    use_amp: bool = True,
) -> torch.Tensor:
    """Resample cropped logits to ``output_shape`` slab-by-slab via separable Z-blend + 2D bilinear.

    Mathematically matches full-volume ``F.interpolate(..., mode="trilinear", align_corners=False)``
    in exact FP32 coordinates without allocating a 3D meshgrid or running ``F.grid_sample``,
    and skips output Z-slabs outside the mapped body bounding box.
    """
    device = crop_logits.device
    num_classes = int(crop_logits.shape[0])
    d_in, h_in, w_in = (int(v) for v in full_resampled_shape)
    d_out, h_out, w_out = (int(v) for v in output_shape)
    (bz0, bz1), (by0, by1), (bx0, bx1) = bbox

    use_fp16 = bool(use_amp and device.type == "cuda")
    work_dtype = torch.float16 if use_fp16 else torch.float32
    slab_z = compute_adaptive_slab_thickness(
        num_classes, h_out, w_out, slab_thickness, max_slab_bytes, bytes_per_elem=2 if use_fp16 else 4
    )

    out_labels = torch.zeros((d_out, h_out, w_out), device=device, dtype=torch.uint8)
    if bz1 <= bz0 or by1 <= by0 or bx1 <= bx0:
        return out_labels

    # Precompute exact align_corners=False Z sampling indices and weights in FP32.
    if d_in > 1:
        z_src = torch.clamp(
            (torch.arange(d_out, device=device, dtype=torch.float32) + 0.5) * (float(d_in) / float(d_out)) - 0.5,
            0.0,
            float(d_in - 1),
        )
    else:
        z_src = torch.zeros(d_out, device=device, dtype=torch.float32)

    z_i0_all = torch.floor(z_src).to(dtype=torch.long)
    z_i1_all = torch.clamp(z_i0_all + 1, max=max(0, d_in - 1))
    z_w1_all = (z_src - z_i0_all.to(dtype=torch.float32)).to(dtype=work_dtype)
    z_w0_all = (1.0 - z_w1_all).to(dtype=work_dtype)

    # Only output Z slices touching [bz0, bz1) can ever have non-background logits.
    active_z = ((z_i0_all < bz1) & (z_i1_all >= bz0)).nonzero(as_tuple=False)
    if active_z.numel() == 0:
        return out_labels
    oz0 = int(active_z[0].item())
    oz1 = int(active_z[-1].item()) + 1

    # Helper background slice for out-of-bbox Z positions inside the Y/X crop.
    crop_h = by1 - by0
    crop_w = bx1 - bx0
    crop_work = crop_logits.to(dtype=work_dtype)

    # Reusable buffer for (slab_z, C, h_in, w_in) to avoid repeated allocations.
    max_cur = min(slab_z, oz1 - oz0)
    z_slab_buf = torch.zeros((max_cur, num_classes, h_in, w_in), device=device, dtype=work_dtype)
    z_slab_buf[:, 0].fill_(1.0)
    bg_crop = torch.zeros((num_classes, crop_h, crop_w), device=device, dtype=work_dtype)
    bg_crop[0].fill_(1.0)

    with torch.inference_mode():
        for z_out0 in range(oz0, oz1, slab_z):
            z_out1 = min(oz1, z_out0 + slab_z)
            cur_len = z_out1 - z_out0
            z_slab = z_slab_buf[:cur_len]

            i0_chunk = z_i0_all[z_out0:z_out1]
            i1_chunk = z_i1_all[z_out0:z_out1]
            w0_chunk = z_w0_all[z_out0:z_out1].view(cur_len, 1, 1, 1)
            w1_chunk = z_w1_all[z_out0:z_out1].view(cur_len, 1, 1, 1)

            in0_valid = (i0_chunk >= bz0) & (i0_chunk < bz1)
            in1_valid = (i1_chunk >= bz0) & (i1_chunk < bz1)
            c0_idx = torch.clamp(i0_chunk - bz0, 0, bz1 - bz0 - 1)
            c1_idx = torch.clamp(i1_chunk - bz0, 0, bz1 - bz0 - 1)

            # Gather Z slices from crop_work: (C, cur_len, crop_h, crop_w) -> (cur_len, C, crop_h, crop_w)
            s0 = crop_work.index_select(1, c0_idx).permute(1, 0, 2, 3)
            s1 = crop_work.index_select(1, c1_idx).permute(1, 0, 2, 3)
            if not bool(in0_valid.all()):
                s0 = torch.where(in0_valid.view(cur_len, 1, 1, 1), s0, bg_crop.unsqueeze(0))
            if not bool(in1_valid.all()):
                s1 = torch.where(in1_valid.view(cur_len, 1, 1, 1), s1, bg_crop.unsqueeze(0))

            z_slab[:, :, by0:by1, bx0:bx1] = s0 * w0_chunk + s1 * w1_chunk

            # Single fused 2D bilinear interpolation across (H, W) with exact align_corners=False.
            if h_in == h_out and w_in == w_out:
                resampled = z_slab
            else:
                resampled = F.interpolate(z_slab, size=(h_out, w_out), mode="bilinear", align_corners=False)

            out_labels[z_out0:z_out1] = resampled.argmax(dim=1).to(torch.uint8)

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
    """Run end-to-end GPU-resident inference on a canonical RAS ``(Z, Y, X)`` array."""
    if volume_ras_zyx.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z, Y, X), got shape {volume_ras_zyx.shape}")

    metadata = loaded_model.metadata
    cfg = config if config is not None else InferenceConfig.from_metadata(metadata)
    device = loaded_model.device
    loaded_model.model.eval()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    orig_shape = tuple(int(s) for s in volume_ras_zyx.shape)
    spacing = tuple(float(s) for s in spacing_zyx)

    with torch.inference_mode():
        arr_contig = volume_ras_zyx if volume_ras_zyx.flags.c_contiguous else np.ascontiguousarray(volume_ras_zyx)
        # Transfer raw array (e.g. int16 = half PCIe bandwidth) and cast to float32 on GPU.
        hu_tensor = torch.from_numpy(arr_contig).to(device=device, dtype=torch.float32, non_blocking=device.type == "cuda")

        do_resample = needs_resampling(spacing, target_spacing=cfg.target_spacing, tol=cfg.resample_tol)
        if do_resample:
            target_shape = compute_resampled_shape(orig_shape, spacing, cfg.target_spacing)
            hu_work = (
                F.interpolate(
                    hu_tensor.unsqueeze(0).unsqueeze(0), size=target_shape, mode="trilinear", align_corners=False
                )
                .squeeze(0)
                .squeeze(0)
            )
            del hu_tensor
        else:
            target_shape, hu_work = orig_shape, hu_tensor

        bbox = (
            compute_body_bbox(hu_work, threshold=cfg.body_hu_threshold, margin=cfg.body_margin)
            if cfg.use_body_crop
            else ((0, target_shape[0]), (0, target_shape[1]), (0, target_shape[2]))
        )
        (bz0, bz1), (by0, by1), (bx0, bx1) = bbox
        norm_crop = normalize_hu(hu_work[bz0:bz1, by0:by1, bx0:bx1], metadata.clip_bounds, metadata.mean, metadata.std)
        del hu_work

        denom = float(metadata.std) if float(metadata.std) > 0.0 else 1.0
        air_pad_val = (float(metadata.clip_bounds[0]) - float(metadata.mean)) / denom

        crop_logits = sliding_window_inference(
            model=loaded_model.model,
            volume_zyx=norm_crop,
            num_classes=metadata.num_classes,
            window_size=cfg.window_size,
            step_size=cfg.step_size,
            use_amp=cfg.use_amp,
            sigma_scale=cfg.gaussian_sigma_scale,
            pad_value=air_pad_val,
            sw_batch_size=cfg.sw_batch_size,
            channels_last_3d=cfg.channels_last_3d,
        )
        del norm_crop

        labels_gpu = (
            resample_logits_slabwise_to_argmax(
                crop_logits, bbox, target_shape, orig_shape, cfg.slab_thickness, cfg.max_slab_bytes, cfg.use_amp
            )
            if do_resample
            else argmax_cropped_logits(crop_logits, bbox, orig_shape)
        )
        del crop_logits
        return labels_gpu.cpu().numpy()


def predict_volume(
    loaded_model: LoadedModel,
    volume: VolumeData,
    config: InferenceConfig | None = None,
) -> np.ndarray:
    """Run end-to-end GPU-resident inference on a loaded `VolumeData` object."""
    return predict_array(loaded_model, volume.array, volume.spacing_zyx, config=config)
