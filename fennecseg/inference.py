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
    use_feature_ring: bool = True
    presence_threshold: float = 0.0

    @classmethod
    def from_metadata(cls, metadata: ModelMetadata, **overrides: object) -> InferenceConfig:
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


def supports_feature_ring_streaming(model: nn.Module) -> bool:
    """Return True if ``model`` exposes ``forward_features`` and a pointwise 1x1x1 ``seg_head``."""
    base = getattr(model, "_orig_mod", model)
    head = getattr(base, "seg_head", None)
    return (
        callable(getattr(base, "forward_features", None))
        and isinstance(head, nn.Conv3d)
        and tuple(int(k) for k in head.kernel_size) == (1, 1, 1)
    )


def streaming_feature_ring_inference(
    model: nn.Module,
    volume_zyx: torch.Tensor,
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    full_resampled_shape: tuple[int, int, int],
    output_shape: tuple[int, int, int],
    num_classes: int,
    do_resample: bool,
    window_size: tuple[int, int, int] = (160, 160, 160),
    step_size: float = 0.8,
    use_amp: bool = True,
    sigma_scale: float = 8.0,
    pad_value: float | None = None,
    sw_batch_size: int = 1,
    channels_last_3d: bool = False,
    presence_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact Proposition 1 feature-ring streaming inference (arXiv:2611.27630).

    Blends ``F`` compact decoder features in a Z-ring of ``window_d + 1`` slices,
    applies the pointwise 1x1x1 affine head in FP32 per finished slice (retaining
    at most 2 working logit slices), resamples directly to ``output_shape``, and
    optionally applies scan-level organ-presence gating.
    """
    base_model = getattr(model, "_orig_mod", model)
    seg_head: nn.Conv3d = base_model.seg_head
    has_presence = callable(getattr(base_model, "forward_features_and_presence", None))
    feat_channels = int(seg_head.in_channels)

    device = volume_zyx.device
    amp_enabled = bool(use_amp and device.type == "cuda")
    use_cl3d = bool(channels_last_3d and device.type == "cuda")
    accum_dtype = torch.float16 if amp_enabled else torch.float32
    wd, wh, ww = (int(window_size[0]), int(window_size[1]), int(window_size[2]))
    d0, h0, w0 = (int(volume_zyx.shape[0]), int(volume_zyx.shape[1]), int(volume_zyx.shape[2]))
    d_in, h_in, w_in = (int(v) for v in full_resampled_shape)
    d_out, h_out, w_out = (int(v) for v in output_shape)
    (bz0, bz1), (by0, by1), (bx0, bx1) = bbox

    out_labels = torch.zeros((d_out, h_out, w_out), device=device, dtype=torch.uint8)
    if d0 == 0 or h0 == 0 or w0 == 0:
        return out_labels, None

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

    # Precompute FP32 2D pointwise head weights for slicewise projection.
    head_w2d = seg_head.weight.detach().float().reshape(int(num_classes), feat_channels, 1, 1)
    head_b1d = seg_head.bias.detach().float() if seg_head.bias is not None else None

    # Precompute exact align_corners=False Z sampling table when resampling.
    if do_resample:
        if d_in > 1:
            z_src = torch.clamp(
                (torch.arange(d_out, device=device, dtype=torch.float32) + 0.5) * (float(d_in) / float(d_out)) - 0.5,
                0.0,
                float(d_in - 1),
            )
        else:
            z_src = torch.zeros(d_out, device=device, dtype=torch.float32)
        z_i0_all = torch.floor(z_src).to(dtype=torch.long).cpu().tolist()
        z_i1_all = torch.clamp(torch.floor(z_src).to(dtype=torch.long) + 1, max=max(0, d_in - 1)).cpu().tolist()
        z_w1_all = (z_src - torch.floor(z_src)).cpu().tolist()
        active_out = [zo for zo in range(d_out) if z_i0_all[zo] < bz1 and z_i1_all[zo] >= bz0]
        oz_ptr = 0
        bg_crop = torch.zeros((int(num_classes), h0, w0), device=device, dtype=torch.float32)
        bg_crop[0].fill_(1.0)
        full_slice_buf = torch.zeros((1, int(num_classes), h_in, w_in), device=device, dtype=torch.float32)
        full_slice_buf[:, 0].fill_(1.0)
        prev_z_in = bz0 - 1
        prev_logits = bg_crop

        def emit_output_slices_up_to(cur_z_in: int, cur_logits: torch.Tensor) -> None:
            nonlocal oz_ptr
            while oz_ptr < len(active_out):
                zo = active_out[oz_ptr]
                i0, i1 = z_i0_all[zo], z_i1_all[zo]
                if i1 > cur_z_in:
                    break
                w1 = float(z_w1_all[zo])
                w0_val = 1.0 - w1
                s0 = cur_logits if i0 == cur_z_in else (prev_logits if i0 == prev_z_in else bg_crop)
                s1 = cur_logits if i1 == cur_z_in else (prev_logits if i1 == prev_z_in else bg_crop)
                blended = s0 * w0_val + s1 * w1
                full_slice_buf.zero_()
                full_slice_buf[:, 0].fill_(1.0)
                full_slice_buf[0, :, by0:by1, bx0:bx1] = blended
                if h_in == h_out and w_in == w_out:
                    resampled = full_slice_buf
                else:
                    resampled = F.interpolate(
                        full_slice_buf, size=(h_out, w_out), mode="bilinear", align_corners=False
                    )
                out_labels[zo] = resampled[0].argmax(dim=0).to(torch.uint8)
                oz_ptr += 1

    ring_size = wd + 1
    feat_ring = torch.zeros((ring_size, feat_channels, hp, wp), device=device, dtype=accum_dtype)
    weight_ring = torch.zeros((ring_size, 1, hp, wp), device=device, dtype=accum_dtype)
    gauss = get_gaussian_weight_map((wd, wh, ww), device=device, dtype=accum_dtype, sigma_scale=sigma_scale)
    # Reshape gauss to (wd, 1, wh, ww) to match ring layout (ring_size, F, hp, wp).
    gauss_ring = gauss.unsqueeze(1)
    work_cast = work.to(dtype=accum_dtype)
    yx_coords = [(y0, x0) for y0 in y_starts for x0 in x_starts]
    batch_n = max(1, int(sw_batch_size))
    next_zc = 0
    scan_presence_max: torch.Tensor | None = None

    with torch.inference_mode():
        for z_idx, z0 in enumerate(z_starts):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                for idx in range(0, len(yx_coords), batch_n):
                    chunk = yx_coords[idx : idx + batch_n]
                    if len(chunk) == 1:
                        y0, x0 = chunk[0]
                        batch_in = work_cast[z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww].unsqueeze(0).unsqueeze(0)
                    else:
                        batch_in = torch.stack(
                            [work_cast[z0 : z0 + wd, y0 : y0 + wh, x0 : x0 + ww] for y0, x0 in chunk],
                            dim=0,
                        ).unsqueeze(1)
                    if use_cl3d:
                        batch_in = batch_in.to(memory_format=torch.channels_last_3d)

                    if has_presence:
                        feats, pres_logits = base_model.forward_features_and_presence(batch_in)
                        win_probs = torch.sigmoid(pres_logits.float()).amax(dim=0)
                        scan_presence_max = (
                            win_probs
                            if scan_presence_max is None
                            else torch.maximum(scan_presence_max, win_probs)
                        )
                    else:
                        feats = base_model.forward_features(batch_in)

                    feats_cast = feats.to(dtype=accum_dtype)
                    slot_indices = torch.arange(z0, z0 + wd, device=device, dtype=torch.long) % ring_size
                    for b_idx, (y0, x0) in enumerate(chunk):
                        # (F, wd, wh, ww) -> (wd, F, wh, ww)
                        f_dhw = feats_cast[b_idx].permute(1, 0, 2, 3)
                        feat_ring[slot_indices, :, y0 : y0 + wh, x0 : x0 + ww] += f_dhw * gauss_ring
                        weight_ring[slot_indices, :, y0 : y0 + wh, x0 : x0 + ww] += gauss_ring

            export_end_pad = z_starts[z_idx + 1] if (z_idx + 1 < len(z_starts)) else dp
            export_end_zc = min(d0, max(0, export_end_pad - p_d0))
            while next_zc < export_end_zc:
                zp = next_zc + p_d0
                slot = zp % ring_size
                denom = weight_ring[slot, :, p_h0 : p_h0 + h0, p_w0 : p_w0 + w0].float().clamp_min(1e-6)
                feat_slice = feat_ring[slot, :, p_h0 : p_h0 + h0, p_w0 : p_w0 + w0].float() / denom
                feat_ring[slot].zero_()
                weight_ring[slot].zero_()

                logits_slice = F.conv2d(feat_slice.unsqueeze(0), head_w2d, head_b1d).squeeze(0)
                cur_z_in = bz0 + next_zc
                if do_resample:
                    emit_output_slices_up_to(cur_z_in, logits_slice)
                    prev_z_in = cur_z_in
                    prev_logits = logits_slice
                else:
                    out_labels[cur_z_in, by0:by1, bx0:bx1] = logits_slice.argmax(dim=0).to(torch.uint8)
                next_zc += 1

        if do_resample and oz_ptr < len(active_out):
            emit_output_slices_up_to(bz1, bg_crop)

        if presence_threshold > 0.0 and scan_presence_max is not None:
            for fg_idx in range(int(scan_presence_max.numel())):
                if float(scan_presence_max[fg_idx].item()) < float(presence_threshold):
                    out_labels[out_labels == (fg_idx + 1)] = 0

    return out_labels, scan_presence_max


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

        if cfg.use_feature_ring and supports_feature_ring_streaming(loaded_model.model):
            labels_gpu, _ = streaming_feature_ring_inference(
                model=loaded_model.model,
                volume_zyx=norm_crop,
                bbox=bbox,
                full_resampled_shape=target_shape,
                output_shape=orig_shape,
                num_classes=metadata.num_classes,
                do_resample=do_resample,
                window_size=cfg.window_size,
                step_size=cfg.step_size,
                use_amp=cfg.use_amp,
                sigma_scale=cfg.gaussian_sigma_scale,
                pad_value=air_pad_val,
                sw_batch_size=cfg.sw_batch_size,
                channels_last_3d=cfg.channels_last_3d,
                presence_threshold=cfg.presence_threshold,
            )
            del norm_crop
            return labels_gpu.cpu().numpy()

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
