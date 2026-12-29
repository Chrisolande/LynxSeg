"""Memory-bounded slabwise trilinear logit resampling and GPU argmax."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fennecseg.inference.preprocess import DEFAULT_SLAB_THICKNESS, MAX_SLAB_BYTES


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
    """Resample cropped logits to ``output_shape`` slab-by-slab via separable Z-blend + 2D bilinear."""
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

    active_z = ((z_i0_all < bz1) & (z_i1_all >= bz0)).nonzero(as_tuple=False)
    if active_z.numel() == 0:
        return out_labels
    oz0 = int(active_z[0].item())
    oz1 = int(active_z[-1].item()) + 1

    crop_h = by1 - by0
    crop_w = bx1 - bx0
    crop_work = crop_logits.to(dtype=work_dtype)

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

            s0 = crop_work.index_select(1, c0_idx).permute(1, 0, 2, 3)
            s1 = crop_work.index_select(1, c1_idx).permute(1, 0, 2, 3)
            if not bool(in0_valid.all()):
                s0 = torch.where(in0_valid.view(cur_len, 1, 1, 1), s0, bg_crop.unsqueeze(0))
            if not bool(in1_valid.all()):
                s1 = torch.where(in1_valid.view(cur_len, 1, 1, 1), s1, bg_crop.unsqueeze(0))

            z_slab[:, :, by0:by1, bx0:bx1] = s0 * w0_chunk + s1 * w1_chunk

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


__all__ = [
    "argmax_cropped_logits",
    "assemble_full_logits_slice",
    "compute_adaptive_slab_thickness",
    "resample_logits_slabwise_to_argmax",
]
