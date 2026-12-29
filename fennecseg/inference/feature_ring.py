"""Exact Proposition 1 feature-ring streaming inference (arXiv:2611.27630).

Optimized for variable patient crop shapes on NVIDIA GPUs:
- Contiguous 1-or-2-slice ring updates (avoids scatter/index_put_ overhead).
- Direct FP32 GEMM projection for the 1x1x1 seg_head (avoids cuDNN conv2d re-tuning).
- Slabbed 256-entry uint8 LUT presence gating (avoids per-class GPU syncs & full scans).
- Preserves torch.compile entry points when forward_features methods are compiled.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fennecseg.inference.sliding_window import compute_tile_starts, get_gaussian_weight_map


def supports_feature_ring_streaming(model: nn.Module) -> bool:
    """Return True if ``model`` exposes ``forward_features`` and a pointwise 1x1x1 ``seg_head``."""
    base = getattr(model, "_orig_mod", model)
    head = getattr(base, "seg_head", None)
    return (
        callable(getattr(base, "forward_features", None))
        and isinstance(head, nn.Conv3d)
        and tuple(int(k) for k in head.kernel_size) == (1, 1, 1)
    )


def compile_for_streaming(model: nn.Module, **compile_kwargs: object) -> nn.Module:
    """Compile a model's streaming feature extractor methods so ``torch.compile`` is not bypassed."""
    base = getattr(model, "_orig_mod", model)
    if callable(getattr(base, "forward_features_and_presence", None)):
        base.forward_features_and_presence = torch.compile(
            base.forward_features_and_presence, **compile_kwargs
        )
    elif callable(getattr(base, "forward_features", None)):
        base.forward_features = torch.compile(base.forward_features, **compile_kwargs)
    return model


def apply_presence_lut_gating(
    out_labels: torch.Tensor,
    scan_presence_max: torch.Tensor,
    presence_threshold: float,
    slab_z: int = 64,
) -> None:
    """Suppress absent foreground classes in-place with a single sync + slabbed uint8 LUT."""
    suppressed = scan_presence_max < float(presence_threshold)
    if not bool(suppressed.any()):
        return
    device = out_labels.device
    lut = torch.arange(256, device=device, dtype=torch.uint8)
    num_fg = min(int(suppressed.numel()), 255)
    fg_lut = lut[1 : 1 + num_fg]
    lut[1 : 1 + num_fg] = torch.where(suppressed[:num_fg], torch.zeros_like(fg_lut), fg_lut)
    d_out = int(out_labels.shape[0])
    for z_slab0 in range(0, d_out, slab_z):
        z_slab1 = min(d_out, z_slab0 + slab_z)
        out_labels[z_slab0:z_slab1] = lut[out_labels[z_slab0:z_slab1].long()]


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
    """Exact Proposition 1 feature-ring streaming inference (arXiv:2611.27630)."""
    base_model = getattr(model, "_orig_mod", model)
    seg_head: nn.Conv3d = base_model.seg_head
    feat_pres_fn = getattr(model, "forward_features_and_presence", None)
    feat_only_fn = getattr(model, "forward_features", None)
    has_presence = callable(feat_pres_fn)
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

    # Precompute FP32 GEMM head weights (C, F) and bias (C, 1) to bypass cuDNN conv2d autotuning.
    head_w = seg_head.weight.detach().float().reshape(int(num_classes), feat_channels)
    head_b = seg_head.bias.detach().float().unsqueeze(1) if seg_head.bias is not None else None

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
    gauss_ring = gauss.unsqueeze(1)
    work_cast = work.to(dtype=accum_dtype)
    yx_coords = [(y0, x0) for y0 in y_starts for x0 in x_starts]
    batch_n = max(1, int(sw_batch_size))
    next_zc = 0
    scan_presence_max: torch.Tensor | None = None

    with torch.inference_mode():
        for z_idx, z0 in enumerate(z_starts):
            ring_start = z0 % ring_size
            first_len = min(wd, ring_size - ring_start)
            rem_len = wd - first_len
            gauss_first = gauss_ring[:first_len]
            gauss_rem = gauss_ring[first_len:] if rem_len > 0 else None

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
                        feats, pres_logits = feat_pres_fn(batch_in)
                        win_probs = torch.sigmoid(pres_logits.float()).amax(dim=0)
                        scan_presence_max = (
                            win_probs
                            if scan_presence_max is None
                            else torch.maximum(scan_presence_max, win_probs)
                        )
                    else:
                        feats = feat_only_fn(batch_in)

                    feats_cast = feats.to(dtype=accum_dtype)
                    for b_idx, (y0, x0) in enumerate(chunk):
                        f_dhw = feats_cast[b_idx].permute(1, 0, 2, 3)
                        feat_ring[ring_start : ring_start + first_len, :, y0 : y0 + wh, x0 : x0 + ww].addcmul_(
                            f_dhw[:first_len], gauss_first
                        )
                        weight_ring[ring_start : ring_start + first_len, :, y0 : y0 + wh, x0 : x0 + ww].add_(
                            gauss_first
                        )
                        if rem_len > 0 and gauss_rem is not None:
                            feat_ring[0:rem_len, :, y0 : y0 + wh, x0 : x0 + ww].addcmul_(
                                f_dhw[first_len:], gauss_rem
                            )
                            weight_ring[0:rem_len, :, y0 : y0 + wh, x0 : x0 + ww].add_(gauss_rem)

            export_end_pad = z_starts[z_idx + 1] if (z_idx + 1 < len(z_starts)) else dp
            export_end_zc = min(d0, max(0, export_end_pad - p_d0))
            while next_zc < export_end_zc:
                zp = next_zc + p_d0
                slot = zp % ring_size
                denom = weight_ring[slot, :, p_h0 : p_h0 + h0, p_w0 : p_w0 + w0].float().clamp_min(1e-6)
                feat_slice = feat_ring[slot, :, p_h0 : p_h0 + h0, p_w0 : p_w0 + w0].float() / denom
                feat_ring[slot].zero_()
                weight_ring[slot].zero_()

                logits_flat = head_w @ feat_slice.reshape(feat_channels, -1)
                if head_b is not None:
                    logits_flat.add_(head_b)
                logits_slice = logits_flat.view(int(num_classes), h0, w0)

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
            apply_presence_lut_gating(out_labels, scan_presence_max, presence_threshold)

    return out_labels, scan_presence_max


__all__ = [
    "apply_presence_lut_gating",
    "compile_for_streaming",
    "streaming_feature_ring_inference",
    "supports_feature_ring_streaming",
]
