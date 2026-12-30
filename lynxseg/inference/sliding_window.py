"""GPU-resident Gaussian-weighted 3D sliding-window inference fallback."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from lynxseg.inference.preprocess import GAUSSIAN_MIN_WEIGHT

GAUSSIAN_CACHE_MAX_SIZE = 16
GAUSSIAN_WEIGHT_CACHE: OrderedDict[tuple[tuple[int, int, int], float, str, torch.dtype], torch.Tensor] = OrderedDict()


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
        GAUSSIAN_WEIGHT_CACHE.move_to_end(key)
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
    if len(GAUSSIAN_WEIGHT_CACHE) > GAUSSIAN_CACHE_MAX_SIZE:
        GAUSSIAN_WEIGHT_CACHE.popitem(last=False)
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


__all__ = [
    "GAUSSIAN_WEIGHT_CACHE",
    "compute_tile_starts",
    "get_gaussian_weight_map",
    "sliding_window_inference",
]
