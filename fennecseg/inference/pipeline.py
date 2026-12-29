"""End-to-end GPU-resident 3D CT segmentation inference pipeline."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from fennecseg.inference.feature_ring import (
    streaming_feature_ring_inference,
    supports_feature_ring_streaming,
)
from fennecseg.inference.preprocess import (
    InferenceConfig,
    compute_body_bbox,
    compute_resampled_shape,
    needs_resampling,
    normalize_hu,
)
from fennecseg.inference.resample import (
    argmax_cropped_logits,
    resample_logits_slabwise_to_argmax,
)
from fennecseg.inference.sliding_window import sliding_window_inference
from fennecseg.io_utils import VolumeData
from fennecseg.registry import LoadedModel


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
        # Transfer raw array (e.g. int16 = half PCIe bandwidth), then cast to float32 on GPU.
        hu_tensor = torch.from_numpy(arr_contig).to(device=device).float()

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


__all__ = ["predict_array", "predict_volume"]
