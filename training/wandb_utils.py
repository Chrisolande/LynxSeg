"""Weights & Biases visual overlay and model-artifact helpers for 3D CT segmentation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch


def normalize_slice_to_uint8(slice_2d: np.ndarray) -> np.ndarray:
    """Scale a 2D CT slice (raw HU or z-scored) into a high-contrast ``uint8`` grayscale image."""
    arr = np.asarray(slice_2d, dtype=np.float32)
    lo, hi = np.percentile(arr, (1.0, 99.0))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return np.rint(scaled * 255.0).astype(np.uint8)


def select_richest_axial_index(gt_zyx: np.ndarray, pred_zyx: np.ndarray | None = None) -> int:
    """Choose the Z slice with the highest foreground voxel count (falling back to mid-slice)."""
    fg_counts = (gt_zyx > 0).sum(axis=(1, 2))
    if int(fg_counts.max()) > 0:
        return int(np.argmax(fg_counts))
    if pred_zyx is not None:
        pred_counts = (pred_zyx > 0).sum(axis=(1, 2))
        if int(pred_counts.max()) > 0:
            return int(np.argmax(pred_counts))
    return int(gt_zyx.shape[0] // 2)


def build_wandb_class_labels(label_map: Mapping[int, str]) -> dict[int, str]:
    """Ensure class label dictionary includes ``0: 'background'`` for W&B mask overlays."""
    labels = {int(k): str(v) for k, v in label_map.items()}
    labels.setdefault(0, "background")
    return labels


def build_wandb_segmentation_images(
    images_b1dhw: torch.Tensor,
    targets_bdhw: torch.Tensor,
    preds_bdhw: torch.Tensor,
    label_map: Mapping[int, str],
    max_samples: int = 2,
    step: int | None = None,
) -> list[Any]:
    """Build interactive ``wandb.Image`` overlays with Ground Truth and Prediction masks."""
    try:
        import wandb
    except ImportError:
        return []

    cls_labels = build_wandb_class_labels(label_map)
    img_np = images_b1dhw.detach().cpu().float().numpy()
    gt_np = targets_bdhw.detach().cpu().numpy()
    pred_np = preds_bdhw.detach().cpu().numpy()

    batch_n = min(int(img_np.shape[0]), max(1, int(max_samples)))
    out_images: list[Any] = []
    for idx in range(batch_n):
        vol_ct = img_np[idx, 0] if img_np.ndim == 5 else img_np[idx]
        vol_gt = gt_np[idx]
        vol_pred = pred_np[idx]
        z_idx = select_richest_axial_index(vol_gt, vol_pred)
        ct_u8 = normalize_slice_to_uint8(vol_ct[z_idx])
        gt_u8 = np.clip(vol_gt[z_idx], 0, 255).astype(np.uint8)
        pred_u8 = np.clip(vol_pred[z_idx], 0, 255).astype(np.uint8)

        caption = f"val_sample_{idx} z={z_idx}" if step is None else f"step={step} sample={idx} z={z_idx}"
        out_images.append(
            wandb.Image(
                ct_u8,
                caption=caption,
                masks={
                    "predictions": {"mask_data": pred_u8, "class_labels": cls_labels},
                    "ground_truth": {"mask_data": gt_u8, "class_labels": cls_labels},
                },
            )
        )
    return out_images


def log_wandb_checkpoint_artifact(
    ckpt_path: Path,
    task_name: str,
    step: int,
    aliases: tuple[str, ...] = ("latest",),
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Log a model checkpoint file as a versioned W&B Model Artifact."""
    try:
        import wandb
    except ImportError:
        return False

    if wandb.run is None or not ckpt_path.is_file():
        return False

    meta = {"task": task_name, "step": int(step)}
    if metadata:
        meta.update(metadata)
    artifact = wandb.Artifact(name=f"lynxseg-{task_name}", type="model", metadata=meta)
    artifact.add_file(str(ckpt_path), name=ckpt_path.name)
    wandb.run.log_artifact(artifact, aliases=list(aliases))
    print(f"[wandb-artifact] logged {ckpt_path.name} ({', '.join(aliases)}) at step {step}", flush=True)
    return True


__all__ = [
    "build_wandb_class_labels",
    "build_wandb_segmentation_images",
    "log_wandb_checkpoint_artifact",
    "normalize_slice_to_uint8",
    "select_richest_axial_index",
]
