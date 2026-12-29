"""Weights & Biases visual overlay and model-artifact helpers for 3D CT segmentation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

CLASS_COLOR_PALETTE: np.ndarray = np.array(
    [
        [0, 0, 0],
        [230, 57, 70],
        [29, 130, 210],
        [42, 157, 143],
        [233, 196, 106],
        [244, 162, 97],
        [155, 93, 229],
        [0, 187, 249],
        [241, 91, 181],
        [138, 201, 38],
        [255, 190, 11],
        [131, 56, 236],
        [255, 0, 110],
        [58, 134, 255],
        [6, 214, 160],
        [255, 107, 107],
        [78, 205, 196],
        [199, 125, 255],
        [255, 159, 28],
        [46, 196, 182],
        [231, 29, 54],
        [114, 9, 183],
        [67, 97, 238],
        [76, 201, 240],
        [181, 23, 158],
        [144, 190, 109],
        [249, 199, 79],
    ],
    dtype=np.uint8,
)

ERROR_FN_COLOR = np.array([255, 65, 54], dtype=np.float32)
ERROR_FP_COLOR = np.array([0, 195, 255], dtype=np.float32)
ERROR_CONF_COLOR = np.array([255, 210, 0], dtype=np.float32)


def normalize_slice_to_uint8(slice_2d: np.ndarray) -> np.ndarray:
    """Scale a 2D CT slice (raw HU or z-scored) into a high-contrast ``uint8`` grayscale image."""
    arr = np.asarray(slice_2d, dtype=np.float32)
    lo, hi = np.percentile(arr, (1.0, 99.0))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return np.rint(scaled * 255.0).astype(np.uint8)


def select_richest_slice_indices(
    gt_zyx: np.ndarray,
    pred_zyx: np.ndarray | None = None,
) -> tuple[int, int, int]:
    """Choose (z, y, x) indices maximizing foreground voxels on each orthogonal plane."""
    source = gt_zyx if int((gt_zyx > 0).sum()) > 0 else pred_zyx
    if source is None or int((source > 0).sum()) == 0:
        return (int(gt_zyx.shape[0] // 2), int(gt_zyx.shape[1] // 2), int(gt_zyx.shape[2] // 2))
    fg = source > 0
    z_idx = int(np.argmax(fg.sum(axis=(1, 2))))
    y_idx = int(np.argmax(fg.sum(axis=(0, 2))))
    x_idx = int(np.argmax(fg.sum(axis=(0, 1))))
    return (z_idx, y_idx, x_idx)


def select_richest_axial_index(gt_zyx: np.ndarray, pred_zyx: np.ndarray | None = None) -> int:
    """Choose the Z slice with the highest foreground voxel count (falling back to mid-slice)."""
    return select_richest_slice_indices(gt_zyx, pred_zyx)[0]


def class_color_for_id(class_id: int) -> np.ndarray:
    """Return a consistent RGB uint8 color for a foreground class ID."""
    if class_id <= 0:
        return CLASS_COLOR_PALETTE[0]
    palette_n = CLASS_COLOR_PALETTE.shape[0] - 1
    return CLASS_COLOR_PALETTE[1 + ((class_id - 1) % palette_n)]


def compute_mask_contour(mask_2d: np.ndarray) -> np.ndarray:
    """Compute a 1-pixel binary boundary mask for any foreground label transition."""
    padded = np.pad(mask_2d, 1, mode="edge")
    center = mask_2d
    diff = (
        (center != padded[:-2, 1:-1])
        | (center != padded[2:, 1:-1])
        | (center != padded[1:-1, :-2])
        | (center != padded[1:-1, 2:])
    )
    return (center > 0) & diff


def render_mask_overlay_rgb(
    ct_u8: np.ndarray,
    mask_2d: np.ndarray,
    alpha: float = 0.28,
) -> np.ndarray:
    """Render a 2D CT slice with semi-transparent class fills and crisp 1px contours."""
    base = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.float32)
    out = base.copy()
    fg_ids = [int(cid) for cid in np.unique(mask_2d) if int(cid) > 0]
    if not fg_ids:
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    contour = compute_mask_contour(mask_2d)
    for cid in fg_ids:
        color = class_color_for_id(cid).astype(np.float32)
        region = mask_2d == cid
        out[region] = (1.0 - alpha) * base[region] + alpha * color
        edge = region & contour
        out[edge] = color
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def render_error_map_rgb(
    ct_u8: np.ndarray,
    gt_2d: np.ndarray,
    pred_2d: np.ndarray,
) -> np.ndarray:
    """Render error map: red=FN (missed), cyan=FP (extra), amber=class confusion."""
    base = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.float32) * 0.65
    fn_mask = (gt_2d > 0) & (pred_2d == 0)
    fp_mask = (gt_2d == 0) & (pred_2d > 0)
    conf_mask = (gt_2d > 0) & (pred_2d > 0) & (gt_2d != pred_2d)

    out = base.copy()
    out[fn_mask] = 0.20 * base[fn_mask] + 0.80 * ERROR_FN_COLOR
    out[fp_mask] = 0.20 * base[fp_mask] + 0.80 * ERROR_FP_COLOR
    out[conf_mask] = 0.15 * base[conf_mask] + 0.85 * ERROR_CONF_COLOR
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def render_triplane_review_grid(
    ct_zyx: np.ndarray,
    gt_zyx: np.ndarray,
    pred_zyx: np.ndarray,
    alpha: float = 0.28,
    upscale: int = 2,
    border_px: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a 3-plane x 4-column RGB review grid: CT | GT | Prediction | Error Map."""
    z_idx, y_idx, x_idx = select_richest_slice_indices(gt_zyx, pred_zyx)
    planes = (
        (ct_zyx[z_idx], gt_zyx[z_idx], pred_zyx[z_idx]),
        (ct_zyx[:, y_idx, :], gt_zyx[:, y_idx, :], pred_zyx[:, y_idx, :]),
        (ct_zyx[:, :, x_idx], gt_zyx[:, :, x_idx], pred_zyx[:, :, x_idx]),
    )
    rows: list[np.ndarray] = []
    scale = max(1, int(upscale))
    for ct_2d, gt_2d, pred_2d in planes:
        ct_u8 = normalize_slice_to_uint8(ct_2d)
        ct_rgb = np.stack([ct_u8, ct_u8, ct_u8], axis=-1)
        gt_rgb = render_mask_overlay_rgb(ct_u8, gt_2d, alpha=alpha)
        pred_rgb = render_mask_overlay_rgb(ct_u8, pred_2d, alpha=alpha)
        err_rgb = render_error_map_rgb(ct_u8, gt_2d, pred_2d)

        sep = np.full((ct_u8.shape[0], border_px, 3), 255, dtype=np.uint8)
        row = np.concatenate([ct_rgb, sep, gt_rgb, sep, pred_rgb, sep, err_rgb], axis=1)
        if scale > 1:
            row = np.repeat(np.repeat(row, scale, axis=0), scale, axis=1)
        rows.append(row)

    max_w = max(r.shape[1] for r in rows)
    padded_rows: list[np.ndarray] = []
    h_sep = np.full((border_px * scale, max_w, 3), 255, dtype=np.uint8)
    for idx, row in enumerate(rows):
        if row.shape[1] < max_w:
            pad_w = max_w - row.shape[1]
            row = np.pad(row, ((0, 0), (0, pad_w), (0, 0)), mode="constant", constant_values=0)
        padded_rows.append(row)
        if idx < len(rows) - 1:
            padded_rows.append(h_sep)

    grid = np.concatenate(padded_rows, axis=0)
    stats = {
        "z": z_idx,
        "y": y_idx,
        "x": x_idx,
        "fn_px": int(((gt_zyx > 0) & (pred_zyx == 0)).sum()),
        "fp_px": int(((gt_zyx == 0) & (pred_zyx > 0)).sum()),
        "conf_px": int(((gt_zyx > 0) & (pred_zyx > 0) & (gt_zyx != pred_zyx)).sum()),
        "gt_classes": [int(c) for c in np.unique(gt_zyx) if int(c) > 0],
        "pred_classes": [int(c) for c in np.unique(pred_zyx) if int(c) > 0],
    }
    return grid, stats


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


def build_wandb_error_grid_images(
    images_b1dhw: torch.Tensor,
    targets_bdhw: torch.Tensor,
    preds_bdhw: torch.Tensor,
    label_map: Mapping[int, str],
    max_samples: int = 2,
    step: int | None = None,
    alpha: float = 0.28,
    upscale: int = 2,
) -> list[Any]:
    """Build 3-plane x 4-column review grids (CT | GT | Pred | Error Map) for W&B Media."""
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
        grid_rgb, stats = render_triplane_review_grid(vol_ct, vol_gt, vol_pred, alpha=alpha, upscale=upscale)
        present_ids = sorted(set(stats["gt_classes"]) | set(stats["pred_classes"]))
        present_names = [cls_labels.get(cid, str(cid)) for cid in present_ids[:6]]
        class_summary = ",".join(present_names) if present_names else "none"
        prefix = f"step={step} " if step is not None else ""
        caption = (
            f"{prefix}sample={idx} (z={stats['z']},y={stats['y']},x={stats['x']}) "
            f"| rows: Axial/Coronal/Sagittal | cols: CT | GT | Pred | Err(R=FN,C=FP,Y=Conf) "
            f"| FN={stats['fn_px']} FP={stats['fp_px']} Conf={stats['conf_px']} | cls={class_summary}"
        )
        out_images.append(wandb.Image(grid_rgb, caption=caption))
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


def log_test_eval_to_wandb(
    raw_summary: Mapping[str, Any],
    gated_summary: Mapping[str, Any],
    task_name: str,
    run_id: str | None = None,
    project: str = "lynxseg",
    entity: str | None = None,
    extra_summary: Mapping[str, Any] | None = None,
    per_case_rows: list[Mapping[str, Any]] | None = None,
    qualitative_images: list[tuple[str, np.ndarray]] | None = None,
) -> bool:
    """Log full-volume test evaluation metrics, tables, and best/median/worst grids to W&B."""
    try:
        import wandb
    except ImportError:
        return False

    init_kwargs: dict[str, Any] = {"project": project}
    if entity:
        init_kwargs["entity"] = entity
    if run_id:
        init_kwargs.update({"id": run_id, "resume": "must"})
    else:
        init_kwargs["name"] = f"{task_name}-test-eval"
        init_kwargs["job_type"] = "eval"

    owns_run = wandb.run is None
    run = wandb.init(**init_kwargs) if owns_run else wandb.run
    if run is None:
        return False

    try:
        raw_ov = raw_summary.get("overall", {})
        gate_ov = gated_summary.get("overall", {})
        summary_updates: dict[str, Any] = {
            "test/num_scans": int(gated_summary.get("num_scans", 0)),
            "test/included_structures": int(gated_summary.get("included_structure_count", 0)),
            "test/raw_dice": raw_ov.get("dice"),
            "test/raw_nsd_2mm": raw_ov.get("nsd_2mm"),
            "test/raw_nsd_3mm": raw_ov.get("nsd_3mm"),
            "test/gated_dice": gate_ov.get("dice"),
            "test/gated_nsd_2mm": gate_ov.get("nsd_2mm"),
            "test/gated_nsd_3mm": gate_ov.get("nsd_3mm"),
        }
        if extra_summary:
            for key, val in extra_summary.items():
                summary_updates[f"test/{key}"] = val
        for key, val in summary_updates.items():
            run.summary[key] = val

        # Per-structure table (raw vs gated).
        struct_cols = [
            "structure",
            "class_id",
            "scans",
            "included",
            "raw_dice",
            "gated_dice",
            "gated_dice_std",
            "gated_nsd_2mm",
            "gated_nsd_3mm",
        ]
        struct_data: list[list[Any]] = []
        raw_ps = raw_summary.get("per_structure", {})
        gate_ps = gated_summary.get("per_structure", {})
        for name, ginfo in gate_ps.items():
            rinfo = raw_ps.get(name, {})
            struct_data.append(
                [
                    name,
                    int(ginfo.get("class_id", 0)),
                    int(ginfo.get("scans", 0)),
                    bool(ginfo.get("included_in_mean", True)),
                    rinfo.get("dice"),
                    ginfo.get("dice"),
                    ginfo.get("dice_std"),
                    ginfo.get("nsd_2mm"),
                    ginfo.get("nsd_3mm"),
                ]
            )
        log_payload: dict[str, Any] = {
            "test/per_structure_table": wandb.Table(columns=struct_cols, data=struct_data),
        }

        if per_case_rows:
            case_cols = ["case_id", "rank_tag", "mean_dice", "nsd_2mm", "nsd_3mm", "absent_fp", "infer_s"]
            case_data = [[row.get(col) for col in case_cols] for row in per_case_rows]
            log_payload["test/per_case_table"] = wandb.Table(columns=case_cols, data=case_data)
            dices = [float(r["mean_dice"]) for r in per_case_rows if r.get("mean_dice") is not None]
            if dices:
                arr = np.asarray(dices, dtype=np.float64)
                run.summary["test/case_dice_median"] = float(np.median(arr))
                run.summary["test/case_dice_q25"] = float(np.percentile(arr, 25))
                run.summary["test/case_dice_q75"] = float(np.percentile(arr, 75))
                run.summary["test/case_dice_min"] = float(np.min(arr))
                run.summary["test/case_dice_max"] = float(np.max(arr))

        if qualitative_images:
            log_payload["test/qualitative_review_grids"] = [
                wandb.Image(img_rgb, caption=cap) for cap, img_rgb in qualitative_images
            ]

        run.log(log_payload)
        return True
    finally:
        if owns_run:
            run.finish(exit_code=0)


__all__ = [
    "CLASS_COLOR_PALETTE",
    "ERROR_CONF_COLOR",
    "ERROR_FN_COLOR",
    "ERROR_FP_COLOR",
    "build_wandb_class_labels",
    "build_wandb_error_grid_images",
    "build_wandb_segmentation_images",
    "class_color_for_id",
    "compute_mask_contour",
    "log_test_eval_to_wandb",
    "log_wandb_checkpoint_artifact",
    "normalize_slice_to_uint8",
    "render_error_map_rgb",
    "render_mask_overlay_rgb",
    "render_triplane_review_grid",
    "select_richest_axial_index",
    "select_richest_slice_indices",
]
