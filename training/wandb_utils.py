"""Weights & Biases prediction table, error map, and model-artifact helpers for 3D CT segmentation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
    """Choose ``(z, y, x)`` indices maximizing foreground voxels on each orthogonal plane."""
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


def build_wandb_class_labels(label_map: Mapping[int, str]) -> dict[int, str]:
    """Ensure class label dictionary includes ``0: 'background'`` for W&B mask overlays."""
    labels = {int(k): str(v) for k, v in label_map.items()}
    labels.setdefault(0, "background")
    return labels


def build_wandb_class_set(label_map: Mapping[int, str]) -> Any:
    """Build a ``wandb.Classes`` registry from ``label_map`` for interactive Table masks."""
    import wandb

    labels = build_wandb_class_labels(label_map)
    return wandb.Classes([{"name": name, "id": cid} for cid, name in sorted(labels.items())])


def build_wandb_mask_image(
    bg_img: np.ndarray,
    class_set: Any,
    pred_mask: np.ndarray | None = None,
    true_mask: np.ndarray | None = None,
) -> Any:
    """Build a ``wandb.Image`` carrying an interactive prediction or ground-truth mask layer."""
    import wandb

    masks: dict[str, dict[str, Any]] = {}
    if pred_mask is not None:
        masks["prediction"] = {"mask_data": np.asarray(pred_mask, dtype=np.uint8)}
    if true_mask is not None:
        masks["ground_truth"] = {"mask_data": np.asarray(true_mask, dtype=np.uint8)}
    return wandb.Image(bg_img, classes=class_set, masks=masks)


def render_error_map_rgb(
    ct_u8: np.ndarray,
    gt_2d: np.ndarray,
    pred_2d: np.ndarray,
) -> np.ndarray:
    """Render error map over dimmed CT: red=FN (missed), cyan=FP (extra), amber=class confusion."""
    base = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.float32) * 0.65
    fn_mask = (gt_2d > 0) & (pred_2d == 0)
    fp_mask = (gt_2d == 0) & (pred_2d > 0)
    conf_mask = (gt_2d > 0) & (pred_2d > 0) & (gt_2d != pred_2d)

    out = base.copy()
    out[fn_mask] = 0.20 * base[fn_mask] + 0.80 * ERROR_FN_COLOR
    out[fp_mask] = 0.20 * base[fp_mask] + 0.80 * ERROR_FP_COLOR
    out[conf_mask] = 0.15 * base[conf_mask] + 0.85 * ERROR_CONF_COLOR
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def compute_slice_metrics(
    pred_2d: np.ndarray,
    gt_2d: np.ndarray,
    label_map: Mapping[int, str],
) -> dict[str, Any]:
    """Compute per-class 2D slice Dice (None when absent in both), macro mean Dice, and error counts."""
    fg_items = [(int(cid), str(name)) for cid, name in sorted(label_map.items()) if int(cid) > 0]
    per_class: dict[str, float | None] = {}
    present_dices: list[float] = []
    for cid, name in fg_items:
        p = pred_2d == cid
        g = gt_2d == cid
        p_sum = int(p.sum())
        g_sum = int(g.sum())
        if p_sum == 0 and g_sum == 0:
            per_class[name] = None
        elif p_sum == 0 or g_sum == 0:
            per_class[name] = 0.0
            present_dices.append(0.0)
        else:
            inter = int(np.count_nonzero(p & g))
            score = float(2.0 * inter / (p_sum + g_sum))
            per_class[name] = score
            present_dices.append(score)

    return {
        "mean_dice": float(np.mean(present_dices)) if present_dices else None,
        "fn_px": int(np.count_nonzero((gt_2d > 0) & (pred_2d == 0))),
        "fp_px": int(np.count_nonzero((gt_2d == 0) & (pred_2d > 0))),
        "conf_px": int(np.count_nonzero((gt_2d > 0) & (pred_2d > 0) & (gt_2d != pred_2d))),
        "per_class_dice": per_class,
    }


def extract_orthogonal_slice(
    vol_zyx: np.ndarray,
    plane: str,
    indices_zyx: tuple[int, int, int],
) -> tuple[np.ndarray, int]:
    """Slice a ``(Z, Y, X)`` volume along ``axial``, ``coronal``, or ``sagittal``."""
    z_idx, y_idx, x_idx = indices_zyx
    if plane == "axial":
        return vol_zyx[z_idx], z_idx
    if plane == "coronal":
        return vol_zyx[:, y_idx, :], y_idx
    if plane == "sagittal":
        return vol_zyx[:, :, x_idx], x_idx
    raise ValueError(f"Unsupported plane {plane!r}. Expected 'axial', 'coronal', or 'sagittal'.")


def build_wandb_predictions_table(
    images_b1dhw: torch.Tensor,
    targets_bdhw: torch.Tensor,
    preds_bdhw: torch.Tensor,
    label_map: Mapping[int, str],
    max_samples: int = 2,
    step: int | None = None,
    planes: Sequence[str] = ("axial",),
    sample_ids: Sequence[str] | None = None,
) -> Any | None:
    """Build a sortable ``wandb.Table`` with raw CT, interactive GT & Pred masks, Error Map, and per-class Dice."""
    try:
        import wandb
    except ImportError:
        return None

    fg_items = [(int(cid), str(name)) for cid, name in sorted(label_map.items()) if int(cid) > 0]
    class_set = build_wandb_class_set(label_map)
    columns = [
        "id",
        "step",
        "plane",
        "slice_idx",
        "raw_ct",
        "ground_truth",
        "prediction",
        "error_map",
        "mean_dice",
        "fn_px",
        "fp_px",
        "conf_px",
        *(f"dice_{name}" for _, name in fg_items),
    ]

    img_np = images_b1dhw.detach().cpu().float().numpy()
    gt_np = targets_bdhw.detach().cpu().numpy()
    pred_np = preds_bdhw.detach().cpu().numpy()

    batch_n = min(int(img_np.shape[0]), max(1, int(max_samples)))
    rows_with_sort: list[tuple[float, list[Any]]] = []
    for idx in range(batch_n):
        vol_ct = img_np[idx, 0] if img_np.ndim == 5 else img_np[idx]
        vol_gt = gt_np[idx]
        vol_pred = pred_np[idx]
        indices_zyx = select_richest_slice_indices(vol_gt, vol_pred)
        base_id = sample_ids[idx] if sample_ids and idx < len(sample_ids) else f"val_sample_{idx}"

        for plane in planes:
            ct_2d, slice_idx = extract_orthogonal_slice(vol_ct, plane, indices_zyx)
            gt_2d, _ = extract_orthogonal_slice(vol_gt, plane, indices_zyx)
            pred_2d, _ = extract_orthogonal_slice(vol_pred, plane, indices_zyx)

            ct_u8 = normalize_slice_to_uint8(ct_2d)
            gt_u8 = np.clip(gt_2d, 0, 255).astype(np.uint8)
            pred_u8 = np.clip(pred_2d, 0, 255).astype(np.uint8)
            err_rgb = render_error_map_rgb(ct_u8, gt_u8, pred_u8)

            metrics = compute_slice_metrics(pred_u8, gt_u8, label_map)
            row_id = f"{base_id}_{plane}" if len(planes) > 1 else base_id
            row: list[Any] = [
                row_id,
                int(step) if step is not None else 0,
                plane,
                int(slice_idx),
                wandb.Image(ct_u8),
                build_wandb_mask_image(ct_u8, class_set, true_mask=gt_u8),
                build_wandb_mask_image(ct_u8, class_set, pred_mask=pred_u8),
                wandb.Image(err_rgb),
                metrics["mean_dice"],
                metrics["fn_px"],
                metrics["fp_px"],
                metrics["conf_px"],
                *(metrics["per_class_dice"][name] for _, name in fg_items),
            ]
            sort_key = float(metrics["mean_dice"]) if metrics["mean_dice"] is not None else 2.0
            rows_with_sort.append((sort_key, row))

    rows_with_sort.sort(key=lambda item: item[0])
    return wandb.Table(columns=columns, data=[row for _, row in rows_with_sort])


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
    label_map: Mapping[int, str],
    run_id: str | None = None,
    project: str = "lynxseg",
    entity: str | None = None,
    extra_summary: Mapping[str, Any] | None = None,
    per_case_rows: list[Mapping[str, Any]] | None = None,
    visual_case_entries: list[Mapping[str, Any]] | None = None,
) -> bool:
    """Log full-volume test evaluation metrics, tables, and interactive visual predictions table to W&B."""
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
        struct_data.sort(key=lambda r: float(r[5]) if r[5] is not None else 2.0)
        log_payload: dict[str, Any] = {
            "test/per_structure_table": wandb.Table(columns=struct_cols, data=struct_data),
        }

        if per_case_rows:
            case_cols = ["case_id", "rank_tag", "mean_dice", "nsd_2mm", "nsd_3mm", "absent_fp", "infer_s"]
            sorted_cases = sorted(
                per_case_rows,
                key=lambda r: float(r["mean_dice"]) if r.get("mean_dice") is not None else 2.0,
            )
            case_data = [[row.get(col) for col in case_cols] for row in sorted_cases]
            log_payload["test/per_case_table"] = wandb.Table(columns=case_cols, data=case_data)
            dices = [float(r["mean_dice"]) for r in sorted_cases if r.get("mean_dice") is not None]
            if dices:
                arr = np.asarray(dices, dtype=np.float64)
                run.summary["test/case_dice_median"] = float(np.median(arr))
                run.summary["test/case_dice_q25"] = float(np.percentile(arr, 25))
                run.summary["test/case_dice_q75"] = float(np.percentile(arr, 75))
                run.summary["test/case_dice_min"] = float(np.min(arr))
                run.summary["test/case_dice_max"] = float(np.max(arr))

        if visual_case_entries:
            fg_items = [(int(cid), str(name)) for cid, name in sorted(label_map.items()) if int(cid) > 0]
            class_set = build_wandb_class_set(label_map)
            vis_cols = [
                "case_id",
                "rank_tag",
                "plane",
                "slice_idx",
                "raw_ct",
                "ground_truth",
                "prediction",
                "error_map",
                "mean_dice",
                "nsd_2mm",
                "nsd_3mm",
                "absent_fp",
                "infer_s",
                *(f"dice_{name}" for _, name in fg_items),
            ]
            vis_rows: list[tuple[float, list[Any]]] = []
            for entry in visual_case_entries:
                ct_u8 = normalize_slice_to_uint8(entry["ct_2d"])
                gt_u8 = np.clip(entry["gt_2d"], 0, 255).astype(np.uint8)
                pred_u8 = np.clip(entry["pred_2d"], 0, 255).astype(np.uint8)
                err_rgb = render_error_map_rgb(ct_u8, gt_u8, pred_u8)
                per_org = entry.get("per_class_dice", {})
                row = [
                    str(entry["case_id"]),
                    str(entry.get("rank_tag", "")),
                    str(entry.get("plane", "axial")),
                    int(entry.get("slice_idx", 0)),
                    wandb.Image(ct_u8),
                    build_wandb_mask_image(ct_u8, class_set, true_mask=gt_u8),
                    build_wandb_mask_image(ct_u8, class_set, pred_mask=pred_u8),
                    wandb.Image(err_rgb),
                    entry.get("mean_dice"),
                    entry.get("nsd_2mm"),
                    entry.get("nsd_3mm"),
                    entry.get("absent_fp"),
                    entry.get("infer_s"),
                    *(per_org.get(name) for _, name in fg_items),
                ]
                sort_val = float(entry["mean_dice"]) if entry.get("mean_dice") is not None else 2.0
                vis_rows.append((sort_val, row))
            vis_rows.sort(key=lambda item: item[0])
            log_payload["test/predictions_table"] = wandb.Table(
                columns=vis_cols,
                data=[row for _, row in vis_rows],
            )

        run.log(log_payload)
        return True
    finally:
        if owns_run:
            run.finish(exit_code=0)


__all__ = [
    "ERROR_CONF_COLOR",
    "ERROR_FN_COLOR",
    "ERROR_FP_COLOR",
    "build_wandb_class_labels",
    "build_wandb_class_set",
    "build_wandb_mask_image",
    "build_wandb_predictions_table",
    "compute_slice_metrics",
    "extract_orthogonal_slice",
    "log_test_eval_to_wandb",
    "log_wandb_checkpoint_artifact",
    "normalize_slice_to_uint8",
    "render_error_map_rgb",
    "select_richest_axial_index",
    "select_richest_slice_indices",
]
