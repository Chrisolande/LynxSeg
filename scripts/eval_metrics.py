"""Per-structure 3D Dice and Normalised Surface Dice (NSD) evaluator.

Computes 3D Dice and NSD at configurable physical tolerances (default 2.0 mm
and 3.0 mm) across CT segmentation predictions and ground-truth labels.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fennecseg.io_utils import read_volume, strip_known_suffix
from training.dataset import (
    DEFAULT_SPLIT_SEED,
    DEFAULT_VAL_HOLDOUT,
    TaskSpec,
    discover_totalseg_cases,
    load_case_label,
    load_task_spec,
)

DEFAULT_TASKS_YAML = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"
DEFAULT_TOLERANCES_MM: tuple[float, ...] = (2.0, 3.0)


def compute_binary_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float | None:
    """Compute 3D Dice score for a pair of binary masks.

    Returns ``None`` if both masks are empty (skipped per protocol).
    """
    pred_sum = int(np.count_nonzero(pred_mask))
    gt_sum = int(np.count_nonzero(gt_mask))
    if pred_sum == 0 and gt_sum == 0:
        return None
    if pred_sum == 0 or gt_sum == 0:
        return 0.0
    intersection = int(np.count_nonzero(np.logical_and(pred_mask, gt_mask)))
    return float((2.0 * intersection) / (pred_sum + gt_sum))


def extract_surface_mask(mask: np.ndarray) -> np.ndarray:
    """Extract 1-voxel-thick 3D surface mask using binary erosion (6-connectivity)."""
    from scipy.ndimage import binary_erosion, generate_binary_structure

    bool_mask = np.asarray(mask, dtype=bool)
    if not np.any(bool_mask):
        return np.zeros_like(bool_mask, dtype=bool)
    structure = generate_binary_structure(rank=bool_mask.ndim, connectivity=1)
    eroded = binary_erosion(bool_mask, structure=structure, border_value=0)
    return np.logical_and(bool_mask, np.logical_not(eroded))


def compute_surface_distances(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_zyx: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute physical surface-to-surface distances in mm via SciPy EDT.

    Returns ``(dists_pred_to_gt, dists_gt_to_pred)``.
    """
    from scipy.ndimage import distance_transform_edt

    spacing = tuple(float(s) for s in spacing_zyx)
    if len(spacing) != 3 or any(s <= 0 for s in spacing):
        raise ValueError(f"spacing_zyx must contain 3 positive floats, got {spacing_zyx}.")

    pred_surface = extract_surface_mask(pred_mask)
    gt_surface = extract_surface_mask(gt_mask)

    if not np.any(pred_surface) and not np.any(gt_surface):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    if not np.any(pred_surface):
        return np.empty(0, dtype=np.float64), np.full(int(np.count_nonzero(gt_surface)), np.inf, dtype=np.float64)
    if not np.any(gt_surface):
        return np.full(int(np.count_nonzero(pred_surface)), np.inf, dtype=np.float64), np.empty(0, dtype=np.float64)

    dt_gt = distance_transform_edt(np.logical_not(gt_surface), sampling=spacing)
    dt_pred = distance_transform_edt(np.logical_not(pred_surface), sampling=spacing)
    dists_pred_to_gt = dt_gt[pred_surface]
    dists_gt_to_pred = dt_pred[gt_surface]
    return dists_pred_to_gt, dists_gt_to_pred


def compute_binary_nsd(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_zyx: Sequence[float],
    tolerance_mm: float,
    precomputed_distances: tuple[np.ndarray, np.ndarray] | None = None,
) -> float | None:
    """Compute Normalised Surface Dice (NSD) at ``tolerance_mm`` via MONAI.

    Returns ``None`` if both masks are empty.
    """
    pred_any = bool(np.any(pred_mask))
    gt_any = bool(np.any(gt_mask))
    if not pred_any and not gt_any:
        return None
    if not pred_any or not gt_any:
        return 0.0

    if precomputed_distances is not None:
        dists_pred_to_gt, dists_gt_to_pred = precomputed_distances
        total_surface = dists_pred_to_gt.size + dists_gt_to_pred.size
        if total_surface == 0:
            return None
        within_pred = int(np.count_nonzero(dists_pred_to_gt <= tolerance_mm))
        within_gt = int(np.count_nonzero(dists_gt_to_pred <= tolerance_mm))
        return float((within_pred + within_gt) / total_surface)

    import torch
    from monai.metrics import compute_surface_dice

    y_pred = torch.from_numpy(np.asarray(pred_mask, dtype=bool))[None, None]
    y = torch.from_numpy(np.asarray(gt_mask, dtype=bool))[None, None]
    score = compute_surface_dice(
        y_pred=y_pred,
        y=y,
        class_thresholds=[float(tolerance_mm)],
        include_background=True,
        distance_metric="euclidean",
        spacing=tuple(float(s) for s in spacing_zyx),
    )
    return float(score.item())


def format_tolerance_key(tolerance_mm: float) -> str:
    """Format a numeric tolerance (e.g., 2.0) into a stable metric key (e.g., ``nsd_2mm``)."""
    if float(tolerance_mm).is_integer():
        return f"nsd_{int(tolerance_mm)}mm"
    cleaned = str(tolerance_mm).replace(".", "p")
    return f"nsd_{cleaned}mm"


def evaluate_scan_pair(
    pred_label: np.ndarray,
    gt_label: np.ndarray,
    spacing_zyx: Sequence[float],
    label_map: Mapping[int, str],
    tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM,
    crop_to_union: bool = True,
) -> dict[int, dict[str, float | None]]:
    """Evaluate Dice and NSD for every foreground structure in a single scan pair.

    Skips ``(scan, structure)`` pairs where both prediction and ground truth are empty.
    """
    if pred_label.shape != gt_label.shape:
        raise ValueError(
            f"Shape mismatch between prediction {pred_label.shape} and ground truth {gt_label.shape}."
        )

    results: dict[int, dict[str, float | None]] = {}
    for class_id in sorted(label_map.keys()):
        if class_id == 0:
            continue
        pred_mask = pred_label == class_id
        gt_mask = gt_label == class_id
        pred_any = bool(np.any(pred_mask))
        gt_any = bool(np.any(gt_mask))
        if not pred_any and not gt_any:
            continue

        metrics: dict[str, float | None] = {}
        if not pred_any or not gt_any:
            metrics["dice"] = 0.0
            for tol in tolerances_mm:
                metrics[format_tolerance_key(tol)] = 0.0
            results[class_id] = metrics
            continue

        if crop_to_union:
            union = np.logical_or(pred_mask, gt_mask)
            coords = np.nonzero(union)
            slices = tuple(
                slice(max(0, int(c.min()) - 1), min(pred_label.shape[axis], int(c.max()) + 2))
                for axis, c in enumerate(coords)
            )
            sub_pred = pred_mask[slices]
            sub_gt = gt_mask[slices]
        else:
            sub_pred = pred_mask
            sub_gt = gt_mask

        metrics["dice"] = compute_binary_dice(sub_pred, sub_gt)
        if tolerances_mm:
            surface_dists = compute_surface_distances(sub_pred, sub_gt, spacing_zyx)
            for tol in tolerances_mm:
                metrics[format_tolerance_key(tol)] = compute_binary_nsd(
                    sub_pred,
                    sub_gt,
                    spacing_zyx,
                    tolerance_mm=float(tol),
                    precomputed_distances=surface_dists,
                )
        results[class_id] = metrics
    return results


def aggregate_dataset_metrics(
    per_scan_results: Sequence[Mapping[str, Any]],
    label_map: Mapping[int, str],
    tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM,
    exclude_names: Sequence[str] | None = None,
    min_gt_scans: int = 1,
) -> dict[str, Any]:
    """Aggregate per-scan metrics into unweighted mean across structures.

    Structures listed in ``exclude_names`` or appearing in fewer than
    ``min_gt_scans`` scans are reported in ``per_structure`` but excluded from
    ``overall``.
    """
    excluded = set(exclude_names or ())
    metric_keys = ["dice"] + [format_tolerance_key(t) for t in tolerances_mm]
    buckets: dict[int, dict[str, list[float]]] = {
        cid: {k: [] for k in metric_keys}
        for cid in sorted(label_map.keys())
        if cid != 0
    }
    scan_counts: dict[int, int] = {cid: 0 for cid in buckets}

    for entry in per_scan_results:
        scan_metrics = entry["metrics"]
        for cid, values in scan_metrics.items():
            if cid not in buckets:
                continue
            scan_counts[cid] += 1
            for key in metric_keys:
                val = values.get(key)
                if val is not None:
                    buckets[cid][key].append(float(val))

    per_structure: dict[str, dict[str, Any]] = {}
    overall_lists: dict[str, list[float]] = {k: [] for k in metric_keys}
    included_structures: list[str] = []

    for cid in sorted(buckets.keys()):
        name = label_map[cid]
        count = scan_counts[cid]
        included = name not in excluded and count >= min_gt_scans
        struct_summary: dict[str, Any] = {
            "class_id": int(cid),
            "scans": int(count),
            "included_in_mean": bool(included),
        }
        for key in metric_keys:
            vals = buckets[cid][key]
            mean_val = float(np.mean(vals)) if vals else None
            std_val = float(np.std(vals)) if vals else None
            struct_summary[key] = mean_val
            struct_summary[f"{key}_std"] = std_val
            if included and mean_val is not None:
                overall_lists[key].append(mean_val)
        per_structure[name] = struct_summary
        if included:
            included_structures.append(name)

    overall: dict[str, Any] = {
        key: (float(np.mean(vals)) if vals else None)
        for key, vals in overall_lists.items()
    }
    overall["num_structures"] = len(included_structures)
    return {
        "num_scans": len(per_scan_results),
        "included_structure_count": len(included_structures),
        "included_structures": included_structures,
        "excluded_structures": sorted(excluded),
        "overall": overall,
        "per_structure": per_structure,
    }


def find_prediction_file(pred_dir: Path, case_id: str) -> Path | None:
    """Locate a prediction file matching ``case_id`` inside ``pred_dir``."""
    candidates = [
        pred_dir / f"{case_id}.nii.gz",
        pred_dir / f"{case_id}.nii",
        pred_dir / f"{case_id}.nrrd",
        pred_dir / f"{case_id}.mha",
        pred_dir / f"{case_id}.mhd",
        pred_dir / f"{case_id}.npy",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for path in sorted(pred_dir.iterdir()):
        if path.is_file() and strip_known_suffix(path) == case_id:
            return path
    return None


def load_prediction_array(path: Path) -> tuple[np.ndarray, tuple[float, float, float] | None]:
    """Load a predicted label volume in canonical RAS ``(Z, Y, X)`` order."""
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path), dtype=np.int16), None
    vol = read_volume(path)
    return np.asarray(vol.array, dtype=np.int16), vol.spacing_zyx


def evaluate_directory(
    pred_dir: str | Path,
    data_root: str | Path,
    task_spec: TaskSpec,
    split: str = "test",
    tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM,
    val_holdout: int = DEFAULT_VAL_HOLDOUT,
    split_seed: int = DEFAULT_SPLIT_SEED,
    min_gt_scans: int = 1,
    use_ts_labels: bool = False,
    max_scans: int | None = None,
) -> dict[str, Any]:
    """Evaluate a directory of predictions against TotalSegmentator v3 cases."""
    pred_root = Path(pred_dir)
    cases = discover_totalseg_cases(
        data_root=data_root,
        split=split,
        val_holdout=val_holdout,
        seed=split_seed,
    )
    if max_scans is not None:
        cases = cases[:max_scans]

    per_scan: list[dict[str, Any]] = []
    missing_cases: list[str] = []
    ts_to_model = task_spec.ts_to_model_id

    for record in cases:
        pred_path = find_prediction_file(pred_root, record.case_id)
        if pred_path is None:
            missing_cases.append(record.case_id)
            continue
        img_vol = read_volume(record.image_path)
        gt_label = load_case_label(record, task_spec, img_vol.array.shape)
        pred_label, pred_spacing = load_prediction_array(pred_path)
        if use_ts_labels and ts_to_model:
            remapped = np.zeros_like(pred_label, dtype=np.int16)
            for ts_id, model_id in ts_to_model.items():
                remapped[pred_label == ts_id] = model_id
            pred_label = remapped
        spacing_zyx = pred_spacing if pred_spacing is not None else img_vol.spacing_zyx
        scan_metrics = evaluate_scan_pair(
            pred_label=pred_label,
            gt_label=gt_label,
            spacing_zyx=spacing_zyx,
            label_map=task_spec.label_map,
            tolerances_mm=tolerances_mm,
        )
        per_scan.append({"case_id": record.case_id, "metrics": scan_metrics})

    summary = aggregate_dataset_metrics(
        per_scan_results=per_scan,
        label_map=task_spec.label_map,
        tolerances_mm=tolerances_mm,
        exclude_names=task_spec.eval_exclude,
        min_gt_scans=min_gt_scans,
    )
    summary["task"] = task_spec.name
    summary["split"] = split
    summary["missing_cases"] = missing_cases
    summary["per_scan"] = per_scan
    return summary


def format_metrics_table(summary: Mapping[str, Any], tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM) -> str:
    """Format aggregated evaluation metrics as a human-readable table."""
    tol_keys = [format_tolerance_key(t) for t in tolerances_mm]
    header_cols = ["Structure", "Scans", "Dice"] + [k.upper() for k in tol_keys] + ["Incl"]
    lines = [
        f"Task: {summary.get('task', 'unknown')} | Split: {summary.get('split', 'unknown')} | "
        f"Scans: {summary.get('num_scans', 0)} | Structures in mean: {summary.get('included_structure_count', 0)}",
        " | ".join(header_cols),
        "-" * 78,
    ]
    for name, info in summary.get("per_structure", {}).items():
        dice_str = f"{info['dice']:.4f}" if info.get("dice") is not None else "   n/a"
        tol_strs = [
            f"{info[k]:.4f}" if info.get(k) is not None else "   n/a"
            for k in tol_keys
        ]
        incl = "yes" if info.get("included_in_mean", True) else "no"
        row = [f"{name:24s}", f"{info.get('scans', 0):5d}", dice_str] + tol_strs + [incl]
        lines.append(" | ".join(row))
    lines.append("-" * 78)
    overall = summary.get("overall", {})
    overall_dice = f"{overall['dice']:.4f}" if overall.get("dice") is not None else "   n/a"
    overall_tols = [
        f"{overall[k]:.4f}" if overall.get(k) is not None else "   n/a"
        for k in tol_keys
    ]
    lines.append(" | ".join([f"{'MEAN':24s}", f"{summary.get('num_scans', 0):5d}", overall_dice] + overall_tols + ["-"]))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for ``eval_metrics.py``."""
    parser = argparse.ArgumentParser(description="Evaluate 3D Dice and NSD for FennecSeg predictions.")
    parser.add_argument("--pred-dir", required=True, help="Directory containing predicted segmentation files.")
    parser.add_argument("--data-root", required=True, help="Root directory of TotalSegmentator v3 dataset.")
    parser.add_argument("--task", default="abdomen14", help="Task name defined in configs/tasks.yaml.")
    parser.add_argument("--config", default=str(DEFAULT_TASKS_YAML), help="Path to tasks.yaml.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split to evaluate.")
    parser.add_argument("--tolerances", type=float, nargs="+", default=list(DEFAULT_TOLERANCES_MM), help="NSD tolerances in mm.")
    parser.add_argument("--val-holdout", type=int, default=DEFAULT_VAL_HOLDOUT, help="Validation holdout count from train split.")
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED, help="Seed for train/val split.")
    parser.add_argument("--min-gt-scans", type=int, default=1, help="Minimum scan count for structure inclusion in overall mean.")
    parser.add_argument("--use-ts-labels", action="store_true", help="Remap prediction IDs from TotalSegmentator IDs back to model IDs.")
    parser.add_argument("--max-scans", type=int, default=None, help="Optional limit on number of evaluated scans.")
    parser.add_argument("--output-json", default=None, help="Optional path to save full JSON metrics report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for metric evaluation."""
    parser = build_parser()
    args = parser.parse_args(argv)
    task_spec = load_task_spec(args.config, args.task)
    summary = evaluate_directory(
        pred_dir=args.pred_dir,
        data_root=args.data_root,
        task_spec=task_spec,
        split=args.split,
        tolerances_mm=args.tolerances,
        val_holdout=args.val_holdout,
        split_seed=args.split_seed,
        min_gt_scans=args.min_gt_scans,
        use_ts_labels=args.use_ts_labels,
        max_scans=args.max_scans,
    )
    print(format_metrics_table(summary, tolerances_mm=args.tolerances))
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
