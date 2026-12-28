"""Per-structure 3D Dice and Normalised Surface Dice (NSD) evaluator backed by MONAI."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from monai.metrics.utils import get_mask_edges, get_surface_distance
from rich.console import Console
from rich.table import Table

from fennecseg.io_utils import read_volume, remap_labels, strip_known_suffix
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
    """Compute 3D binary Dice score in NumPy; returns None when both masks are empty."""
    pred_bool = np.asarray(pred_mask, dtype=bool)
    gt_bool = np.asarray(gt_mask, dtype=bool)
    pred_sum = int(np.count_nonzero(pred_bool))
    gt_sum = int(np.count_nonzero(gt_bool))
    if pred_sum == 0 and gt_sum == 0:
        return None
    if pred_sum == 0 or gt_sum == 0:
        return 0.0
    inter = int(np.count_nonzero(pred_bool & gt_bool))
    return float(2.0 * inter / (pred_sum + gt_sum))


def compute_binary_nsd_multi(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_zyx: Sequence[float],
    tolerances_mm: Sequence[float],
) -> dict[float, float | None]:
    """Compute Normalised Surface Dice across multiple tolerances with a single 3D EDT pass."""
    spacing = tuple(float(s) for s in spacing_zyx)
    if len(spacing) != 3 or any(s <= 0 for s in spacing):
        raise ValueError(f"spacing_zyx must contain 3 positive floats, got {spacing_zyx}.")
    tols = [float(t) for t in tolerances_mm]
    pred_bool = np.asarray(pred_mask, dtype=bool)
    gt_bool = np.asarray(gt_mask, dtype=bool)
    pred_any, gt_any = bool(np.any(pred_bool)), bool(np.any(gt_bool))
    if not pred_any and not gt_any:
        return dict.fromkeys(tols, None)
    if not pred_any or not gt_any:
        return dict.fromkeys(tols, 0.0)

    edges_pred, edges_gt = get_mask_edges(pred_bool, gt_bool, crop=True)
    d_pred_to_gt = np.asarray(get_surface_distance(edges_pred, edges_gt, spacing=spacing), dtype=np.float64)
    d_gt_to_pred = np.asarray(get_surface_distance(edges_gt, edges_pred, spacing=spacing), dtype=np.float64)
    total_surface = int(d_pred_to_gt.size + d_gt_to_pred.size)
    if total_surface == 0:
        return dict.fromkeys(tols, 1.0)

    out: dict[float, float | None] = {}
    for tol in tols:
        matched = int(np.count_nonzero(d_pred_to_gt <= tol) + np.count_nonzero(d_gt_to_pred <= tol))
        out[tol] = float(matched / total_surface)
    return out


def compute_binary_nsd(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_zyx: Sequence[float],
    tolerance_mm: float,
) -> float | None:
    """Compute Normalised Surface Dice (NSD) at ``tolerance_mm``."""
    return compute_binary_nsd_multi(pred_mask, gt_mask, spacing_zyx, [float(tolerance_mm)])[float(tolerance_mm)]


def format_tolerance_key(tolerance_mm: float) -> str:
    """Format a numeric tolerance (e.g., 2.0) into a stable metric key (e.g., ``nsd_2mm``)."""
    return f"nsd_{int(tolerance_mm)}mm" if float(tolerance_mm).is_integer() else f"nsd_{str(tolerance_mm).replace('.', 'p')}mm"


def evaluate_scan_pair(
    pred_label: np.ndarray,
    gt_label: np.ndarray,
    spacing_zyx: Sequence[float],
    label_map: Mapping[int, str],
    tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM,
    crop_to_union: bool = True,
) -> dict[int, dict[str, float | None]]:
    """Evaluate Dice and NSD for every foreground structure in a single scan pair."""
    if pred_label.shape != gt_label.shape:
        raise ValueError(f"Shape mismatch between prediction {pred_label.shape} and ground truth {gt_label.shape}.")

    results: dict[int, dict[str, float | None]] = {}
    for class_id in sorted(label_map):
        if class_id == 0:
            continue
        pred_mask = pred_label == class_id
        gt_mask = gt_label == class_id
        pred_any, gt_any = bool(np.any(pred_mask)), bool(np.any(gt_mask))
        if not pred_any and not gt_any:
            continue
        if not pred_any or not gt_any:
            results[class_id] = {"dice": 0.0, **{format_tolerance_key(t): 0.0 for t in tolerances_mm}}
            continue

        if crop_to_union:
            coords = np.nonzero(np.logical_or(pred_mask, gt_mask))
            slices = tuple(
                slice(max(0, int(c.min()) - 1), min(pred_label.shape[ax], int(c.max()) + 2))
                for ax, c in enumerate(coords)
            )
            sub_pred, sub_gt = pred_mask[slices], gt_mask[slices]
        else:
            sub_pred, sub_gt = pred_mask, gt_mask

        metrics: dict[str, float | None] = {"dice": compute_binary_dice(sub_pred, sub_gt)}
        nsd_by_tol = compute_binary_nsd_multi(sub_pred, sub_gt, spacing_zyx, tolerances_mm)
        for tol in tolerances_mm:
            metrics[format_tolerance_key(tol)] = nsd_by_tol[float(tol)]
        results[class_id] = metrics
    return results


def aggregate_dataset_metrics(
    per_scan_results: Sequence[Mapping[str, Any]],
    label_map: Mapping[int, str],
    tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM,
    exclude_names: Sequence[str] | None = None,
    min_gt_scans: int = 1,
) -> dict[str, Any]:
    """Aggregate per-scan metrics into unweighted mean across structures."""
    excluded = set(exclude_names or ())
    metric_keys = ["dice", *(format_tolerance_key(t) for t in tolerances_mm)]
    buckets = {cid: {k: [] for k in metric_keys} for cid in sorted(label_map) if cid != 0}
    scan_counts = dict.fromkeys(buckets, 0)

    for entry in per_scan_results:
        for cid, values in entry["metrics"].items():
            if cid not in buckets:
                continue
            scan_counts[cid] += 1
            for key in metric_keys:
                if (val := values.get(key)) is not None:
                    buckets[cid][key].append(float(val))

    per_structure: dict[str, dict[str, Any]] = {}
    overall_lists: dict[str, list[float]] = {k: [] for k in metric_keys}
    included_structures: list[str] = []

    for cid in sorted(buckets):
        name, count = label_map[cid], scan_counts[cid]
        included = name not in excluded and count >= min_gt_scans
        summary_row: dict[str, Any] = {"class_id": int(cid), "scans": int(count), "included_in_mean": bool(included)}
        for key in metric_keys:
            vals = buckets[cid][key]
            mean_val = float(np.mean(vals)) if vals else None
            summary_row[key] = mean_val
            summary_row[f"{key}_std"] = float(np.std(vals)) if vals else None
            if included and mean_val is not None:
                overall_lists[key].append(mean_val)
        per_structure[name] = summary_row
        if included:
            included_structures.append(name)

    overall: dict[str, Any] = {k: (float(np.mean(v)) if v else None) for k, v in overall_lists.items()}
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
    for ext in (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd", ".npy"):
        candidate = pred_dir / f"{case_id}{ext}"
        if candidate.is_file():
            return candidate
    return next((p for p in sorted(pred_dir.iterdir()) if p.is_file() and strip_known_suffix(p) == case_id), None)


def load_prediction_array(path: Path) -> tuple[np.ndarray, tuple[float, float, float] | None]:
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
    cases = discover_totalseg_cases(data_root, split=split, val_holdout=val_holdout, seed=split_seed)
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
            full_map = {int(v): ts_to_model.get(int(v), 0) for v in np.unique(pred_label)}
            pred_label = remap_labels(pred_label, full_map).astype(np.int16, copy=False)
        scan_metrics = evaluate_scan_pair(
            pred_label, gt_label, pred_spacing or img_vol.spacing_zyx, task_spec.label_map, tolerances_mm
        )
        per_scan.append({"case_id": record.case_id, "metrics": scan_metrics})

    summary = aggregate_dataset_metrics(per_scan, task_spec.label_map, tolerances_mm, task_spec.eval_exclude, min_gt_scans)
    summary.update({"task": task_spec.name, "split": split, "missing_cases": missing_cases, "per_scan": per_scan})
    return summary


def format_metrics_table(summary: Mapping[str, Any], tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM) -> str:
    """Format aggregated evaluation metrics as a readable Rich table."""
    tol_keys = [format_tolerance_key(t) for t in tolerances_mm]
    title = (
        f"Task: {summary.get('task', 'unknown')} | Split: {summary.get('split', 'unknown')} | "
        f"Scans: {summary.get('num_scans', 0)} | Structures in mean: {summary.get('included_structure_count', 0)}"
    )
    table = Table(title=title)
    table.add_column("Structure")
    table.add_column("Scans", justify="right")
    table.add_column("Dice", justify="right")
    for k in tol_keys:
        table.add_column(k.upper(), justify="right")
    table.add_column("Incl", justify="center")

    def fmt(val: Any) -> str:
        return f"{val:.4f}" if val is not None else "n/a"

    for name, info in summary.get("per_structure", {}).items():
        table.add_row(
            name,
            str(info.get("scans", 0)),
            fmt(info.get("dice")),
            *(fmt(info.get(k)) for k in tol_keys),
            "yes" if info.get("included_in_mean", True) else "no",
        )
    overall = summary.get("overall", {})
    table.add_row(
        "MEAN",
        str(summary.get("num_scans", 0)),
        fmt(overall.get("dice")),
        *(fmt(overall.get(k)) for k in tol_keys),
        "-",
        end_section=True,
    )
    console = Console(width=100, no_color=True)
    with console.capture() as capture:
        console.print(table)
    return capture.get().rstrip()


def cli(
    pred_dir: Annotated[Path, typer.Option("--pred-dir", help="Directory containing predicted segmentation files.")],
    data_root: Annotated[Path, typer.Option("--data-root", help="Root directory of TotalSegmentator v3 dataset.")],
    task: Annotated[str, typer.Option("--task", help="Task name defined in configs/tasks.yaml.")] = "abdomen14",
    config: Annotated[Path, typer.Option("--config", help="Path to tasks.yaml.")] = DEFAULT_TASKS_YAML,
    split: Annotated[str, typer.Option("--split", help="Dataset split: train, val, or test.")] = "test",
    tolerances: Annotated[list[float], typer.Option("--tolerances", help="NSD tolerances in mm.")] = list(DEFAULT_TOLERANCES_MM),
    val_holdout: Annotated[int, typer.Option("--val-holdout")] = DEFAULT_VAL_HOLDOUT,
    split_seed: Annotated[int, typer.Option("--split-seed")] = DEFAULT_SPLIT_SEED,
    min_gt_scans: Annotated[int, typer.Option("--min-gt-scans")] = 1,
    use_ts_labels: Annotated[bool, typer.Option("--use-ts-labels")] = False,
    max_scans: Annotated[int | None, typer.Option("--max-scans")] = None,
    output_json: Annotated[Path | None, typer.Option("--output-json")] = None,
    wandb_project: Annotated[str | None, typer.Option("--wandb-project", help="Optional W&B project to log eval tables.")] = None,
    wandb_run_name: Annotated[str | None, typer.Option("--wandb-run-name")] = None,
) -> None:
    """Evaluate 3D Dice and NSD for FennecSeg predictions."""
    task_spec = load_task_spec(config, task)
    summary = evaluate_directory(
        pred_dir, data_root, task_spec, split, tolerances, val_holdout, split_seed, min_gt_scans, use_ts_labels, max_scans
    )
    print(format_metrics_table(summary, tolerances_mm=tolerances))
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if wandb_project:
        import wandb

        tol_keys = [format_tolerance_key(t) for t in tolerances]
        run = wandb.init(project=wandb_project, name=wandb_run_name or f"eval-{task}-{split}", config={"task": task, "split": split})
        rows = [
            [name, info["scans"], info["dice"], *(info[k] for k in tol_keys), info["included_in_mean"]]
            for name, info in summary["per_structure"].items()
        ]
        run.log(
            {
                **{f"eval/{k}": v for k, v in summary["overall"].items() if v is not None},
                "eval/per_structure": wandb.Table(columns=["structure", "scans", "dice", *tol_keys, "included"], data=rows),
            }
        )
        run.finish()


if __name__ == "__main__":
    typer.run(cli)
