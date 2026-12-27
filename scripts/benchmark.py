"""End-to-end timing, peak VRAM, and post-processing filter sweep benchmark.

Measures disk read -> GPU inference -> CPU post-processing -> disk write
latency after a warm-up scan, tracks peak CUDA VRAM via
``torch.cuda.max_memory_allocated()``, and optionally computes 3D Dice / NSD
metrics or sweeps 26-connectivity small-component volume thresholds.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fennecseg import (
    DEFAULT_HF_REPO_ID,
    InferenceConfig,
    LoadedModel,
    load,
    postprocess_prediction,
    predict_volume,
    read_volume,
    save_segmentation,
)
from fennecseg.postprocess import filter_small_components, keep_largest_component
from fennecseg.registry import normalize_window_size
from scripts.eval_metrics import (
    DEFAULT_TASKS_YAML,
    DEFAULT_TOLERANCES_MM,
    aggregate_dataset_metrics,
    evaluate_scan_pair,
    format_metrics_table,
)
from training.dataset import (
    DEFAULT_SPLIT_SEED,
    DEFAULT_VAL_HOLDOUT,
    CaseRecord,
    TaskSpec,
    discover_totalseg_cases,
    load_case_label,
    load_task_spec,
)

DEFAULT_SWEEP_MIN_VOXELS: tuple[int, ...] = (
    0,
    10,
    25,
    50,
    100,
    200,
    400,
    800,
    1600,
)


def sync_cuda_if_available(device: torch.device) -> None:
    """Synchronize CUDA stream for accurate wall-clock timing."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def reset_peak_vram(device: torch.device) -> None:
    """Reset PyTorch peak CUDA memory counter if running on GPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_vram_gb(device: torch.device) -> float:
    """Return peak CUDA VRAM allocated in GiB (0.0 on CPU)."""
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    return 0.0


def run_single_timed_scan(
    loaded_model: LoadedModel,
    case: CaseRecord,
    output_path: Path,
    config: InferenceConfig,
    min_volume_mm3: float = 0.0,
    postprocess_enabled: bool = True,
    use_keep_largest: bool = False,
    use_ts_labels: bool = False,
) -> tuple[np.ndarray, tuple[float, float, float], dict[str, float]]:
    """Execute one end-to-end timed scan: read -> infer -> postprocess -> write."""
    device = loaded_model.device
    metadata = loaded_model.metadata

    sync_cuda_if_available(device)
    t0 = time.perf_counter()

    volume = read_volume(case.image_path)
    t1 = time.perf_counter()

    raw_pred = predict_volume(loaded_model, volume, config=config)
    sync_cuda_if_available(device)
    t2 = time.perf_counter()

    if use_keep_largest:
        pred = keep_largest_component(
            raw_pred,
            num_classes=metadata.num_classes,
        )
    else:
        pred = postprocess_prediction(
            raw_pred,
            spacing=volume.spacing_zyx,
            min_volume_mm3=min_volume_mm3,
            enabled=postprocess_enabled,
            num_classes=metadata.num_classes,
        )
    t3 = time.perf_counter()

    save_segmentation(
        pred,
        volume.geometry,
        output_path,
        label_names=metadata.label_map,
        ts_label_map=metadata.ts_label_map,
        use_ts_labels=use_ts_labels,
        split_files=False,
    )
    t4 = time.perf_counter()

    timings = {
        "read_s": t1 - t0,
        "infer_s": t2 - t1,
        "postprocess_s": t3 - t2,
        "write_s": t4 - t3,
        "total_s": t4 - t0,
    }
    return pred, volume.spacing_zyx, timings


def summarize_timings(records: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Compute mean and std timing summary across benchmarked scans."""
    keys = ("read_s", "infer_s", "postprocess_s", "write_s", "total_s")
    summary: dict[str, float] = {"num_scans": float(len(records))}
    if not records:
        for key in keys:
            summary[f"mean_{key}"] = 0.0
            summary[f"std_{key}"] = 0.0
        return summary

    for key in keys:
        vals = np.asarray([float(rec[key]) for rec in records], dtype=np.float64)
        summary[f"mean_{key}"] = float(np.mean(vals))
        summary[f"std_{key}"] = float(np.std(vals))
    return summary


def run_benchmark(
    loaded_model: LoadedModel,
    cases: Sequence[CaseRecord],
    task_spec: TaskSpec | None = None,
    config: InferenceConfig | None = None,
    output_dir: str | Path | None = None,
    min_volume_mm3: float | None = None,
    postprocess_enabled: bool = True,
    use_keep_largest: bool = False,
    use_ts_labels: bool = False,
    warmup_scans: int = 1,
    evaluate: bool = True,
    tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM,
    min_gt_scans: int = 1,
) -> dict[str, Any]:
    """Run end-to-end benchmark over ``cases`` after warm-up scan(s)."""
    if not cases:
        raise ValueError("No cases provided for benchmarking.")

    effective_config = config or InferenceConfig.from_metadata(loaded_model.metadata)
    effective_min_vol = (
        float(loaded_model.metadata.min_volume_mm3)
        if min_volume_mm3 is None
        else float(min_volume_mm3)
    )
    device = loaded_model.device

    temp_dir_ctx: tempfile.TemporaryDirectory[str] | None = None
    if output_dir is None:
        temp_dir_ctx = tempfile.TemporaryDirectory(prefix="fennecseg_bench_")
        out_root = Path(temp_dir_ctx.name)
    else:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

    try:
        warmup_count = max(0, min(warmup_scans, len(cases)))
        for idx in range(warmup_count):
            warmup_case = cases[idx]
            warmup_out = out_root / f"_warmup_{warmup_case.case_id}.nii.gz"
            run_single_timed_scan(
                loaded_model=loaded_model,
                case=warmup_case,
                output_path=warmup_out,
                config=effective_config,
                min_volume_mm3=effective_min_vol,
                postprocess_enabled=postprocess_enabled,
                use_keep_largest=use_keep_largest,
                use_ts_labels=use_ts_labels,
            )

        reset_peak_vram(device)

        timing_records: list[dict[str, float]] = []
        per_scan_metrics: list[dict[str, Any]] = []
        peak_vram_gb = 0.0

        for case in cases:
            out_path = out_root / f"{case.case_id}.nii.gz"
            pred, spacing_zyx, timings = run_single_timed_scan(
                loaded_model=loaded_model,
                case=case,
                output_path=out_path,
                config=effective_config,
                min_volume_mm3=effective_min_vol,
                postprocess_enabled=postprocess_enabled,
                use_keep_largest=use_keep_largest,
                use_ts_labels=use_ts_labels,
            )
            timing_records.append(timings)
            peak_vram_gb = max(peak_vram_gb, get_peak_vram_gb(device))

            if evaluate and task_spec is not None:
                gt_label = load_case_label(case, task_spec, pred.shape)
                scan_scores = evaluate_scan_pair(
                    pred_label=pred,
                    gt_label=gt_label,
                    spacing_zyx=spacing_zyx,
                    label_map=task_spec.label_map,
                    tolerances_mm=tolerances_mm,
                )
                per_scan_metrics.append(
                    {
                        "case_id": case.case_id,
                        "spacing_zyx": list(spacing_zyx),
                        "metrics": scan_scores,
                    }
                )

        result: dict[str, Any] = {
            "task": loaded_model.metadata.task,
            "version": loaded_model.metadata.version,
            "device": str(device),
            "num_scans": len(cases),
            "warmup_scans": warmup_count,
            "window_size": list(effective_config.window_size),
            "step_size": float(effective_config.step_size),
            "use_amp": bool(effective_config.use_amp),
            "use_body_crop": bool(effective_config.use_body_crop),
            "postprocess_enabled": bool(postprocess_enabled),
            "min_volume_mm3": effective_min_vol,
            "use_keep_largest": bool(use_keep_largest),
            "peak_vram_gb": float(peak_vram_gb),
            "timing": summarize_timings(timing_records),
        }

        if evaluate and task_spec is not None and per_scan_metrics:
            result["metrics"] = aggregate_dataset_metrics(
                per_scan_results=per_scan_metrics,
                label_map=task_spec.label_map,
                tolerances_mm=tolerances_mm,
                exclude_names=task_spec.eval_exclude,
                min_gt_scans=min_gt_scans,
            )

        return result
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


def run_filter_sweep(
    loaded_model: LoadedModel,
    cases: Sequence[CaseRecord],
    task_spec: TaskSpec,
    min_voxel_thresholds: Sequence[int] = DEFAULT_SWEEP_MIN_VOXELS,
    reference_spacing: float = 1.5,
    config: InferenceConfig | None = None,
    tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM,
    min_gt_scans: int = 1,
) -> dict[str, Any]:
    """Sweep 26-connectivity small-component thresholds on a cached prediction set.

    Runs GPU inference once per scan, then evaluates every ``min_voxels``
    threshold converted to physical volume via ``min_voxels * reference_spacing**3``.
    """
    if not cases:
        raise ValueError("No cases provided for filter sweep.")

    effective_config = config or InferenceConfig.from_metadata(loaded_model.metadata)
    voxel_vol_mm3 = float(reference_spacing) ** 3

    cached_scans: list[tuple[str, np.ndarray, np.ndarray, tuple[float, float, float]]] = []
    for case in cases:
        volume = read_volume(case.image_path)
        raw_pred = predict_volume(loaded_model, volume, config=effective_config)
        gt_label = load_case_label(case, task_spec, raw_pred.shape)
        cached_scans.append((case.case_id, raw_pred, gt_label, volume.spacing_zyx))

    sweep_results: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None

    for min_voxels in min_voxel_thresholds:
        min_vol_mm3 = float(min_voxels) * voxel_vol_mm3
        per_scan: list[dict[str, Any]] = []
        filter_times: list[float] = []

        for case_id, raw_pred, gt_label, spacing_zyx in cached_scans:
            t0 = time.perf_counter()
            if min_vol_mm3 > 0.0:
                pred = filter_small_components(
                    raw_pred,
                    spacing=spacing_zyx,
                    min_volume_mm3=min_vol_mm3,
                    num_classes=loaded_model.metadata.num_classes,
                )
            else:
                pred = raw_pred
            filter_times.append(time.perf_counter() - t0)

            scan_scores = evaluate_scan_pair(
                pred_label=pred,
                gt_label=gt_label,
                spacing_zyx=spacing_zyx,
                label_map=task_spec.label_map,
                tolerances_mm=tolerances_mm,
            )
            per_scan.append(
                {
                    "case_id": case_id,
                    "spacing_zyx": list(spacing_zyx),
                    "metrics": scan_scores,
                }
            )

        agg = aggregate_dataset_metrics(
            per_scan_results=per_scan,
            label_map=task_spec.label_map,
            tolerances_mm=tolerances_mm,
            exclude_names=task_spec.eval_exclude,
            min_gt_scans=min_gt_scans,
        )
        overall = agg["overall"]
        entry: dict[str, Any] = {
            "min_voxels": int(min_voxels),
            "min_volume_mm3": min_vol_mm3,
            "mean_filter_s": float(np.mean(filter_times)),
            "overall": overall,
        }
        sweep_results.append(entry)

        dice = overall.get("dice")
        if dice is not None:
            if best_entry is None or dice > best_entry["overall"].get("dice", -1.0):
                best_entry = entry

    return {
        "task": loaded_model.metadata.task,
        "version": loaded_model.metadata.version,
        "num_scans": len(cases),
        "reference_spacing": float(reference_spacing),
        "best": best_entry,
        "results": sweep_results,
    }


def format_benchmark_report(
    report: Mapping[str, Any],
    tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM,
) -> str:
    """Format a benchmark result dictionary as a readable plain-text report."""
    timing = report["timing"]
    lines = [
        f"Benchmark: {report['task']} v{report['version']} on {report['device']}",
        f"  Scans:          {report['num_scans']} (warmup={report['warmup_scans']})",
        f"  Window/Step:    {report['window_size']} / {report['step_size']}",
        f"  AMP/BodyCrop:   {report['use_amp']} / {report['use_body_crop']}",
        f"  Postprocess:    enabled={report['postprocess_enabled']} "
        f"min_vol={report['min_volume_mm3']:.2f} mm^3 "
        f"keep_largest={report['use_keep_largest']}",
        f"  Peak VRAM:      {report['peak_vram_gb']:.2f} GB",
        f"  Mean Read:      {timing['mean_read_s']:.3f} s",
        f"  Mean Infer:     {timing['mean_infer_s']:.3f} s",
        f"  Mean Postproc:  {timing['mean_postprocess_s']:.3f} s",
        f"  Mean Write:     {timing['mean_write_s']:.3f} s",
        f"  Mean Total:     {timing['mean_total_s']:.3f} +/- {timing['std_total_s']:.3f} s",
    ]
    metrics = report.get("metrics")
    if metrics is not None:
        lines.append("")
        lines.append(format_metrics_table(metrics, tolerances_mm=tolerances_mm))
    return "\n".join(lines)


def format_sweep_table(sweep: Mapping[str, Any]) -> str:
    """Format filter sweep results as a compact plain-text table."""
    lines = [
        f"Filter sweep: {sweep['task']} v{sweep['version']} "
        f"({sweep['num_scans']} scans, spacing={sweep['reference_spacing']} mm)",
        f"{'min_vox':>8}  {'min_mm3':>9}  {'filter_s':>8}  {'dice':>8}  {'nsd_2mm':>8}  {'nsd_3mm':>8}",
        "-" * 60,
    ]
    for entry in sweep["results"]:
        overall = entry["overall"]
        dice = overall.get("dice")
        nsd2 = overall.get("nsd_2mm")
        nsd3 = overall.get("nsd_3mm")
        d_str = f"{dice:.4f}" if dice is not None else "   n/a"
        n2_str = f"{nsd2:.4f}" if nsd2 is not None else "   n/a"
        n3_str = f"{nsd3:.4f}" if nsd3 is not None else "   n/a"
        lines.append(
            f"{entry['min_voxels']:>8d}  {entry['min_volume_mm3']:>9.1f}  "
            f"{entry['mean_filter_s']:>8.3f}  {d_str:>8}  {n2_str:>8}  {n3_str:>8}"
        )
    best = sweep.get("best")
    if best is not None:
        lines.append("")
        lines.append(
            f"Best: {best['min_voxels']} voxels ({best['min_volume_mm3']:.1f} mm^3) "
            f"-> Dice={best['overall']['dice']:.4f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``scripts/benchmark.py``."""
    parser = argparse.ArgumentParser(
        prog="fennecseg-benchmark",
        description="Benchmark FennecSeg inference speed, VRAM, and filter thresholds.",
    )
    parser.add_argument("--model", required=True, help="Model spec or package directory.")
    parser.add_argument("--data-root", required=True, help="TotalSegmentator v3 root directory.")
    parser.add_argument("--task", default=None, help="Task name (defaults to model metadata task).")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_TASKS_YAML),
        help="Path to configs/tasks.yaml.",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("train", "val", "test"),
        help="Dataset split to benchmark (default: test).",
    )
    parser.add_argument("--max-scans", type=int, default=None, help="Optional cap on number of scans.")
    parser.add_argument("--warmup-scans", type=int, default=1, help="Warm-up scans excluded from timing.")
    parser.add_argument("--val-holdout", type=int, default=DEFAULT_VAL_HOLDOUT)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--min-gt-scans", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-dir", default=None, help="Optional directory to keep written outputs.")
    parser.add_argument("--output-json", default=None, help="Optional path to save JSON report.")
    parser.add_argument("--window-size", type=int, nargs="+", default=None)
    parser.add_argument("--step-size", type=float, default=None)
    parser.add_argument("--slab-thickness", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-body-crop", action="store_true")
    parser.add_argument("--no-postprocess", action="store_true")
    parser.add_argument("--min-volume-mm3", type=float, default=None)
    parser.add_argument("--keep-largest", action="store_true", help="Ablation: keep largest component only.")
    parser.add_argument("--use-ts-labels", action="store_true")
    parser.add_argument("--no-eval", action="store_true", help="Skip Dice/NSD metric computation.")
    parser.add_argument(
        "--tolerances",
        type=float,
        nargs="+",
        default=list(DEFAULT_TOLERANCES_MM),
    )
    parser.add_argument(
        "--sweep-min-voxels",
        type=int,
        nargs="*",
        default=None,
        help="Run filter sweep over min voxel thresholds (uses defaults if flag has no args).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for benchmarking and filter sweep experiments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    loaded_model = load(
        args.model,
        device=args.device,
        cache_dir=args.cache_dir,
        repo_id=args.repo_id,
        local_files_only=args.local_files_only,
    )
    task_name = args.task or loaded_model.metadata.task
    task_spec = load_task_spec(args.config, task_name)

    overrides: dict[str, Any] = {
        "use_amp": not args.no_amp,
        "use_body_crop": not args.no_body_crop,
    }
    if args.window_size is not None:
        overrides["window_size"] = normalize_window_size(args.window_size)
    if args.step_size is not None:
        overrides["step_size"] = float(args.step_size)
    if args.slab_thickness is not None:
        overrides["slab_thickness"] = int(args.slab_thickness)

    infer_config = InferenceConfig.from_metadata(loaded_model.metadata, **overrides)

    cases = discover_totalseg_cases(
        data_root=args.data_root,
        split=args.split,
        val_holdout=args.val_holdout,
        seed=args.split_seed,
    )
    if args.max_scans is not None:
        cases = cases[: args.max_scans]

    if args.sweep_min_voxels is not None:
        thresholds = args.sweep_min_voxels if args.sweep_min_voxels else list(DEFAULT_SWEEP_MIN_VOXELS)
        report = run_filter_sweep(
            loaded_model=loaded_model,
            cases=cases,
            task_spec=task_spec,
            min_voxel_thresholds=thresholds,
            reference_spacing=loaded_model.metadata.spacing,
            config=infer_config,
            tolerances_mm=args.tolerances,
            min_gt_scans=args.min_gt_scans,
        )
        print(format_sweep_table(report))
    else:
        report = run_benchmark(
            loaded_model=loaded_model,
            cases=cases,
            task_spec=task_spec,
            config=infer_config,
            output_dir=args.output_dir,
            min_volume_mm3=args.min_volume_mm3,
            postprocess_enabled=not args.no_postprocess,
            use_keep_largest=args.keep_largest,
            use_ts_labels=args.use_ts_labels,
            warmup_scans=args.warmup_scans,
            evaluate=not args.no_eval,
            tolerances_mm=args.tolerances,
            min_gt_scans=args.min_gt_scans,
        )
        print(format_benchmark_report(report, tolerances_mm=args.tolerances))

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
