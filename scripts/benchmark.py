"""End-to-end timing, peak VRAM, and post-processing filter sweep benchmark."""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
from rich.console import Console
from rich.table import Table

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

DEFAULT_SWEEP_MIN_VOXELS: tuple[int, ...] = (0, 10, 25, 50, 100, 200, 400, 800, 1600)


def sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def get_peak_vram_gb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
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
    device, meta = loaded_model.device, loaded_model.metadata
    sync_cuda(device)
    t0 = time.perf_counter()
    volume = read_volume(case.image_path)
    t1 = time.perf_counter()
    raw_pred = predict_volume(loaded_model, volume, config=config)
    sync_cuda(device)
    t2 = time.perf_counter()
    pred = (
        keep_largest_component(raw_pred, num_classes=meta.num_classes)
        if use_keep_largest
        else postprocess_prediction(raw_pred, volume.spacing_zyx, min_volume_mm3, postprocess_enabled, meta.num_classes)
    )
    t3 = time.perf_counter()
    save_segmentation(pred, volume.geometry, output_path, meta.label_map, meta.ts_label_map, use_ts_labels, False)
    t4 = time.perf_counter()
    return pred, volume.spacing_zyx, {
        "read_s": t1 - t0,
        "infer_s": t2 - t1,
        "postprocess_s": t3 - t2,
        "write_s": t4 - t3,
        "total_s": t4 - t0,
    }


def summarize_timings(records: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Compute mean and std timing summary across benchmarked scans."""
    summary: dict[str, float] = {"num_scans": float(len(records))}
    for key in ("read_s", "infer_s", "postprocess_s", "write_s", "total_s"):
        vals = np.asarray([float(r[key]) for r in records], dtype=np.float64)
        summary[f"mean_{key}"] = float(np.mean(vals)) if vals.size else 0.0
        summary[f"std_{key}"] = float(np.std(vals)) if vals.size else 0.0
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

    cfg = config or InferenceConfig.from_metadata(loaded_model.metadata)
    min_vol = float(loaded_model.metadata.min_volume_mm3 if min_volume_mm3 is None else min_volume_mm3)
    device = loaded_model.device
    temp_ctx = tempfile.TemporaryDirectory(prefix="fennecseg_bench_") if output_dir is None else None
    out_root = Path(temp_ctx.name) if temp_ctx is not None else Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        warmup_count = max(0, min(warmup_scans, len(cases)))
        for case in cases[:warmup_count]:
            run_single_timed_scan(
                loaded_model, case, out_root / f"warmup_{case.case_id}.nii.gz",
                cfg, min_vol, postprocess_enabled, use_keep_largest, use_ts_labels,
            )
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        timing_records, per_scan_metrics, peak_vram_gb = [], [], 0.0
        for case in cases:
            pred, spacing_zyx, timings = run_single_timed_scan(
                loaded_model, case, out_root / f"{case.case_id}.nii.gz",
                cfg, min_vol, postprocess_enabled, use_keep_largest, use_ts_labels,
            )
            timing_records.append(timings)
            peak_vram_gb = max(peak_vram_gb, get_peak_vram_gb(device))
            if evaluate and task_spec is not None:
                gt_label = load_case_label(case, task_spec, pred.shape)
                per_scan_metrics.append({
                    "case_id": case.case_id,
                    "spacing_zyx": list(spacing_zyx),
                    "metrics": evaluate_scan_pair(pred, gt_label, spacing_zyx, task_spec.label_map, tolerances_mm),
                })

        result: dict[str, Any] = {
            "task": loaded_model.metadata.task,
            "version": loaded_model.metadata.version,
            "device": str(device),
            "num_scans": len(cases),
            "warmup_scans": warmup_count,
            "window_size": list(cfg.window_size),
            "step_size": float(cfg.step_size),
            "use_amp": bool(cfg.use_amp),
            "use_body_crop": bool(cfg.use_body_crop),
            "postprocess_enabled": bool(postprocess_enabled),
            "min_volume_mm3": min_vol,
            "use_keep_largest": bool(use_keep_largest),
            "peak_vram_gb": float(peak_vram_gb),
            "timing": summarize_timings(timing_records),
        }
        if evaluate and task_spec is not None and per_scan_metrics:
            result["metrics"] = aggregate_dataset_metrics(
                per_scan_metrics, task_spec.label_map, tolerances_mm, task_spec.eval_exclude, min_gt_scans
            )
        return result
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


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
    """Sweep 26-connectivity small-component thresholds on a cached prediction set."""
    if not cases:
        raise ValueError("No cases provided for filter sweep.")

    cfg = config or InferenceConfig.from_metadata(loaded_model.metadata)
    voxel_vol = float(reference_spacing) ** 3
    cached = []
    for case in cases:
        vol = read_volume(case.image_path)
        raw_pred = predict_volume(loaded_model, vol, config=cfg)
        cached.append((case.case_id, raw_pred, load_case_label(case, task_spec, raw_pred.shape), vol.spacing_zyx))

    sweep_results: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    for min_vox in min_voxel_thresholds:
        min_vol = float(min_vox) * voxel_vol
        per_scan, times = [], []
        for case_id, raw_pred, gt_label, spacing_zyx in cached:
            t0 = time.perf_counter()
            pred = (
                filter_small_components(raw_pred, spacing_zyx, min_vol, loaded_model.metadata.num_classes)
                if min_vol > 0.0
                else raw_pred
            )
            times.append(time.perf_counter() - t0)
            per_scan.append({
                "case_id": case_id,
                "spacing_zyx": list(spacing_zyx),
                "metrics": evaluate_scan_pair(pred, gt_label, spacing_zyx, task_spec.label_map, tolerances_mm),
            })
        overall = aggregate_dataset_metrics(
            per_scan, task_spec.label_map, tolerances_mm, task_spec.eval_exclude, min_gt_scans
        )["overall"]
        entry = {"min_voxels": int(min_vox), "min_volume_mm3": min_vol, "mean_filter_s": float(np.mean(times)), "overall": overall}
        sweep_results.append(entry)
        if overall.get("dice") is not None and (best_entry is None or overall["dice"] > best_entry["overall"].get("dice", -1.0)):
            best_entry = entry

    return {
        "task": loaded_model.metadata.task,
        "version": loaded_model.metadata.version,
        "num_scans": len(cases),
        "reference_spacing": float(reference_spacing),
        "best": best_entry,
        "results": sweep_results,
    }


def format_benchmark_report(report: Mapping[str, Any], tolerances_mm: Sequence[float] = DEFAULT_TOLERANCES_MM) -> str:
    """Format a benchmark result dictionary as a readable plain-text report."""
    t = report["timing"]
    lines = [
        f"Benchmark: {report['task']} v{report['version']} on {report['device']}",
        f"  Scans:          {report['num_scans']} (warmup={report['warmup_scans']})",
        f"  Window/Step:    {report['window_size']} / {report['step_size']}",
        f"  AMP/BodyCrop:   {report['use_amp']} / {report['use_body_crop']}",
        f"  Postprocess:    enabled={report['postprocess_enabled']} min_vol={report['min_volume_mm3']:.2f} mm^3 keep_largest={report['use_keep_largest']}",
        f"  Peak VRAM:      {report['peak_vram_gb']:.2f} GB",
        f"  Mean Read:      {t['mean_read_s']:.3f} s | Infer: {t['mean_infer_s']:.3f} s | Postproc: {t['mean_postprocess_s']:.3f} s | Write: {t['mean_write_s']:.3f} s",
        f"  Mean Total:     {t['mean_total_s']:.3f} +/- {t['std_total_s']:.3f} s",
    ]
    if report.get("metrics") is not None:
        lines.extend(["", format_metrics_table(report["metrics"], tolerances_mm=tolerances_mm)])
    return "\n".join(lines)


def format_sweep_table(sweep: Mapping[str, Any]) -> str:
    """Format filter sweep results as a compact Rich table."""
    table = Table(title=f"Filter sweep: {sweep['task']} v{sweep['version']} ({sweep['num_scans']} scans, spacing={sweep['reference_spacing']} mm)")
    for col in ("min_vox", "min_mm3", "filter_s", "dice", "nsd_2mm", "nsd_3mm"):
        table.add_column(col, justify="right")

    def fmt(val: Any) -> str:
        return f"{val:.4f}" if val is not None else "n/a"

    for entry in sweep["results"]:
        ov = entry["overall"]
        table.add_row(
            str(entry["min_voxels"]), f"{entry['min_volume_mm3']:.1f}", f"{entry['mean_filter_s']:.3f}",
            fmt(ov.get("dice")), fmt(ov.get("nsd_2mm")), fmt(ov.get("nsd_3mm")),
        )
    console = Console(width=100, no_color=True)
    with console.capture() as capture:
        console.print(table)
    out = capture.get().rstrip()
    if (best := sweep.get("best")) is not None:
        out += f"\nBest: {best['min_voxels']} voxels ({best['min_volume_mm3']:.1f} mm^3) -> Dice={best['overall']['dice']:.4f}"
    return out


@dataclass
class BenchmarkConfig:
    """CLI configuration for benchmarking and filter sweep experiments."""

    model: str
    data_root: str
    task: str | None = None
    config: str = str(DEFAULT_TASKS_YAML)
    split: str = "test"
    max_scans: int | None = None
    warmup_scans: int = 1
    val_holdout: int = DEFAULT_VAL_HOLDOUT
    split_seed: int = DEFAULT_SPLIT_SEED
    min_gt_scans: int = 1
    device: str = "auto"
    cache_dir: str | None = None
    repo_id: str = DEFAULT_HF_REPO_ID
    local_files_only: bool = False
    output_dir: str | None = None
    output_json: str | None = None
    window_size: tuple[int, int, int] | None = None
    step_size: float | None = None
    slab_thickness: int | None = None
    use_amp: bool = True
    use_body_crop: bool = True
    postprocess: bool = True
    min_volume_mm3: float | None = None
    keep_largest: bool = False
    use_ts_labels: bool = False
    evaluate: bool = True
    tolerances: tuple[float, ...] = field(default_factory=lambda: DEFAULT_TOLERANCES_MM)
    sweep_min_voxels: list[int] | None = None
    shard: str | None = None  # e.g. "0/2" or "1/2" to split scans across T4x2 GPUs


def apply_case_shard(cases: list[CaseRecord], shard: str | None) -> list[CaseRecord]:
    if not shard:
        return cases
    idx_str, total_str = shard.split("/", 1)
    idx, total = int(idx_str), int(total_str)
    if total < 1 or not (0 <= idx < total):
        raise ValueError(f"Invalid shard '{shard}'; expected 'idx/total' with 0 <= idx < total.")
    return [case for i, case in enumerate(cases) if i % total == idx]


def main(cfg: BenchmarkConfig) -> int:
    loaded = load(cfg.model, device=cfg.device, cache_dir=cfg.cache_dir, repo_id=cfg.repo_id, local_files_only=cfg.local_files_only)
    task_spec = load_task_spec(cfg.config, cfg.task or loaded.metadata.task)
    overrides: dict[str, Any] = {"use_amp": cfg.use_amp, "use_body_crop": cfg.use_body_crop}
    if cfg.window_size is not None:
        overrides["window_size"] = normalize_window_size(cfg.window_size)
    if cfg.step_size is not None:
        overrides["step_size"] = cfg.step_size
    if cfg.slab_thickness is not None:
        overrides["slab_thickness"] = cfg.slab_thickness

    infer_cfg = InferenceConfig.from_metadata(loaded.metadata, **overrides)
    cases = discover_totalseg_cases(cfg.data_root, split=cfg.split, val_holdout=cfg.val_holdout, seed=cfg.split_seed)
    cases = apply_case_shard(cases, cfg.shard)
    if cfg.max_scans is not None:
        cases = cases[: cfg.max_scans]

    if cfg.sweep_min_voxels is not None:
        thresholds = cfg.sweep_min_voxels or list(DEFAULT_SWEEP_MIN_VOXELS)
        report = run_filter_sweep(loaded, cases, task_spec, thresholds, loaded.metadata.spacing, infer_cfg, cfg.tolerances, cfg.min_gt_scans)
        print(format_sweep_table(report))
    else:
        report = run_benchmark(
            loaded, cases, task_spec, infer_cfg, cfg.output_dir, cfg.min_volume_mm3,
            cfg.postprocess, cfg.keep_largest, cfg.use_ts_labels, cfg.warmup_scans, cfg.evaluate, cfg.tolerances, cfg.min_gt_scans,
        )
        print(format_benchmark_report(report, tolerances_mm=cfg.tolerances))

    if cfg.output_json:
        out_json = Path(cfg.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(tyro.cli(BenchmarkConfig)))
