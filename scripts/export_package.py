"""Export a trained FennecSeg checkpoint to a standalone safetensors + model.json package."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

import torch
import typer

from fennecseg.model import count_parameters, load_checkpoint_state
from fennecseg.registry import (
    CONFIG_FILENAME,
    MODEL_FILENAME,
    ModelMetadata,
    build_model_from_metadata,
    normalize_window_size,
    save_metadata,
)
from training.dataset import TaskSpec, load_task_spec, load_tasks_yaml

DEFAULT_TASKS_YAML = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def prepare_state_dict_for_export(
    state_dict: Mapping[str, torch.Tensor],
    dtype: str = "float32",
) -> dict[str, torch.Tensor]:
    """Move tensors to CPU, ensure contiguity, and cast floating-point weights."""
    key = dtype.lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unsupported export dtype '{dtype}'. Choose from {sorted(DTYPE_MAP)}.")
    target_dtype = DTYPE_MAP[key]
    return {
        name: (tensor.detach().cpu().to(dtype=target_dtype) if tensor.is_floating_point() else tensor.detach().cpu()).contiguous()
        for name, tensor in state_dict.items()
    }


def resolve_intensity_stats(
    task_spec: TaskSpec,
    ckpt_meta: Mapping[str, Any],
    stats_json: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve real clip bounds, mean, and std from JSON override, checkpoint, or task spec (no placeholders)."""
    stats: dict[str, Any] = {}
    if task_spec.clip_bounds is not None:
        stats["clip_bounds"] = list(task_spec.clip_bounds)
    if task_spec.mean is not None:
        stats["mean"] = float(task_spec.mean)
    if task_spec.std is not None:
        stats["std"] = float(task_spec.std)

    sources: list[Mapping[str, Any]] = []
    if isinstance(ckpt_meta.get("intensity_stats"), Mapping):
        sources.append(ckpt_meta["intensity_stats"])
    if stats_json is not None:
        stats_path = Path(stats_json)
        if not stats_path.is_file():
            raise FileNotFoundError(f"Stats JSON file not found: {stats_path}")
        sources.append(json.loads(stats_path.read_text(encoding="utf-8")))

    for src in sources:
        if src.get("clip_bounds") is not None:
            stats["clip_bounds"] = [float(src["clip_bounds"][0]), float(src["clip_bounds"][1])]
        if src.get("mean") is not None:
            stats["mean"] = float(src["mean"])
        if src.get("std") is not None:
            stats["std"] = float(src["std"])

    missing = [k for k in ("clip_bounds", "mean", "std") if k not in stats]
    if missing:
        raise ValueError(
            f"Missing real intensity statistics ({', '.join(missing)}) for task '{task_spec.name}'. "
            "Pass --stats-json or export from a training checkpoint containing intensity_stats."
        )
    if float(stats["std"]) <= 0.0:
        raise ValueError(f"Intensity std must be positive, got {stats['std']}")
    return stats


def resolve_benchmarks(
    config_path: str | Path,
    task_name: str,
    benchmarks_json: str | Path | None = None,
    include_task_benchmarks: bool = False,
) -> dict[str, Any]:
    if benchmarks_json is not None:
        bench_path = Path(benchmarks_json)
        if not bench_path.is_file():
            raise FileNotFoundError(f"Benchmarks JSON file not found: {bench_path}")
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        return dict(data) if isinstance(data, Mapping) else {"results": data}
    if include_task_benchmarks:
        benchmarks = load_tasks_yaml(config_path).get("tasks", {}).get(task_name, {}).get("benchmarks", {})
        return dict(benchmarks) if isinstance(benchmarks, Mapping) else {}
    return {}


def export_package(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    task: str | None = None,
    version: str | None = None,
    config_path: str | Path = DEFAULT_TASKS_YAML,
    stats_json: str | Path | None = None,
    benchmarks_json: str | Path | None = None,
    include_task_benchmarks: bool = False,
    min_volume_mm3: float | None = None,
    window_size: int | Sequence[int] | None = None,
    step_size: float | None = None,
    dtype: str = "float32",
    validate: bool = True,
) -> dict[str, Any]:
    """Export a checkpoint to a ``model.safetensors`` + ``model.json`` package."""
    from safetensors.torch import save_file

    state_dict, ckpt_meta = load_checkpoint_state(checkpoint_path, map_location="cpu")
    resolved_task = task or ckpt_meta.get("task")
    if not resolved_task:
        raise ValueError("Could not determine task name from checkpoint; pass --task explicitly.")

    task_spec = load_task_spec(config_path, str(resolved_task))
    defaults = load_tasks_yaml(config_path).get("defaults", {})
    stats = resolve_intensity_stats(task_spec, ckpt_meta, stats_json=stats_json)
    benchmarks = resolve_benchmarks(config_path, task_spec.name, benchmarks_json, include_task_benchmarks)

    arch = dict(ckpt_meta["model_config"]) if isinstance(ckpt_meta.get("model_config"), Mapping) else {}
    arch.setdefault("num_classes", task_spec.num_classes)

    export_tensors = prepare_state_dict_for_export(state_dict, dtype=dtype)
    extra: dict[str, Any] = {"export_dtype": dtype.lower(), "source_checkpoint": Path(checkpoint_path).name}
    for src_key, dst_key, cast in (
        ("best_val_loss", "best_val_loss", float),
        ("step", "training_steps", int),
        ("elapsed_seconds", "elapsed_seconds", float),
    ):
        if ckpt_meta.get(src_key) is not None:
            extra[dst_key] = cast(ckpt_meta[src_key])

    metadata = ModelMetadata.model_validate(
        {
            "task": task_spec.name,
            "version": version or str(ckpt_meta.get("version") or task_spec.version),
            "architecture": arch,
            "label_map": dict(task_spec.label_map),
            "ts_label_map": dict(task_spec.ts_label_map),
            "spacing": float(task_spec.spacing),
            "clip_bounds": tuple(stats["clip_bounds"]),
            "mean": float(stats["mean"]),
            "std": float(stats["std"]),
            "window_size": normalize_window_size(window_size if window_size is not None else defaults.get("window_size", 160)),
            "step_size": float(step_size if step_size is not None else defaults.get("step_size", 0.8)),
            "min_volume_mm3": float(min_volume_mm3 if min_volume_mm3 is not None else task_spec.min_volume_mm3),
            "benchmarks": benchmarks,
            **extra,
        }
    )

    num_params: int | None = None
    if validate:
        model = build_model_from_metadata(metadata)
        model.load_state_dict(
            {k: v.to(dtype=torch.float32) if v.is_floating_point() else v for k, v in export_tensors.items()},
            strict=True,
        )
        num_params = count_parameters(model)
        metadata = ModelMetadata.model_validate({**metadata.to_dict(), "num_parameters": int(num_params)})

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / MODEL_FILENAME
    metadata_path = out_dir / CONFIG_FILENAME
    save_file(export_tensors, str(model_path))
    save_metadata(metadata, metadata_path)

    return {
        "package_dir": str(out_dir),
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "num_parameters": num_params,
        "metadata": metadata.to_dict(),
    }


def cli(
    checkpoint: Annotated[Path, typer.Option("--checkpoint", help="Path to trained .pt or .safetensors file.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Destination directory for model package.")],
    task: Annotated[str | None, typer.Option("--task", help="Task name (abdomen14, spine26, thorax7).")] = None,
    version: Annotated[str | None, typer.Option("--version", help="Package version override.")] = None,
    config: Annotated[Path, typer.Option("--config", help="Path to configs/tasks.yaml.")] = DEFAULT_TASKS_YAML,
    stats_json: Annotated[Path | None, typer.Option("--stats-json")] = None,
    benchmarks_json: Annotated[Path | None, typer.Option("--benchmarks-json")] = None,
    include_task_benchmarks: Annotated[bool, typer.Option("--include-task-benchmarks")] = False,
    min_volume_mm3: Annotated[float | None, typer.Option("--min-volume-mm3")] = None,
    window_size: Annotated[list[int] | None, typer.Option("--window-size")] = None,
    step_size: Annotated[float | None, typer.Option("--step-size")] = None,
    dtype: Annotated[str, typer.Option("--dtype")] = "float32",
    no_validate: Annotated[bool, typer.Option("--no-validate")] = False,
) -> None:
    """Export a trained FennecSeg checkpoint to safetensors + model.json."""
    result = export_package(
        checkpoint_path=checkpoint,
        output_dir=output_dir,
        task=task,
        version=version,
        config_path=config,
        stats_json=stats_json,
        benchmarks_json=benchmarks_json,
        include_task_benchmarks=include_task_benchmarks,
        min_volume_mm3=min_volume_mm3,
        window_size=window_size,
        step_size=step_size,
        dtype=dtype,
        validate=not no_validate,
    )
    print(f"Exported '{result['metadata']['task']}@{result['metadata']['version']}' to {result['package_dir']}")
    if result["num_parameters"] is not None:
        print(f"Parameters: {result['num_parameters']:,}")
    print(f"Weights:    {result['model_path']}\nMetadata:   {result['metadata_path']}")


if __name__ == "__main__":
    typer.run(cli)
