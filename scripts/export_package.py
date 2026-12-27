"""Export a trained FennecSeg checkpoint to a standalone model package.

Writes a self-contained directory containing:
  - ``model.safetensors``: model weights in safetensors format.
  - ``model.json``: architecture, label map, intensity stats, inference defaults,
    and optional benchmark metrics.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from fennecseg.model import (
    DEFAULT_BLOCKS_PER_STAGE,
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    ResidualEncoderUNet3D,
    count_parameters,
)
from fennecseg.registry import (
    CONFIG_FILENAME,
    MODEL_FILENAME,
    ModelMetadata,
    normalize_window_size,
    save_metadata,
)
from training.dataset import TaskSpec, load_task_spec, load_tasks_yaml

DEFAULT_TASKS_YAML = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"


def load_checkpoint_payload(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load state dict and embedded metadata from a ``.pt`` or ``.safetensors`` file."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(path), device=str(map_location))
        return dict(state_dict), {}

    payload = torch.load(str(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload)!r}")

    if "model_state_dict" in payload and isinstance(payload["model_state_dict"], Mapping):
        state_dict = dict(payload["model_state_dict"])
        meta = {k: v for k, v in payload.items() if k != "model_state_dict"}
        return state_dict, meta
    if "state_dict" in payload and isinstance(payload["state_dict"], Mapping):
        state_dict = dict(payload["state_dict"])
        meta = {k: v for k, v in payload.items() if k != "state_dict"}
        return state_dict, meta

    if all(isinstance(v, torch.Tensor) for v in payload.values()):
        return dict(payload), {}

    raise ValueError(
        f"Could not locate model state dict in checkpoint {path}. "
        "Expected 'model_state_dict', 'state_dict', or a raw tensor mapping."
    )


def prepare_state_dict_for_export(
    state_dict: Mapping[str, torch.Tensor],
    dtype: str = "float32",
) -> dict[str, torch.Tensor]:
    """Move tensors to CPU, ensure contiguity, and cast floating-point weights."""
    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = dtype.lower()
    if key not in dtype_map:
        raise ValueError(f"Unsupported export dtype '{dtype}'. Choose from {sorted(dtype_map)}.")
    target_dtype = dtype_map[key]

    exported: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        out = tensor.detach().cpu()
        if out.is_floating_point():
            out = out.to(dtype=target_dtype)
        exported[name] = out.contiguous()
    return exported


def resolve_intensity_stats(
    task_spec: TaskSpec,
    ckpt_meta: Mapping[str, Any],
    stats_json: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve clip bounds, mean, and std from JSON override, checkpoint, or task spec."""
    stats: dict[str, Any] = {
        "clip_bounds": list(task_spec.clip_bounds),
        "mean": float(task_spec.mean),
        "std": float(task_spec.std),
    }

    embedded = ckpt_meta.get("intensity_stats")
    if isinstance(embedded, Mapping):
        if "clip_bounds" in embedded:
            stats["clip_bounds"] = [float(embedded["clip_bounds"][0]), float(embedded["clip_bounds"][1])]
        if "mean" in embedded:
            stats["mean"] = float(embedded["mean"])
        if "std" in embedded:
            stats["std"] = float(embedded["std"])

    if stats_json is not None:
        stats_path = Path(stats_json)
        if not stats_path.is_file():
            raise FileNotFoundError(f"Stats JSON file not found: {stats_path}")
        with stats_path.open("r", encoding="utf-8") as handle:
            override = json.load(handle)
        if "clip_bounds" in override:
            stats["clip_bounds"] = [float(override["clip_bounds"][0]), float(override["clip_bounds"][1])]
        if "mean" in override:
            stats["mean"] = float(override["mean"])
        if "std" in override:
            stats["std"] = float(override["std"])

    if float(stats["std"]) <= 0.0:
        raise ValueError(f"Intensity std must be positive, got {stats['std']}")
    return stats


def resolve_architecture(
    task_spec: TaskSpec,
    ckpt_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the architecture dictionary for ``model.json``."""
    embedded = ckpt_meta.get("model_config")
    if isinstance(embedded, Mapping):
        arch = dict(embedded)
        arch.setdefault("num_classes", task_spec.num_classes)
        arch.setdefault("in_channels", 1)
        arch.setdefault("channels", list(DEFAULT_CHANNELS))
        arch.setdefault("blocks_per_stage", list(DEFAULT_BLOCKS_PER_STAGE))
        arch.setdefault("strides", list(DEFAULT_STRIDES))
        arch.setdefault("negative_slope", 0.01)
        arch.setdefault("deep_supervision", False)
        return arch

    return {
        "in_channels": 1,
        "num_classes": int(task_spec.num_classes),
        "channels": list(DEFAULT_CHANNELS),
        "blocks_per_stage": list(DEFAULT_BLOCKS_PER_STAGE),
        "strides": list(DEFAULT_STRIDES),
        "negative_slope": 0.01,
        "deep_supervision": False,
    }


def resolve_benchmarks(
    config_path: str | Path,
    task_name: str,
    benchmarks_json: str | Path | None = None,
    include_task_benchmarks: bool = False,
) -> dict[str, Any]:
    """Load benchmark metrics from a JSON file or optionally from ``tasks.yaml``."""
    if benchmarks_json is not None:
        bench_path = Path(benchmarks_json)
        if not bench_path.is_file():
            raise FileNotFoundError(f"Benchmarks JSON file not found: {bench_path}")
        with bench_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return dict(data) if isinstance(data, Mapping) else {"results": data}

    if include_task_benchmarks:
        raw_yaml = load_tasks_yaml(config_path)
        task_block = raw_yaml.get("tasks", {}).get(task_name, {})
        benchmarks = task_block.get("benchmarks", {})
        if isinstance(benchmarks, Mapping):
            return dict(benchmarks)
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

    state_dict, ckpt_meta = load_checkpoint_payload(checkpoint_path, map_location="cpu")

    resolved_task = task or ckpt_meta.get("task")
    if not resolved_task:
        raise ValueError(
            "Could not determine task name from checkpoint; pass --task explicitly."
        )
    task_spec = load_task_spec(config_path, str(resolved_task))
    resolved_version = version or str(ckpt_meta.get("version") or task_spec.version)

    arch = resolve_architecture(task_spec, ckpt_meta)
    stats = resolve_intensity_stats(task_spec, ckpt_meta, stats_json=stats_json)
    benchmarks = resolve_benchmarks(
        config_path=config_path,
        task_name=task_spec.name,
        benchmarks_json=benchmarks_json,
        include_task_benchmarks=include_task_benchmarks,
    )

    defaults = load_tasks_yaml(config_path).get("defaults", {})
    default_window = normalize_window_size(defaults.get("window_size", (160, 160, 160)))
    resolved_window = normalize_window_size(window_size) if window_size is not None else default_window
    resolved_step = float(step_size) if step_size is not None else float(defaults.get("step_size", 0.8))
    resolved_min_vol = (
        float(min_volume_mm3) if min_volume_mm3 is not None else float(task_spec.min_volume_mm3)
    )

    export_tensors = prepare_state_dict_for_export(state_dict, dtype=dtype)

    num_params: int | None = None
    if validate:
        model = ResidualEncoderUNet3D(
            in_channels=int(arch["in_channels"]),
            num_classes=int(arch["num_classes"]),
            channels=[int(c) for c in arch["channels"]],
            blocks_per_stage=[int(b) for b in arch["blocks_per_stage"]],
            strides=[int(s) for s in arch["strides"]],
            negative_slope=float(arch.get("negative_slope", 0.01)),
        )
        load_state = {k: v.to(dtype=torch.float32) if v.is_floating_point() else v for k, v in export_tensors.items()}
        model.load_state_dict(load_state, strict=True)
        num_params = count_parameters(model)

    extra: dict[str, Any] = {
        "export_dtype": dtype.lower(),
        "source_checkpoint": str(Path(checkpoint_path).name),
    }
    if "best_val_loss" in ckpt_meta and ckpt_meta["best_val_loss"] is not None:
        extra["best_val_loss"] = float(ckpt_meta["best_val_loss"])
    if "step" in ckpt_meta and ckpt_meta["step"] is not None:
        extra["training_steps"] = int(ckpt_meta["step"])
    if "elapsed_seconds" in ckpt_meta and ckpt_meta["elapsed_seconds"] is not None:
        extra["elapsed_seconds"] = float(ckpt_meta["elapsed_seconds"])
    if num_params is not None:
        extra["num_parameters"] = int(num_params)

    metadata = ModelMetadata(
        task=task_spec.name,
        version=resolved_version,
        architecture=arch,
        label_map=dict(task_spec.label_map),
        ts_label_map=dict(task_spec.ts_label_map),
        spacing=float(task_spec.spacing),
        clip_bounds=(float(stats["clip_bounds"][0]), float(stats["clip_bounds"][1])),
        mean=float(stats["mean"]),
        std=float(stats["std"]),
        window_size=resolved_window,
        step_size=resolved_step,
        min_volume_mm3=resolved_min_vol,
        benchmarks=benchmarks,
        extra=extra,
    )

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


def parse_window_size_arg(values: Sequence[int]) -> tuple[int, int, int]:
    """Normalize CLI ``--window-size`` values (1 or 3 ints)."""
    if len(values) == 1:
        return normalize_window_size(int(values[0]))
    if len(values) == 3:
        return normalize_window_size([int(v) for v in values])
    raise ValueError(f"--window-size expects 1 or 3 integers, got {len(values)}")


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``fennecseg-export``."""
    parser = argparse.ArgumentParser(
        prog="fennecseg-export",
        description="Export a trained FennecSeg checkpoint to safetensors + model.json.",
    )
    parser.add_argument("--checkpoint", required=True, help="Path to trained .pt or .safetensors file.")
    parser.add_argument("--output-dir", required=True, help="Destination directory for the model package.")
    parser.add_argument("--task", default=None, help="Task name (abdomen14, spine26, thorax7).")
    parser.add_argument("--version", default=None, help="Package version override (e.g. 0.3.0).")
    parser.add_argument("--config", default=str(DEFAULT_TASKS_YAML), help="Path to configs/tasks.yaml.")
    parser.add_argument("--stats-json", default=None, help="Optional JSON file with clip_bounds/mean/std.")
    parser.add_argument("--benchmarks-json", default=None, help="Optional JSON file with benchmark metrics.")
    parser.add_argument(
        "--include-task-benchmarks",
        action="store_true",
        help="Include target benchmark metrics from tasks.yaml in model.json.",
    )
    parser.add_argument("--min-volume-mm3", type=float, default=None, help="Override post-processing threshold.")
    parser.add_argument(
        "--window-size",
        type=int,
        nargs="+",
        default=None,
        help="Sliding window size override (1 or 3 integers).",
    )
    parser.add_argument("--step-size", type=float, default=None, help="Sliding window step size override.")
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "fp32", "float16", "fp16", "bfloat16", "bf16"],
        help="Floating-point weight dtype for model.safetensors.",
    )
    parser.add_argument("--no-validate", action="store_true", help="Skip strict model state-dict validation.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for exporting a FennecSeg model package."""
    parser = build_parser()
    args = parser.parse_args(argv)
    window_size = parse_window_size_arg(args.window_size) if args.window_size is not None else None

    result = export_package(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        task=args.task,
        version=args.version,
        config_path=args.config,
        stats_json=args.stats_json,
        benchmarks_json=args.benchmarks_json,
        include_task_benchmarks=args.include_task_benchmarks,
        min_volume_mm3=args.min_volume_mm3,
        window_size=window_size,
        step_size=args.step_size,
        dtype=args.dtype,
        validate=not args.no_validate,
    )
    print(
        f"Exported FennecSeg package '{result['metadata']['task']}@{result['metadata']['version']}' "
        f"to {result['package_dir']}"
    )
    if result["num_parameters"] is not None:
        print(f"Parameters: {result['num_parameters']:,}")
    print(f"Weights:    {result['model_path']}")
    print(f"Metadata:   {result['metadata_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
