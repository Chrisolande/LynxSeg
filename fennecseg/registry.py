from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from fennecseg.model import (
    DEFAULT_BLOCKS_PER_STAGE,
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    ResidualEncoderUNet3D,
)

CONFIG_FILENAME = "model.json"
MODEL_FILENAME = "model.safetensors"
DEFAULT_CACHE_ENV = "FENNECSEG_CACHE_DIR"
DEFAULT_HF_REPO_ID = "fennecseg/fennecseg-models"

DEFAULT_MODEL_VERSIONS: dict[str, str] = {
    "abdomen14": "0.3.0",
    "spine26": "0.1.0",
    "thorax7": "0.1.0",
}


def parse_int_key_dict(mapping: Mapping[Any, Any], value_type: type) -> dict[int, Any]:
    """Convert JSON string-keyed mappings into integer-keyed dictionaries."""
    result: dict[int, Any] = {}
    for key, value in mapping.items():
        result[int(key)] = value_type(value)
    return result


def normalize_window_size(value: int | Sequence[int]) -> tuple[int, int, int]:
    """Normalize scalar or 3-element window size into a (D, H, W) tuple."""
    if isinstance(value, (int, float)):
        size = int(value)
        return (size, size, size)
    values = tuple(int(v) for v in value)
    if len(values) != 3:
        raise ValueError(f"Expected 3-element window_size or scalar int, got {value!r}")
    return values


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve 'auto', string device specs, or torch.device objects."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class ModelMetadata:
    """Parsed contents of a FennecSeg package `model.json` manifest."""

    task: str
    version: str
    architecture: dict[str, Any]
    label_map: dict[int, str]
    ts_label_map: dict[int, int] = field(default_factory=dict)
    spacing: float = 1.5
    clip_bounds: tuple[float, float] = (-1000.0, 1000.0)
    mean: float = 0.0
    std: float = 1.0
    window_size: tuple[int, int, int] = (160, 160, 160)
    step_size: float = 0.8
    min_volume_mm3: float = 0.0
    benchmarks: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return int(self.architecture["num_classes"])

    @property
    def spacing_tuple(self) -> tuple[float, float, float]:
        return (float(self.spacing), float(self.spacing), float(self.spacing))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelMetadata:
        known_keys = {
            "task",
            "version",
            "architecture",
            "arch",
            "label_map",
            "ts_label_map",
            "spacing",
            "clip_bounds",
            "mean",
            "std",
            "window_size",
            "step_size",
            "min_volume_mm3",
            "benchmarks",
        }
        raw_arch = data.get("architecture") or data.get("arch") or {}
        label_map_raw = data.get("label_map") or {}
        label_map = parse_int_key_dict(label_map_raw, str)

        ts_label_map_raw = data.get("ts_label_map") or {}
        ts_label_map = parse_int_key_dict(ts_label_map_raw, int)

        num_classes = int(raw_arch.get("num_classes", len(label_map) if label_map else 15))
        if label_map and 0 not in label_map and num_classes == len(label_map) + 1:
            label_map[0] = "background"

        architecture: dict[str, Any] = {
            "in_channels": int(raw_arch.get("in_channels", 1)),
            "num_classes": num_classes,
            "channels": [int(c) for c in raw_arch.get("channels", DEFAULT_CHANNELS)],
            "blocks_per_stage": [int(b) for b in raw_arch.get("blocks_per_stage", DEFAULT_BLOCKS_PER_STAGE)],
            "strides": [int(s) for s in raw_arch.get("strides", DEFAULT_STRIDES)],
            "negative_slope": float(raw_arch.get("negative_slope", 0.01)),
            "deep_supervision": bool(raw_arch.get("deep_supervision", False)),
        }

        raw_clip = data.get("clip_bounds", (-1000.0, 1000.0))
        if len(raw_clip) != 2:
            raise ValueError(f"clip_bounds must have length 2, got {raw_clip!r}")
        clip_bounds = (float(raw_clip[0]), float(raw_clip[1]))

        window_size = normalize_window_size(data.get("window_size", 160))
        extra = {k: v for k, v in data.items() if k not in known_keys}

        return cls(
            task=str(data.get("task", "unknown")),
            version=str(data.get("version", "0.0.0")),
            architecture=architecture,
            label_map=label_map,
            ts_label_map=ts_label_map,
            spacing=float(data.get("spacing", 1.5)),
            clip_bounds=clip_bounds,
            mean=float(data.get("mean", 0.0)),
            std=float(data.get("std", 1.0)),
            window_size=window_size,
            step_size=float(data.get("step_size", 0.8)),
            min_volume_mm3=float(data.get("min_volume_mm3", 0.0)),
            benchmarks=dict(data.get("benchmarks", {})),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task": self.task,
            "version": self.version,
            "architecture": dict(self.architecture),
            "label_map": {str(k): v for k, v in sorted(self.label_map.items())},
            "ts_label_map": {str(k): int(v) for k, v in sorted(self.ts_label_map.items())},
            "spacing": float(self.spacing),
            "clip_bounds": [float(self.clip_bounds[0]), float(self.clip_bounds[1])],
            "mean": float(self.mean),
            "std": float(self.std),
            "window_size": list(self.window_size),
            "step_size": float(self.step_size),
            "min_volume_mm3": float(self.min_volume_mm3),
            "benchmarks": dict(self.benchmarks),
        }
        payload.update(self.extra)
        return payload


@dataclass
class LoadedModel:
    """Container for an instantiated model, its metadata, package path, and device."""

    model: ResidualEncoderUNet3D
    metadata: ModelMetadata
    package_dir: Path
    device: torch.device


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """Parse a model spec like 'abdomen14' or 'abdomen14@0.3.0'."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Model specification must be non-empty.")
    if "@" in cleaned:
        task, version = cleaned.split("@", 1)
        task = task.strip()
        version = version.strip()
        if not task or not version:
            raise ValueError(f"Invalid model specification: {spec!r}")
        return task, version
    return cleaned, None


def get_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the local cache directory for downloaded model packages."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    env_dir = os.environ.get(DEFAULT_CACHE_ENV)
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".cache" / "fennecseg").resolve()


def is_valid_package_dir(path: Path) -> bool:
    """Check whether a directory contains both model.json and model.safetensors."""
    return path.is_dir() and (path / CONFIG_FILENAME).is_file() and (path / MODEL_FILENAME).is_file()


def find_cached_package(cache_root: Path, task: str, version: str | None) -> Path | None:
    """Search cache_root for a local package matching task and optional version."""
    if not cache_root.is_dir():
        return None

    if version is not None:
        candidates = [
            cache_root / f"{task}-v{version}",
            cache_root / f"{task}@{version}",
            cache_root / task / version,
            cache_root / task,
        ]
        for candidate in candidates:
            if is_valid_package_dir(candidate):
                return candidate
        return None

    default_version = DEFAULT_MODEL_VERSIONS.get(task)
    if default_version is not None:
        exact = find_cached_package(cache_root, task, default_version)
        if exact is not None:
            return exact

    direct = cache_root / task
    if is_valid_package_dir(direct):
        return direct

    prefix_matches = sorted(
        p for p in cache_root.iterdir() if p.name.startswith(f"{task}-v") and is_valid_package_dir(p)
    )
    if prefix_matches:
        return prefix_matches[-1]
    return None


def download_from_hub(
    task: str,
    version: str | None,
    cache_root: Path,
    repo_id: str = DEFAULT_HF_REPO_ID,
) -> Path:
    """Download a versioned FennecSeg package from Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    resolved_version = version or DEFAULT_MODEL_VERSIONS.get(task)
    if resolved_version is None:
        raise ValueError(
            f"Unknown task {task!r} without explicit version; specify '<task>@<version>' or a local path."
        )

    tag = f"{task}-v{resolved_version}"
    target_dir = cache_root / tag
    target_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        revision=tag,
        local_dir=str(target_dir),
        allow_patterns=[CONFIG_FILENAME, MODEL_FILENAME, f"{task}/*"],
    )

    if is_valid_package_dir(target_dir):
        return target_dir
    nested = target_dir / task
    if is_valid_package_dir(nested):
        return nested
    raise FileNotFoundError(
        f"Downloaded repository {repo_id!r} at tag {tag!r}, but {CONFIG_FILENAME} and {MODEL_FILENAME} were not found."
    )


def resolve_package_dir(
    spec: str | Path,
    cache_dir: str | Path | None = None,
    repo_id: str = DEFAULT_HF_REPO_ID,
    local_files_only: bool = False,
) -> Path:
    """Resolve a local directory path or '<task>[@<version>]' spec to a package directory."""
    spec_path = Path(spec).expanduser()
    if is_valid_package_dir(spec_path):
        return spec_path.resolve()

    spec_str = str(spec)
    if spec_path.exists() and spec_path.is_dir():
        raise FileNotFoundError(
            f"Directory {spec_path} exists but does not contain both {CONFIG_FILENAME} and {MODEL_FILENAME}."
        )

    task, version = parse_model_spec(spec_str)
    cache_root = get_cache_dir(cache_dir)
    cached = find_cached_package(cache_root, task, version)
    if cached is not None:
        return cached

    if local_files_only:
        raise FileNotFoundError(
            f"Model package {spec_str!r} not found locally in {cache_root} and local_files_only=True."
        )

    return download_from_hub(task=task, version=version, cache_root=cache_root, repo_id=repo_id)


def load_metadata(package_dir: str | Path) -> ModelMetadata:
    """Load and validate model.json from a package directory."""
    cfg_path = Path(package_dir) / CONFIG_FILENAME
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return ModelMetadata.from_dict(data)


def save_metadata(metadata: ModelMetadata, out_path: str | Path) -> Path:
    """Serialize ModelMetadata as formatted JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata.to_dict(), handle, indent=2)
    return path


def build_model_from_metadata(metadata: ModelMetadata) -> ResidualEncoderUNet3D:
    """Instantiate ResidualEncoderUNet3D from ModelMetadata architecture settings."""
    arch = metadata.architecture
    return ResidualEncoderUNet3D(
        in_channels=int(arch["in_channels"]),
        num_classes=int(arch["num_classes"]),
        channels=arch["channels"],
        blocks_per_stage=arch["blocks_per_stage"],
        strides=arch["strides"],
        negative_slope=float(arch.get("negative_slope", 0.01)),
    )


def load_package(
    spec: str | Path,
    device: str | torch.device = "auto",
    cache_dir: str | Path | None = None,
    repo_id: str = DEFAULT_HF_REPO_ID,
    local_files_only: bool = False,
) -> LoadedModel:
    """Load a FennecSeg model package (weights + metadata) ready for inference."""
    from safetensors.torch import load_file

    package_dir = resolve_package_dir(
        spec=spec,
        cache_dir=cache_dir,
        repo_id=repo_id,
        local_files_only=local_files_only,
    )
    metadata = load_metadata(package_dir)
    model = build_model_from_metadata(metadata)

    weights_path = package_dir / MODEL_FILENAME
    state_dict = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)

    target_device = resolve_device(device)
    model.to(target_device)
    model.eval()

    return LoadedModel(
        model=model,
        metadata=metadata,
        package_dir=package_dir,
        device=target_device,
    )
