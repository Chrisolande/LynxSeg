from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from fennecseg.lynxseg import LYNXSEG_PRESETS, LynxSeg3D
from fennecseg.model import (
    DEFAULT_BLOCKS_PER_STAGE,
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    ResidualEncoderUNet3D,
)

CONFIG_FILENAME = "model.json"
MODEL_FILENAME = "model.safetensors"
DEFAULT_CACHE_ENV = "FENNECSEG_CACHE_DIR"
DEFAULT_HF_REPO_ID = "amine0110/fennecseg"

DEFAULT_MODEL_VERSIONS: dict[str, str] = {
    "abdomen14": "0.3.0",
    "spine26": "0.1.0",
    "thorax7": "0.1.0",
}


def normalize_window_size(value: int | Sequence[int]) -> tuple[int, int, int]:
    """Normalize scalar or 3-element window size into a (D, H, W) tuple."""
    if isinstance(value, (int, float)):
        size = int(value)
        return (size, size, size)
    values = tuple(int(v) for v in value)
    if len(values) == 1:
        return (values[0], values[0], values[0])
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


class ModelMetadata(BaseModel):
    """Parsed contents of a FennecSeg package `model.json` manifest."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    task: str = "unknown"
    version: str = "0.0.0"
    architecture: dict[str, Any] = Field(default_factory=dict, validation_alias=AliasChoices("architecture", "arch"))
    label_map: dict[int, str] = Field(default_factory=dict)
    ts_label_map: dict[int, int] = Field(default_factory=dict)
    spacing: float = 1.5
    clip_bounds: tuple[float, float] = (-1000.0, 1000.0)
    mean: float = 0.0
    std: float = 1.0
    window_size: tuple[int, int, int] = (160, 160, 160)
    step_size: float = 0.8
    min_volume_mm3: float = 0.0
    benchmarks: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def flatten_extra_field(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and isinstance(data.get("extra"), Mapping):
            merged = {k: v for k, v in data.items() if k != "extra"}
            merged.update(data["extra"])
            return merged
        return data

    @field_validator("window_size", mode="before")
    @classmethod
    def validate_window_size(cls, value: Any) -> tuple[int, int, int]:
        return normalize_window_size(value)

    @model_validator(mode="after")
    def populate_architecture_defaults(self) -> ModelMetadata:
        raw_arch = self.architecture or {}
        num_classes = int(raw_arch.get("num_classes", len(self.label_map) if self.label_map else 15))
        if self.label_map and 0 not in self.label_map and num_classes == len(self.label_map) + 1:
            self.label_map[0] = "background"
        arch_type = str(raw_arch.get("arch_type", "resenc_unet")).lower()
        if arch_type == "lynxseg":
            preset = str(raw_arch.get("preset", "base_d")).lower()
            defaults = LYNXSEG_PRESETS.get(preset, LYNXSEG_PRESETS["base_d"])
            self.architecture = {
                "arch_type": "lynxseg",
                "preset": preset,
                "in_channels": int(raw_arch.get("in_channels", 1)),
                "num_classes": num_classes,
                "channels": [int(c) for c in raw_arch.get("channels", defaults["channels"])],
                "enc_blocks": [int(b) for b in raw_arch.get("enc_blocks", defaults["enc_blocks"])],
                "expansions": [int(r) for r in raw_arch.get("expansions", defaults["expansions"])],
                "trunk_dilations": [int(d) for d in raw_arch.get("trunk_dilations", defaults["trunk_dilations"])],
                "trunk_dense": bool(raw_arch.get("trunk_dense", defaults["trunk_dense"])),
                "norm_groups": int(raw_arch.get("norm_groups", defaults["norm_groups"])),
                "deep_supervision": bool(raw_arch.get("deep_supervision", True)),
            }
        else:
            self.architecture = {
                "arch_type": "resenc_unet",
                "in_channels": int(raw_arch.get("in_channels", 1)),
                "num_classes": num_classes,
                "channels": [int(c) for c in raw_arch.get("channels", DEFAULT_CHANNELS)],
                "blocks_per_stage": [int(b) for b in raw_arch.get("blocks_per_stage", DEFAULT_BLOCKS_PER_STAGE)],
                "strides": [int(s) for s in raw_arch.get("strides", DEFAULT_STRIDES)],
                "negative_slope": float(raw_arch.get("negative_slope", 0.01)),
                "deep_supervision": bool(raw_arch.get("deep_supervision", False)),
            }
        return self

    @property
    def num_classes(self) -> int:
        return int(self.architecture["num_classes"])

    @property
    def spacing_tuple(self) -> tuple[float, float, float]:
        return (float(self.spacing), float(self.spacing), float(self.spacing))

    @property
    def extra(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelMetadata:
        return cls.model_validate(data)

    def to_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["label_map"] = {str(k): v for k, v in sorted(self.label_map.items())}
        payload["ts_label_map"] = {str(k): int(v) for k, v in sorted(self.ts_label_map.items())}
        return payload


@dataclass
class LoadedModel:
    """Container for an instantiated model, its metadata, package path, and device."""

    model: nn.Module
    metadata: ModelMetadata
    package_dir: Path
    device: torch.device


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """Parse a model spec like 'abdomen14' or 'abdomen14@0.3.0'."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Model specification must be non-empty.")
    if "@" in cleaned:
        task, version = (part.strip() for part in cleaned.split("@", 1))
        if not task or not version:
            raise ValueError(f"Invalid model specification: {spec!r}")
        return task, version
    return cleaned, None


def get_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the local cache directory for downloaded model packages."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    env_dir = os.environ.get(DEFAULT_CACHE_ENV)
    return Path(env_dir).expanduser().resolve() if env_dir else (Path.home() / ".cache" / "fennecseg").resolve()


def is_valid_package_dir(path: Path) -> bool:
    """Check whether a directory contains both model.json and model.safetensors."""
    return path.is_dir() and (path / CONFIG_FILENAME).is_file() and (path / MODEL_FILENAME).is_file()


def find_cached_package(cache_root: Path, task: str, version: str | None) -> Path | None:
    """Search cache_root for a local package matching task and optional version."""
    if not cache_root.is_dir():
        return None
    if version is not None:
        candidates = (
            cache_root / f"{task}-v{version}",
            cache_root / f"{task}@{version}",
            cache_root / task / version,
            cache_root / task,
        )
        return next((c for c in candidates if is_valid_package_dir(c)), None)

    if (default_version := DEFAULT_MODEL_VERSIONS.get(task)) is not None:
        if (exact := find_cached_package(cache_root, task, default_version)) is not None:
            return exact
    if is_valid_package_dir(cache_root / task):
        return cache_root / task
    prefix_matches = sorted(p for p in cache_root.iterdir() if p.name.startswith(f"{task}-v") and is_valid_package_dir(p))
    return prefix_matches[-1] if prefix_matches else None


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
        raise ValueError(f"Unknown task {task!r} without explicit version; specify '<task>@<version>' or a local path.")
    tag = f"{task}-v{resolved_version}"
    target_dir = cache_root / tag
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=tag,
        local_dir=str(target_dir),
        allow_patterns=[CONFIG_FILENAME, MODEL_FILENAME, f"{task}/*"],
    )
    for candidate in (target_dir, target_dir / task):
        if is_valid_package_dir(candidate):
            return candidate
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
    if spec_path.exists() and spec_path.is_dir():
        raise FileNotFoundError(f"Directory {spec_path} exists but lacks {CONFIG_FILENAME} and {MODEL_FILENAME}.")

    task, version = parse_model_spec(str(spec))
    cache_root = get_cache_dir(cache_dir)
    if (cached := find_cached_package(cache_root, task, version)) is not None:
        return cached
    if local_files_only:
        raise FileNotFoundError(f"Model package {spec!r} not found locally in {cache_root} and local_files_only=True.")
    return download_from_hub(task=task, version=version, cache_root=cache_root, repo_id=repo_id)


def load_metadata(package_dir: str | Path) -> ModelMetadata:
    """Load and validate model.json from a package directory."""
    cfg_path = Path(package_dir) / CONFIG_FILENAME
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {cfg_path}")
    return ModelMetadata.model_validate_json(cfg_path.read_text(encoding="utf-8"))


def save_metadata(metadata: ModelMetadata, out_path: str | Path) -> Path:
    """Serialize ModelMetadata as formatted JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    return path


def build_model_from_metadata(metadata: ModelMetadata) -> nn.Module:
    """Instantiate ``LynxSeg3D`` or ``ResidualEncoderUNet3D`` from ``ModelMetadata``."""
    arch = metadata.architecture
    if str(arch.get("arch_type", "resenc_unet")).lower() == "lynxseg":
        return LynxSeg3D(
            in_channels=int(arch["in_channels"]),
            num_classes=int(arch["num_classes"]),
            channels=arch["channels"],
            enc_blocks=arch["enc_blocks"],
            expansions=arch["expansions"],
            trunk_dilations=arch["trunk_dilations"],
            trunk_dense=bool(arch["trunk_dense"]),
            norm_groups=int(arch.get("norm_groups", 8)),
            deep_supervision=bool(arch.get("deep_supervision", True)),
            preset=str(arch.get("preset", "base_d")),
        )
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
    channels_last_3d: bool = False,
    compile_model: bool = False,
) -> LoadedModel:
    """Load a FennecSeg model package (weights + metadata) ready for inference."""
    from safetensors.torch import load_file

    package_dir = resolve_package_dir(spec, cache_dir=cache_dir, repo_id=repo_id, local_files_only=local_files_only)
    metadata = load_metadata(package_dir)
    model = build_model_from_metadata(metadata)
    model.load_state_dict(load_file(str(package_dir / MODEL_FILENAME), device="cpu"), strict=True)
    target_device = resolve_device(device)
    model.to(target_device).eval()
    if channels_last_3d and target_device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model, mode="reduce-overhead")
    return LoadedModel(model=model, metadata=metadata, package_dir=package_dir, device=target_device)
