"""Parameter counting and checkpoint weight loading utilities."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint_state(
    ckpt_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """Load state dict and embedded metadata from a ``.pt`` or ``.safetensors`` file."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path), device=str(map_location))), {}

    payload = torch.load(str(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Unsupported checkpoint format in {path}")
    for key in ("model_state_dict", "state_dict"):
        if isinstance(payload.get(key), Mapping):
            return dict(payload[key]), {k: v for k, v in payload.items() if k != key}
    if all(isinstance(v, torch.Tensor) for v in payload.values()):
        return dict(payload), {}
    raise ValueError(f"Could not locate model state dict in checkpoint {path}.")


def load_warm_start_weights(
    model: nn.Module,
    ckpt_path: str | Path,
    map_location: str | torch.device = "cpu",
    skip_prefixes: Sequence[str] | None = None,
    target_task: str | None = None,
) -> tuple[list[str], list[str]]:
    """Load matching weights from a checkpoint or safetensors file."""
    state, meta = load_checkpoint_state(ckpt_path, map_location=map_location)
    if skip_prefixes is None:
        ckpt_task = meta.get("task")
        effective_skip: Sequence[str] = (
            () if (target_task is not None and ckpt_task == target_task) else ("seg_head.",)
        )
    else:
        effective_skip = skip_prefixes

    model_state = model.state_dict()
    loaded_keys: list[str] = []
    skipped_keys: list[str] = []
    filtered: dict[str, torch.Tensor] = {}

    for key, value in state.items():
        if (
            any(key.startswith(prefix) for prefix in effective_skip)
            or key not in model_state
            or model_state[key].shape != value.shape
        ):
            skipped_keys.append(key)
            continue
        filtered[key] = value
        loaded_keys.append(key)

    model.load_state_dict(filtered, strict=False)
    return loaded_keys, skipped_keys


__all__ = [
    "count_parameters",
    "load_checkpoint_state",
    "load_warm_start_weights",
]
