"""Wall-clock learning rate schedulers, EMA, and optimizer utilities for LynxSeg."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler

DEFAULT_INITIAL_LR = 0.01
DEFAULT_MOMENTUM = 0.99
DEFAULT_WEIGHT_DECAY = 3e-5
DEFAULT_POLY_POWER = 0.9


def compute_poly_lr(
    progress: float,
    initial_lr: float = DEFAULT_INITIAL_LR,
    power: float = DEFAULT_POLY_POWER,
    min_lr: float = 0.0,
) -> float:
    """Compute polynomial-decayed learning rate for progress in [0, 1]."""
    clamped = max(0.0, min(1.0, float(progress)))
    return max(float(min_lr), float(initial_lr) * ((1.0 - clamped) ** float(power)))


def build_optimizer(
    model: nn.Module,
    lr: float = DEFAULT_INITIAL_LR,
    momentum: float = DEFAULT_MOMENTUM,
    nesterov: bool = True,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
) -> torch.optim.SGD:
    """Construct the SGD optimizer (fused CUDA when available)."""
    params = list(model.parameters())
    use_fused = bool(params) and all(p.is_cuda for p in params)
    kwargs: dict[str, Any] = {
        "lr": lr,
        "momentum": momentum,
        "nesterov": nesterov,
        "weight_decay": weight_decay,
    }
    if use_fused:
        try:
            return torch.optim.SGD(params, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.SGD(params, **kwargs)


class WallClockPolyScheduler(LRScheduler):
    """Polynomial LR scheduler driven by monotonic wall-clock elapsed time."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        budget_seconds: float,
        initial_lr: float | None = None,
        power: float = DEFAULT_POLY_POWER,
        min_lr: float = 0.0,
        time_fn: Callable[[], float] = time.monotonic,
        elapsed_offset: float = 0.0,
    ) -> None:
        if budget_seconds <= 0.0:
            raise ValueError(f"budget_seconds must be > 0, got {budget_seconds}")
        if power < 0.0:
            raise ValueError(f"power must be >= 0, got {power}")
        if elapsed_offset < 0.0:
            raise ValueError(f"elapsed_offset must be >= 0, got {elapsed_offset}")

        self.budget_seconds = float(budget_seconds)
        self.power = float(power)
        self.min_lr = float(min_lr)
        self.time_fn = time_fn
        self.elapsed_offset = float(elapsed_offset)
        self.start_time: float | None = None
        self.last_progress = 0.0
        self.pending_now: float | None = None
        self.ready = False
        self.last_lr: list[float] = []

        if initial_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = float(initial_lr)

        super().__init__(optimizer)
        self.last_lr = [float(g["lr"]) for g in optimizer.param_groups]
        self.ready = True

    def start(self, now: float | None = None) -> float:
        self.start_time = float(self.time_fn() if now is None else now)
        return self.start_time

    def elapsed_seconds(self, now: float | None = None) -> float:
        if self.start_time is None:
            return self.elapsed_offset
        current = float(self.time_fn() if now is None else now)
        return max(0.0, current - self.start_time) + self.elapsed_offset

    def progress(self, now: float | None = None) -> float:
        return min(1.0, self.elapsed_seconds(now) / self.budget_seconds)

    def should_stop(self, now: float | None = None) -> bool:
        return self.elapsed_seconds(now) >= self.budget_seconds

    def remaining_seconds(self, now: float | None = None) -> float:
        return max(0.0, self.budget_seconds - self.elapsed_seconds(now))

    def get_lr(self, now: float | None = None) -> list[float]:
        prog = self.progress(self.pending_now if now is None else now)
        self.last_progress = prog
        return [compute_poly_lr(prog, base_lr, self.power, self.min_lr) for base_lr in self.base_lrs]

    def get_last_lr(self) -> list[float]:
        return list(self.last_lr)

    def step(self, now: float | None = None) -> list[float]:
        if not self.ready:
            return super().step() or list(self.base_lrs)
        if self.start_time is None:
            self.start(now)
        new_lrs = self.get_lr(now)
        for group, lr in zip(self.optimizer.param_groups, new_lrs):
            group["lr"] = lr
        self.last_epoch += 1
        self.last_lr = list(new_lrs)
        return new_lrs

    def state_dict(self) -> dict[str, Any]:
        state = {k: v for k, v in super().state_dict().items() if k not in {"time_fn", "pending_now", "ready"}}
        state["elapsed_offset"] = self.elapsed_seconds()
        state["start_time"] = None
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        cleaned = {k: v for k, v in state_dict.items() if k not in {"time_fn", "pending_now", "ready"}}
        super().load_state_dict(cleaned)
        self.start_time = None


def build_adamw_optimizer(
    model: nn.Module,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Construct AdamW optimizer with no decay on biases, normalization, and 3D GRN parameters."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "grn" in name.lower()
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    all_params = decay_params + no_decay_params
    use_fused = bool(all_params) and all(p.is_cuda for p in all_params)
    kwargs: dict[str, Any] = {"lr": float(lr), "betas": betas, "eps": float(eps)}
    if use_fused:
        try:
            return torch.optim.AdamW(param_groups, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(param_groups, **kwargs)


def compute_warmup_cosine_lr(
    progress: float,
    step: int,
    initial_lr: float,
    min_lr: float = 1e-5,
    warmup_steps: int = 500,
) -> float:
    """Compute linear-warmup + cosine-annealed learning rate."""
    clamped_prog = max(0.0, min(1.0, float(progress)))
    if warmup_steps > 0 and step < warmup_steps:
        warm_factor = float(step + 1) / float(warmup_steps)
        return max(float(min_lr), float(initial_lr) * warm_factor)
    cosine = 0.5 * (1.0 + math.cos(math.pi * clamped_prog))
    return float(min_lr) + (float(initial_lr) - float(min_lr)) * cosine


class WallClockWarmupCosineScheduler(LRScheduler):
    """Wall-clock cosine LR scheduler with step-based linear warmup (SegLite-CT / MedNeXt-v2)."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        budget_seconds: float,
        initial_lr: float | None = None,
        min_lr: float = 1e-5,
        warmup_steps: int = 500,
        time_fn: Callable[[], float] = time.monotonic,
        elapsed_offset: float = 0.0,
    ) -> None:
        if budget_seconds <= 0.0:
            raise ValueError(f"budget_seconds must be > 0, got {budget_seconds}")
        self.budget_seconds = float(budget_seconds)
        self.min_lr = float(min_lr)
        self.warmup_steps = max(0, int(warmup_steps))
        self.time_fn = time_fn
        self.elapsed_offset = float(elapsed_offset)
        self.start_time: float | None = None
        self.last_progress = 0.0
        self.step_count = 0
        self.pending_now: float | None = None
        self.ready = False
        self.last_lr: list[float] = []

        if initial_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = float(initial_lr)

        super().__init__(optimizer)
        self.last_lr = [float(g["lr"]) for g in optimizer.param_groups]
        self.ready = True

    def start(self, now: float | None = None) -> float:
        self.start_time = float(self.time_fn() if now is None else now)
        return self.start_time

    def elapsed_seconds(self, now: float | None = None) -> float:
        if self.start_time is None:
            return self.elapsed_offset
        current = float(self.time_fn() if now is None else now)
        return max(0.0, current - self.start_time) + self.elapsed_offset

    def progress(self, now: float | None = None) -> float:
        return min(1.0, self.elapsed_seconds(now) / self.budget_seconds)

    def should_stop(self, now: float | None = None) -> bool:
        return self.elapsed_seconds(now) >= self.budget_seconds

    def remaining_seconds(self, now: float | None = None) -> float:
        return max(0.0, self.budget_seconds - self.elapsed_seconds(now))

    def get_lr(self, now: float | None = None) -> list[float]:
        prog = self.progress(self.pending_now if now is None else now)
        self.last_progress = prog
        return [
            compute_warmup_cosine_lr(prog, self.step_count, base_lr, self.min_lr, self.warmup_steps)
            for base_lr in self.base_lrs
        ]

    def get_last_lr(self) -> list[float]:
        return list(self.last_lr)

    def step(self, now: float | None = None) -> list[float]:
        if not self.ready:
            return super().step() or list(self.base_lrs)
        if self.start_time is None:
            self.start(now)
        new_lrs = self.get_lr(now)
        for group, lr in zip(self.optimizer.param_groups, new_lrs):
            group["lr"] = lr
        self.step_count += 1
        self.last_epoch += 1
        self.last_lr = list(new_lrs)
        return new_lrs

    def state_dict(self) -> dict[str, Any]:
        state = {k: v for k, v in super().state_dict().items() if k not in {"time_fn", "pending_now", "ready"}}
        state["elapsed_offset"] = self.elapsed_seconds()
        state["start_time"] = None
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        cleaned = {k: v for k, v in state_dict.items() if k not in {"time_fn", "pending_now", "ready"}}
        super().load_state_dict(cleaned)
        self.start_time = None


class ModelEMA:
    """Exponential Moving Average of model weights (decay=0.999, SegLite-CT App. E3)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        # Warm up effective decay early so EMA tracks rapidly moving initial weights.
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        src_state = model.state_dict()
        for key, dst_val in self.ema_model.state_dict().items():
            src_val = src_state[key].detach()
            if dst_val.is_floating_point():
                dst_val.mul_(eff_decay).add_(src_val.to(device=dst_val.device, dtype=dst_val.dtype), alpha=1.0 - eff_decay)
            else:
                dst_val.copy_(src_val.to(device=dst_val.device))

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "num_updates": self.num_updates, "model_state_dict": self.ema_model.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        if "model_state_dict" in state:
            self.ema_model.load_state_dict(state["model_state_dict"], strict=True)


__all__ = [
    "DEFAULT_INITIAL_LR",
    "DEFAULT_MOMENTUM",
    "DEFAULT_POLY_POWER",
    "DEFAULT_WEIGHT_DECAY",
    "ModelEMA",
    "WallClockPolyScheduler",
    "WallClockWarmupCosineScheduler",
    "build_adamw_optimizer",
    "build_optimizer",
    "compute_poly_lr",
    "compute_warmup_cosine_lr",
]
