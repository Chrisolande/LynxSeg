"""Wall-clock polynomial learning rate scheduler and optimizer utilities for FennecSeg."""

from __future__ import annotations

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
    """Construct the FennecSeg SGD optimizer matching the paper recipe (fused CUDA when available)."""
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

        if initial_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = float(initial_lr)

        super().__init__(optimizer)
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

    def step(self, now: float | None = None) -> list[float]:
        if not self.ready:
            return super().step() or list(self.base_lrs)
        if self.start_time is None:
            self.start(now)
        new_lrs = self.get_lr(now)
        for group, lr in zip(self.optimizer.param_groups, new_lrs):
            group["lr"] = lr
        self.last_epoch += 1
        self._last_lr = list(new_lrs)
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


__all__ = [
    "DEFAULT_INITIAL_LR",
    "DEFAULT_MOMENTUM",
    "DEFAULT_POLY_POWER",
    "DEFAULT_WEIGHT_DECAY",
    "WallClockPolyScheduler",
    "build_optimizer",
    "compute_poly_lr",
]
