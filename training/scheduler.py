"""Wall-clock polynomial learning rate scheduler and optimizer utilities for FennecSeg."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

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
    decayed = float(initial_lr) * ((1.0 - clamped) ** float(power))
    return max(float(min_lr), decayed)


def build_optimizer(
    model: nn.Module,
    lr: float = DEFAULT_INITIAL_LR,
    momentum: float = DEFAULT_MOMENTUM,
    nesterov: bool = True,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
) -> torch.optim.SGD:
    """Construct the FennecSeg SGD optimizer matching the paper recipe."""
    return torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        nesterov=nesterov,
        weight_decay=weight_decay,
    )


class WallClockPolyScheduler:
    """Polynomial LR scheduler driven by monotonic wall-clock elapsed time.

    Follows:
        progress = min(1.0, elapsed_seconds / budget_seconds)
        lr = initial_lr * (1.0 - progress) ** power
    """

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

        self.optimizer = optimizer
        self.budget_seconds = float(budget_seconds)
        self.power = float(power)
        self.min_lr = float(min_lr)
        self.time_fn = time_fn
        self.elapsed_offset = float(elapsed_offset)
        self.start_time: float | None = None

        if initial_lr is None:
            self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        else:
            self.base_lrs = [float(initial_lr) for _ in optimizer.param_groups]
            for group, base_lr in zip(optimizer.param_groups, self.base_lrs):
                group["lr"] = base_lr

        self.last_lrs = list(self.base_lrs)
        self.last_progress = 0.0

    def start(self, now: float | None = None) -> float:
        """Mark the start timestamp for wall-clock budgeting."""
        self.start_time = float(self.time_fn() if now is None else now)
        return self.start_time

    def elapsed_seconds(self, now: float | None = None) -> float:
        """Return total elapsed training time including any resumed offset."""
        if self.start_time is None:
            return self.elapsed_offset
        current = float(self.time_fn() if now is None else now)
        return max(0.0, current - self.start_time) + self.elapsed_offset

    def progress(self, now: float | None = None) -> float:
        """Return clamped training progress in [0.0, 1.0]."""
        return min(1.0, self.elapsed_seconds(now) / self.budget_seconds)

    def should_stop(self, now: float | None = None) -> bool:
        """Return True when elapsed wall-clock time has reached the budget."""
        return self.elapsed_seconds(now) >= self.budget_seconds

    def get_lr(self, now: float | None = None) -> list[float]:
        """Compute per-group learning rates at the current wall-clock time."""
        prog = self.progress(now)
        return [
            compute_poly_lr(prog, initial_lr=base_lr, power=self.power, min_lr=self.min_lr)
            for base_lr in self.base_lrs
        ]

    def step(self, now: float | None = None) -> list[float]:
        """Update optimizer learning rates based on current wall-clock progress."""
        if self.start_time is None:
            self.start(now)
        prog = self.progress(now)
        new_lrs = [
            compute_poly_lr(prog, initial_lr=base_lr, power=self.power, min_lr=self.min_lr)
            for base_lr in self.base_lrs
        ]
        for group, lr in zip(self.optimizer.param_groups, new_lrs):
            group["lr"] = lr
        self.last_progress = prog
        self.last_lrs = new_lrs
        return new_lrs

    def get_last_lr(self) -> list[float]:
        """Return the most recently applied learning rates."""
        return list(self.last_lrs)

    def remaining_seconds(self, now: float | None = None) -> float:
        """Return remaining wall-clock time budget in seconds."""
        return max(0.0, self.budget_seconds - self.elapsed_seconds(now))

    def state_dict(self) -> dict[str, Any]:
        """Serialize scheduler state for checkpoint resumption."""
        return {
            "budget_seconds": self.budget_seconds,
            "power": self.power,
            "min_lr": self.min_lr,
            "base_lrs": list(self.base_lrs),
            "last_lrs": list(self.last_lrs),
            "last_progress": self.last_progress,
            "elapsed_offset": self.elapsed_seconds(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore scheduler state from a checkpoint dictionary."""
        self.budget_seconds = float(state_dict.get("budget_seconds", self.budget_seconds))
        self.power = float(state_dict.get("power", self.power))
        self.min_lr = float(state_dict.get("min_lr", self.min_lr))
        if "base_lrs" in state_dict:
            self.base_lrs = [float(lr) for lr in state_dict["base_lrs"]]
        if "last_lrs" in state_dict:
            self.last_lrs = [float(lr) for lr in state_dict["last_lrs"]]
        self.last_progress = float(state_dict.get("last_progress", self.last_progress))
        self.elapsed_offset = float(state_dict.get("elapsed_offset", self.elapsed_offset))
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
