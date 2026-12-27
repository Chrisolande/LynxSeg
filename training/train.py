"""Wall-clock training loop and cross-task warm-start launcher for FennecSeg."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from fennecseg.augment import AugmentConfig, GPUAugmentation3D
from fennecseg.losses import DiceCELoss
from fennecseg.model import (
    DEFAULT_BLOCKS_PER_STAGE,
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    ResidualEncoderUNet3D,
    count_parameters,
    load_warm_start_weights,
)
from fennecseg.registry import resolve_device
from training.dataset import (
    DEFAULT_FG_PROB,
    DEFAULT_PATCH_SIZE,
    DEFAULT_SPLIT_SEED,
    DEFAULT_VAL_HOLDOUT,
    TaskSpec,
    TotalSegmentatorDataset,
    build_dataloader,
    compute_intensity_stats,
    discover_totalseg_cases,
    load_task_spec,
)
from training.scheduler import (
    DEFAULT_INITIAL_LR,
    DEFAULT_MOMENTUM,
    DEFAULT_POLY_POWER,
    DEFAULT_WEIGHT_DECAY,
    WallClockPolyScheduler,
    build_optimizer,
)

DEFAULT_TASKS_YAML = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"


@dataclass
class TrainConfig:
    """Configuration for a single FennecSeg wall-clock training run."""

    task: str = "abdomen14"
    config_path: str = str(DEFAULT_TASKS_YAML)
    data_root: str = ""
    output_dir: str = "runs/abdomen14"
    stats_path: str | None = None
    compute_stats: bool = False
    budget_seconds: float = 4.5 * 3600.0
    max_steps: int | None = None
    batch_size: int = 2
    patch_size: tuple[int, int, int] = DEFAULT_PATCH_SIZE
    num_workers: int = 0
    fg_prob: float = DEFAULT_FG_PROB
    use_weak_organ_weights: bool = False
    loss_present_only: bool = True
    ce_weight: float = 1.0
    dice_weight: float = 1.0
    initial_lr: float = DEFAULT_INITIAL_LR
    momentum: float = DEFAULT_MOMENTUM
    nesterov: bool = True
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    poly_power: float = DEFAULT_POLY_POWER
    use_amp: bool = True
    use_augment: bool = True
    grad_clip_norm: float = 12.0
    warm_start: str | None = None
    resume: str | None = None
    val_holdout: int = DEFAULT_VAL_HOLDOUT
    split_seed: int = DEFAULT_SPLIT_SEED
    seed: int = 42
    cache_in_memory: bool = False
    pin_memory: bool = True
    log_interval: int = 50
    save_interval_minutes: float = 30.0
    eval_interval_steps: int = 0
    val_steps: int = 10
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["patch_size"] = list(self.patch_size)
        return data


def init_distributed(requested_device: str) -> tuple[bool, int, int, int, torch.device]:
    """Initialize PyTorch DDP when launched under ``torchrun``."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1, resolve_device(requested_device)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = requested_device != "cpu" and torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return True, rank, local_rank, world_size, device


def should_stop_distributed(scheduler: WallClockPolyScheduler, device: torch.device, is_distributed: bool) -> bool:
    """Broadcast rank 0's wall-clock stop decision so all DDP ranks exit together."""
    stop = scheduler.should_stop()
    if not is_distributed:
        return stop
    flag = torch.tensor([1 if stop else 0], dtype=torch.int64, device=device)
    dist.broadcast(flag, src=0)
    return bool(flag.item())


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_grad_scaler(device: torch.device, use_amp: bool) -> torch.amp.GradScaler:
    """Create a GradScaler enabled only for CUDA AMP runs."""
    enabled = bool(use_amp and device.type == "cuda")
    return torch.amp.GradScaler("cuda", enabled=enabled)


def cycle_dataloader(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield batches indefinitely from a PyTorch DataLoader."""
    while True:
        yield from loader


def load_or_compute_stats(
    task_spec: TaskSpec,
    train_cases: Sequence[Any],
    stats_path: str | Path | None = None,
    compute_stats: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Load foreground intensity stats from JSON or compute them from train cases."""
    if stats_path is not None:
        path = Path(stats_path)
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        if not compute_stats:
            raise FileNotFoundError(f"Intensity stats file not found: {path}")

    if compute_stats:
        stats = compute_intensity_stats(
            cases=train_cases,
            task_spec=task_spec,
            seed=seed,
            save_path=stats_path,
        )
        return stats

    return {
        "task": task_spec.name,
        "clip_bounds": list(task_spec.clip_bounds),
        "mean": float(task_spec.mean),
        "std": float(task_spec.std),
    }


def build_model(
    num_classes: int,
    in_channels: int = 1,
    channels: Sequence[int] = DEFAULT_CHANNELS,
    blocks_per_stage: Sequence[int] = DEFAULT_BLOCKS_PER_STAGE,
    strides: Sequence[int] = DEFAULT_STRIDES,
) -> ResidualEncoderUNet3D:
    """Instantiate the compact 5-stage ResidualEncoderUNet3D model."""
    return ResidualEncoderUNet3D(
        in_channels=in_channels,
        num_classes=num_classes,
        channels=channels,
        blocks_per_stage=blocks_per_stage,
        strides=strides,
    )


def save_checkpoint(
    path: str | Path,
    model: ResidualEncoderUNet3D,
    optimizer: torch.optim.Optimizer,
    scheduler: WallClockPolyScheduler,
    scaler: torch.amp.GradScaler,
    step: int,
    task_spec: TaskSpec,
    intensity_stats: dict[str, Any],
    config: TrainConfig,
    best_val_loss: float | None = None,
) -> Path:
    """Save a resumable training checkpoint to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": int(step),
        "model_state_dict": model.state_dict(),
        "model_config": model.config_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "task": task_spec.name,
        "version": task_spec.version,
        "intensity_stats": intensity_stats,
        "best_val_loss": best_val_loss,
        "train_config": config.to_dict(),
        "elapsed_seconds": float(scheduler.elapsed_seconds()),
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    ckpt_path: str | Path,
    model: ResidualEncoderUNet3D,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: WallClockPolyScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore model and optional training states from a checkpoint file."""
    payload = torch.load(Path(ckpt_path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in payload:
        scaler.load_state_dict(payload["scaler_state_dict"])
    return payload


def evaluate_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: DiceCELoss,
    device: torch.device,
    use_amp: bool = True,
    max_batches: int = 10,
) -> dict[str, float]:
    """Compute mean validation total, CE, and Dice loss over held-out patches."""
    was_training = model.training
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")

    total_sum = 0.0
    ce_sum = 0.0
    dice_sum = 0.0
    count = 0

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(images)
            total_loss, ce_loss, dice_loss = criterion.forward_with_components(logits, targets)
            total_sum += float(total_loss.detach().cpu().item())
            ce_sum += float(ce_loss.detach().cpu().item())
            dice_sum += float(dice_loss.detach().cpu().item())
            count += 1
            if count >= max_batches:
                break

    if was_training:
        model.train()

    denom = max(count, 1)
    return {
        "val_loss": total_sum / denom,
        "val_ce": ce_sum / denom,
        "val_dice": dice_sum / denom,
        "val_batches": float(count),
    }


def train_one_step(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    criterion: DiceCELoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    augmenter: GPUAugmentation3D | None = None,
    use_amp: bool = True,
    grad_clip_norm: float = 12.0,
) -> dict[str, float]:
    """Execute one forward/backward/optimizer update step."""
    images = images.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    if augmenter is not None:
        images, targets = augmenter(images, targets)
        assert targets is not None

    amp_enabled = bool(use_amp and device.type == "cuda")
    optimizer.zero_grad(set_to_none=True)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        logits = model(images)
        total_loss, ce_loss, dice_loss = criterion.forward_with_components(logits, targets)

    if scaler.is_enabled():
        scaler.scale(total_loss).backward()
        if grad_clip_norm > 0.0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        if grad_clip_norm > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

    return {
        "loss": float(total_loss.detach().cpu().item()),
        "ce": float(ce_loss.detach().cpu().item()),
        "dice": float(dice_loss.detach().cpu().item()),
    }


def run_training(config: TrainConfig) -> dict[str, Any]:
    """Run the full wall-clock training loop for a FennecSeg task."""
    if not config.data_root:
        raise ValueError("data_root must be provided to run training")
    if config.budget_seconds <= 0.0:
        raise ValueError(f"budget_seconds must be positive, got {config.budget_seconds}")

    is_distributed, rank, local_rank, world_size, device = init_distributed(config.device)
    is_main = rank == 0
    set_seed(config.seed + rank)
    output_dir = Path(config.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    if is_distributed:
        dist.barrier()

    task_spec = load_task_spec(config.config_path, config.task)
    train_cases = discover_totalseg_cases(
        data_root=config.data_root,
        split="train",
        val_holdout=config.val_holdout,
        seed=config.split_seed,
    )
    val_cases = discover_totalseg_cases(
        data_root=config.data_root,
        split="val",
        val_holdout=config.val_holdout,
        seed=config.split_seed,
    )
    if not train_cases:
        raise RuntimeError(f"No training cases found in {config.data_root}")

    intensity_stats = load_or_compute_stats(
        task_spec=task_spec,
        train_cases=train_cases,
        stats_path=config.stats_path,
        compute_stats=config.compute_stats,
        seed=config.seed + rank,
    )
    clip_bounds = (float(intensity_stats["clip_bounds"][0]), float(intensity_stats["clip_bounds"][1]))
    mean_val = float(intensity_stats["mean"])
    std_val = float(intensity_stats["std"])

    train_ds = TotalSegmentatorDataset(
        cases=train_cases,
        task_spec=task_spec,
        patch_size=config.patch_size,
        fg_prob=config.fg_prob,
        use_weak_organ_weights=config.use_weak_organ_weights,
        normalize=True,
        clip_bounds=clip_bounds,
        mean=mean_val,
        std=std_val,
        cache_in_memory=config.cache_in_memory,
        seed=config.seed + rank,
    )
    train_loader = build_dataloader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and device.type == "cuda",
        drop_last=len(train_ds) >= config.batch_size,
    )

    val_loader: DataLoader | None = None
    if val_cases and config.eval_interval_steps > 0:
        val_ds = TotalSegmentatorDataset(
            cases=val_cases,
            task_spec=task_spec,
            patch_size=config.patch_size,
            fg_prob=config.fg_prob,
            use_weak_organ_weights=False,
            normalize=True,
            clip_bounds=clip_bounds,
            mean=mean_val,
            std=std_val,
            cache_in_memory=config.cache_in_memory,
            seed=config.seed + 1,
        )
        val_loader = build_dataloader(
            val_ds,
            batch_size=min(config.batch_size, max(1, len(val_ds))),
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory and device.type == "cuda",
            drop_last=False,
        )

    raw_model = build_model(num_classes=task_spec.num_classes).to(device)
    param_count = count_parameters(raw_model)

    warm_loaded: list[str] = []
    warm_skipped: list[str] = []
    if config.warm_start and not config.resume:
        warm_loaded, warm_skipped = load_warm_start_weights(
            model=raw_model,
            ckpt_path=config.warm_start,
            map_location=device,
            skip_prefixes=("seg_head.",),
        )
        if is_main:
            print(
                f"[warm-start] Loaded {len(warm_loaded)} tensors, "
                f"skipped {len(warm_skipped)} tensors from {config.warm_start}",
                flush=True,
            )

    optimizer = build_optimizer(
        model=raw_model,
        lr=config.initial_lr,
        momentum=config.momentum,
        nesterov=config.nesterov,
        weight_decay=config.weight_decay,
    )
    scheduler = WallClockPolyScheduler(
        optimizer=optimizer,
        budget_seconds=config.budget_seconds,
        initial_lr=config.initial_lr,
        power=config.poly_power,
    )
    scaler = make_grad_scaler(device=device, use_amp=config.use_amp)
    criterion = DiceCELoss(
        ce_weight=config.ce_weight,
        dice_weight=config.dice_weight,
        present_only=config.loss_present_only,
    )
    augmenter = GPUAugmentation3D(AugmentConfig()) if config.use_augment else None

    step = 0
    best_val_loss: float | None = None
    if config.resume:
        resume_payload = load_checkpoint(
            ckpt_path=config.resume,
            model=raw_model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=device,
        )
        step = int(resume_payload.get("step", 0))
        best_val_loss = resume_payload.get("best_val_loss")
        if is_main:
            print(f"[resume] Resumed from {config.resume} at step {step}", flush=True)

    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None)
        if is_distributed
        else raw_model
    )

    if is_main:
        save_config_path = output_dir / "train_config.json"
        with save_config_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "config": config.to_dict(),
                    "intensity_stats": intensity_stats,
                    "num_parameters": param_count,
                    "train_cases": len(train_cases),
                    "val_cases": len(val_cases),
                    "world_size": world_size,
                },
                handle,
                indent=2,
            )

        print(
            f"[train] task={task_spec.name} classes={task_spec.num_classes} "
            f"params={param_count:,} device={device} world_size={world_size} "
            f"budget={config.budget_seconds:.1f}s train_cases={len(train_cases)} "
            f"val_cases={len(val_cases)}",
            flush=True,
        )

    scheduler.start()
    last_save_time = time.monotonic()
    save_interval_seconds = max(0.0, config.save_interval_minutes * 60.0)
    batch_iter = cycle_dataloader(train_loader)
    loss_history: list[dict[str, float]] = []
    running_loss = 0.0
    running_ce = 0.0
    running_dice = 0.0
    running_count = 0

    model.train()
    try:
        while not should_stop_distributed(scheduler, device, is_distributed):
            if config.max_steps is not None and step >= config.max_steps:
                break

            current_lrs = scheduler.step()
            images, targets = next(batch_iter)
            metrics = train_one_step(
                model=model,
                images=images,
                targets=targets,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                augmenter=augmenter,
                use_amp=config.use_amp,
                grad_clip_norm=config.grad_clip_norm,
            )
            step += 1
            running_loss += metrics["loss"]
            running_ce += metrics["ce"]
            running_dice += metrics["dice"]
            running_count += 1

            if is_main and config.log_interval > 0 and (step % config.log_interval == 0 or step == 1):
                avg_loss = running_loss / max(running_count, 1)
                avg_ce = running_ce / max(running_count, 1)
                avg_dice = running_dice / max(running_count, 1)
                elapsed = scheduler.elapsed_seconds()
                progress = scheduler.progress()
                entry = {
                    "step": float(step),
                    "elapsed_s": elapsed,
                    "progress": progress,
                    "lr": current_lrs[0],
                    "loss": avg_loss,
                    "ce": avg_ce,
                    "dice": avg_dice,
                }
                loss_history.append(entry)
                print(
                    f"[step {step:6d}] elapsed={elapsed:8.1f}s ({progress * 100:5.1f}%) "
                    f"lr={current_lrs[0]:.6f} loss={avg_loss:.4f} ce={avg_ce:.4f} dice={avg_dice:.4f}",
                    flush=True,
                )
                running_loss = 0.0
                running_ce = 0.0
                running_dice = 0.0
                running_count = 0

            if is_main and val_loader is not None and config.eval_interval_steps > 0 and step % config.eval_interval_steps == 0:
                val_metrics = evaluate_val_loss(
                    model=raw_model,
                    val_loader=val_loader,
                    criterion=criterion,
                    device=device,
                    use_amp=config.use_amp,
                    max_batches=config.val_steps,
                )
                print(
                    f"[val   {step:6d}] val_loss={val_metrics['val_loss']:.4f} "
                    f"val_ce={val_metrics['val_ce']:.4f} val_dice={val_metrics['val_dice']:.4f}",
                    flush=True,
                )
                if best_val_loss is None or val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]
                    save_checkpoint(
                        path=output_dir / "best.pt",
                        model=raw_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        step=step,
                        task_spec=task_spec,
                        intensity_stats=intensity_stats,
                        config=config,
                        best_val_loss=best_val_loss,
                    )

            now = time.monotonic()
            if is_main and save_interval_seconds > 0.0 and (now - last_save_time) >= save_interval_seconds:
                save_checkpoint(
                    path=output_dir / "latest.pt",
                    model=raw_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    step=step,
                    task_spec=task_spec,
                    intensity_stats=intensity_stats,
                    config=config,
                    best_val_loss=best_val_loss,
                )
                last_save_time = now

        if is_distributed:
            dist.barrier()

        final_ckpt = output_dir / "final.pt"
        if is_main:
            final_ckpt = save_checkpoint(
                path=output_dir / "final.pt",
                model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                step=step,
                task_spec=task_spec,
                intensity_stats=intensity_stats,
                config=config,
                best_val_loss=best_val_loss,
            )
            save_checkpoint(
                path=output_dir / "latest.pt",
                model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                step=step,
                task_spec=task_spec,
                intensity_stats=intensity_stats,
                config=config,
                best_val_loss=best_val_loss,
            )

        summary: dict[str, Any] = {
            "task": task_spec.name,
            "version": task_spec.version,
            "steps": step,
            "elapsed_seconds": float(scheduler.elapsed_seconds()),
            "budget_seconds": float(config.budget_seconds),
            "final_lr": float(scheduler.get_last_lr()[0]),
            "best_val_loss": best_val_loss,
            "num_parameters": param_count,
            "final_checkpoint": str(final_ckpt),
            "warm_start_loaded": len(warm_loaded),
            "warm_start_skipped": len(warm_skipped),
            "world_size": world_size,
            "loss_history": loss_history,
        }
        if is_main:
            summary_path = output_dir / "train_summary.json"
            with summary_path.open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2)

            print(
                f"[done] task={task_spec.name} steps={step} elapsed={summary['elapsed_seconds']:.1f}s "
                f"world_size={world_size} saved={final_ckpt}",
                flush=True,
            )
        return summary
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for FennecSeg training."""
    parser = argparse.ArgumentParser(
        prog="fennecseg-train",
        description="Wall-clock training loop and warm-start launcher for FennecSeg.",
    )
    parser.add_argument("--task", type=str, default="abdomen14", help="Task name (abdomen14, spine26, thorax7)")
    parser.add_argument("--config", type=str, default=str(DEFAULT_TASKS_YAML), help="Path to tasks.yaml")
    parser.add_argument("--data-root", type=str, required=True, help="TotalSegmentator v3 root directory")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for checkpoints and logs")
    parser.add_argument("--stats-path", type=str, default=None, help="Path to foreground intensity stats JSON")
    parser.add_argument("--compute-stats", action="store_true", help="Compute intensity stats from training split")
    parser.add_argument("--budget-hours", type=float, default=None, help="Wall-clock training budget in hours")
    parser.add_argument("--budget-seconds", type=float, default=None, help="Wall-clock training budget in seconds")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional hard step cap (useful for smoke tests)")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size (default: 2)")
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        default=list(DEFAULT_PATCH_SIZE),
        metavar=("D", "H", "W"),
        help="Training patch size (default: 128 128 128)",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--fg-prob", type=float, default=DEFAULT_FG_PROB, help="Foreground sampling probability")
    parser.add_argument("--weak-organ-weights", action="store_true", help="Enable 2x weak-organ sampling weights")
    parser.add_argument("--all-class-dice", action="store_true", help="Disable present-only Dice masking (ablation)")
    parser.add_argument("--lr", type=float, default=DEFAULT_INITIAL_LR, help="Initial SGD learning rate")
    parser.add_argument("--momentum", type=float, default=DEFAULT_MOMENTUM, help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY, help="SGD weight decay")
    parser.add_argument("--poly-power", type=float, default=DEFAULT_POLY_POWER, help="Polynomial LR decay exponent")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 AMP")
    parser.add_argument("--no-augment", action="store_true", help="Disable GPU 3D augmentations")
    parser.add_argument("--grad-clip", type=float, default=12.0, help="Gradient clipping max norm (0 to disable)")
    parser.add_argument("--warm-start", type=str, default=None, help="Checkpoint path for cross-task warm start")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume training")
    parser.add_argument("--val-holdout", type=int, default=DEFAULT_VAL_HOLDOUT, help="Train-to-val holdout count")
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED, help="Seed for train/val holdout")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--cache-in-memory", action="store_true", help="Cache loaded volumes in RAM")
    parser.add_argument("--log-interval", type=int, default=50, help="Log interval in steps")
    parser.add_argument("--save-interval-minutes", type=float, default=30.0, help="Periodic checkpoint interval")
    parser.add_argument("--eval-interval-steps", type=int, default=0, help="Validation interval in steps (0 disables)")
    parser.add_argument("--val-steps", type=int, default=10, help="Number of validation batches per eval")
    parser.add_argument("--device", type=str, default="auto", help="Device spec (auto, cuda, cpu)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for training a FennecSeg model."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.budget_seconds is not None:
        budget_seconds = float(args.budget_seconds)
    elif args.budget_hours is not None:
        budget_seconds = float(args.budget_hours) * 3600.0
    else:
        budget_seconds = 4.5 * 3600.0

    config = TrainConfig(
        task=args.task,
        config_path=args.config,
        data_root=args.data_root,
        output_dir=args.output_dir,
        stats_path=args.stats_path,
        compute_stats=bool(args.compute_stats),
        budget_seconds=budget_seconds,
        max_steps=args.max_steps,
        batch_size=int(args.batch_size),
        patch_size=(int(args.patch_size[0]), int(args.patch_size[1]), int(args.patch_size[2])),
        num_workers=int(args.num_workers),
        fg_prob=float(args.fg_prob),
        use_weak_organ_weights=bool(args.weak_organ_weights),
        loss_present_only=not bool(args.all_class_dice),
        initial_lr=float(args.lr),
        momentum=float(args.momentum),
        weight_decay=float(args.weight_decay),
        poly_power=float(args.poly_power),
        use_amp=not bool(args.no_amp),
        use_augment=not bool(args.no_augment),
        grad_clip_norm=float(args.grad_clip),
        warm_start=args.warm_start,
        resume=args.resume,
        val_holdout=int(args.val_holdout),
        split_seed=int(args.split_seed),
        seed=int(args.seed),
        cache_in_memory=bool(args.cache_in_memory),
        log_interval=int(args.log_interval),
        save_interval_minutes=float(args.save_interval_minutes),
        eval_interval_steps=int(args.eval_interval_steps),
        val_steps=int(args.val_steps),
        device=args.device,
    )
    run_training(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
