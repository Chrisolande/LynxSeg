"""Wall-clock LynxSeg3D training loop backed by Accelerate + tyro."""

import json
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import tyro
from accelerate import Accelerator, DDPCommunicationHookType, DistributedDataParallelKwargs
from accelerate.utils import broadcast_object_list, set_seed
from torch import nn
from torch.utils.data import DataLoader

from lynxseg.augment import AugmentConfig, GPUAugmentation3D
from lynxseg.losses import DEFAULT_TUBULAR_CLASSES_BY_TASK, LynxSegCompositeLoss
from lynxseg.models import LynxSeg3D, build_lynxseg, count_parameters, load_warm_start_weights
from training.checkpoint import (
    CheckpointManager,
    load_checkpoint,
    save_checkpoint,
    sync_checkpoint_remote,
)
from training.config import TrainConfig
from training.dataset import TotalSegmentatorDataset, build_dataloader
from training.eval import (
    evaluate_val_loss,
    init_wandb_tracker,
    log_validation_to_wandb,
    unpack_model_outputs,
)
from training.io import compute_intensity_stats
from training.scheduler import ModelEMA, WallClockWarmupCosineScheduler, build_adamw_optimizer
from training.tasks import DEFAULT_TASKS_YAML, TaskSpec, discover_totalseg_cases, load_task_spec


def build_training_model(model_arch: str, num_classes: int) -> LynxSeg3D:
    """Instantiate a ``LynxSeg3D`` model preset for training."""
    key = model_arch.strip().lower()
    if key.startswith("lynxseg") or key in {"base_d", "base", "nano"}:
        return build_lynxseg(preset=key, num_classes=num_classes, deep_supervision=True)
    raise ValueError(
        f"Unsupported model_arch {model_arch!r}. Choose 'lynxseg_base_d', 'lynxseg_base', or 'lynxseg_nano'."
    )


def build_training_criterion(config: TrainConfig, task_spec: TaskSpec) -> LynxSegCompositeLoss:
    """Construct the LynxSeg composite multi-scale loss function."""
    tubular = DEFAULT_TUBULAR_CLASSES_BY_TASK.get(task_spec.name, ())
    return LynxSegCompositeLoss(
        uf_weight=config.uf_weight,
        uf_delta=config.uf_delta,
        uf_gamma=config.uf_gamma,
        cldice_weight=config.cldice_weight,
        tubular_classes=tubular,
        cldice_iters=config.cldice_iters,
        presence_weight=config.presence_weight,
    )


def iter_infinite(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield batches indefinitely without caching batches in memory while reshuffling DDP epochs."""
    epoch = 0
    while True:
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        elif hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def sync_distributed_schedule(
    scheduler: WallClockWarmupCosineScheduler,
    accelerator: Accelerator,
    session_start: float,
    session_limit_seconds: float | None,
) -> tuple[bool, float]:
    """Broadcast rank 0's stop flag and wall-clock progress so all DDP ranks share identical LR."""
    session_expired = session_limit_seconds is not None and (time.monotonic() - session_start) >= session_limit_seconds
    stop = scheduler.should_stop() or session_expired
    elapsed = float(scheduler.elapsed_seconds())
    if accelerator.num_processes <= 1 or not dist.is_initialized():
        return stop, elapsed
    state = torch.tensor([1.0 if stop else 0.0, elapsed], dtype=torch.float64, device=accelerator.device)
    dist.broadcast(state, src=0)
    return bool(state[0].item() >= 0.5), float(state[1].item())


def load_or_compute_stats(
    task_spec: TaskSpec,
    train_cases: Sequence[Any],
    data_root: str | Path,
    output_dir: str | Path,
    stats_path: str | Path | None = None,
    compute_stats: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Load foreground intensity stats from JSON or compute them from the training split."""
    if stats_path is not None:
        path = Path(stats_path)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        if not compute_stats:
            raise FileNotFoundError(f"Intensity stats file not found: {path}")

    for candidate in (Path(data_root) / "intensity_stats.json", Path(output_dir) / "intensity_stats.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))

    if task_spec.clip_bounds is not None and task_spec.mean is not None and task_spec.std is not None:
        return {
            "task": task_spec.name,
            "clip_bounds": list(task_spec.clip_bounds),
            "mean": float(task_spec.mean),
            "std": float(task_spec.std),
        }

    if compute_stats:
        save_target = Path(stats_path) if stats_path is not None else (Path(output_dir) / "intensity_stats.json")
        return compute_intensity_stats(train_cases, task_spec, seed=seed, save_path=save_target)

    raise ValueError(
        f"No real foreground intensity statistics found for task '{task_spec.name}'. "
        "Provide --stats-path, generate <data_root>/intensity_stats.json, or leave --compute-stats enabled."
    )


def train_one_step(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    criterion: LynxSegCompositeLoss,
    optimizer: torch.optim.Optimizer,
    accelerator: Accelerator,
    augmenter: GPUAugmentation3D | None = None,
    grad_clip_norm: float = 12.0,
    use_channels_last_3d: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one Accelerate-managed update step returning detached GPU loss tensors."""
    if augmenter is not None:
        images, targets = augmenter(images, targets)
        if targets is None:
            raise RuntimeError("GPUAugmentation3D returned None targets during training.")
    if use_channels_last_3d:
        images = images.to(memory_format=torch.channels_last_3d)

    optimizer.zero_grad(set_to_none=True)
    with accelerator.autocast():
        logits, ds_logits, presence_logits = unpack_model_outputs(model(images))
        total_loss, ce_loss, dice_loss = criterion.forward_with_components(
            logits,
            targets,
            deep_supervision=ds_logits,
            presence_logits=presence_logits,
        )

    accelerator.backward(total_loss)
    if grad_clip_norm > 0.0 and accelerator.sync_gradients:
        accelerator.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return total_loss.detach(), ce_loss.detach(), dice_loss.detach()


def create_accelerator(config: TrainConfig) -> tuple[Accelerator, bool]:
    """Initialize Accelerator with DDP FP16 communication hooks and CUDA fast-math flags."""
    force_cpu = config.device == "cpu" or not torch.cuda.is_available()
    use_cuda_amp = bool(config.use_amp and not force_cpu)
    ddp_kwargs = DistributedDataParallelKwargs(
        gradient_as_bucket_view=True,
        static_graph=True,
        broadcast_buffers=False,
        comm_hook=DDPCommunicationHookType.FP16 if use_cuda_amp else DDPCommunicationHookType.NO,
    )
    accelerator = Accelerator(
        mixed_precision="fp16" if use_cuda_amp else "no",
        cpu=force_cpu,
        log_with="wandb" if config.wandb_project else None,
        kwargs_handlers=[ddp_kwargs],
    )
    set_seed(config.seed, device_specific=True)
    use_cl3d = bool(config.channels_last_3d and accelerator.device.type == "cuda")
    if accelerator.device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return accelerator, use_cl3d


def resolve_intensity_stats_distributed(
    accelerator: Accelerator,
    task_spec: TaskSpec,
    train_cases: Sequence[Any],
    config: TrainConfig,
    output_dir: Path,
) -> dict[str, Any]:
    """Compute/load foreground intensity stats on rank 0 and broadcast to all DDP ranks."""
    stats_holder: list[dict[str, Any] | None] = [
        load_or_compute_stats(
            task_spec, train_cases, config.data_root, output_dir, config.stats_path, config.compute_stats, config.seed
        )
        if accelerator.is_main_process
        else None
    ]
    intensity_stats = (
        broadcast_object_list(stats_holder, from_process=0)[0]
        if accelerator.num_processes > 1
        else stats_holder[0]
    )
    if intensity_stats is None:
        raise RuntimeError("Failed to compute or broadcast intensity_stats.")
    return intensity_stats


def make_phase_dataloader(
    cases: Sequence[Any],
    task_spec: TaskSpec,
    patch_sz: tuple[int, int, int],
    batch_size: int,
    config: TrainConfig,
    clip_bounds: tuple[float, float],
    mean_val: float,
    std_val: float,
    accelerator: Accelerator,
    is_val: bool = False,
) -> DataLoader:
    """Build a train or validation DataLoader for the requested PGPS patch size."""
    ds = TotalSegmentatorDataset(
        cases,
        task_spec,
        patch_sz,
        config.fg_prob,
        False if is_val else config.use_weak_organ_weights,
        True,
        clip_bounds,
        mean_val,
        std_val,
        config.cache_in_memory,
        config.cache_max_items,
        patches_per_case=1 if is_val else config.patches_per_case,
        seed=config.seed + (1 if is_val else accelerator.process_index),
    )
    eff_bs = min(batch_size, max(1, len(ds))) if is_val else batch_size
    return build_dataloader(
        ds,
        eff_bs,
        shuffle=not is_val,
        num_workers=0 if is_val else config.num_workers,
        pin_memory=config.pin_memory and accelerator.device.type == "cuda",
        drop_last=False if is_val else (len(ds) >= batch_size),
        prefetch_factor=config.prefetch_factor,
    )


def build_augmenter(config: TrainConfig, clip_low: float, mean_val: float, std_val: float) -> GPUAugmentation3D | None:
    if not config.use_augment:
        return None
    air_fill_norm = (float(clip_low) - float(mean_val)) / max(float(std_val), 1e-6)
    return GPUAugmentation3D(
        AugmentConfig(
            spatial_prob=config.spatial_prob,
            rotation_deg=(-abs(config.rotation_deg), abs(config.rotation_deg)),
            fov_trunc_prob=config.fov_trunc_prob,
            fov_air_value=air_fill_norm,
            thick_slice_prob=config.thick_slice_prob,
        )
    )


def run_training(config: TrainConfig) -> dict[str, Any]:
    """Run the full wall-clock training loop for a LynxSeg3D task (single GPU or DDP)."""
    budget_seconds = config.effective_budget_seconds()
    if not config.data_root:
        raise ValueError("data_root must be provided to run training")
    if budget_seconds <= 0.0:
        raise ValueError(f"budget_seconds must be positive, got {budget_seconds}")

    accelerator, use_cl3d = create_accelerator(config)
    output_dir = Path(config.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    task_spec = load_task_spec(config.config_path, config.task)
    train_cases = discover_totalseg_cases(config.data_root, split="train", val_holdout=config.val_holdout, seed=config.split_seed)
    val_cases = discover_totalseg_cases(config.data_root, split="val", val_holdout=config.val_holdout, seed=config.split_seed)
    if not train_cases:
        raise RuntimeError(f"No training cases found in {config.data_root}")

    intensity_stats = resolve_intensity_stats_distributed(accelerator, task_spec, train_cases, config, output_dir)
    clip_bounds = (float(intensity_stats["clip_bounds"][0]), float(intensity_stats["clip_bounds"][1]))
    mean_val, std_val = float(intensity_stats["mean"]), float(intensity_stats["std"])

    use_pgps = config.phase1_patch_size is not None and 0.0 < config.phase1_fraction < 1.0
    p1_patch = config.phase1_patch_size if use_pgps else config.patch_size
    p1_bs = int(config.phase1_batch_size) if (use_pgps and config.phase1_batch_size is not None) else config.batch_size
    train_loader = make_phase_dataloader(
        train_cases, task_spec, p1_patch, p1_bs, config, clip_bounds, mean_val, std_val, accelerator
    )
    val_loader = (
        make_phase_dataloader(
            val_cases, task_spec, config.patch_size, config.batch_size, config, clip_bounds, mean_val, std_val, accelerator, is_val=True
        )
        if val_cases and config.eval_interval_steps > 0
        else None
    )

    raw_model = build_training_model(config.model_arch, num_classes=task_spec.num_classes)
    raw_model.return_aux = True
    if use_cl3d:
        raw_model = raw_model.to(memory_format=torch.channels_last_3d)
    param_count = count_parameters(raw_model)

    warm_loaded, warm_skipped = ([], [])
    if config.warm_start and not config.resume:
        warm_loaded, warm_skipped = load_warm_start_weights(
            raw_model, config.warm_start, map_location="cpu", target_task=task_spec.name
        )
        if accelerator.is_main_process:
            print(f"[warm-start] Loaded {len(warm_loaded)} tensors, skipped {len(warm_skipped)} from {config.warm_start}", flush=True)

    raw_model = raw_model.to(accelerator.device)
    optimizer = build_adamw_optimizer(raw_model, lr=config.initial_lr, weight_decay=config.weight_decay)
    scheduler = WallClockWarmupCosineScheduler(
        optimizer,
        budget_seconds=budget_seconds,
        initial_lr=config.initial_lr,
        min_lr=config.min_lr,
        warmup_steps=config.warmup_steps,
    )
    criterion = build_training_criterion(config, task_spec)
    augmenter = build_augmenter(config, clip_bounds[0], mean_val, std_val)
    ema = ModelEMA(raw_model, decay=config.ema_decay) if config.ema_decay > 0.0 else None

    step, best_val_loss, active_wandb_id, resumed_scaler = 0, None, config.wandb_run_id, None
    if config.resume:
        payload = load_checkpoint(config.resume, raw_model, optimizer, scheduler, map_location=accelerator.device, ema=ema)
        step = int(payload.get("step", 0))
        best_val_loss = payload.get("best_val_loss")
        active_wandb_id = active_wandb_id or payload.get("wandb_run_id")
        resumed_scaler = payload.get("scaler_state_dict")
        if accelerator.is_main_process:
            print(f"[resume] Resumed from {config.resume} at step {step}", flush=True)

    in_phase2 = not use_pgps
    if use_pgps and scheduler.progress() >= config.phase1_fraction:
        in_phase2 = True
        train_loader = make_phase_dataloader(
            train_cases, task_spec, config.patch_size, config.batch_size, config, clip_bounds, mean_val, std_val, accelerator
        )

    if config.compile_model:
        raw_model = torch.compile(raw_model)
    model, optimizer, train_loader = accelerator.prepare(raw_model, optimizer, train_loader)
    if resumed_scaler is not None and accelerator.scaler is not None:
        accelerator.scaler.load_state_dict(resumed_scaler)

    active_wandb_id = init_wandb_tracker(accelerator, config, task_spec, output_dir, param_count, active_wandb_id)
    if accelerator.is_main_process:
        (output_dir / "train_config.json").write_text(
            json.dumps(
                {
                    "config": config.to_dict(),
                    "intensity_stats": intensity_stats,
                    "num_parameters": param_count,
                    "train_cases": len(train_cases),
                    "val_cases": len(val_cases),
                    "world_size": accelerator.num_processes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[train] task={task_spec.name} classes={task_spec.num_classes} params={param_count:,} "
            f"device={accelerator.device} world_size={accelerator.num_processes} budget={budget_seconds:.1f}s",
            flush=True,
        )

    ckpt_mgr = CheckpointManager(output_dir, task_spec, intensity_stats, config)
    scheduler.start()
    session_start = time.monotonic()
    session_limit_s = float(config.session_hours) * 3600.0 if config.session_hours is not None else None
    last_save_time = last_log_time = session_start
    save_interval_s = max(0.0, config.save_interval_minutes * 60.0)
    batch_iter = iter_infinite(train_loader)
    loss_history: list[dict[str, float]] = []
    val_table_rows: list[list[float]] = []
    run_totals = torch.zeros(3, device=accelerator.device, dtype=torch.float32)
    run_count = 0

    model.train()
    try:
        while True:
            should_stop, synced_elapsed = sync_distributed_schedule(scheduler, accelerator, session_start, session_limit_s)
            if should_stop or (config.max_steps is not None and step >= config.max_steps):
                break

            synced_now = (
                (scheduler.start_time + max(0.0, synced_elapsed - scheduler.elapsed_offset))
                if scheduler.start_time is not None
                else None
            )
            if not in_phase2 and (synced_elapsed / budget_seconds) >= config.phase1_fraction:
                in_phase2 = True
                phase2_loader = make_phase_dataloader(
                    train_cases, task_spec, config.patch_size, config.batch_size, config, clip_bounds, mean_val, std_val, accelerator
                )
                train_loader = accelerator.prepare(phase2_loader)
                batch_iter = iter_infinite(train_loader)
                if accelerator.device.type == "cuda":
                    torch.cuda.empty_cache()
                if accelerator.is_main_process:
                    print(f"[pgps] Switching to Phase 2 at step {step}: patch={config.patch_size} bs={config.batch_size}", flush=True)

            current_lrs = scheduler.step(now=synced_now)
            images, targets = next(batch_iter)
            loss_t, ce_t, dice_t = train_one_step(
                model, images, targets, criterion, optimizer, accelerator, augmenter, config.grad_clip_norm, use_cl3d
            )
            if ema is not None:
                unwrapped = accelerator.unwrap_model(model)
                ema.update(getattr(unwrapped, "_orig_mod", unwrapped))
            step += 1
            run_totals[0] += loss_t
            run_totals[1] += ce_t
            run_totals[2] += dice_t
            run_count += 1

            if accelerator.is_main_process and config.log_interval > 0 and (step % config.log_interval == 0 or step == 1):
                now_log = time.monotonic()
                avg = (run_totals / float(max(run_count, 1))).cpu().tolist()
                elapsed, progress = scheduler.elapsed_seconds(), scheduler.progress()
                steps_per_sec = run_count / max(now_log - last_log_time, 1e-6)
                vram_gb = torch.cuda.max_memory_allocated(accelerator.device) / (1024.0**3) if accelerator.device.type == "cuda" else 0.0
                loss_history.append({"step": float(step), "elapsed_s": elapsed, "progress": progress, "lr": current_lrs[0], "loss": avg[0], "ce": avg[1], "dice": avg[2]})
                print(
                    f"[step {step:6d}] elapsed={elapsed:8.1f}s ({progress * 100:5.1f}%) "
                    f"lr={current_lrs[0]:.6f} loss={avg[0]:.4f} ce={avg[1]:.4f} dice={avg[2]:.4f} ({steps_per_sec:.2f} it/s)",
                    flush=True,
                )
                if config.wandb_project:
                    accelerator.log(
                        {
                            "train/loss": avg[0], "train/ce": avg[1], "train/dice": avg[2],
                            "train/lr": current_lrs[0], "train/elapsed_s": elapsed,
                            "train/progress": progress, "train/steps_per_sec": steps_per_sec,
                            "system/vram_gb": vram_gb,
                        },
                        step=step,
                    )
                run_totals.zero_()
                run_count = 0
                last_log_time = now_log

            if val_loader is not None and config.eval_interval_steps > 0 and step % config.eval_interval_steps == 0:
                if accelerator.is_main_process:
                    eval_model = ema.ema_model if ema is not None else accelerator.unwrap_model(model)
                    vis_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                    val_m = evaluate_val_loss(
                        eval_model, val_loader, criterion, accelerator, config.val_steps, use_cl3d,
                        vis_out=vis_batches if (config.wandb_project and config.wandb_log_images) else None,
                        vis_max_samples=config.wandb_image_max_samples,
                    )
                    print(
                        f"[val   {step:6d}] val_loss={val_m['val_loss']:.4f} val_ce={val_m['val_ce']:.4f} "
                        f"val_dice_loss={val_m['val_dice']:.4f} val_mean_dice={val_m['val_mean_dice']:.4f}",
                        flush=True,
                    )
                    val_table_rows.append([float(step), float(scheduler.elapsed_seconds()), val_m["val_loss"], val_m["val_ce"], val_m["val_dice"], val_m["val_mean_dice"]])
                    log_validation_to_wandb(accelerator, val_m, val_table_rows, vis_batches, task_spec, config, step)
                    if best_val_loss is None or val_m["val_loss"] < best_val_loss:
                        best_val_loss = val_m["val_loss"]
                        ckpt_mgr.save("best.pt", accelerator, model, optimizer, scheduler, step, best_val_loss, active_wandb_id, ema, sync=True)
                accelerator.wait_for_everyone()

            if accelerator.is_main_process and save_interval_s > 0.0 and (time.monotonic() - last_save_time) >= save_interval_s:
                ckpt_mgr.save("latest.pt", accelerator, model, optimizer, scheduler, step, best_val_loss, active_wandb_id, ema, sync=True)
                last_save_time = time.monotonic()

        accelerator.wait_for_everyone()
        final_ckpt = output_dir / "final.pt"
        if accelerator.is_main_process:
            ckpt_mgr.join_uploads()
            final_ckpt = ckpt_mgr.save("final.pt", accelerator, model, optimizer, scheduler, step, best_val_loss, active_wandb_id, ema)
            ckpt_mgr.save("latest.pt", accelerator, model, optimizer, scheduler, step, best_val_loss, active_wandb_id, ema, sync=True, wait_sync=True)
    finally:
        if config.wandb_project:
            accelerator.end_training()

    summary: dict[str, Any] = {
        "task": task_spec.name,
        "version": task_spec.version,
        "steps": step,
        "elapsed_seconds": float(scheduler.elapsed_seconds()),
        "budget_seconds": budget_seconds,
        "final_lr": float(scheduler.get_last_lr()[0]),
        "best_val_loss": best_val_loss,
        "num_parameters": param_count,
        "final_checkpoint": str(final_ckpt),
        "warm_start_loaded": len(warm_loaded),
        "warm_start_skipped": len(warm_skipped),
        "world_size": accelerator.num_processes,
        "loss_history": loss_history,
    }
    if accelerator.is_main_process:
        (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[done] task={task_spec.name} steps={step} elapsed={summary['elapsed_seconds']:.1f}s saved={final_ckpt}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for training a LynxSeg3D model via tyro."""
    run_training(tyro.cli(TrainConfig, args=list(argv) if argv is not None else None))
    return 0


__all__ = [
    "DEFAULT_TASKS_YAML",
    "TrainConfig",
    "build_training_criterion",
    "build_training_model",
    "evaluate_val_loss",
    "load_checkpoint",
    "load_or_compute_stats",
    "main",
    "run_training",
    "save_checkpoint",
    "sync_checkpoint_remote",
    "train_one_step",
]


if __name__ == "__main__":
    raise SystemExit(main())
