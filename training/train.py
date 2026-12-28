"""Wall-clock training loop and cross-task warm-start launcher backed by Accelerate + tyro."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import tyro
from accelerate import Accelerator, DDPCommunicationHookType, DistributedDataParallelKwargs
from accelerate.utils import broadcast_object_list, set_seed
from torch import nn
from torch.utils.data import DataLoader

from fennecseg.augment import AugmentConfig, GPUAugmentation3D
from fennecseg.losses import DiceCELoss
from fennecseg.model import ResidualEncoderUNet3D, count_parameters, load_warm_start_weights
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

    data_root: str
    output_dir: str = "runs/abdomen14"
    task: str = "abdomen14"
    config_path: str = str(DEFAULT_TASKS_YAML)
    stats_path: str | None = None
    compute_stats: bool = False
    budget_hours: float | None = None
    budget_seconds: float = 4.5 * 3600.0
    session_hours: float | None = None
    max_steps: int | None = None
    batch_size: int = 2
    patch_size: tuple[int, int, int] = DEFAULT_PATCH_SIZE
    num_workers: int = 0
    prefetch_factor: int = 2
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
    channels_last_3d: bool = True
    use_augment: bool = True
    grad_clip_norm: float = 12.0
    warm_start: str | None = None
    resume: str | None = None
    val_holdout: int = DEFAULT_VAL_HOLDOUT
    split_seed: int = DEFAULT_SPLIT_SEED
    seed: int = 42
    cache_in_memory: bool = False
    cache_max_items: int = 0
    patches_per_case: int = 1
    pin_memory: bool = True
    log_interval: int = 50
    save_interval_minutes: float = 30.0
    eval_interval_steps: int = 0
    val_steps: int = 10
    hub_checkpoint_repo: str | None = None
    kaggle_dataset_slug: str | None = None
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    wandb_run_id: str | None = None
    device: str = "auto"

    def effective_budget_seconds(self) -> float:
        return float(self.budget_hours) * 3600.0 if self.budget_hours is not None else float(self.budget_seconds)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["patch_size"] = list(self.patch_size)
        data["budget_seconds"] = self.effective_budget_seconds()
        return data


def load_kaggle_secrets_if_available() -> None:
    """Populate HF_TOKEN and WANDB_API_KEY from Kaggle Secrets when running on Kaggle."""
    if os.environ.get("HF_TOKEN") and os.environ.get("WANDB_API_KEY"):
        return
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        return
    client = UserSecretsClient()
    for secret_name, env_var in (("HF_TOKEN", "HF_TOKEN"), ("wandb", "WANDB_API_KEY")):
        if not os.environ.get(env_var):
            try:
                if val := client.get_secret(secret_name):
                    os.environ[env_var] = val
            except Exception:
                pass


def iter_infinite(
    loader: DataLoader,
    dataset: TotalSegmentatorDataset | None = None,
    shuffle_seed: int = 42,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield batches indefinitely without caching batches in memory and reshuffling DDP epochs."""
    epoch = 0
    while True:
        if dataset is not None and dataset.patches_per_case > 1:
            random.Random(shuffle_seed + epoch).shuffle(dataset.cases)
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        elif hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def should_stop_distributed(
    scheduler: WallClockPolyScheduler,
    accelerator: Accelerator,
    session_start: float,
    session_limit_seconds: float | None,
) -> bool:
    """Broadcast rank 0's wall-clock and session-limit stop decision across all DDP ranks."""
    session_expired = session_limit_seconds is not None and (time.monotonic() - session_start) >= session_limit_seconds
    stop = scheduler.should_stop() or session_expired
    if accelerator.num_processes <= 1 or not dist.is_initialized():
        return stop
    flag = torch.tensor([1 if stop else 0], dtype=torch.int64, device=accelerator.device)
    dist.broadcast(flag, src=0)
    return bool(flag.item())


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
            return json.loads(path.read_text(encoding="utf-8"))
        if not compute_stats:
            raise FileNotFoundError(f"Intensity stats file not found: {path}")
    if compute_stats:
        return compute_intensity_stats(train_cases, task_spec, seed=seed, save_path=stats_path)
    return {
        "task": task_spec.name,
        "clip_bounds": list(task_spec.clip_bounds),
        "mean": float(task_spec.mean),
        "std": float(task_spec.std),
    }


def save_checkpoint(
    path: str | Path,
    model: ResidualEncoderUNet3D,
    optimizer: torch.optim.Optimizer,
    scheduler: WallClockPolyScheduler,
    step: int,
    task_spec: TaskSpec,
    intensity_stats: dict[str, Any],
    config: TrainConfig,
    best_val_loss: float | None = None,
    wandb_run_id: str | None = None,
) -> Path:
    """Atomically save a resumable training checkpoint compatible with ``scripts/export_package.py``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(
        {
            "step": int(step),
            "model_state_dict": model.state_dict(),
            "model_config": model.config_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "task": task_spec.name,
            "version": task_spec.version,
            "intensity_stats": intensity_stats,
            "best_val_loss": best_val_loss,
            "wandb_run_id": wandb_run_id,
            "train_config": config.to_dict(),
            "elapsed_seconds": float(scheduler.elapsed_seconds()),
        },
        tmp_path,
    )
    os.replace(tmp_path, out_path)
    return out_path


def sync_checkpoint_remote(
    ckpt_path: Path,
    output_dir: Path,
    task_name: str,
    step: int,
    hub_repo_id: str | None = None,
    kaggle_dataset_slug: str | None = None,
) -> None:
    """Optionally sync saved checkpoints to a private HF Hub repo and/or Kaggle Dataset."""
    if hub_repo_id:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=hub_repo_id, private=True, exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(ckpt_path),
                path_in_repo=f"{task_name}/{ckpt_path.name}",
                repo_id=hub_repo_id,
                commit_message=f"{task_name}: checkpoint {ckpt_path.name} at step {step}",
            )
            print(f"[sync-hub] uploaded {ckpt_path.name} -> {hub_repo_id}", flush=True)
        except Exception as exc:
            print(f"[sync-hub] warning: upload failed ({exc})", flush=True)

    if kaggle_dataset_slug:
        try:
            meta_file = output_dir / "dataset-metadata.json"
            if not meta_file.is_file():
                slug_title = kaggle_dataset_slug.split("/")[-1].replace("-", " ").title()
                meta_file.write_text(
                    json.dumps({"title": slug_title, "id": kaggle_dataset_slug, "licenses": [{"name": "apache-2.0"}]}, indent=2),
                    encoding="utf-8",
                )
            subprocess.run(
                ["kaggle", "datasets", "version", "-p", str(output_dir), "-m", f"{task_name} step {step}", "--dir-mode", "zip"],
                check=True,
                capture_output=True,
                text=True,
            )
            print(f"[sync-kaggle] updated dataset {kaggle_dataset_slug} at step {step}", flush=True)
        except Exception as exc:
            print(f"[sync-kaggle] warning: dataset push failed ({exc})", flush=True)


def load_checkpoint(
    ckpt_path: str | Path,
    model: ResidualEncoderUNet3D,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: WallClockPolyScheduler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore model and optional optimizer/scheduler states from a checkpoint file."""
    payload = torch.load(Path(ckpt_path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload


def evaluate_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: DiceCELoss,
    accelerator: Accelerator,
    max_batches: int = 10,
    use_channels_last_3d: bool = False,
) -> dict[str, float]:
    """Compute mean validation total, CE, and Dice loss over held-out patches."""
    was_training = model.training
    model.eval()
    totals = [0.0, 0.0, 0.0]
    count = 0
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(accelerator.device, non_blocking=True)
            if use_channels_last_3d:
                images = images.to(memory_format=torch.channels_last_3d)
            targets = targets.to(accelerator.device, non_blocking=True)
            with accelerator.autocast():
                logits = model(images)
            total_loss, ce_loss, dice_loss = criterion.forward_with_components(logits, targets)
            totals[0] += float(total_loss.detach().cpu().item())
            totals[1] += float(ce_loss.detach().cpu().item())
            totals[2] += float(dice_loss.detach().cpu().item())
            count += 1
            if count >= max_batches:
                break
    if was_training:
        model.train()
    denom = max(count, 1)
    return {"val_loss": totals[0] / denom, "val_ce": totals[1] / denom, "val_dice": totals[2] / denom, "val_batches": float(count)}


def train_one_step(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    criterion: DiceCELoss,
    optimizer: torch.optim.Optimizer,
    accelerator: Accelerator,
    augmenter: GPUAugmentation3D | None = None,
    grad_clip_norm: float = 12.0,
    use_channels_last_3d: bool = False,
) -> dict[str, float]:
    """Execute one Accelerate-managed forward/backward/optimizer update step."""
    if augmenter is not None:
        images, targets = augmenter(images, targets)
        assert targets is not None
    if use_channels_last_3d:
        images = images.to(memory_format=torch.channels_last_3d)

    optimizer.zero_grad(set_to_none=True)
    with accelerator.autocast():
        logits = model(images)
        total_loss, ce_loss, dice_loss = criterion.forward_with_components(logits, targets)

    accelerator.backward(total_loss)
    if grad_clip_norm > 0.0 and accelerator.sync_gradients:
        accelerator.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return {
        "loss": float(total_loss.detach().cpu().item()),
        "ce": float(ce_loss.detach().cpu().item()),
        "dice": float(dice_loss.detach().cpu().item()),
    }


def run_training(config: TrainConfig) -> dict[str, Any]:
    """Run the full wall-clock training loop for a FennecSeg task (single GPU or DDP)."""
    budget_seconds = config.effective_budget_seconds()
    if not config.data_root:
        raise ValueError("data_root must be provided to run training")
    if budget_seconds <= 0.0:
        raise ValueError(f"budget_seconds must be positive, got {budget_seconds}")

    load_kaggle_secrets_if_available()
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

    output_dir = Path(config.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    task_spec = load_task_spec(config.config_path, config.task)
    train_cases = discover_totalseg_cases(config.data_root, split="train", val_holdout=config.val_holdout, seed=config.split_seed)
    val_cases = discover_totalseg_cases(config.data_root, split="val", val_holdout=config.val_holdout, seed=config.split_seed)
    if not train_cases:
        raise RuntimeError(f"No training cases found in {config.data_root}")

    stats_holder: list[dict[str, Any] | None] = [
        load_or_compute_stats(task_spec, train_cases, config.stats_path, config.compute_stats, config.seed)
        if accelerator.is_main_process
        else None
    ]
    intensity_stats: dict[str, Any] = (
        broadcast_object_list(stats_holder, from_process=0)[0]
        if accelerator.num_processes > 1
        else stats_holder[0]
    )
    assert intensity_stats is not None
    clip_bounds = (float(intensity_stats["clip_bounds"][0]), float(intensity_stats["clip_bounds"][1]))
    mean_val, std_val = float(intensity_stats["mean"]), float(intensity_stats["std"])

    train_ds = TotalSegmentatorDataset(
        train_cases, task_spec, config.patch_size, config.fg_prob, config.use_weak_organ_weights,
        True, clip_bounds, mean_val, std_val, config.cache_in_memory, config.cache_max_items,
        patches_per_case=config.patches_per_case,
        seed=config.seed + accelerator.process_index,
    )
    train_loader = build_dataloader(
        train_ds, config.batch_size, config.patches_per_case <= 1, config.num_workers,
        pin_memory=config.pin_memory and accelerator.device.type == "cuda",
        drop_last=len(train_ds) >= config.batch_size,
        prefetch_factor=config.prefetch_factor,
    )

    val_loader: DataLoader | None = None
    if val_cases and config.eval_interval_steps > 0:
        val_ds = TotalSegmentatorDataset(
            val_cases, task_spec, config.patch_size, config.fg_prob, False,
            True, clip_bounds, mean_val, std_val, config.cache_in_memory, config.cache_max_items, seed=config.seed + 1,
        )
        val_loader = build_dataloader(
            val_ds, min(config.batch_size, max(1, len(val_ds))), False, config.num_workers,
            pin_memory=config.pin_memory and accelerator.device.type == "cuda", drop_last=False,
            prefetch_factor=config.prefetch_factor,
        )

    raw_model = ResidualEncoderUNet3D(num_classes=task_spec.num_classes)
    if use_cl3d:
        raw_model = raw_model.to(memory_format=torch.channels_last_3d)
    param_count = count_parameters(raw_model)

    warm_loaded, warm_skipped = ([], [])
    if config.warm_start and not config.resume:
        warm_loaded, warm_skipped = load_warm_start_weights(raw_model, config.warm_start, map_location="cpu")
        if accelerator.is_main_process:
            print(f"[warm-start] Loaded {len(warm_loaded)} tensors, skipped {len(warm_skipped)} from {config.warm_start}", flush=True)

    optimizer = build_optimizer(raw_model, config.initial_lr, config.momentum, config.nesterov, config.weight_decay)
    scheduler = WallClockPolyScheduler(optimizer, budget_seconds=budget_seconds, initial_lr=config.initial_lr, power=config.poly_power)
    criterion = DiceCELoss(ce_weight=config.ce_weight, dice_weight=config.dice_weight, present_only=config.loss_present_only)
    augmenter = GPUAugmentation3D(AugmentConfig()) if config.use_augment else None

    step = 0
    best_val_loss: float | None = None
    active_wandb_id: str | None = config.wandb_run_id
    if config.resume:
        payload = load_checkpoint(config.resume, raw_model, optimizer, scheduler, map_location="cpu")
        step = int(payload.get("step", 0))
        best_val_loss = payload.get("best_val_loss")
        active_wandb_id = active_wandb_id or payload.get("wandb_run_id")
        if accelerator.is_main_process:
            print(f"[resume] Resumed from {config.resume} at step {step}", flush=True)

    model, optimizer, train_loader = accelerator.prepare(raw_model, optimizer, train_loader)

    if config.wandb_project:
        wandb_kwargs: dict[str, Any] = {
            "name": config.wandb_run_name or f"{task_spec.name}-{output_dir.name}",
            "resume": "allow",
        }
        if config.wandb_entity:
            wandb_kwargs["entity"] = config.wandb_entity
        if active_wandb_id:
            wandb_kwargs["id"] = active_wandb_id
        try:
            accelerator.init_trackers(
                project_name=config.wandb_project,
                config={**config.to_dict(), "num_parameters": param_count, "world_size": accelerator.num_processes},
                init_kwargs={"wandb": wandb_kwargs},
            )
        except Exception as exc:
            if active_wandb_id and "in use" in str(exc).lower():
                if accelerator.is_main_process:
                    print(f"[wandb] run ID {active_wandb_id} still in use; starting a fresh W&B run ID", flush=True)
                wandb_kwargs.pop("id", None)
                active_wandb_id = None
                accelerator.init_trackers(
                    project_name=config.wandb_project,
                    config={**config.to_dict(), "num_parameters": param_count, "world_size": accelerator.num_processes},
                    init_kwargs={"wandb": wandb_kwargs},
                )
            else:
                raise
        if accelerator.is_main_process:
            try:
                import wandb

                if wandb.run is not None:
                    active_wandb_id = wandb.run.id
            except ImportError:
                pass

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
            f"device={accelerator.device} world_size={accelerator.num_processes} "
            f"channels_last_3d={use_cl3d} budget={budget_seconds:.1f}s",
            flush=True,
        )

    def write_ckpt(filename: str, sync: bool = False) -> Path:
        ckpt = save_checkpoint(
            output_dir / filename, accelerator.unwrap_model(model), optimizer, scheduler,
            step, task_spec, intensity_stats, config, best_val_loss, active_wandb_id,
        )
        if sync:
            sync_checkpoint_remote(ckpt, output_dir, task_spec.name, step, config.hub_checkpoint_repo, config.kaggle_dataset_slug)
        return ckpt

    scheduler.start()
    session_start = time.monotonic()
    session_limit_s = float(config.session_hours) * 3600.0 if config.session_hours is not None else None
    last_save_time = session_start
    last_log_time = session_start
    save_interval_s = max(0.0, config.save_interval_minutes * 60.0)
    batch_iter = iter_infinite(train_loader, dataset=train_ds, shuffle_seed=config.seed)
    loss_history: list[dict[str, float]] = []
    val_table_rows: list[list[float]] = []
    run_totals = [0.0, 0.0, 0.0]
    run_count = 0

    model.train()
    try:
        while not should_stop_distributed(scheduler, accelerator, session_start, session_limit_s):
            if config.max_steps is not None and step >= config.max_steps:
                break

            current_lrs = scheduler.step()
            images, targets = next(batch_iter)
            metrics = train_one_step(
                model, images, targets, criterion, optimizer, accelerator, augmenter, config.grad_clip_norm, use_cl3d
            )
            step += 1
            run_totals[0] += metrics["loss"]
            run_totals[1] += metrics["ce"]
            run_totals[2] += metrics["dice"]
            run_count += 1

            if accelerator.is_main_process and config.log_interval > 0 and (step % config.log_interval == 0 or step == 1):
                now_log = time.monotonic()
                avg = [v / max(run_count, 1) for v in run_totals]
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
                            "train/loss": avg[0],
                            "train/ce": avg[1],
                            "train/dice": avg[2],
                            "train/lr": current_lrs[0],
                            "train/elapsed_s": elapsed,
                            "train/progress": progress,
                            "train/steps_per_sec": steps_per_sec,
                            "system/vram_gb": vram_gb,
                        },
                        step=step,
                    )
                run_totals, run_count, last_log_time = [0.0, 0.0, 0.0], 0, now_log

            if accelerator.is_main_process and val_loader is not None and config.eval_interval_steps > 0 and step % config.eval_interval_steps == 0:
                val_m = evaluate_val_loss(accelerator.unwrap_model(model), val_loader, criterion, accelerator, config.val_steps, use_cl3d)
                print(f"[val   {step:6d}] val_loss={val_m['val_loss']:.4f} val_ce={val_m['val_ce']:.4f} val_dice={val_m['val_dice']:.4f}", flush=True)
                val_table_rows.append([float(step), float(scheduler.elapsed_seconds()), val_m["val_loss"], val_m["val_ce"], val_m["val_dice"]])
                if config.wandb_project:
                    accelerator.log({"val/loss": val_m["val_loss"], "val/ce": val_m["val_ce"], "val/dice": val_m["val_dice"]}, step=step)
                    try:
                        import wandb

                        if wandb.run is not None:
                            wandb.log(
                                {"eval/validation_history": wandb.Table(columns=["step", "elapsed_s", "val_loss", "val_ce", "val_dice"], data=val_table_rows)},
                                step=step,
                            )
                    except ImportError:
                        pass
                if best_val_loss is None or val_m["val_loss"] < best_val_loss:
                    best_val_loss = val_m["val_loss"]
                    write_ckpt("best.pt", sync=True)

            if accelerator.is_main_process and save_interval_s > 0.0 and (time.monotonic() - last_save_time) >= save_interval_s:
                write_ckpt("latest.pt", sync=True)
                last_save_time = time.monotonic()

        accelerator.wait_for_everyone()
        final_ckpt = output_dir / "final.pt"
        if accelerator.is_main_process:
            final_ckpt = write_ckpt("final.pt", sync=False)
            write_ckpt("latest.pt", sync=True)
            if config.wandb_project and val_table_rows:
                try:
                    import wandb

                    if wandb.run is not None:
                        wandb.log(
                            {"eval/validation_history": wandb.Table(columns=["step", "elapsed_s", "val_loss", "val_ce", "val_dice"], data=val_table_rows)},
                            step=step,
                        )
                except ImportError:
                    pass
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
    """CLI entry point for training a FennecSeg model via tyro."""
    run_training(tyro.cli(TrainConfig, args=list(argv) if argv is not None else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
