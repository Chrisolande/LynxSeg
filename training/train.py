"""Wall-clock training loop and cross-task warm-start launcher backed by Accelerate + tyro."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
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

from lynxseg.augment import AugmentConfig, GPUAugmentation3D
from lynxseg.losses import (
    DEFAULT_TUBULAR_CLASSES_BY_TASK,
    DiceCELoss,
    LynxSegCompositeLoss,
)
from lynxseg.models import (
    LynxSeg3D,
    ResidualEncoderUNet3D,
    build_lynxseg,
    count_parameters,
    load_warm_start_weights,
)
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
    ModelEMA,
    WallClockPolyScheduler,
    WallClockWarmupCosineScheduler,
    build_adamw_optimizer,
    build_optimizer,
)
from training.wandb_utils import (
    build_wandb_error_grid_images,
    build_wandb_segmentation_images,
    log_wandb_checkpoint_artifact,
)

DEFAULT_TASKS_YAML = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"


@dataclass
class TrainConfig:
    """Configuration for a single LynxSeg wall-clock training run."""

    data_root: str
    output_dir: str = "runs/abdomen14"
    task: str = "abdomen14"
    model_arch: str = "resenc_unet"
    config_path: str = str(DEFAULT_TASKS_YAML)
    stats_path: str | None = None
    compute_stats: bool = True
    budget_hours: float | None = None
    budget_seconds: float = 4.5 * 3600.0
    session_hours: float | None = None
    max_steps: int | None = None
    batch_size: int = 2
    patch_size: tuple[int, int, int] = DEFAULT_PATCH_SIZE
    phase1_patch_size: tuple[int, int, int] | None = None
    phase1_batch_size: int | None = None
    phase1_fraction: float = 0.6
    num_workers: int = 0
    prefetch_factor: int = 2
    fg_prob: float = DEFAULT_FG_PROB
    use_weak_organ_weights: bool = False
    loss_name: str = "dice_ce"
    loss_present_only: bool = True
    ce_weight: float = 1.0
    dice_weight: float = 1.0
    uf_weight: float = 0.5
    uf_delta: float = 0.6
    uf_gamma: float = 0.5
    cldice_weight: float = 0.15
    cldice_iters: int = 3
    presence_weight: float = 0.20
    optimizer_name: str = "sgd"
    scheduler_name: str = "poly"
    initial_lr: float = DEFAULT_INITIAL_LR
    min_lr: float = 1e-5
    warmup_steps: int = 500
    momentum: float = DEFAULT_MOMENTUM
    nesterov: bool = True
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    poly_power: float = DEFAULT_POLY_POWER
    ema_decay: float = 0.0
    use_amp: bool = True
    channels_last_3d: bool = False
    compile_model: bool = False
    use_augment: bool = True
    spatial_prob: float = 0.3
    rotation_deg: float = 15.0
    fov_trunc_prob: float = 0.0
    thick_slice_prob: float = 0.0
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
    wandb_log_images: bool = True
    wandb_image_max_samples: int = 2
    wandb_log_checkpoints: bool = False
    device: str = "auto"

    def effective_budget_seconds(self) -> float:
        return float(self.budget_hours) * 3600.0 if self.budget_hours is not None else float(self.budget_seconds)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["patch_size"] = list(self.patch_size)
        if self.phase1_patch_size is not None:
            data["phase1_patch_size"] = list(self.phase1_patch_size)
        data["budget_seconds"] = self.effective_budget_seconds()
        return data


def build_training_model(model_arch: str, num_classes: int) -> nn.Module:
    """Instantiate either ``LynxSeg3D`` or legacy ``ResidualEncoderUNet3D``."""
    key = model_arch.strip().lower()
    if key.startswith("lynxseg"):
        return build_lynxseg(preset=key, num_classes=num_classes, deep_supervision=True)
    if key in {"resenc", "resenc_unet"}:
        return ResidualEncoderUNet3D(num_classes=num_classes)
    raise ValueError(
        f"Unsupported model_arch {model_arch!r}. Choose 'resenc_unet', 'lynxseg_base_d', 'lynxseg_base', or 'lynxseg_nano'."
    )


def build_training_criterion(config: TrainConfig, task_spec: TaskSpec) -> nn.Module:
    """Construct the configured segmentation loss function."""
    key = config.loss_name.strip().lower()
    if key == "lynxseg":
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
    if key == "dice_ce":
        return DiceCELoss(
            ce_weight=config.ce_weight,
            dice_weight=config.dice_weight,
            present_only=config.loss_present_only,
        )
    raise ValueError(f"Unsupported loss_name {config.loss_name!r}. Choose 'dice_ce' or 'lynxseg'.")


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


def iter_infinite(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield batches indefinitely without caching batches in memory and reshuffling DDP epochs."""
    epoch = 0
    while True:
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        elif hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def sync_distributed_schedule(
    scheduler: WallClockPolyScheduler | WallClockWarmupCosineScheduler,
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
    """Load foreground intensity stats from JSON or compute them from the training split (no placeholders)."""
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


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WallClockPolyScheduler | WallClockWarmupCosineScheduler,
    step: int,
    task_spec: TaskSpec,
    intensity_stats: dict[str, Any],
    config: TrainConfig,
    best_val_loss: float | None = None,
    wandb_run_id: str | None = None,
    scaler_state_dict: dict[str, Any] | None = None,
    ema: ModelEMA | None = None,
) -> Path:
    """Atomically save a resumable training checkpoint compatible with ``scripts/export_package.py``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    export_state = ema.ema_model.state_dict() if ema is not None else model.state_dict()
    payload: dict[str, Any] = {
        "step": int(step),
        "model_state_dict": export_state,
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
    }
    if ema is not None:
        payload["online_model_state_dict"] = model.state_dict()
        payload["ema_state_dict"] = ema.state_dict()
    if scaler_state_dict is not None:
        payload["scaler_state_dict"] = scaler_state_dict
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)
    return out_path


def sync_checkpoint_remote(
    ckpt_path: Path,
    output_dir: Path,
    task_name: str,
    step: int,
    hub_repo_id: str | None = None,
    kaggle_dataset_slug: str | None = None,
    remote_name: str | None = None,
) -> None:
    """Optionally sync saved checkpoints to a private HF Hub repo and/or Kaggle Dataset."""
    target_name = remote_name or ckpt_path.name
    if hub_repo_id:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=hub_repo_id, private=True, exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(ckpt_path),
                path_in_repo=f"{task_name}/{target_name}",
                repo_id=hub_repo_id,
                commit_message=f"{task_name}: checkpoint {target_name} at step {step}",
            )
            print(f"[sync-hub] uploaded {target_name} -> {hub_repo_id}", flush=True)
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
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: WallClockPolyScheduler | WallClockWarmupCosineScheduler | None = None,
    map_location: str | torch.device = "cpu",
    ema: ModelEMA | None = None,
) -> dict[str, Any]:
    """Restore model and optional optimizer/scheduler/EMA states from a checkpoint file."""
    payload = torch.load(Path(ckpt_path), map_location=map_location, weights_only=False)
    online_key = "online_model_state_dict" if "online_model_state_dict" in payload else "model_state_dict"
    model.load_state_dict(payload[online_key], strict=True)
    if ema is not None and "ema_state_dict" in payload:
        ema.load_state_dict(payload["ema_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload


def evaluate_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    accelerator: Accelerator,
    max_batches: int = 10,
    use_channels_last_3d: bool = False,
    val_seed: int = 12345,
    vis_out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    vis_max_samples: int = 2,
) -> dict[str, float]:
    """Compute deterministic val loss + exact argmax C x C confusion-matrix mean foreground Dice."""
    was_training = model.training
    model.eval()
    if isinstance(val_loader.dataset, TotalSegmentatorDataset):
        val_loader.dataset.set_rng_seed(val_seed)
    base_model = getattr(model, "_orig_mod", model)
    num_classes = int(getattr(base_model, "num_classes", 15))
    conf_mat = torch.zeros((num_classes, num_classes), device=accelerator.device, dtype=torch.int64)
    totals = torch.zeros(3, device=accelerator.device, dtype=torch.float32)
    count = 0
    best_vis_fg = -1
    best_vis_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    with torch.inference_mode():
        for images, targets in val_loader:
            images = images.to(accelerator.device, non_blocking=True)
            if use_channels_last_3d:
                images = images.to(memory_format=torch.channels_last_3d)
            targets = targets.to(accelerator.device, non_blocking=True)
            with accelerator.autocast():
                if isinstance(criterion, LynxSegCompositeLoss) and callable(getattr(base_model, "forward_with_aux", None)):
                    aux_out = base_model.forward_with_aux(images)
                    logits = aux_out.logits
                    total_loss, ce_loss, dice_loss = criterion.forward_with_components(
                        logits,
                        targets,
                        deep_supervision=aux_out.deep_supervision,
                        presence_logits=aux_out.presence_logits,
                    )
                else:
                    logits = model(images)
                    total_loss, ce_loss, dice_loss = criterion.forward_with_components(logits, targets)
            pred_vol = logits.argmax(dim=1)
            preds = pred_vol.reshape(-1)
            tgts = targets.long().reshape(-1)
            valid = (tgts >= 0) & (tgts < num_classes)
            idx = tgts[valid] * num_classes + preds[valid]
            conf_mat.view(-1).scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))

            if vis_out is not None:
                fg_voxels = int((targets > 0).sum().item())
                if fg_voxels > best_vis_fg:
                    best_vis_fg = fg_voxels
                    n_keep = max(1, int(vis_max_samples))
                    best_vis_batch = (
                        images[:n_keep].detach().cpu(),
                        targets[:n_keep].detach().cpu(),
                        pred_vol[:n_keep].detach().cpu(),
                    )

            totals[0] += total_loss.detach()
            totals[1] += ce_loss.detach()
            totals[2] += dice_loss.detach()
            count += 1
            if count >= max_batches:
                break
    if vis_out is not None and best_vis_batch is not None:
        vis_out.append(best_vis_batch)
    if was_training:
        model.train()
    denom = max(count, 1)
    vals = (totals / float(denom)).cpu().tolist()

    cm = conf_mat.cpu().to(dtype=torch.float64)
    tp = torch.diag(cm)[1:]
    gt_sum = cm.sum(dim=1)[1:]
    pred_sum = cm.sum(dim=0)[1:]
    present = (gt_sum + pred_sum) > 0
    if bool(present.any()):
        mean_fg_dice = float(((2.0 * tp[present]) / (gt_sum[present] + pred_sum[present])).mean().item())
    else:
        mean_fg_dice = 0.0

    return {
        "val_loss": float(vals[0]),
        "val_ce": float(vals[1]),
        "val_dice": float(vals[2]),
        "val_mean_dice": mean_fg_dice,
        "val_batches": float(count),
    }


def unpack_model_outputs(
    outputs: torch.Tensor | tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor | None]:
    """Normalize plain logits or ``(logits, *ds_logits, presence_logits)`` tuple outputs."""
    if isinstance(outputs, tuple):
        logits = outputs[0]
        presence_logits = outputs[-1] if len(outputs) >= 2 else None
        ds_logits = outputs[1:-1] if len(outputs) > 2 else ()
        return logits, ds_logits, presence_logits
    return outputs, (), None


def train_one_step(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    accelerator: Accelerator,
    augmenter: GPUAugmentation3D | None = None,
    grad_clip_norm: float = 12.0,
    use_channels_last_3d: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one Accelerate-managed update step returning detached GPU loss tensors (zero CUDA sync)."""
    if augmenter is not None:
        images, targets = augmenter(images, targets)
        assert targets is not None
    if use_channels_last_3d:
        images = images.to(memory_format=torch.channels_last_3d)

    optimizer.zero_grad(set_to_none=True)
    with accelerator.autocast():
        raw_out = model(images)
        logits, ds_logits, presence_logits = unpack_model_outputs(raw_out)
        if isinstance(criterion, LynxSegCompositeLoss):
            total_loss, ce_loss, dice_loss = criterion.forward_with_components(
                logits,
                targets,
                deep_supervision=ds_logits,
                presence_logits=presence_logits,
            )
        else:
            total_loss, ce_loss, dice_loss = criterion.forward_with_components(logits, targets)

    accelerator.backward(total_loss)
    if grad_clip_norm > 0.0 and accelerator.sync_gradients:
        accelerator.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return total_loss.detach(), ce_loss.detach(), dice_loss.detach()


def run_training(config: TrainConfig) -> dict[str, Any]:
    """Run the full wall-clock training loop for a LynxSeg task (single GPU or DDP)."""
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
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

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
        load_or_compute_stats(
            task_spec, train_cases, config.data_root, output_dir, config.stats_path, config.compute_stats, config.seed
        )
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

    def build_phase_loader(patch_sz: tuple[int, int, int], bs: int) -> DataLoader:
        ds = TotalSegmentatorDataset(
            train_cases,
            task_spec,
            patch_sz,
            config.fg_prob,
            config.use_weak_organ_weights,
            True,
            clip_bounds,
            mean_val,
            std_val,
            config.cache_in_memory,
            config.cache_max_items,
            patches_per_case=config.patches_per_case,
            seed=config.seed + accelerator.process_index,
        )
        return build_dataloader(
            ds,
            bs,
            True,
            config.num_workers,
            pin_memory=config.pin_memory and accelerator.device.type == "cuda",
            drop_last=len(ds) >= bs,
            prefetch_factor=config.prefetch_factor,
        )

    use_pgps = config.phase1_patch_size is not None and 0.0 < config.phase1_fraction < 1.0
    p1_patch = config.phase1_patch_size if use_pgps else config.patch_size
    p1_bs = int(config.phase1_batch_size) if (use_pgps and config.phase1_batch_size is not None) else config.batch_size
    train_loader = build_phase_loader(p1_patch, p1_bs)

    val_loader: DataLoader | None = None
    if val_cases and config.eval_interval_steps > 0:
        val_ds = TotalSegmentatorDataset(
            val_cases, task_spec, config.patch_size, config.fg_prob, False,
            True, clip_bounds, mean_val, std_val, config.cache_in_memory, config.cache_max_items, seed=config.seed + 1,
        )
        # Keep val num_workers=0 so deterministic RNG reset works cleanly on every eval.
        val_loader = build_dataloader(
            val_ds, min(config.batch_size, max(1, len(val_ds))), False, 0,
            pin_memory=config.pin_memory and accelerator.device.type == "cuda", drop_last=False,
        )

    raw_model = build_training_model(config.model_arch, num_classes=task_spec.num_classes)
    if isinstance(raw_model, LynxSeg3D) and config.loss_name.strip().lower() == "lynxseg":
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
    if config.optimizer_name.strip().lower() == "adamw":
        optimizer: torch.optim.Optimizer = build_adamw_optimizer(
            raw_model, lr=config.initial_lr, weight_decay=config.weight_decay
        )
    else:
        optimizer = build_optimizer(
            raw_model, config.initial_lr, config.momentum, config.nesterov, config.weight_decay
        )

    if config.scheduler_name.strip().lower() == "cosine":
        scheduler: WallClockPolyScheduler | WallClockWarmupCosineScheduler = WallClockWarmupCosineScheduler(
            optimizer,
            budget_seconds=budget_seconds,
            initial_lr=config.initial_lr,
            min_lr=config.min_lr,
            warmup_steps=config.warmup_steps,
        )
    else:
        scheduler = WallClockPolyScheduler(
            optimizer, budget_seconds=budget_seconds, initial_lr=config.initial_lr, power=config.poly_power
        )

    criterion = build_training_criterion(config, task_spec)
    air_fill_norm = (float(clip_bounds[0]) - float(mean_val)) / max(float(std_val), 1e-6)
    augmenter = (
        GPUAugmentation3D(
            AugmentConfig(
                spatial_prob=config.spatial_prob,
                rotation_deg=(-abs(config.rotation_deg), abs(config.rotation_deg)),
                fov_trunc_prob=config.fov_trunc_prob,
                fov_air_value=air_fill_norm,
                thick_slice_prob=config.thick_slice_prob,
            )
        )
        if config.use_augment
        else None
    )
    ema = ModelEMA(raw_model, decay=config.ema_decay) if config.ema_decay > 0.0 else None

    step = 0
    best_val_loss: float | None = None
    active_wandb_id: str | None = config.wandb_run_id
    resumed_scaler_state: dict[str, Any] | None = None
    if config.resume:
        payload = load_checkpoint(config.resume, raw_model, optimizer, scheduler, map_location=accelerator.device, ema=ema)
        step = int(payload.get("step", 0))
        best_val_loss = payload.get("best_val_loss")
        active_wandb_id = active_wandb_id or payload.get("wandb_run_id")
        resumed_scaler_state = payload.get("scaler_state_dict")
        if accelerator.is_main_process:
            print(f"[resume] Resumed from {config.resume} at step {step}", flush=True)

    # If resuming already past PGPS phase1_fraction, start directly in Phase 2.
    in_phase2 = not use_pgps
    if use_pgps and scheduler.progress() >= config.phase1_fraction:
        in_phase2 = True
        train_loader = build_phase_loader(config.patch_size, config.batch_size)
        if accelerator.is_main_process:
            print(f"[pgps] Resumed past phase1_fraction={config.phase1_fraction:.2f}; starting in Phase 2 {config.patch_size} bs={config.batch_size}", flush=True)

    if config.compile_model and hasattr(torch, "compile"):
        raw_model = torch.compile(raw_model)

    model, optimizer, train_loader = accelerator.prepare(raw_model, optimizer, train_loader)
    if resumed_scaler_state is not None and accelerator.scaler is not None:
        accelerator.scaler.load_state_dict(resumed_scaler_state)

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

    sync_threads: list[threading.Thread] = []

    def write_ckpt(filename: str, sync: bool = False, wait_sync: bool = False) -> Path:
        scaler_state = accelerator.scaler.state_dict() if accelerator.scaler is not None else None
        unwrapped = accelerator.unwrap_model(model)
        base_mod = getattr(unwrapped, "_orig_mod", unwrapped)
        ckpt = save_checkpoint(
            output_dir / filename, base_mod, optimizer, scheduler,
            step, task_spec, intensity_stats, config, best_val_loss, active_wandb_id, scaler_state, ema=ema,
        )
        if sync and (config.hub_checkpoint_repo or config.kaggle_dataset_slug):
            if wait_sync:
                sync_checkpoint_remote(ckpt, output_dir, task_spec.name, step, config.hub_checkpoint_repo, config.kaggle_dataset_slug)
            else:
                # Stage a snapshot copy and upload asynchronously so training & DDP never stall.
                staged = output_dir / f".upload_{filename}"
                shutil.copy2(ckpt, staged)
                cur_step = step

                def run_upload() -> None:
                    try:
                        sync_checkpoint_remote(
                            staged, output_dir, task_spec.name, cur_step,
                            config.hub_checkpoint_repo, config.kaggle_dataset_slug,
                            remote_name=filename,
                        )
                    finally:
                        staged.unlink(missing_ok=True)

                thread = threading.Thread(target=run_upload, name=f"ckpt-sync-{filename}", daemon=True)
                thread.start()
                sync_threads.append(thread)
        if config.wandb_project and config.wandb_log_checkpoints and filename in {"best.pt", "final.pt"}:
            alias = "best" if filename == "best.pt" else "final"
            log_wandb_checkpoint_artifact(
                ckpt,
                task_name=task_spec.name,
                step=step,
                aliases=(alias, "latest"),
                metadata={"best_val_loss": best_val_loss},
            )
        return ckpt

    scheduler.start()
    session_start = time.monotonic()
    session_limit_s = float(config.session_hours) * 3600.0 if config.session_hours is not None else None
    last_save_time = session_start
    last_log_time = session_start
    save_interval_s = max(0.0, config.save_interval_minutes * 60.0)
    batch_iter = iter_infinite(train_loader)
    loss_history: list[dict[str, float]] = []
    val_table_rows: list[list[float]] = []
    run_totals = torch.zeros(3, device=accelerator.device, dtype=torch.float32)
    run_count = 0

    model.train()
    try:
        while True:
            should_stop, synced_elapsed = sync_distributed_schedule(
                scheduler, accelerator, session_start, session_limit_s
            )
            if should_stop or (config.max_steps is not None and step >= config.max_steps):
                break

            # Drive LR from rank-0's broadcast elapsed time so all DDP ranks stay identical.
            synced_now = (
                (scheduler.start_time + max(0.0, synced_elapsed - scheduler.elapsed_offset))
                if scheduler.start_time is not None
                else None
            )
            if not in_phase2 and (synced_elapsed / budget_seconds) >= config.phase1_fraction:
                in_phase2 = True
                phase2_loader = build_phase_loader(config.patch_size, config.batch_size)
                train_loader = accelerator.prepare(phase2_loader)
                batch_iter = iter_infinite(train_loader)
                if accelerator.device.type == "cuda":
                    torch.cuda.empty_cache()
                if accelerator.is_main_process:
                    print(
                        f"[pgps] Switching to Phase 2 at step {step} ({synced_elapsed / budget_seconds * 100:.1f}%): "
                        f"patch={config.patch_size} bs={config.batch_size}",
                        flush=True,
                    )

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
                run_totals.zero_()
                run_count = 0
                last_log_time = now_log

            if val_loader is not None and config.eval_interval_steps > 0 and step % config.eval_interval_steps == 0:
                if accelerator.is_main_process:
                    eval_model = ema.ema_model if ema is not None else accelerator.unwrap_model(model)
                    vis_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                    capture_vis = bool(config.wandb_project and config.wandb_log_images)
                    val_m = evaluate_val_loss(
                        eval_model,
                        val_loader,
                        criterion,
                        accelerator,
                        config.val_steps,
                        use_cl3d,
                        vis_out=vis_batches if capture_vis else None,
                        vis_max_samples=config.wandb_image_max_samples,
                    )
                    print(
                        f"[val   {step:6d}] val_loss={val_m['val_loss']:.4f} val_ce={val_m['val_ce']:.4f} "
                        f"val_dice_loss={val_m['val_dice']:.4f} val_mean_dice={val_m['val_mean_dice']:.4f}",
                        flush=True,
                    )
                    val_table_rows.append(
                        [
                            float(step),
                            float(scheduler.elapsed_seconds()),
                            val_m["val_loss"],
                            val_m["val_ce"],
                            val_m["val_dice"],
                            val_m["val_mean_dice"],
                        ]
                    )
                    if config.wandb_project:
                        accelerator.log(
                            {
                                "val/loss": val_m["val_loss"],
                                "val/ce": val_m["val_ce"],
                                "val/dice": val_m["val_dice"],
                                "val/mean_dice": val_m["val_mean_dice"],
                            },
                            step=step,
                        )
                        try:
                            import wandb

                            if wandb.run is not None:
                                wb_payload: dict[str, Any] = {
                                    "eval/validation_history": wandb.Table(
                                        columns=["step", "elapsed_s", "val_loss", "val_ce", "val_dice", "val_mean_dice"],
                                        data=val_table_rows,
                                    )
                                }
                                if vis_batches:
                                    vis_imgs, vis_tgts, vis_preds = vis_batches[0]
                                    wb_imgs = build_wandb_segmentation_images(
                                        vis_imgs,
                                        vis_tgts,
                                        vis_preds,
                                        label_map=task_spec.label_map,
                                        max_samples=config.wandb_image_max_samples,
                                        step=step,
                                    )
                                    if wb_imgs:
                                        wb_payload["val/segmentation_overlays"] = wb_imgs
                                    wb_grids = build_wandb_error_grid_images(
                                        vis_imgs,
                                        vis_tgts,
                                        vis_preds,
                                        label_map=task_spec.label_map,
                                        max_samples=config.wandb_image_max_samples,
                                        step=step,
                                    )
                                    if wb_grids:
                                        wb_payload["val/segmentation_review_grid"] = wb_grids
                                wandb.log(wb_payload, step=step)
                        except ImportError:
                            pass
                    if best_val_loss is None or val_m["val_loss"] < best_val_loss:
                        best_val_loss = val_m["val_loss"]
                        write_ckpt("best.pt", sync=True, wait_sync=False)
                accelerator.wait_for_everyone()

            if accelerator.is_main_process and save_interval_s > 0.0 and (time.monotonic() - last_save_time) >= save_interval_s:
                write_ckpt("latest.pt", sync=True, wait_sync=False)
                last_save_time = time.monotonic()

        accelerator.wait_for_everyone()
        final_ckpt = output_dir / "final.pt"
        if accelerator.is_main_process:
            for thread in sync_threads:
                thread.join(timeout=120.0)
            final_ckpt = write_ckpt("final.pt", sync=False)
            write_ckpt("latest.pt", sync=True, wait_sync=True)
            if config.wandb_project and val_table_rows:
                try:
                    import wandb

                    if wandb.run is not None:
                        wandb.log(
                            {
                                "eval/validation_history": wandb.Table(
                                    columns=["step", "elapsed_s", "val_loss", "val_ce", "val_dice", "val_mean_dice"],
                                    data=val_table_rows,
                                )
                            },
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
    """CLI entry point for training a LynxSeg model via tyro."""
    run_training(tyro.cli(TrainConfig, args=list(argv) if argv is not None else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
