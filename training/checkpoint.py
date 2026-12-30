"""Checkpoint persistence, resume loading, and asynchronous HF Hub syncing."""

import os
import shutil
import threading
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from torch import nn

from training.config import TrainConfig
from training.scheduler import ModelEMA, WallClockWarmupCosineScheduler
from training.tasks import TaskSpec
from training.wandb_utils import log_wandb_checkpoint_artifact


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WallClockWarmupCosineScheduler,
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
    task_name: str,
    step: int,
    hub_repo_id: str | None = None,
    remote_name: str | None = None,
) -> None:
    """Optionally sync saved checkpoints to a private HF Hub repository."""
    if not hub_repo_id:
        return
    target_name = remote_name or ckpt_path.name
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


def load_checkpoint(
    ckpt_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: WallClockWarmupCosineScheduler | None = None,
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


class CheckpointManager:
    """Manages atomic checkpoint saves, async HF Hub uploads, and optional W&B artifacts."""

    def __init__(
        self,
        output_dir: Path,
        task_spec: TaskSpec,
        intensity_stats: dict[str, Any],
        config: TrainConfig,
    ) -> None:
        self.output_dir = output_dir
        self.task_spec = task_spec
        self.intensity_stats = intensity_stats
        self.config = config
        self.threads: list[threading.Thread] = []

    def save(
        self,
        filename: str,
        accelerator: Accelerator,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: WallClockWarmupCosineScheduler,
        step: int,
        best_val_loss: float | None,
        wandb_run_id: str | None,
        ema: ModelEMA | None,
        sync: bool = False,
        wait_sync: bool = False,
    ) -> Path:
        scaler_state = accelerator.scaler.state_dict() if accelerator.scaler is not None else None
        unwrapped = accelerator.unwrap_model(model)
        base_mod = getattr(unwrapped, "_orig_mod", unwrapped)
        ckpt = save_checkpoint(
            self.output_dir / filename,
            base_mod,
            optimizer,
            scheduler,
            step,
            self.task_spec,
            self.intensity_stats,
            self.config,
            best_val_loss,
            wandb_run_id,
            scaler_state,
            ema=ema,
        )
        if sync and self.config.hub_checkpoint_repo:
            if wait_sync:
                sync_checkpoint_remote(ckpt, self.task_spec.name, step, self.config.hub_checkpoint_repo)
            else:
                staged = self.output_dir / f".upload_{filename}"
                shutil.copy2(ckpt, staged)

                def run_upload() -> None:
                    try:
                        sync_checkpoint_remote(
                            staged, self.task_spec.name, step, self.config.hub_checkpoint_repo, remote_name=filename
                        )
                    finally:
                        staged.unlink(missing_ok=True)

                thread = threading.Thread(target=run_upload, name=f"ckpt-sync-{filename}", daemon=True)
                thread.start()
                self.threads.append(thread)

        if self.config.wandb_project and self.config.wandb_log_checkpoints and filename in {"best.pt", "final.pt"}:
            alias = "best" if filename == "best.pt" else "final"
            log_wandb_checkpoint_artifact(
                ckpt,
                task_name=self.task_spec.name,
                step=step,
                aliases=(alias, "latest"),
                metadata={"best_val_loss": best_val_loss},
            )
        return ckpt

    def join_uploads(self, timeout: float = 120.0) -> None:
        for thread in self.threads:
            thread.join(timeout=timeout)


__all__ = [
    "CheckpointManager",
    "load_checkpoint",
    "save_checkpoint",
    "sync_checkpoint_remote",
]
