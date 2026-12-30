"""Validation evaluation and W&B tracker logging helpers."""

from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from torch import nn
from torch.utils.data import DataLoader

from lynxseg.losses import LynxSegCompositeLoss
from training.config import TrainConfig
from training.dataset import TotalSegmentatorDataset
from training.tasks import TaskSpec
from training.wandb_utils import build_wandb_predictions_table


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


def evaluate_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: LynxSegCompositeLoss,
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
                aux_out = base_model.forward_with_aux(images)
                logits = aux_out.logits
                total_loss, ce_loss, dice_loss = criterion.forward_with_components(
                    logits,
                    targets,
                    deep_supervision=aux_out.deep_supervision,
                    presence_logits=aux_out.presence_logits,
                )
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

    vals = (totals / float(max(count, 1))).cpu().tolist()
    cm = conf_mat.cpu().to(dtype=torch.float64)
    tp = torch.diag(cm)[1:]
    gt_sum = cm.sum(dim=1)[1:]
    pred_sum = cm.sum(dim=0)[1:]
    present = (gt_sum + pred_sum) > 0
    mean_fg_dice = (
        float(((2.0 * tp[present]) / (gt_sum[present] + pred_sum[present])).mean().item())
        if bool(present.any())
        else 0.0
    )
    return {
        "val_loss": float(vals[0]),
        "val_ce": float(vals[1]),
        "val_dice": float(vals[2]),
        "val_mean_dice": mean_fg_dice,
        "val_batches": float(count),
    }


def init_wandb_tracker(
    accelerator: Accelerator,
    config: TrainConfig,
    task_spec: TaskSpec,
    output_dir: Path,
    param_count: int,
    active_wandb_id: str | None,
) -> str | None:
    """Initialize Accelerate's W&B tracker with automatic fallback if a previous run ID is locked."""
    if not config.wandb_project:
        return active_wandb_id
    wandb_kwargs: dict[str, Any] = {
        "name": config.wandb_run_name or f"{task_spec.name}-{output_dir.name}",
        "resume": "allow",
    }
    if config.wandb_entity:
        wandb_kwargs["entity"] = config.wandb_entity
    if active_wandb_id:
        wandb_kwargs["id"] = active_wandb_id
    tracker_cfg = {**config.to_dict(), "num_parameters": param_count, "world_size": accelerator.num_processes}
    try:
        accelerator.init_trackers(project_name=config.wandb_project, config=tracker_cfg, init_kwargs={"wandb": wandb_kwargs})
    except Exception as exc:
        if active_wandb_id and "in use" in str(exc).lower():
            if accelerator.is_main_process:
                print(f"[wandb] run ID {active_wandb_id} still in use; starting a fresh W&B run ID", flush=True)
            wandb_kwargs.pop("id", None)
            active_wandb_id = None
            accelerator.init_trackers(project_name=config.wandb_project, config=tracker_cfg, init_kwargs={"wandb": wandb_kwargs})
        else:
            raise
    if accelerator.is_main_process:
        try:
            import wandb

            if wandb.run is not None:
                return wandb.run.id
        except ImportError:
            pass
    return active_wandb_id


def log_validation_to_wandb(
    accelerator: Accelerator,
    val_metrics: dict[str, float],
    val_table_rows: list[list[float]],
    vis_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    task_spec: TaskSpec,
    config: TrainConfig,
    step: int,
) -> None:
    """Log validation scalars, history table, and optional 3-plane visual overlays to W&B."""
    if not config.wandb_project:
        return
    accelerator.log(
        {
            "val/loss": val_metrics["val_loss"],
            "val/ce": val_metrics["val_ce"],
            "val/dice": val_metrics["val_dice"],
            "val/mean_dice": val_metrics["val_mean_dice"],
        },
        step=step,
    )
    try:
        import wandb

        if wandb.run is None:
            return
        wb_payload: dict[str, Any] = {
            "eval/validation_history": wandb.Table(
                columns=["step", "elapsed_s", "val_loss", "val_ce", "val_dice", "val_mean_dice"],
                data=val_table_rows,
            )
        }
        if vis_batches:
            vis_imgs, vis_tgts, vis_preds = vis_batches[0]
            wb_table = build_wandb_predictions_table(
                vis_imgs,
                vis_tgts,
                vis_preds,
                label_map=task_spec.label_map,
                max_samples=config.wandb_image_max_samples,
                step=step,
                planes=("axial", "coronal", "sagittal"),
            )
            if wb_table is not None:
                wb_payload["val/predictions_table"] = wb_table
        wandb.run.log(wb_payload, step=step)
    except ImportError:
        pass


__all__ = [
    "evaluate_val_loss",
    "init_wandb_tracker",
    "log_validation_to_wandb",
    "unpack_model_outputs",
]
