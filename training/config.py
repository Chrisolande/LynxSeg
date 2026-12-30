"""Training configuration dataclass for LynxSeg3D wall-clock runs."""

from dataclasses import asdict, dataclass
from typing import Any

from training.scheduler import DEFAULT_INITIAL_LR, DEFAULT_WEIGHT_DECAY
from training.tasks import (
    DEFAULT_FG_PROB,
    DEFAULT_PATCH_SIZE,
    DEFAULT_SPLIT_SEED,
    DEFAULT_TASKS_YAML,
    DEFAULT_VAL_HOLDOUT,
)


@dataclass
class TrainConfig:
    """Configuration for a single LynxSeg3D wall-clock training run."""

    data_root: str
    output_dir: str = "runs/abdomen14"
    task: str = "abdomen14"
    model_arch: str = "lynxseg_base_d"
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
    uf_weight: float = 0.5
    uf_delta: float = 0.6
    uf_gamma: float = 0.5
    cldice_weight: float = 0.15
    cldice_iters: int = 3
    presence_weight: float = 0.20
    initial_lr: float = DEFAULT_INITIAL_LR
    min_lr: float = 1e-5
    warmup_steps: int = 500
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    ema_decay: float = 0.999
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


__all__ = ["TrainConfig"]
