#!/usr/bin/env python3
"""End-to-end Kaggle T4x2 overnight runner: pull data, load secrets, auto-resume from HF, train with W&B."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from scripts.pull_totalseg_v3 import ZENODO_RECORD_ID, cmd_pull, pack_task_to_npy
from training.dataset import compute_intensity_stats, discover_totalseg_cases, load_task_spec
from training.train import DEFAULT_TASKS_YAML, load_kaggle_secrets_if_available

app = typer.Typer(help="Run end-to-end TotalSegmentator v3 pull + FennecSeg DDP training on Kaggle.")


def try_download_hf_resume(hub_repo: str, task: str, output_dir: Path) -> Path | None:
    """Download <task>/latest.pt from HF Hub if present so multi-session training auto-resumes."""
    from huggingface_hub import hf_hub_download

    target = output_dir / "latest.pt"
    if target.is_file():
        print(f"[resume] Found local checkpoint: {target}", flush=True)
        return target
    try:
        downloaded = hf_hub_download(
            repo_id=hub_repo,
            filename=f"{task}/latest.pt",
            repo_type="model",
            local_dir=str(output_dir / "hf_resume"),
        )
        src = Path(downloaded)
        if src.is_file():
            output_dir.mkdir(parents=True, exist_ok=True)
            target.write_bytes(src.read_bytes())
            print(f"[resume] Downloaded {task}/latest.pt from {hub_repo} -> {target}", flush=True)
            return target
    except Exception as exc:
        print(f"[resume] No existing {task}/latest.pt on {hub_repo} ({exc}); starting fresh.", flush=True)
    return None


@app.command("run")
def cmd_run(
    task: Annotated[str, typer.Option("--task", help="FennecSeg task name (abdomen14, spine26, thorax7).")] = "abdomen14",
    dest_root: Annotated[Path, typer.Option("--dest-root", help="Root dir in /tmp for TotalSegmentator v3.")] = Path("/tmp/totalseg_v3"),
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Checkpoint and log output directory.")] = Path("/kaggle/working/runs/abdomen14"),
    budget_hours: Annotated[float, typer.Option("--budget-hours", help="Total poly-LR wall-clock budget in hours.")] = 4.5,
    session_hours: Annotated[float, typer.Option("--session-hours", help="Soft wall-clock stop limit for this Kaggle session.")] = 10.5,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Per-GPU batch size.")] = 2,
    initial_lr: Annotated[float, typer.Option("--initial-lr", help="Initial SGD learning rate.")] = 0.014,
    num_workers: Annotated[int, typer.Option("--num-workers", help="DataLoader workers per rank.")] = 2,
    cache_max_items: Annotated[int, typer.Option("--cache-max-items", help="Max cached mmap/coord handles per worker.")] = 64,
    patches_per_case: Annotated[int, typer.Option("--patches-per-case", help="Samples per case per epoch (1 = i.i.d. shuffled scans).")] = 1,
    log_interval: Annotated[int, typer.Option("--log-interval", help="Steps between train logs.")] = 25,
    eval_interval_steps: Annotated[int, typer.Option("--eval-interval-steps", help="Steps between validation runs.")] = 250,
    val_steps: Annotated[int, typer.Option("--val-steps", help="Validation batches per evaluation.")] = 10,
    save_interval_minutes: Annotated[float, typer.Option("--save-interval-minutes", help="Minutes between HF checkpoint syncs.")] = 20.0,
    hub_checkpoint_repo: Annotated[str, typer.Option("--hub-checkpoint-repo", help="Private HF Hub repo for checkpoints.")] = "ChrisOlande/fennecseg-ckpts",
    wandb_project: Annotated[str, typer.Option("--wandb-project", help="W&B project name.")] = "fennecseg",
    wandb_entity: Annotated[str | None, typer.Option("--wandb-entity", help="W&B entity (None = API key default entity).")] = None,
    wandb_run_name: Annotated[str | None, typer.Option("--wandb-run-name", help="Optional W&B run name.")] = None,
    num_processes: Annotated[int, typer.Option("--num-processes", help="Number of GPUs for Accelerate DDP.")] = 2,
    pack_workers: Annotated[int, typer.Option("--pack-workers", help="CPU workers for .npy pre-packing.")] = 4,
    compile_model: Annotated[bool, typer.Option("--compile-model/--no-compile-model", help="Enable torch.compile during DDP training.")] = True,
    channels_last_3d: Annotated[bool, typer.Option("--channels-last-3d/--no-channels-last-3d", help="Enable NDHWC format (default False: NCDHW is ~1.5x faster on T4).")] = False,
    warm_start: Annotated[str | None, typer.Option("--warm-start", help="Optional checkpoint path to warm-start with a fresh LR schedule.")] = None,
    auto_resume: Annotated[bool, typer.Option("--auto-resume/--no-auto-resume", help="Resume from HF latest.pt if present.")] = True,
    use_weak_organ_weights: Annotated[bool, typer.Option("--use-weak-organ-weights/--no-use-weak-organ-weights")] = False,
    loss_present_only: Annotated[bool, typer.Option("--loss-present-only/--no-loss-present-only")] = True,
    max_steps: Annotated[int | None, typer.Option("--max-steps", help="Optional hard step cap (useful for smoke tests).")] = None,
    skip_pull: Annotated[bool, typer.Option("--skip-pull", help="Skip dataset pull/pack step if already prepared.")] = False,
) -> None:
    """Prepare TotalSegmentator v3.0.0 data and run DDP training with HF checkpoints and W&B tracking."""
    load_kaggle_secrets_if_available()
    hf_ok = bool(os.environ.get("HF_TOKEN"))
    wandb_ok = bool(os.environ.get("WANDB_API_KEY"))
    print(f"[secrets] HF_TOKEN={'set' if hf_ok else 'MISSING'} WANDB_API_KEY={'set' if wandb_ok else 'MISSING'}", flush=True)

    packed_dir = dest_root / f"packed_{task}"
    raw_dir = dest_root / "raw"
    if not skip_pull and not (packed_dir / "intensity_stats.json").is_file():
        if raw_dir.is_dir() and any(raw_dir.iterdir()):
            print(f"[pack] Found existing raw dataset at {raw_dir}; packing directly to {packed_dir}", flush=True)
            pack_task_to_npy(raw_dir, packed_dir, task, DEFAULT_TASKS_YAML, workers=pack_workers, delete_raw=True)
        else:
            cmd_pull(
                dest_root=dest_root,
                tasks=task,
                config_path=DEFAULT_TASKS_YAML,
                pack_task=task,
                workers=pack_workers,
                prefer_mirror=True,
                keep_zip=False,
                delete_raw_after_pack=True,
                record_id=ZENODO_RECORD_ID,
            )

    data_root = packed_dir if (packed_dir / "intensity_stats.json").is_file() else raw_dir
    stats_path = output_dir / "intensity_stats.json"
    if not stats_path.is_file():
        packed_stats = packed_dir / "intensity_stats.json"
        if packed_stats.is_file():
            stats_path = packed_stats
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"[stats] Computing foreground intensity stats on full train split -> {stats_path}", flush=True)
            task_spec = load_task_spec(DEFAULT_TASKS_YAML, task)
            train_cases = discover_totalseg_cases(data_root, split="train")
            compute_intensity_stats(train_cases, task_spec, max_cases=None, save_path=stats_path)
            print(f"[stats] Saved {stats_path}", flush=True)

    resume_ckpt: Path | None = None
    if auto_resume and hub_checkpoint_repo and hf_ok:
        resume_ckpt = try_download_hf_resume(hub_checkpoint_repo, task, output_dir)

    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        f"--num_processes={num_processes}",
        "--mixed_precision=fp16",
        "-m",
        "training.train",
        "--data-root",
        str(data_root),
        "--output-dir",
        str(output_dir),
        "--task",
        task,
        "--budget-hours",
        str(budget_hours),
        "--session-hours",
        str(session_hours),
        "--batch-size",
        str(batch_size),
        "--initial-lr",
        str(initial_lr),
        "--num-workers",
        str(num_workers),
        "--cache-max-items",
        str(cache_max_items),
        "--patches-per-case",
        str(patches_per_case),
        "--log-interval",
        str(log_interval),
        "--eval-interval-steps",
        str(eval_interval_steps),
        "--val-steps",
        str(val_steps),
        "--save-interval-minutes",
        str(save_interval_minutes),
        "--hub-checkpoint-repo",
        hub_checkpoint_repo,
        "--wandb-project",
        wandb_project,
        "--use-weak-organ-weights" if use_weak_organ_weights else "--no-use-weak-organ-weights",
        "--loss-present-only" if loss_present_only else "--no-loss-present-only",
        "--compile-model" if compile_model else "--no-compile-model",
        "--channels-last-3d" if channels_last_3d else "--no-channels-last-3d",
    ]
    if stats_path.is_file():
        cmd.extend(["--stats-path", str(stats_path)])
    if wandb_entity:
        cmd.extend(["--wandb-entity", wandb_entity])
    if wandb_run_name:
        cmd.extend(["--wandb-run-name", wandb_run_name])
    if warm_start:
        cmd.extend(["--warm-start", str(warm_start)])
    elif resume_ckpt is not None:
        cmd.extend(["--resume", str(resume_ckpt)])
    if max_steps is not None:
        cmd.extend(["--max-steps", str(max_steps)])

    tmp_dir = output_dir.parent / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("WANDB_SERVICE", None)
    env.setdefault("NCCL_IB_DISABLE", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("TMPDIR", str(tmp_dir))
    env.setdefault("WANDB_DIR", str(output_dir / "wandb"))
    env.setdefault("HF_HOME", str(output_dir.parent / "hf_cache"))

    print("[launch]", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        raise typer.Exit(code=result.returncode)


@app.command("lynxseg")
def cmd_lynxseg(
    task: Annotated[str, typer.Option("--task", help="Task name (abdomen14, spine26, thorax7).")] = "abdomen14",
    preset: Annotated[str, typer.Option("--preset", help="LynxSeg3D preset: base_d (12.0M), base (7.8M), nano (3.8M).")] = "base_d",
    dest_root: Annotated[Path, typer.Option("--dest-root", help="Root dir in /tmp for TotalSegmentator v3.")] = Path("/tmp/totalseg_v3"),
    output_dir: Annotated[Path | None, typer.Option("--output-dir", help="Checkpoint and log output directory (defaults to /kaggle/working/runs/lynxseg_<task>).")] = None,
    budget_hours: Annotated[float, typer.Option("--budget-hours", help="Total 1-session PGPS wall-clock budget in hours.")] = 9.5,
    session_hours: Annotated[float, typer.Option("--session-hours", help="Soft wall-clock stop limit for this Kaggle session.")] = 10.5,
    phase1_patch_size: Annotated[int, typer.Option("--phase1-patch-size", help="PGPS Phase 1 isotropic patch size (96).")] = 96,
    phase1_batch_size: Annotated[int, typer.Option("--phase1-batch-size", help="Per-GPU batch size in Phase 1.")] = 4,
    phase1_fraction: Annotated[float, typer.Option("--phase1-fraction", help="Fraction of budget spent in Phase 1.")] = 0.6,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Per-GPU batch size in Phase 2 (128^3).")] = 2,
    initial_lr: Annotated[float, typer.Option("--initial-lr", help="AdamW peak learning rate.")] = 1.5e-3,
    weight_decay: Annotated[float, typer.Option("--weight-decay", help="AdamW weight decay.")] = 1e-4,
    warmup_steps: Annotated[int, typer.Option("--warmup-steps", help="Linear LR warmup steps.")] = 500,
    ema_decay: Annotated[float, typer.Option("--ema-decay", help="EMA decay (0.999).")] = 0.999,
    patches_per_case: Annotated[int, typer.Option("--patches-per-case", help="Patches drawn per loaded scan.")] = 4,
    num_workers: Annotated[int, typer.Option("--num-workers", help="DataLoader workers per rank.")] = 2,
    cache_max_items: Annotated[int, typer.Option("--cache-max-items", help="Max cached mmap/coord handles per worker.")] = 64,
    fov_trunc_prob: Annotated[float, typer.Option("--fov-trunc-prob", help="Random FOV truncation prob (trains presence head).")] = 0.15,
    thick_slice_prob: Annotated[float, typer.Option("--thick-slice-prob", help="Random Z-axis thick-slice simulation prob.")] = 0.20,
    log_interval: Annotated[int, typer.Option("--log-interval", help="Steps between train logs.")] = 25,
    eval_interval_steps: Annotated[int, typer.Option("--eval-interval-steps", help="Steps between validation runs.")] = 250,
    val_steps: Annotated[int, typer.Option("--val-steps", help="Validation batches per evaluation.")] = 10,
    save_interval_minutes: Annotated[float, typer.Option("--save-interval-minutes", help="Minutes between HF checkpoint syncs.")] = 20.0,
    hub_checkpoint_repo: Annotated[str, typer.Option("--hub-checkpoint-repo", help="Private HF Hub repo for LynxSeg checkpoints.")] = "ChrisOlande/lynxseg-ckpts",
    wandb_project: Annotated[str, typer.Option("--wandb-project", help="W&B project name.")] = "lynxseg",
    wandb_entity: Annotated[str | None, typer.Option("--wandb-entity", help="W&B entity.")] = None,
    wandb_run_name: Annotated[str | None, typer.Option("--wandb-run-name", help="Optional W&B run name.")] = None,
    wandb_log_images: Annotated[bool, typer.Option("--wandb-log-images/--no-wandb-log-images", help="Log interactive W&B segmentation mask overlays during validation.")] = True,
    wandb_log_checkpoints: Annotated[bool, typer.Option("--wandb-log-checkpoints/--no-wandb-log-checkpoints", help="Upload best/final checkpoints as W&B Model Artifacts.")] = False,
    warm_start: Annotated[Path | None, typer.Option("--warm-start", help="Optional checkpoint path for cross-task warm-start (e.g. abdomen14 best.pt).")] = None,
    num_processes: Annotated[int, typer.Option("--num-processes", help="Number of GPUs for Accelerate DDP.")] = 2,
    pack_workers: Annotated[int, typer.Option("--pack-workers", help="CPU workers for .npy pre-packing.")] = 4,
    compile_model: Annotated[bool, typer.Option("--compile-model/--no-compile-model", help="Enable torch.compile during DDP training.")] = True,
    channels_last_3d: Annotated[bool, typer.Option("--channels-last-3d/--no-channels-last-3d", help="Enable NDHWC format (default False: NCDHW is ~1.5x faster on T4).")] = False,
    auto_resume: Annotated[bool, typer.Option("--auto-resume/--no-auto-resume", help="Resume from HF latest.pt if present.")] = True,
    max_steps: Annotated[int | None, typer.Option("--max-steps", help="Optional hard step cap (e.g. 40 for a 2-min Kaggle T4x2 benchmark).")] = None,
    skip_pull: Annotated[bool, typer.Option("--skip-pull", help="Skip dataset pull/pack step if already prepared.")] = False,
) -> None:
    """Run clean-room LynxSeg3D 1-session PGPS training on Kaggle T4x2."""
    load_kaggle_secrets_if_available()
    resolved_output_dir = output_dir if output_dir is not None else Path(f"/kaggle/working/runs/lynxseg_{task}")
    hf_ok = bool(os.environ.get("HF_TOKEN"))
    wandb_ok = bool(os.environ.get("WANDB_API_KEY"))
    print(f"[secrets] HF_TOKEN={'set' if hf_ok else 'MISSING'} WANDB_API_KEY={'set' if wandb_ok else 'MISSING'}", flush=True)

    packed_dir = dest_root / f"packed_{task}"
    raw_dir = dest_root / "raw"
    if not skip_pull and not (packed_dir / "intensity_stats.json").is_file():
        if raw_dir.is_dir() and any(raw_dir.iterdir()):
            pack_task_to_npy(raw_dir, packed_dir, task, DEFAULT_TASKS_YAML, workers=pack_workers, delete_raw=True)
        else:
            cmd_pull(
                dest_root=dest_root,
                tasks=task,
                config_path=DEFAULT_TASKS_YAML,
                pack_task=task,
                workers=pack_workers,
                prefer_mirror=True,
                keep_zip=False,
                delete_raw_after_pack=True,
                record_id=ZENODO_RECORD_ID,
            )

    data_root = packed_dir if (packed_dir / "intensity_stats.json").is_file() else raw_dir
    stats_path = resolved_output_dir / "intensity_stats.json"
    if not stats_path.is_file():
        packed_stats = packed_dir / "intensity_stats.json"
        if packed_stats.is_file():
            stats_path = packed_stats
        else:
            resolved_output_dir.mkdir(parents=True, exist_ok=True)
            task_spec = load_task_spec(DEFAULT_TASKS_YAML, task)
            train_cases = discover_totalseg_cases(data_root, split="train")
            compute_intensity_stats(train_cases, task_spec, max_cases=None, save_path=stats_path)

    resume_ckpt: Path | None = None
    if auto_resume and warm_start is None and hub_checkpoint_repo and hf_ok:
        resume_ckpt = try_download_hf_resume(hub_checkpoint_repo, task, resolved_output_dir)

    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        f"--num_processes={num_processes}",
        "--mixed_precision=fp16",
        "-m",
        "training.train",
        "--data-root",
        str(data_root),
        "--output-dir",
        str(resolved_output_dir),
        "--task",
        task,
        "--model-arch",
        f"lynxseg_{preset}",
        "--loss-name",
        "lynxseg",
        "--optimizer-name",
        "adamw",
        "--scheduler-name",
        "cosine",
        "--budget-hours",
        str(budget_hours),
        "--session-hours",
        str(session_hours),
        "--phase1-patch-size",
        str(phase1_patch_size),
        str(phase1_patch_size),
        str(phase1_patch_size),
        "--phase1-batch-size",
        str(phase1_batch_size),
        "--phase1-fraction",
        str(phase1_fraction),
        "--batch-size",
        str(batch_size),
        "--initial-lr",
        str(initial_lr),
        "--weight-decay",
        str(weight_decay),
        "--warmup-steps",
        str(warmup_steps),
        "--ema-decay",
        str(ema_decay),
        "--grad-clip-norm",
        "5.0",
        "--spatial-prob",
        "0.4",
        "--rotation-deg",
        "20.0",
        "--fov-trunc-prob",
        str(fov_trunc_prob),
        "--thick-slice-prob",
        str(thick_slice_prob),
        "--use-weak-organ-weights",
        "--num-workers",
        str(num_workers),
        "--cache-max-items",
        str(cache_max_items),
        "--patches-per-case",
        str(patches_per_case),
        "--log-interval",
        str(log_interval),
        "--eval-interval-steps",
        str(eval_interval_steps),
        "--val-steps",
        str(val_steps),
        "--save-interval-minutes",
        str(save_interval_minutes),
        "--hub-checkpoint-repo",
        hub_checkpoint_repo,
        "--wandb-project",
        wandb_project,
        "--wandb-log-images" if wandb_log_images else "--no-wandb-log-images",
        "--wandb-log-checkpoints" if wandb_log_checkpoints else "--no-wandb-log-checkpoints",
        "--compile-model" if compile_model else "--no-compile-model",
        "--channels-last-3d" if channels_last_3d else "--no-channels-last-3d",
    ]
    if stats_path.is_file():
        cmd.extend(["--stats-path", str(stats_path)])
    if wandb_entity:
        cmd.extend(["--wandb-entity", wandb_entity])
    if wandb_run_name:
        cmd.extend(["--wandb-run-name", wandb_run_name])
    if warm_start is not None:
        cmd.extend(["--warm-start", str(warm_start)])
    elif resume_ckpt is not None:
        cmd.extend(["--resume", str(resume_ckpt)])
    if max_steps is not None:
        cmd.extend(["--max-steps", str(max_steps)])

    tmp_dir = resolved_output_dir.parent / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("WANDB_SERVICE", None)
    env.setdefault("NCCL_IB_DISABLE", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("TMPDIR", str(tmp_dir))
    env.setdefault("WANDB_DIR", str(resolved_output_dir / "wandb"))
    env.setdefault("HF_HOME", str(resolved_output_dir.parent / "hf_cache"))

    print("[launch]", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        raise typer.Exit(code=result.returncode)


if __name__ == "__main__":
    app()
