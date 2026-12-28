"""Head-to-head GPU training and streaming-inference micro-benchmark on T4."""

from __future__ import annotations

import argparse
import gc
import time

import numpy as np
import torch

from fennecseg.inference import InferenceConfig, predict_array
from fennecseg.losses import DEFAULT_TUBULAR_CLASSES_BY_TASK, DiceCELoss, LynxSegCompositeLoss
from fennecseg.lynxseg import LynxSeg3D, build_lynxseg
from fennecseg.model import ResidualEncoderUNet3D, count_parameters
from fennecseg.registry import LoadedModel, ModelMetadata
from training.scheduler import build_adamw_optimizer, build_optimizer


def bench_train_step(
    label: str,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    patch_size: int,
    batch_size: int,
    device: torch.device,
    channels_last_3d: bool = True,
    use_adamw: bool = True,
    warmup: int = 3,
    iters: int = 10,
) -> dict[str, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = model.to(device).train()
    if isinstance(model, LynxSeg3D) and isinstance(criterion, LynxSegCompositeLoss):
        model.return_aux = True
    if channels_last_3d:
        model = model.to(memory_format=torch.channels_last_3d)

    opt = build_adamw_optimizer(model, lr=1.5e-3) if use_adamw else build_optimizer(model, lr=0.01)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(batch_size, 1, patch_size, patch_size, patch_size, device=device, dtype=torch.float32)
    if channels_last_3d:
        x = x.to(memory_format=torch.channels_last_3d)
    y = torch.randint(0, 15, (batch_size, patch_size, patch_size, patch_size), device=device, dtype=torch.long)

    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x)
            loss = (
                criterion(out[0], y, deep_supervision=out[1:-1], presence_logits=out[-1])
                if isinstance(out, tuple)
                else criterion(out, y)
            )
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x)
            loss = (
                criterion(out[0], y, deep_supervision=out[1:-1], presence_logits=out[-1])
                if isinstance(out, tuple)
                else criterion(out, y)
            )
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    ms_per_step = (elapsed / iters) * 1000.0
    patches_per_sec = (iters * batch_size) / elapsed
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    params_m = count_parameters(model) / 1e6
    print(
        f"{label:44s} | {params_m:5.2f}M | {ms_per_step:6.1f} ms/step | "
        f"{patches_per_sec:5.2f} patch/s | {vram_gb:4.2f} GB",
        flush=True,
    )
    return {"ms_per_step": ms_per_step, "patches_per_sec": patches_per_sec, "vram_gb": vram_gb}


def bench_inference(
    label: str,
    model: torch.nn.Module,
    num_classes: int,
    vol_shape: tuple[int, int, int],
    device: torch.device,
    use_feature_ring: bool,
    channels_last_3d: bool = True,
) -> dict[str, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = model.to(device).eval()
    if channels_last_3d:
        model = model.to(memory_format=torch.channels_last_3d)

    metadata = ModelMetadata.model_validate(
        {
            "task": "bench",
            "version": "0.1.0",
            "architecture": model.config_dict(),
            "label_map": {i: f"c{i}" for i in range(num_classes)},
            "spacing": 1.5,
            "clip_bounds": (-500.0, 500.0),
            "mean": 0.0,
            "std": 100.0,
            "window_size": (160, 160, 160),
            "step_size": 0.8,
        }
    )
    loaded = LoadedModel(model=model, metadata=metadata, package_dir=__import__("pathlib").Path("."), device=device)
    cfg = InferenceConfig(
        window_size=(160, 160, 160),
        step_size=0.8,
        use_amp=True,
        use_body_crop=False,
        use_feature_ring=use_feature_ring,
        channels_last_3d=channels_last_3d,
    )
    vol = np.random.default_rng(0).uniform(-200.0, 200.0, size=vol_shape).astype(np.float32)

    # Warm-up 1 pass
    _ = predict_array(loaded, vol, spacing_zyx=(1.5, 1.5, 1.5), config=cfg)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    _ = predict_array(loaded, vol, spacing_zyx=(1.5, 1.5, 1.5), config=cfg)
    torch.cuda.synchronize(device)
    sec = time.perf_counter() - t0
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    print(f"{label:48s} | {sec:5.2f} s/scan | peak VRAM: {vram_gb:4.2f} GB", flush=True)

    del model, loaded, vol
    gc.collect()
    torch.cuda.empty_cache()
    return {"sec": sec, "vram_gb": vram_gb}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    print(f"=== GPU Benchmark on {device} ({torch.cuda.get_device_name(device)}) ===", flush=True)

    print("\n--- TRAINING STEP BENCHMARK (Single T4, NCDHW; multiply patch/s x2 for T4x2 DDP) ---", flush=True)
    tub = DEFAULT_TUBULAR_CLASSES_BY_TASK["abdomen14"]
    bench_train_step(
        "FennecSeg ResEnc 128^3 bs=2 (NCDHW)",
        ResidualEncoderUNet3D(num_classes=15),
        DiceCELoss(present_only=True),
        patch_size=128,
        batch_size=2,
        device=device,
        channels_last_3d=False,
        use_adamw=False,
    )
    bench_train_step(
        "LynxSeg BaseD P1 96^3 bs=4 (clDice@3mm k=3)",
        build_lynxseg("base_d", num_classes=15),
        LynxSegCompositeLoss(tubular_classes=tub, cldice_iters=3),
        patch_size=96,
        batch_size=4,
        device=device,
        channels_last_3d=False,
        use_adamw=True,
    )
    bench_train_step(
        "LynxSeg BaseD P2 128^3 bs=2 (clDice@3mm k=3)",
        build_lynxseg("base_d", num_classes=15),
        LynxSegCompositeLoss(tubular_classes=tub, cldice_iters=3),
        patch_size=128,
        batch_size=2,
        device=device,
        channels_last_3d=False,
        use_adamw=True,
    )
    bench_train_step(
        "LynxSeg BaseD P2 128^3 bs=2 (no clDice)",
        build_lynxseg("base_d", num_classes=15),
        LynxSegCompositeLoss(tubular_classes=(), cldice_weight=0.0),
        patch_size=128,
        batch_size=2,
        device=device,
        channels_last_3d=False,
        use_adamw=True,
    )
    bench_train_step(
        "LynxSeg Base  P1 96^3 bs=4 (clDice@3mm k=3)",
        build_lynxseg("base", num_classes=15),
        LynxSegCompositeLoss(tubular_classes=tub, cldice_iters=3),
        patch_size=96,
        batch_size=4,
        device=device,
        channels_last_3d=False,
        use_adamw=True,
    )
    bench_train_step(
        "LynxSeg Base  P2 128^3 bs=2 (clDice@3mm k=3)",
        build_lynxseg("base", num_classes=15),
        LynxSegCompositeLoss(tubular_classes=tub, cldice_iters=3),
        patch_size=128,
        batch_size=2,
        device=device,
        channels_last_3d=False,
        use_adamw=True,
    )
    bench_train_step(
        "LynxSeg Nano  P1 96^3 bs=4 (clDice@3mm k=3)",
        build_lynxseg("nano", num_classes=15),
        LynxSegCompositeLoss(tubular_classes=tub, cldice_iters=3),
        patch_size=96,
        batch_size=4,
        device=device,
        channels_last_3d=False,
        use_adamw=True,
    )

    print("\n--- INFERENCE BENCHMARK (300x256x256 @ 1.5mm, window=160^3, step=0.8) ---", flush=True)
    vol_shape = (300, 256, 256)
    bench_inference(
        "FennecSeg ResEnc (15 cl) canonical logits",
        ResidualEncoderUNet3D(num_classes=15),
        num_classes=15,
        vol_shape=vol_shape,
        device=device,
        use_feature_ring=False,
        channels_last_3d=False,
    )
    bench_inference(
        "FennecSeg ResEnc (27 cl) canonical logits",
        ResidualEncoderUNet3D(num_classes=27),
        num_classes=27,
        vol_shape=vol_shape,
        device=device,
        use_feature_ring=False,
        channels_last_3d=False,
    )
    bench_inference(
        "LynxSeg BaseD   (15 cl) Feature-Ring",
        build_lynxseg("base_d", num_classes=15),
        num_classes=15,
        vol_shape=vol_shape,
        device=device,
        use_feature_ring=True,
        channels_last_3d=False,
    )
    bench_inference(
        "LynxSeg BaseD   (27 cl) Feature-Ring",
        build_lynxseg("base_d", num_classes=27),
        num_classes=27,
        vol_shape=vol_shape,
        device=device,
        use_feature_ring=True,
        channels_last_3d=False,
    )
    bench_inference(
        "LynxSeg BaseD   (47 cl) Feature-Ring",
        build_lynxseg("base_d", num_classes=47),
        num_classes=47,
        vol_shape=vol_shape,
        device=device,
        use_feature_ring=True,
        channels_last_3d=False,
    )


if __name__ == "__main__":
    main()
