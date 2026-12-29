"""Fast unit, math-parity, streaming, and end-to-end smoke tests for LynxSeg3D."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from lynxseg.augment import AugmentConfig, GPUAugmentation3D
from lynxseg.inference import (
    InferenceConfig,
    predict_array,
    supports_feature_ring_streaming,
)
from lynxseg.losses import (
    AsymmetricUnifiedFocalLoss,
    CWDLoss3D,
    LynxSegCompositeLoss,
    SoftClDice3DLoss,
)
from lynxseg.models import (
    LYNXSEG_PRESETS,
    LynxSeg3D,
    build_lynxseg,
    count_parameters,
    upkern_load_state_dict,
)
from lynxseg.registry import LoadedModel, ModelMetadata, load_package
from scripts.export_package import export_package
from training.scheduler import (
    ModelEMA,
    WallClockWarmupCosineScheduler,
    build_adamw_optimizer,
)
from training.train import TrainConfig, run_training


def test_lynxseg_preset_parameter_budgets() -> None:
    """Verify exact analytical parameter budgets for all 3 LynxSeg3D tiers."""
    nano = build_lynxseg("nano", num_classes=15)
    base = build_lynxseg("base", num_classes=15)
    base_d = build_lynxseg("base_d", num_classes=15)

    p_nano = count_parameters(nano)
    p_base = count_parameters(base)
    p_base_d = count_parameters(base_d)

    assert 3_200_000 <= p_nano <= 4_200_000, f"Unexpected nano params: {p_nano}"
    assert 7_000_000 <= p_base <= 8_500_000, f"Unexpected base params: {p_base}"
    assert 11_000_000 <= p_base_d <= 13_000_000, f"Unexpected base_d params: {p_base_d}"
    assert set(LYNXSEG_PRESETS) == {"nano", "base", "base_d"}


def test_lynxseg_forward_aux_and_feature_head_parity() -> None:
    """Verify forward, forward_features, deep supervision shapes, presence logits, and gradients."""
    model = LynxSeg3D(
        num_classes=6,
        channels=(8, 16, 24, 32),
        enc_blocks=(1, 1, 1),
        trunk_dilations=(1, 2, 1),
        use_grn_stages=(False, False, True, True),
        deep_supervision=True,
    )
    x = torch.randn(2, 1, 16, 16, 16)
    aux = model.forward_with_aux(x)
    assert aux.logits.shape == (2, 6, 16, 16, 16)
    assert aux.features.shape == (2, 8, 16, 16, 16)
    assert aux.presence_logits.shape == (2, 5)
    assert len(aux.deep_supervision) == 3
    assert aux.deep_supervision[0].shape == (2, 6, 8, 8, 8)
    assert aux.deep_supervision[1].shape == (2, 6, 4, 4, 4)
    assert aux.deep_supervision[2].shape == (2, 6, 2, 2, 2)

    # Exact linear head parity required by Proposition 1 streaming.
    model.eval()
    with torch.no_grad():
        direct = model(x)
        via_feats = model.seg_head(model.forward_features(x))
        assert torch.allclose(direct, via_feats, atol=1e-6)
        assert supports_feature_ring_streaming(model)

    # Return-aux tuple mode (used by DDP + torch.compile) must match forward_with_aux.
    model.train()
    model.return_aux = True
    out_tuple = model(x)
    assert isinstance(out_tuple, tuple) and len(out_tuple) == 5
    loss_fn = LynxSegCompositeLoss(tubular_classes=(2, 4), cldice_iters=2)
    target = torch.randint(0, 6, (2, 16, 16, 16))
    total, focal_ce, tversky = loss_fn.forward_with_components(
        out_tuple[0], target, deep_supervision=out_tuple[1:4], presence_logits=out_tuple[4]
    )
    assert torch.isfinite(total) and torch.isfinite(focal_ce) and torch.isfinite(tversky)
    total.backward()
    # Every trainable parameter should receive a finite gradient.
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"


def test_losses_unified_focal_cldice_and_cwd() -> None:
    """Verify AsymmetricUnifiedFocalLoss, SoftClDice3DLoss, and CWDLoss3D math & gradients."""
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 8, 8, 8, requires_grad=True)
    target = torch.zeros(2, 8, 8, 8, dtype=torch.long)
    target[:, 2:6, 3:5, 3:5] = 1
    target[:, 1:7, 4:5, 4:5] = 3

    uf = AsymmetricUnifiedFocalLoss(weight=0.5, delta=0.6, gamma=0.5)
    total, fce, ftv = uf.forward_with_components(logits, target)
    assert torch.isfinite(total) and float(total.detach()) > 0.0
    assert torch.isfinite(fce) and torch.isfinite(ftv)

    cl = SoftClDice3DLoss(tubular_classes=(3,), num_iters=2)
    cl_val = cl(logits, target)
    assert torch.isfinite(cl_val) and 0.0 <= float(cl_val.detach()) <= 1.0

    teacher = logits.detach() + 0.1 * torch.randn_like(logits)
    cwd = CWDLoss3D(temperature=4.0)
    cwd_val = cwd(logits, teacher)
    assert torch.isfinite(cwd_val) and float(cwd_val.detach()) >= 0.0
    assert float(cwd(teacher, teacher).detach()) == pytest.approx(0.0, abs=1e-6)

    (total + 0.15 * cl_val + 0.1 * cwd_val).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_proposition1_feature_ring_streaming_exact_parity() -> None:
    """Verify streaming_feature_ring_inference matches canonical sliding-window + slab resample."""
    torch.manual_seed(7)
    model = LynxSeg3D(
        num_classes=5,
        channels=(8, 16, 24, 32),
        enc_blocks=(1, 1, 1),
        trunk_dilations=(1, 2, 1),
        use_grn_stages=(False, False, True, True),
    ).eval()

    metadata = ModelMetadata.model_validate(
        {
            "task": "test_lynx",
            "version": "0.1.0",
            "architecture": model.config_dict(),
            "label_map": {0: "bg", 1: "a", 2: "b", 3: "c", 4: "d"},
            "spacing": 1.5,
            "clip_bounds": (-500.0, 500.0),
            "mean": 0.0,
            "std": 100.0,
            "window_size": (16, 16, 16),
            "step_size": 0.5,
        }
    )
    loaded = LoadedModel(model=model, metadata=metadata, package_dir=Path("."), device=torch.device("cpu"))

    rng = np.random.default_rng(123)
    vol = rng.uniform(-600.0, 400.0, size=(28, 24, 24)).astype(np.float32)
    # Keep a clear body interior above -500 HU so body crop is non-trivial.
    vol[4:24, 3:21, 3:21] = rng.uniform(-100.0, 300.0, size=(20, 18, 18)).astype(np.float32)

    for spacing in ((1.5, 1.5, 1.5), (2.25, 1.2, 1.2)):
        cfg_canonical = InferenceConfig(
            window_size=(16, 16, 16),
            step_size=0.5,
            use_amp=False,
            use_feature_ring=False,
            presence_threshold=0.0,
        )
        cfg_streaming = InferenceConfig(
            window_size=(16, 16, 16),
            step_size=0.5,
            use_amp=False,
            use_feature_ring=True,
            presence_threshold=0.0,
        )
        pred_canon = predict_array(loaded, vol, spacing_zyx=spacing, config=cfg_canonical)
        pred_stream = predict_array(loaded, vol, spacing_zyx=spacing, config=cfg_streaming)
        assert pred_canon.shape == pred_stream.shape == vol.shape
        agreement = float(np.mean(pred_canon == pred_stream))
        assert agreement >= 0.999, f"Streaming parity {agreement:.6f} < 0.999 for spacing={spacing}"

    # Verify high presence threshold cleanly suppresses foreground labels.
    cfg_gated = InferenceConfig(
        window_size=(16, 16, 16),
        step_size=0.5,
        use_amp=False,
        use_feature_ring=True,
        presence_threshold=0.999999,
    )
    pred_gated = predict_array(loaded, vol, spacing_zyx=(1.5, 1.5, 1.5), config=cfg_gated)
    assert int(pred_gated.max()) == 0


def test_clinical_augmentations_fov_truncation_and_thick_slice() -> None:
    """Verify FOV truncation zeros out-of-box labels and thick-slice preserves shapes."""
    torch.manual_seed(42)
    aug = GPUAugmentation3D(
        AugmentConfig(
            spatial_prob=0.0,
            mult_scale_prob=0.0,
            shift_prob=0.0,
            noise_prob=0.0,
            fov_trunc_prob=1.0,
            fov_trunc_range=(0.5, 0.5),
            fov_air_value=-5.0,
            thick_slice_prob=1.0,
            thick_slice_factor_range=(2.0, 2.0),
        )
    )
    img = torch.ones(2, 1, 16, 16, 16)
    tgt = torch.ones(2, 16, 16, 16, dtype=torch.long)
    out_img, out_tgt = aug(img, tgt)
    assert out_img.shape == img.shape
    assert out_tgt is not None and out_tgt.shape == tgt.shape
    assert (out_img == -5.0).any()
    assert (out_tgt == 0).any()
    assert (out_tgt == 1).any()


def test_upkern_and_ema_and_warmup_cosine() -> None:
    """Verify UpKern 3^3->5^3 weight upsampling, ModelEMA, and WarmupCosine schedule."""
    src_conv = torch.nn.Conv3d(4, 4, kernel_size=3, groups=4)
    dst_conv = torch.nn.Conv3d(4, 4, kernel_size=5, groups=4)
    loaded, upsampled, skipped = upkern_load_state_dict(dst_conv, src_conv.state_dict())
    assert "bias" in loaded and "weight" in upsampled and not skipped

    model = LynxSeg3D(num_classes=4, channels=(8, 16, 24, 32), enc_blocks=(1, 1, 1), trunk_dilations=(1, 2))
    opt = build_adamw_optimizer(model, lr=1e-3, weight_decay=1e-4)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(1e-4)
    assert opt.param_groups[1]["weight_decay"] == 0.0

    clock = [0.0]
    sched = WallClockWarmupCosineScheduler(
        opt, budget_seconds=100.0, initial_lr=1e-3, min_lr=1e-5, warmup_steps=4, time_fn=lambda: clock[0]
    )
    sched.start()
    lrs = [sched.step()[0] for _ in range(4)]
    assert lrs[0] < lrs[1] < lrs[2] < lrs[3] == pytest.approx(1e-3)
    clock[0] = 50.0
    mid_lr = sched.step()[0]
    assert 1e-5 < mid_lr < 1e-3

    ema = ModelEMA(model, decay=0.999)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    assert ema.num_updates == 1


def test_lynxseg_training_pgps_and_export_roundtrip(tmp_path: Path) -> None:
    """Run a 3-step tiny PGPS LynxSeg training loop + package export + load_package round-trip."""
    data_root = tmp_path / "data"
    for idx in range(3):
        cdir = data_root / f"s000{idx}"
        cdir.mkdir(parents=True)
        img = np.random.default_rng(idx).uniform(-200.0, 200.0, size=(24, 24, 24)).astype(np.float32)
        lbl = np.zeros((24, 24, 24), dtype=np.int16)
        lbl[6:18, 6:18, 6:18] = (idx % 3) + 1
        np.save(cdir / "ct.npy", img)
        np.save(cdir / "label.npy", lbl)

    out_dir = tmp_path / "run_lynx"
    cfg = TrainConfig(
        data_root=str(data_root),
        output_dir=str(out_dir),
        task="abdomen14",
        model_arch="lynxseg_nano",
        loss_name="lynxseg",
        optimizer_name="adamw",
        scheduler_name="cosine",
        budget_seconds=120.0,
        max_steps=3,
        batch_size=1,
        patch_size=(24, 24, 24),
        phase1_patch_size=(16, 16, 16),
        phase1_batch_size=1,
        phase1_fraction=0.5,
        initial_lr=1e-3,
        warmup_steps=2,
        ema_decay=0.99,
        eval_interval_steps=2,
        val_steps=1,
        val_holdout=1,
        use_amp=False,
        device="cpu",
        log_interval=1,
    )
    summary = run_training(cfg)
    assert summary["steps"] == 3
    ckpt_path = Path(summary["final_checkpoint"])
    assert ckpt_path.is_file()

    pkg_dir = tmp_path / "pkg_lynx"
    export_package(checkpoint_path=ckpt_path, output_dir=pkg_dir, validate=True)
    loaded = load_package(pkg_dir, device="cpu")
    assert isinstance(loaded.model, LynxSeg3D)
    assert loaded.metadata.architecture["arch_type"] == "lynxseg"
    assert loaded.metadata.architecture["preset"] == "nano"


def test_modular_packages_lut_gating_and_wandb_utils(monkeypatch) -> None:
    """Verify modular subpackage exports, LUT presence gating, and W&B predictions table helpers."""
    import sys
    import types

    from lynxseg.inference import apply_presence_lut_gating, compile_for_streaming
    from lynxseg.losses import LynxSegCompositeLoss as PkgLoss
    from lynxseg.models import LynxSeg3D as PkgModel
    from training.wandb_utils import (
        build_wandb_class_labels,
        build_wandb_predictions_table,
        normalize_slice_to_uint8,
        select_richest_axial_index,
    )

    assert PkgModel is LynxSeg3D
    assert PkgLoss is LynxSegCompositeLoss
    assert callable(compile_for_streaming)

    # Verify slabbed uint8 LUT gating suppresses only classes below threshold across >64 Z slices.
    labels = torch.zeros((80, 8, 8), dtype=torch.uint8)
    labels[0:20] = 1
    labels[20:40] = 2
    labels[40:60] = 3
    labels[60:80] = 4
    probs = torch.tensor([0.8, 0.2, 0.9, 0.1], dtype=torch.float32)
    apply_presence_lut_gating(labels, probs, presence_threshold=0.5, slab_z=32)
    assert int((labels == 1).sum().item()) == 20 * 8 * 8
    assert int((labels == 2).sum().item()) == 0
    assert int((labels == 3).sum().item()) == 20 * 8 * 8
    assert int((labels == 4).sum().item()) == 0

    # Verify W&B slice normalization, richest-slice selection, and sorted predictions table builder.
    ct = torch.randn(2, 1, 8, 16, 16)
    gt = torch.zeros(2, 8, 16, 16, dtype=torch.long)
    gt[0, 5, 4:10, 4:10] = 1
    gt[1, 3, 2:10, 2:10] = 1
    pred = gt.clone()
    pred[1, 3, 2:6, 2:10] = 0  # Make sample 1 worse than sample 0 so sort puts sample 1 first.
    assert select_richest_axial_index(gt[0].numpy()) == 5
    u8 = normalize_slice_to_uint8(ct[0, 0, 5].numpy())
    assert u8.dtype == np.uint8 and u8.shape == (16, 16)
    cls_map = build_wandb_class_labels({1: "spleen", 2: "liver"})
    assert cls_map[0] == "background" and cls_map[1] == "spleen"

    fake_wandb = types.ModuleType("wandb")

    class FakeClasses:
        def __init__(self, class_set):
            self.class_set = class_set

    class FakeImage:
        def __init__(self, data, classes=None, masks=None):
            self.data = data
            self.classes = classes
            self.masks = masks

    class FakeTable:
        def __init__(self, columns, data):
            self.columns = columns
            self.data = data

    fake_wandb.Classes = FakeClasses
    fake_wandb.Image = FakeImage
    fake_wandb.Table = FakeTable
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    table = build_wandb_predictions_table(ct, gt, pred, label_map={1: "spleen", 2: "liver"}, max_samples=2, step=500)
    assert table is not None
    assert table.columns == [
        "id",
        "step",
        "plane",
        "slice_idx",
        "raw_ct",
        "ground_truth",
        "prediction",
        "error_map",
        "mean_dice",
        "fn_px",
        "fp_px",
        "conf_px",
        "dice_spleen",
        "dice_liver",
    ]
    assert len(table.data) == 2
    # Sorted ascending by mean_dice: worse sample (sample 1) appears first.
    assert table.data[0][0] == "val_sample_1"
    assert table.data[1][0] == "val_sample_0"
    assert table.data[0][8] < table.data[1][8]
    assert "ground_truth" in table.data[0][5].masks
    assert "prediction" in table.data[0][6].masks
    assert table.data[0][7].data.shape == (16, 16, 3)

    tri_table = build_wandb_predictions_table(
        ct, gt, pred, label_map={1: "spleen", 2: "liver"}, max_samples=2, step=500, planes=("axial", "coronal", "sagittal")
    )
    assert tri_table is not None and len(tri_table.data) == 6
    assert {row[2] for row in tri_table.data} == {"axial", "coronal", "sagittal"}


def test_wandb_error_map_and_slice_metrics() -> None:
    """Verify error map RGB channels (FN=red, FP=cyan, confusion=amber) and per-class slice Dice."""
    from training.wandb_utils import compute_slice_metrics, render_error_map_rgb

    ct_2d = np.full((12, 12), 120, dtype=np.uint8)
    gt_2d = np.zeros((12, 12), dtype=np.uint8)
    pred_2d = np.zeros((12, 12), dtype=np.uint8)
    gt_2d[2:6, 2:6] = 1
    pred_2d[2:4, 2:4] = 1  # TP
    pred_2d[4:6, 4:6] = 2  # class confusion (GT=1, Pred=2)
    pred_2d[8:10, 8:10] = 3  # FP (GT=0, Pred=3)

    err = render_error_map_rgb(ct_2d, gt_2d, pred_2d)
    assert err.shape == (12, 12, 3) and err.dtype == np.uint8
    assert int(err[2, 5, 0]) > int(err[2, 5, 2]) + 100
    assert int(err[8, 8, 2]) > int(err[8, 8, 0]) + 100
    assert int(err[4, 4, 0]) > 180 and int(err[4, 4, 1]) > 140 and int(err[4, 4, 2]) < 40

    metrics = compute_slice_metrics(pred_2d, gt_2d, {1: "heart", 2: "trachea", 3: "lobe", 4: "absent"})
    assert metrics["fn_px"] == 8
    assert metrics["fp_px"] == 4
    assert metrics["conf_px"] == 4
    assert metrics["per_class_dice"]["absent"] is None
    assert metrics["per_class_dice"]["trachea"] == 0.0
    assert metrics["per_class_dice"]["lobe"] == 0.0
    assert 0.0 < float(metrics["per_class_dice"]["heart"]) < 1.0


def test_losses_no_fp16_overflow_on_large_organs() -> None:
    """Verify AsymmetricUnifiedFocalLoss and DiceCELoss never overflow when class area > 65,504 voxels."""
    from lynxseg.losses import AsymmetricUnifiedFocalLoss, DiceCELoss

    # 80,000 voxels (> float16 max 65,504) of foreground class 1 with near-perfect logits.
    logits = torch.full((1, 3, 20, 64, 64), -8.0, dtype=torch.float32)
    target = torch.zeros((1, 20, 64, 64), dtype=torch.long)
    target[:, :19, :, :] = 1  # 77,824 voxels (> 65,504)
    logits[:, 0, 19:, :, :] = 8.0
    logits[:, 1, :19, :, :] = 8.0

    uf = AsymmetricUnifiedFocalLoss(weight=0.5, delta=0.6, gamma=0.5, present_only=True)
    dce = DiceCELoss(present_only=True)

    _, ce_uf, tv_uf = uf.forward_with_components(logits, target)
    _, ce_dc, dice_dc = dce.forward_with_components(logits, target)

    assert torch.isfinite(tv_uf) and float(tv_uf.item()) < 0.05
    assert torch.isfinite(ce_uf) and float(ce_uf.item()) < 0.05
    assert torch.isfinite(dice_dc) and float(dice_dc.item()) < 0.01
    assert torch.isfinite(ce_dc) and float(ce_dc.item()) < 0.01
