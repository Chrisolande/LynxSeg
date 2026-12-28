"""Comprehensive unit, parity, and integration tests for FennecSeg."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fennecseg.augment import AugmentConfig, GPUAugmentation3D
from fennecseg.cli import main as cli_main
from fennecseg.inference import (
    InferenceConfig,
    argmax_cropped_logits,
    assemble_full_logits_slice,
    compute_body_bbox,
    compute_resampled_shape,
    needs_resampling,
    normalize_hu,
    predict_array,
    resample_logits_slabwise_to_argmax,
    sliding_window_inference,
)
from fennecseg.io_utils import (
    affine_lps_to_ras,
    affine_ras_to_lps,
    remap_labels,
    reorient_from_ras,
    reorient_to_ras,
)
from fennecseg.losses import DiceCELoss, PresentClassSoftDiceLoss
from fennecseg.model import (
    DEFAULT_BLOCKS_PER_STAGE,
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    ResidualEncoderUNet3D,
    count_parameters,
    load_warm_start_weights,
)
from fennecseg.postprocess import (
    compute_min_voxels,
    filter_small_components,
    get_default_min_volume_mm3,
    keep_largest_component,
    postprocess_prediction,
)
from fennecseg.registry import (
    CONFIG_FILENAME,
    MODEL_FILENAME,
    LoadedModel,
    ModelMetadata,
    load_package,
    parse_model_spec,
)
from scripts.benchmark import apply_case_shard, format_sweep_table, summarize_timings
from scripts.eval_metrics import (
    aggregate_dataset_metrics,
    compute_binary_dice,
    compute_binary_nsd,
    evaluate_scan_pair,
    format_metrics_table,
)
from scripts.export_package import export_package
from training.dataset import (
    CaseRecord,
    TotalSegmentatorDataset,
    build_fg_class_ratios,
    load_task_spec,
)
from training.scheduler import (
    WallClockPolyScheduler,
    build_optimizer,
    compute_poly_lr,
)
from training.train import TrainConfig, run_training

TASKS_YAML = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"


def compute_voxel_agreement(pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Return fraction of voxels with identical labels."""
    assert pred_a.shape == pred_b.shape
    return float(np.mean(pred_a == pred_b))


def tost_equivalence_test(
    diffs: np.ndarray,
    margin: float,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Two One-Sided Tests (TOST) for paired differences within [-margin, +margin]."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.size
    mean = float(np.mean(arr))
    if n < 2:
        return {
            "mean": mean,
            "std": 0.0,
            "t_lower": float("inf"),
            "t_upper": float("-inf"),
            "equivalent": float(abs(mean) < margin),
        }
    std = float(np.std(arr, ddof=1))
    se = std / math.sqrt(n)
    if se == 0.0:
        eq = abs(mean) < margin
        return {
            "mean": mean,
            "std": 0.0,
            "t_lower": float("inf") if eq else 0.0,
            "t_upper": float("-inf") if eq else 0.0,
            "equivalent": float(eq),
        }
    t_lower = (mean - (-margin)) / se
    t_upper = (mean - margin) / se
    # Use scipy.stats.t if available, else normal approximation (z_0.95 = 1.64485).
    try:
        from scipy import stats

        t_crit = float(stats.t.ppf(1.0 - alpha, df=n - 1))
    except ImportError:
        t_crit = 1.6448536269514722
    equivalent = (t_lower > t_crit) and (t_upper < -t_crit)
    return {
        "mean": mean,
        "std": std,
        "t_lower": float(t_lower),
        "t_upper": float(t_upper),
        "t_crit": float(t_crit),
        "equivalent": float(equivalent),
    }


# ---------------------------------------------------------------------------
# 1. Model architecture & warm-start tests
# ---------------------------------------------------------------------------


def test_model_parameter_count_and_config() -> None:
    model = ResidualEncoderUNet3D(
        in_channels=1,
        num_classes=15,
        channels=DEFAULT_CHANNELS,
        blocks_per_stage=DEFAULT_BLOCKS_PER_STAGE,
        strides=DEFAULT_STRIDES,
    )
    params = count_parameters(model)
    # Target is ~18.0M parameters (~72 MB FP32).
    assert 17_000_000 <= params <= 19_000_000, f"Unexpected param count: {params}"
    cfg = model.config_dict()
    assert cfg["num_classes"] == 15
    assert cfg["channels"] == list(DEFAULT_CHANNELS)
    assert cfg["blocks_per_stage"] == list(DEFAULT_BLOCKS_PER_STAGE)
    assert cfg["strides"] == list(DEFAULT_STRIDES)
    assert cfg["deep_supervision"] is False


@pytest.mark.parametrize("num_classes", [15, 27, 8])
def test_model_forward_shapes(num_classes: int) -> None:
    model = ResidualEncoderUNet3D(in_channels=1, num_classes=num_classes)
    model.eval()
    x = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, num_classes, 32, 32, 32)
    assert torch.isfinite(y).all()


def test_warm_start_skips_seg_head(tmp_path: Path) -> None:
    src_model = ResidualEncoderUNet3D(in_channels=1, num_classes=15)
    dst_model = ResidualEncoderUNet3D(in_channels=1, num_classes=27)

    ckpt_path = tmp_path / "abdomen14.pt"
    torch.save({"model_state_dict": src_model.state_dict()}, ckpt_path)

    dst_head_before = dst_model.seg_head.weight.detach().clone()
    loaded, skipped = load_warm_start_weights(dst_model, ckpt_path)

    assert len(loaded) > 0
    assert any(k.startswith("seg_head.") for k in skipped)
    assert not any(k.startswith("seg_head.") for k in loaded)
    assert torch.equal(dst_model.seg_head.weight, dst_head_before)
    assert torch.equal(dst_model.stem[0].weight, src_model.stem[0].weight)


def test_warm_start_same_task_keeps_seg_head(tmp_path: Path) -> None:
    src_model = ResidualEncoderUNet3D(in_channels=1, num_classes=15)
    dst_model = ResidualEncoderUNet3D(in_channels=1, num_classes=15)

    ckpt_path = tmp_path / "abdomen14_run1.pt"
    torch.save({"model_state_dict": src_model.state_dict(), "task": "abdomen14"}, ckpt_path)

    loaded, skipped = load_warm_start_weights(dst_model, ckpt_path, target_task="abdomen14")
    assert any(k.startswith("seg_head.") for k in loaded)
    assert len(skipped) == 0
    assert torch.equal(dst_model.seg_head.weight, src_model.seg_head.weight)


def test_dice_ce_ignore_index_minus_100() -> None:
    criterion = DiceCELoss(ce_weight=1.0, dice_weight=1.0, present_only=True, ignore_index=-100)
    logits = torch.randn(2, 4, 8, 8, 8, requires_grad=True)
    target = torch.randint(0, 4, (2, 8, 8, 8))
    target[0, 0:2, :, :] = -100
    total, ce, dice = criterion.forward_with_components(logits, target)
    assert torch.isfinite(total) and torch.isfinite(ce) and torch.isfinite(dice)
    total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


# ---------------------------------------------------------------------------
# 2. Loss function tests
# ---------------------------------------------------------------------------


def test_present_class_dice_all_background_no_nan() -> None:
    loss_fn = PresentClassSoftDiceLoss(present_only=True)
    logits = torch.randn(2, 4, 8, 8, 8, requires_grad=True)
    target = torch.zeros(2, 8, 8, 8, dtype=torch.long)
    loss = loss_fn(logits, target)
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_present_class_dice_excludes_absent_classes() -> None:
    logits = torch.zeros(1, 4, 4, 4, 4)
    logits[:, 1] = 10.0  # Strongly predict class 1
    target = torch.ones(1, 4, 4, 4, dtype=torch.long)  # Only class 1 present

    present_loss = PresentClassSoftDiceLoss(present_only=True)(logits, target)
    all_loss = PresentClassSoftDiceLoss(present_only=False)(logits, target)

    assert float(present_loss.item()) < 0.01
    assert float(all_loss.item()) > float(present_loss.item())


def test_dice_ce_loss_components_and_target_squeeze() -> None:
    criterion = DiceCELoss(ce_weight=1.0, dice_weight=1.0, present_only=True)
    logits = torch.randn(2, 3, 6, 6, 6, requires_grad=True)
    target = torch.randint(0, 3, (2, 1, 6, 6, 6))
    total, ce, dice = criterion.forward_with_components(logits, target)
    assert torch.isclose(total, ce + dice, atol=1e-6)
    total.backward()
    assert logits.grad is not None


# ---------------------------------------------------------------------------
# 3. Inference utilities & slab-wise resampling parity
# ---------------------------------------------------------------------------


def test_needs_resampling_and_shape() -> None:
    assert needs_resampling((1.5, 1.5, 1.5), 1.5, tol=0.01) is False
    assert needs_resampling((1.51, 1.5, 1.5), 1.5, tol=0.01) is False
    assert needs_resampling((1.52, 1.5, 1.5), 1.5, tol=0.01) is True
    shape = compute_resampled_shape((100, 200, 200), (3.0, 1.5, 0.75), 1.5)
    assert shape == (200, 200, 100)


def test_body_bbox_and_empty_fallback() -> None:
    hu = torch.full((20, 30, 40), -1000.0, dtype=torch.float32)
    hu[5:10, 8:15, 12:20] = 50.0
    (z0, z1), (y0, y1), (x0, x1) = compute_body_bbox(hu, threshold=-500.0, margin=2)
    assert (z0, z1) == (3, 12)
    assert (y0, y1) == (6, 17)
    assert (x0, x1) == (10, 22)

    empty = torch.full((10, 12, 14), -1000.0, dtype=torch.float32)
    assert compute_body_bbox(empty, threshold=-500.0, margin=4) == ((0, 10), (0, 12), (0, 14))


def test_normalize_and_sliding_window_small_volume() -> None:
    hu = torch.tensor([-2000.0, 0.0, 2000.0], dtype=torch.float32)
    norm = normalize_hu(hu, (-1000.0, 1000.0), mean=0.0, std=500.0)
    assert torch.allclose(norm, torch.tensor([-2.0, 0.0, 2.0]))

    # Verify MONAI sliding_window_inference pads & crops back cleanly when volume < window_size.
    model = ResidualEncoderUNet3D(in_channels=1, num_classes=3, channels=(8, 16), blocks_per_stage=(1, 1), strides=(1, 2)).eval()
    vol = torch.randn(10, 14, 18)
    logits = sliding_window_inference(model, vol, num_classes=3, window_size=(16, 16, 16), step_size=0.8, use_amp=False)
    assert logits.shape == (3, 10, 14, 18)
    assert torch.isfinite(logits).all()


def test_slabwise_resampling_matches_full_volume() -> None:
    torch.manual_seed(0)
    num_classes = 4
    full_shape = (18, 22, 24)
    output_shape = (13, 19, 17)
    bbox = ((2, 16), (3, 19), (4, 20))
    crop_shape = (bbox[0][1] - bbox[0][0], bbox[1][1] - bbox[1][0], bbox[2][1] - bbox[2][0])
    crop_logits = torch.randn(num_classes, *crop_shape, dtype=torch.float32)

    full_logits = assemble_full_logits_slice(crop_logits, bbox, full_shape, 0, full_shape[0], torch.float32)
    expected = (
        F.interpolate(
            full_logits.unsqueeze(0),
            size=output_shape,
            mode="trilinear",
            align_corners=False,
        )
        .squeeze(0)
        .argmax(dim=0)
        .to(torch.uint8)
        .numpy()
    )

    slab_pred = resample_logits_slabwise_to_argmax(
        crop_logits=crop_logits,
        bbox=bbox,
        full_resampled_shape=full_shape,
        output_shape=output_shape,
        slab_thickness=4,
        use_amp=False,
    ).numpy()

    agreement = compute_voxel_agreement(slab_pred, expected)
    assert agreement >= 0.9999, f"Slab vs full resample agreement too low: {agreement}"


def test_argmax_cropped_and_sliding_window() -> None:
    crop_logits = torch.zeros(3, 4, 4, 4)
    crop_logits[2] = 5.0
    bbox = ((1, 5), (2, 6), (0, 4))
    full_mask = argmax_cropped_logits(crop_logits, bbox, (8, 8, 8))
    assert full_mask.dtype == torch.uint8
    assert int((full_mask == 2).sum().item()) == 64
    assert int((full_mask == 0).sum().item()) == 512 - 64

    model = ResidualEncoderUNet3D(in_channels=1, num_classes=3)
    model.eval()
    vol = torch.randn(32, 32, 32)
    logits = sliding_window_inference(
        model=model,
        volume_zyx=vol,
        num_classes=3,
        window_size=(32, 32, 32),
        step_size=0.8,
        use_amp=False,
    )
    assert logits.shape == (3, 32, 32, 32)
    assert torch.isfinite(logits).all()


# ---------------------------------------------------------------------------
# 4. Post-processing tests
# ---------------------------------------------------------------------------


def test_postprocess_defaults_and_volume_filter() -> None:
    assert get_default_min_volume_mm3("abdomen14") == 337.5
    assert get_default_min_volume_mm3("spine26") == 0.0
    assert get_default_min_volume_mm3("thorax7") == 0.0
    assert compute_min_voxels(337.5, (1.5, 1.5, 1.5)) == pytest.approx(100.0)

    label = np.zeros((20, 20, 20), dtype=np.uint8)
    # Two valid components of 125 voxels each (5x5x5) and one tiny 2x2x2=8 voxel speck.
    label[0:5, 0:5, 0:5] = 1
    label[10:15, 10:15, 10:15] = 1
    label[17:19, 17:19, 17:19] = 1

    filtered = filter_small_components(label, spacing=(1.5, 1.5, 1.5), min_volume_mm3=337.5)
    assert int(np.sum(filtered == 1)) == 250
    assert int(np.sum(filtered[17:19, 17:19, 17:19])) == 0

    largest_only = keep_largest_component(label)
    assert int(np.sum(largest_only == 1)) == 125

    disabled = postprocess_prediction(label, spacing=(1.5, 1.5, 1.5), min_volume_mm3=337.5, enabled=False)
    assert np.array_equal(disabled, label)


def test_postprocess_26_connectivity_diagonal() -> None:
    label = np.zeros((6, 6, 6), dtype=np.uint8)
    label[1, 1, 1] = 1
    label[2, 2, 2] = 1  # 26-connected diagonally to (1,1,1)
    # Volume = 2 voxels at 1x1x1 mm^3; threshold 1.5 keeps both if 26-connected, drops both if 6-connected.
    filtered = filter_small_components(label, spacing=(1.0, 1.0, 1.0), min_volume_mm3=1.5)
    assert int(np.sum(filtered == 1)) == 2


# ---------------------------------------------------------------------------
# 5. Augmentation & scheduler tests
# ---------------------------------------------------------------------------


def test_augmentations_no_flipping_and_shapes() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        GPUAugmentation3D(AugmentConfig(scale_range=(-0.5, 1.2)))

    images = torch.randn(2, 1, 16, 16, 16)
    targets = torch.randint(0, 3, (2, 16, 16, 16))
    aug = GPUAugmentation3D(AugmentConfig(spatial_prob=1.0, mult_scale_prob=1.0, shift_prob=1.0, noise_prob=1.0))
    aug_img, aug_tgt = aug(images, targets)
    assert aug_img.shape == images.shape
    assert aug_tgt is not None and aug_tgt.shape == targets.shape
    assert aug_tgt.dtype == targets.dtype

    img_only, tgt_none = aug(images, None)
    assert img_only.shape == images.shape and tgt_none is None


def test_wall_clock_poly_scheduler_and_resume() -> None:
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    model = torch.nn.Linear(4, 2)
    opt = build_optimizer(model, lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5)
    sched = WallClockPolyScheduler(opt, budget_seconds=100.0, initial_lr=0.01, power=0.9, time_fn=fake_clock)
    sched.start()
    assert compute_poly_lr(0.0, 0.01, 0.9) == pytest.approx(0.01)
    assert compute_poly_lr(1.0, 0.01, 0.9) == pytest.approx(0.0)

    now[0] = 150.0
    lrs = sched.step()
    assert lrs[0] == pytest.approx(0.01 * (0.5 ** 0.9), rel=1e-5)
    assert sched.should_stop() is False

    saved = sched.state_dict()
    resumed = WallClockPolyScheduler(opt, budget_seconds=100.0, initial_lr=0.01, power=0.9, time_fn=fake_clock)
    resumed.load_state_dict(saved)
    resumed.start()
    now[0] = 200.0
    assert resumed.should_stop() is True
    assert resumed.step()[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 6. Evaluation metrics tests
# ---------------------------------------------------------------------------


def test_eval_metrics_dice_and_nsd() -> None:
    empty = np.zeros((10, 10, 10), dtype=np.uint8)
    assert compute_binary_dice(empty, empty) is None
    assert compute_binary_nsd(empty, empty, (1.5, 1.5, 1.5), 2.0) is None

    gt = np.zeros((12, 12, 12), dtype=np.uint8)
    gt[3:8, 3:8, 3:8] = 1
    assert compute_binary_dice(gt, empty) == 0.0
    assert compute_binary_dice(gt, gt) == pytest.approx(1.0)
    assert compute_binary_nsd(gt, gt, (1.5, 1.5, 1.5), 2.0) == pytest.approx(1.0)

    shifted = np.zeros_like(gt)
    shifted[4:9, 3:8, 3:8] = 1  # Shifted by 1 voxel = 1.5 mm
    assert compute_binary_nsd(shifted, gt, (1.5, 1.5, 1.5), 2.0) == pytest.approx(1.0)
    assert compute_binary_nsd(shifted, gt, (1.5, 1.5, 1.5), 0.5) < 1.0

    label_map = {0: "background", 1: "spleen", 2: "liver"}
    per_scan = evaluate_scan_pair(shifted, gt, (1.5, 1.5, 1.5), label_map, tolerances_mm=(2.0, 3.0))
    assert 1 in per_scan and 2 not in per_scan
    agg = aggregate_dataset_metrics(
        [{"case_id": "c1", "metrics": per_scan}],
        label_map=label_map,
        tolerances_mm=(2.0, 3.0),
        exclude_names=["liver"],
    )
    assert agg["overall"]["num_structures"] == 1
    assert agg["overall"]["dice"] is not None


# ---------------------------------------------------------------------------
# 7. I/O, Registry, Export, Dataset & CLI tests
# ---------------------------------------------------------------------------


def test_io_reorientation_and_label_remap() -> None:
    affine_lps = np.diag([1.0, 2.0, 3.0, 1.0])
    affine_ras = affine_lps_to_ras(affine_lps)
    assert np.allclose(affine_ras_to_lps(affine_ras), affine_lps)

    data_xyz = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    non_ras = np.array(
        [
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.5, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    vol = reorient_to_ras(data_xyz, non_ras)
    restored_zyx = reorient_from_ras(vol.array, vol.geometry)
    expected_zyx = np.transpose(data_xyz, (2, 1, 0))
    assert np.array_equal(restored_zyx, expected_zyx)

    labels = np.array([[[0, 1, 2]]], dtype=np.uint8)
    remapped = remap_labels(labels, {1: 5, 2: 300})
    assert remapped.dtype == np.uint16
    assert remapped.tolist() == [[[0, 5, 300]]]


def test_registry_parse_and_export_round_trip(tmp_path: Path) -> None:
    assert parse_model_spec("abdomen14") == ("abdomen14", None)
    assert parse_model_spec("abdomen14@0.3.0") == ("abdomen14", "0.3.0")

    pytest.importorskip("safetensors")
    model = ResidualEncoderUNet3D(in_channels=1, num_classes=8, channels=(8, 16), blocks_per_stage=(1, 1), strides=(1, 2))
    ckpt_path = tmp_path / "thorax7.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.config_dict(),
            "task": "thorax7",
            "version": "0.1.0",
            "intensity_stats": {"clip_bounds": [-1000.0, 1000.0], "mean": 0.0, "std": 1.0},
        },
        ckpt_path,
    )

    pkg_dir = tmp_path / "pkg_thorax7"
    export_package(
        checkpoint_path=ckpt_path,
        output_dir=pkg_dir,
        task="thorax7",
        version="0.1.0",
        config_path=TASKS_YAML,
        dtype="float32",
        validate=True,
    )
    assert (pkg_dir / MODEL_FILENAME).is_file()
    assert (pkg_dir / CONFIG_FILENAME).is_file()

    loaded = load_package(pkg_dir, device="cpu")
    assert isinstance(loaded, LoadedModel)
    assert loaded.metadata.task == "thorax7"
    assert loaded.metadata.num_classes == 8

    # Run end-to-end array prediction on tiny synthetic volume.
    synth = np.random.RandomState(0).normal(-200.0, 100.0, size=(16, 16, 16)).astype(np.float32)
    pred = predict_array(
        loaded,
        synth,
        spacing_zyx=(1.5, 1.5, 1.5),
        config=InferenceConfig(window_size=(16, 16, 16), step_size=0.8, use_amp=False),
    )
    assert pred.dtype == np.uint8
    assert pred.shape == (16, 16, 16)


def test_dataset_task_spec_and_patch_sampler(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    spec = load_task_spec(TASKS_YAML, "abdomen14")
    assert spec.num_classes == 15
    assert spec.min_volume_mm3 == 337.5
    assert len(spec.weak_organs) == 7

    ratios = build_fg_class_ratios(spec.num_classes, class_weights=spec.sampling_weights)
    assert len(ratios) == spec.num_classes
    assert ratios[0] == 0.0 and all(r > 0.0 for r in ratios[1:])

    case_dir = tmp_path / "case_001"
    case_dir.mkdir()
    img = np.zeros((24, 24, 24), dtype=np.float32)
    lbl = np.zeros((24, 24, 24), dtype=np.int16)
    lbl[8:16, 8:16, 8:16] = 3
    np.save(case_dir / "ct.npy", img)
    np.save(case_dir / "label.npy", lbl)
    record = CaseRecord(case_id="case_001", image_path=case_dir / "ct.npy", label_path=case_dir / "label.npy")

    # Verify omitting intensity stats raises instead of silently falling back to placeholders.
    with pytest.raises(ValueError, match="Intensity statistics"):
        TotalSegmentatorDataset([record], spec, patch_size=(16, 16, 16), fg_prob=1.0)

    ds = TotalSegmentatorDataset(
        [record], spec, patch_size=(16, 16, 16), fg_prob=1.0,
        clip_bounds=(-1000.0, 500.0), mean=40.0, std=80.0, cache_in_memory=True,
    )
    img_p, lbl_p = ds[0]
    assert img_p.shape == (1, 16, 16, 16)
    assert lbl_p.shape == (16, 16, 16)
    assert int((lbl_p == 3).sum().item()) > 0

    # Verify 50/50 split works cleanly with fg_prob=0.5 even when only 1 of 14 classes is present.
    ds_half = TotalSegmentatorDataset(
        [record], spec, patch_size=(16, 16, 16), fg_prob=0.5,
        clip_bounds=(-1000.0, 500.0), mean=40.0, std=80.0, cache_in_memory=True,
    )
    img_h, lbl_h = ds_half[0]
    assert img_h.shape == (1, 16, 16, 16) and lbl_h.shape == (16, 16, 16)

    # Verify short-axis padding fills normalized air (clip_low - mean)/std, NOT 0.0 (soft tissue).
    short_dir = tmp_path / "case_short"
    short_dir.mkdir()
    np.save(short_dir / "ct.npy", np.full((8, 20, 20), 50.0, dtype=np.float32))
    short_lbl = np.zeros((8, 20, 20), dtype=np.uint8)
    short_lbl[2:6, 5:15, 5:15] = 1
    np.save(short_dir / "label.npy", short_lbl)
    np.savez(short_dir / "fg_coords.npz", c1=np.array([[4, 10, 10]], dtype=np.int16))
    short_rec = CaseRecord(
        case_id="case_short",
        image_path=short_dir / "ct.npy",
        label_path=short_dir / "label.npy",
        coords_path=short_dir / "fg_coords.npz",
    )
    ds_short = TotalSegmentatorDataset(
        [short_rec],
        spec,
        patch_size=(16, 16, 16),
        fg_prob=1.0,
        clip_bounds=(-1000.0, 500.0),
        mean=50.0,
        std=100.0,
    )
    img_s, _ = ds_short[0]
    expected_air = (-1000.0 - 50.0) / 100.0
    assert float(img_s[0, 0, 0, 0].item()) == pytest.approx(expected_air, abs=1e-5)
    assert float(img_s[0, 8, 8, 8].item()) == pytest.approx(0.0, abs=1e-5)

    # Verify patches_per_case > 1 interleaves distinct cases rather than repeating case 0.
    ds_multi = TotalSegmentatorDataset(
        [record, short_rec], spec, patch_size=(16, 16, 16), patches_per_case=4,
        clip_bounds=(-1000.0, 500.0), mean=40.0, std=80.0,
    )
    assert len(ds_multi) == 8
    assert ds_multi.cases[0 % len(ds_multi.cases)].case_id == "case_001"
    assert ds_multi.cases[1 % len(ds_multi.cases)].case_id == "case_short"


def test_cli_list_models_and_tables(capsys: pytest.CaptureFixture[str]) -> None:
    from fennecseg.registry import DEFAULT_HF_REPO_ID

    assert DEFAULT_HF_REPO_ID == "amine0110/fennecseg"
    assert cli_main(["list-models", "--json"]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "abdomen14" in data
    assert "spine26" in data
    assert "thorax7" in data

    summary = summarize_timings([{"read_s": 0.1, "infer_s": 0.5, "postprocess_s": 0.05, "write_s": 0.1, "total_s": 0.75}])
    assert summary["mean_total_s"] == pytest.approx(0.75)
    tbl = format_sweep_table(
        {
            "task": "abdomen14",
            "version": "0.3.0",
            "num_scans": 1,
            "reference_spacing": 1.5,
            "results": [{"min_voxels": 100, "min_volume_mm3": 337.5, "mean_filter_s": 0.02, "overall": {"dice": 0.884, "nsd_2mm": 0.900, "nsd_3mm": 0.936}}],
            "best": {"min_voxels": 100, "min_volume_mm3": 337.5, "overall": {"dice": 0.884}},
        }
    )
    assert "337.5" in tbl and "0.8840" in tbl

    mtbl = format_metrics_table({"task": "abdomen14", "split": "test", "num_scans": 1, "included_structure_count": 1, "per_structure": {"spleen": {"scans": 1, "dice": 0.96, "nsd_2mm": 0.95, "nsd_3mm": 0.98, "included_in_mean": True}}, "overall": {"dice": 0.96, "nsd_2mm": 0.95, "nsd_3mm": 0.98}})
    assert "spleen" in mtbl and "MEAN" in mtbl


def test_accelerate_training_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import training.train as train_mod

    monkeypatch.setattr(
        train_mod,
        "ResidualEncoderUNet3D",
        lambda num_classes: ResidualEncoderUNet3D(
            in_channels=1, num_classes=num_classes, channels=(8, 16), blocks_per_stage=(1, 1), strides=(1, 2)
        ),
    )
    data_root = tmp_path / "data"
    for cid in ("s001", "s002"):
        cdir = data_root / cid
        cdir.mkdir(parents=True)
        np.save(cdir / "ct.npy", np.random.RandomState(0).normal(0, 100, (16, 16, 16)).astype(np.float32))
        lbl = np.zeros((16, 16, 16), dtype=np.int16)
        lbl[4:12, 4:12, 4:12] = 1
        np.save(cdir / "label.npy", lbl)

    out_dir = tmp_path / "run"
    summary = run_training(
        TrainConfig(
            data_root=str(data_root),
            output_dir=str(out_dir),
            task="thorax7",
            config_path=str(TASKS_YAML),
            budget_seconds=60.0,
            max_steps=1,
            batch_size=1,
            patch_size=(16, 16, 16),
            val_holdout=0,
            use_amp=False,
            use_augment=False,
            log_interval=1,
            device="cpu",
        )
    )
    assert summary["steps"] == 1
    assert (out_dir / "final.pt").is_file()
    assert (out_dir / "latest.pt").is_file()
    assert (out_dir / "train_summary.json").is_file()

    # Verify shard splitting for T4x2 multi-GPU benchmarking.
    dummy_cases = [CaseRecord(case_id=f"c{i}", image_path=Path(f"c{i}.npy")) for i in range(5)]
    s0, s1 = apply_case_shard(dummy_cases, "0/2"), apply_case_shard(dummy_cases, "1/2")
    assert [c.case_id for c in s0] == ["c0", "c2", "c4"]
    assert [c.case_id for c in s1] == ["c1", "c3"]


def test_kaggle_runner_keepalive_and_pull_selective(tmp_path: Path) -> None:
    import zipfile

    import scripts.kaggle_runner as kr
    from scripts.pull_totalseg_v3 import extract_zip_selective, resolve_required_structures

    assert kr.DEFAULT_KEEPALIVE_INTERVAL_SEC == 900

    structs = resolve_required_structures(TASKS_YAML, "abdomen14")
    assert structs is not None and len(structs) == 14 and "spleen" in structs
    assert resolve_required_structures(TASKS_YAML, "all") is None

    # Verify selective extraction extracts meta.csv, ct.nii.gz, and required masks only.
    zpath = tmp_path / "mini.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("Totalseg/meta.csv", "image_id;split\ns0001;train\n")
        zf.writestr("Totalseg/s0001/ct.nii.gz", b"ctbytes")
        zf.writestr("Totalseg/s0001/segmentations/spleen.nii.gz", b"spleenbytes")
        zf.writestr("Totalseg/s0001/segmentations/heart.nii.gz", b"heartbytes")
    out = extract_zip_selective(zpath, tmp_path / "raw", required_structures=structs)
    assert (out / "meta.csv").is_file()
    assert (out / "s0001" / "ct.nii.gz").is_file()
    assert (out / "s0001" / "segmentations" / "spleen.nii.gz").is_file()
    assert not (out / "s0001" / "segmentations" / "heart.nii.gz").exists()

    # Verify streaming zip -> .npy packing (zero raw/ extraction).
    import nibabel as nib

    from scripts.pull_totalseg_v3 import pack_zip_streaming

    nifti_zip = tmp_path / "nifti_stream.zip"
    ct_arr = np.full((12, 12, 12), -100, dtype=np.int16)
    ct_arr[4:8, 4:8, 4:8] = 80
    mask_arr = np.zeros((12, 12, 12), dtype=np.uint8)
    mask_arr[4:8, 4:8, 4:8] = 1
    with zipfile.ZipFile(nifti_zip, "w") as zf:
        zf.writestr("Totalseg/meta.csv", "image_id;split\ns0001;train\n")
        zf.writestr("Totalseg/s0001/ct.nii.gz", nib.Nifti1Image(ct_arr, np.eye(4)).to_bytes())
        zf.writestr("Totalseg/s0001/segmentations/spleen.nii.gz", nib.Nifti1Image(mask_arr, np.eye(4)).to_bytes())

    packed_stream = tmp_path / "packed_stream"
    stats_file = pack_zip_streaming(nifti_zip, packed_stream, "abdomen14", TASKS_YAML, workers=1, val_holdout=0)
    assert stats_file.is_file()
    assert (packed_stream / "s0001" / "ct.npy").is_file()
    assert (packed_stream / "s0001" / "label.npy").is_file()
    assert (packed_stream / "s0001" / "fg_coords.npz").is_file()

    # Verify UTF-8 BOM in TotalSegmentator v3 meta.csv is stripped properly.
    meta_bom = tmp_path / "meta_bom.csv"
    meta_bom.write_text("\ufeffimage_id;age;split\ns0001;50;train\ns0002;60;test\n", encoding="utf-8")
    from training.dataset import read_totalseg_meta

    assert read_totalseg_meta(meta_bom) == {"s0001": "train", "s0002": "test"}


def test_tost_equivalence_helper() -> None:
    rng = np.random.default_rng(42)
    diffs = rng.normal(0.0, 0.002, size=50)
    res = tost_equivalence_test(diffs, margin=0.01)
    assert res["equivalent"] == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cpu_vs_gpu_parity_15mm() -> None:
    model_cpu = ResidualEncoderUNet3D(in_channels=1, num_classes=4, channels=(8, 16), blocks_per_stage=(1, 1), strides=(1, 2))
    model_gpu = ResidualEncoderUNet3D(in_channels=1, num_classes=4, channels=(8, 16), blocks_per_stage=(1, 1), strides=(1, 2))
    model_gpu.load_state_dict(model_cpu.state_dict())
    model_cpu.eval()
    model_gpu.to("cuda").eval()

    meta = ModelMetadata(
        task="synthetic",
        version="0.1.0",
        architecture=model_cpu.config_dict(),
        label_map={0: "background", 1: "a", 2: "b", 3: "c"},
    )
    loaded_cpu = LoadedModel(model=model_cpu, metadata=meta, package_dir=Path("."), device=torch.device("cpu"))
    loaded_gpu = LoadedModel(model=model_gpu, metadata=meta, package_dir=Path("."), device=torch.device("cuda"))

    synth = np.random.RandomState(7).normal(-100.0, 200.0, size=(32, 32, 32)).astype(np.float32)
    cfg = InferenceConfig(window_size=(16, 16, 16), step_size=0.8, use_amp=False)
    pred_cpu = predict_array(loaded_cpu, synth, (1.5, 1.5, 1.5), config=cfg)
    pred_gpu = predict_array(loaded_gpu, synth, (1.5, 1.5, 1.5), config=cfg)
    assert compute_voxel_agreement(pred_cpu, pred_gpu) >= 0.99999
