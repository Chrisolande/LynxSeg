"""Comprehensive unit, parity, and integration tests for FennecSeg."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fennecseg.augment import (
    AugmentConfig,
    GPUAugmentation3D,
    apply_intensity_augmentations,
    apply_random_affine_3d,
    build_rotation_matrix_3d,
    sample_affine_theta,
)
from fennecseg.cli import build_parser
from fennecseg.cli import main as cli_main
from fennecseg.inference import (
    InferenceConfig,
    argmax_cropped_logits,
    assemble_full_logits_slice,
    build_gaussian_weight_map,
    compute_body_bbox,
    compute_resampled_shape,
    compute_tile_starts,
    needs_resampling,
    normalize_hu,
    pad_to_min_size,
    predict_array,
    resample_logits_slabwise_to_argmax,
    sliding_window_inference,
    unpad_volume,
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
from scripts.eval_metrics import (
    aggregate_dataset_metrics,
    compute_binary_dice,
    compute_binary_nsd,
    evaluate_scan_pair,
)
from scripts.export_package import export_package
from training.dataset import (
    compute_class_locations,
    extract_padded_patch,
    load_task_spec,
    sample_patch_start,
)
from training.scheduler import (
    WallClockPolyScheduler,
    build_optimizer,
    compute_poly_lr,
)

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


def test_normalize_pad_unpad_and_tiles() -> None:
    hu = torch.tensor([-2000.0, 0.0, 2000.0], dtype=torch.float32)
    norm = normalize_hu(hu, (-1000.0, 1000.0), mean=0.0, std=500.0)
    assert torch.allclose(norm, torch.tensor([-2.0, 0.0, 2.0]))

    vol = torch.randn(10, 14, 18)
    padded, pads = pad_to_min_size(vol, (16, 16, 16), pad_value=-1.0)
    assert padded.shape == (16, 16, 18)
    unpadded = unpad_volume(padded.unsqueeze(0), pads).squeeze(0)
    assert torch.equal(unpadded, vol)

    starts = compute_tile_starts(300, 160, 0.8)
    assert starts[0] == 0
    assert starts[-1] == 300 - 160
    assert starts == [0, 128, 140]


def test_gaussian_weight_map_bounds() -> None:
    w = build_gaussian_weight_map((16, 16, 16), device=torch.device("cpu"), dtype=torch.float32)
    assert w.shape == (16, 16, 16)
    assert float(w.min()) >= 1e-4 - 1e-7
    assert float(w.max()) == pytest.approx(1.0, abs=1e-5)
    # Center must dominate corners.
    assert float(w[8, 8, 8]) > float(w[0, 0, 0])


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
    assert agreement >= 0.999, f"Slab vs full resample agreement too low: {agreement}"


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
    rot = build_rotation_matrix_3d(0.2, -0.1, 0.3, device=torch.device("cpu"))
    assert torch.allclose(rot @ rot.T, torch.eye(3), atol=1e-5)
    assert float(torch.det(rot).item()) == pytest.approx(1.0, abs=1e-5)

    theta = sample_affine_theta(8, (-15.0, 15.0), (0.8, 1.2), device=torch.device("cpu"))
    assert theta.shape == (8, 3, 4)
    for i in range(8):
        assert float(torch.det(theta[i, :, :3]).item()) > 0.0

    images = torch.randn(2, 1, 16, 16, 16)
    targets = torch.randint(0, 3, (2, 16, 16, 16))
    aug = GPUAugmentation3D(AugmentConfig(spatial_prob=1.0, mult_scale_prob=1.0, shift_prob=1.0, noise_prob=1.0))
    aug_img, aug_tgt = aug(images, targets)
    assert aug_img.shape == images.shape
    assert aug_tgt is not None and aug_tgt.shape == targets.shape
    assert aug_tgt.dtype == targets.dtype

    img_only, tgt_none = apply_random_affine_3d(images, None, prob=1.0)
    assert img_only.shape == images.shape and tgt_none is None
    noisy = apply_intensity_augmentations(images, mult_scale_prob=1.0, shift_prob=1.0, noise_prob=1.0)
    assert noisy.shape == images.shape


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


def test_dataset_task_spec_and_patch_sampler() -> None:
    pytest.importorskip("yaml")
    spec = load_task_spec(TASKS_YAML, "abdomen14")
    assert spec.num_classes == 15
    assert spec.min_volume_mm3 == 337.5
    assert len(spec.weak_organs) == 7

    label = np.zeros((32, 32, 32), dtype=np.int16)
    label[12:18, 12:18, 12:18] = 3
    image = np.zeros((32, 32, 32), dtype=np.float32)
    locs = compute_class_locations(label, num_classes=15)
    assert 3 in locs and len(locs[3]) > 0

    start = sample_patch_start(label.shape, (16, 16, 16), locs, fg_prob=1.0)
    img_p, lbl_p = extract_padded_patch(image, label, start, (16, 16, 16))
    assert img_p.shape == (16, 16, 16)
    assert lbl_p.shape == (16, 16, 16)


def test_cli_parser_and_list_models(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(["list-models", "--json"])
    assert args.command == "list-models"
    assert cli_main(["list-models", "--json"]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "abdomen14" in data
    assert "spine26" in data
    assert "thorax7" in data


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
