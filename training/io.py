"""Volume/label I/O, foreground coordinate extraction, and CT intensity statistics."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lynxseg.io_utils import (
    is_nifti_path,
    read_nifti_array_xyz,
    read_volume,
    reorient_to_ras,
)
from training.tasks import (
    DEFAULT_MAX_COORDS_PER_CLASS,
    DEFAULT_SPLIT_SEED,
    CaseRecord,
    TaskSpec,
    find_case_file,
)


def load_array_zyx(path: Path, dtype: np.dtype | None = None) -> np.ndarray:
    """Load a 3D volume as canonical RAS (Z, Y, X) from .npy/.npz or medical image formats."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
        return arr if dtype is None else np.asarray(arr, dtype=dtype)
    if suffix == ".npz":
        with np.load(path) as data:
            arr = data[data.files[0]]
            return arr if dtype is None else np.asarray(arr, dtype=dtype)
    arr = read_volume(path, dtype=dtype).array
    return arr if dtype is None else np.asarray(arr, dtype=dtype)


def load_nifti_mask_xyz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode a NIfTI mask in native (X, Y, Z) without float32 upcasting or RAS reorientation."""
    raw, affine, _ = read_nifti_array_xyz(path)
    return raw, affine


def load_seg_dir_label(
    seg_dir: Path,
    task_spec: TaskSpec,
    image_shape_zyx: tuple[int, int, int],
    out_dtype: np.dtype,
) -> np.ndarray:
    """Combine per-structure binary masks in ``segmentations/`` into a single RAS label array."""
    combined_ras: np.ndarray | None = None
    combined_xyz: np.ndarray | None = None
    ref_affine: np.ndarray | None = None

    for class_id, class_name in sorted(task_spec.label_map.items()):
        if class_id == 0:
            continue
        mask_path = find_case_file(seg_dir, (f"{class_name}.nii.gz", f"{class_name}.nii", f"{class_name}.npy"))
        if mask_path is None:
            continue
        if combined_ras is None and is_nifti_path(mask_path):
            seg_xyz, seg_affine = load_nifti_mask_xyz(mask_path)
            if not seg_xyz.any():
                continue
            if combined_xyz is None:
                combined_xyz = np.zeros(seg_xyz.shape, dtype=out_dtype)
                ref_affine = seg_affine
                combined_xyz[seg_xyz > 0] = class_id
                continue
            if seg_xyz.shape == combined_xyz.shape and ref_affine is not None and np.allclose(seg_affine, ref_affine, atol=1e-4):
                combined_xyz[seg_xyz > 0] = class_id
                continue
            combined_ras = reorient_to_ras(combined_xyz, ref_affine, source_format="nifti", dtype=out_dtype).array
            if combined_ras.shape != image_shape_zyx:
                raise ValueError(f"Mask shape {combined_ras.shape} != image shape {image_shape_zyx}")
            combined_xyz = None
            seg_ras = reorient_to_ras(seg_xyz, seg_affine, source_format="nifti", dtype=np.uint8).array
            if seg_ras.shape != image_shape_zyx:
                raise ValueError(f"Mask shape {seg_ras.shape} for {class_name} != image shape {image_shape_zyx}")
            combined_ras[seg_ras > 0] = class_id
            continue

        if combined_ras is None:
            if combined_xyz is not None and ref_affine is not None:
                combined_ras = reorient_to_ras(combined_xyz, ref_affine, source_format="nifti", dtype=out_dtype).array
                combined_xyz = None
            else:
                combined_ras = np.zeros(image_shape_zyx, dtype=out_dtype)
        mask = load_array_zyx(mask_path, dtype=np.uint8)
        if mask.shape != image_shape_zyx:
            raise ValueError(f"Mask shape {mask.shape} for {class_name} != image shape {image_shape_zyx}")
        if mask.any():
            combined_ras[mask > 0] = class_id

    if combined_ras is not None:
        return combined_ras
    if combined_xyz is not None and ref_affine is not None:
        combined_ras = reorient_to_ras(combined_xyz, ref_affine, source_format="nifti", dtype=out_dtype).array
        if combined_ras.shape != image_shape_zyx:
            raise ValueError(f"Mask shape {combined_ras.shape} != image shape {image_shape_zyx}")
        return combined_ras
    return np.zeros(image_shape_zyx, dtype=out_dtype)


def load_case_label(
    record: CaseRecord,
    task_spec: TaskSpec,
    image_shape_zyx: tuple[int, int, int],
) -> np.ndarray:
    """Load a combined integer label volume matching ``task_spec.label_map``."""
    out_dtype = np.dtype(np.uint8 if task_spec.num_classes <= 256 else np.int16)
    if record.label_path is not None and record.label_path.is_file():
        raw_label = load_array_zyx(record.label_path, dtype=np.int32)
        if raw_label.max(initial=0) > task_spec.num_classes - 1 and task_spec.ts_to_model_id:
            mapped = np.zeros(raw_label.shape, dtype=out_dtype)
            for ts_id, model_id in task_spec.ts_to_model_id.items():
                mapped[raw_label == ts_id] = model_id
            return mapped
        return raw_label.astype(out_dtype, copy=False)

    if record.seg_dir is not None and record.seg_dir.is_dir():
        return load_seg_dir_label(record.seg_dir, task_spec, image_shape_zyx, out_dtype)

    raise FileNotFoundError(f"No label file or segmentations/ directory found for case {record.case_id}")


def extract_class_coords(
    label_zyx: np.ndarray,
    num_classes: int,
    max_per_class: int = DEFAULT_MAX_COORDS_PER_CLASS,
    rng: np.random.Generator | None = None,
) -> dict[int, np.ndarray]:
    """Collect up to ``max_per_class`` ``(z, y, x)`` coordinates per present foreground class in one pass."""
    nz = np.flatnonzero(label_zyx > 0)
    if nz.size == 0:
        return {}
    vals = label_zyx.ravel()[nz]
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    sorted_nz = nz[order]
    unique_cls, start_idx = np.unique(sorted_vals, return_index=True)
    end_idx = np.append(start_idx[1:], sorted_vals.size)

    gen = rng if rng is not None else np.random.default_rng(0)
    shape = label_zyx.shape
    coords_by_class: dict[int, np.ndarray] = {}
    for cls_id, s, e in zip(unique_cls, start_idx, end_idx, strict=True):
        cid = int(cls_id)
        if cid < 1 or cid >= num_classes:
            continue
        flat_idx = sorted_nz[s:e]
        if flat_idx.size > max_per_class:
            flat_idx = flat_idx[gen.choice(flat_idx.size, size=max_per_class, replace=False)]
        zz, yy, xx = np.unravel_index(flat_idx, shape)
        coords_by_class[cid] = np.stack((zz, yy, xx), axis=1).astype(np.int16)
    return coords_by_class


def load_precomputed_coords(coords_path: Path, num_classes: int) -> dict[int, np.ndarray]:
    """Load pre-extracted per-class foreground coordinates from ``fg_coords.npz``."""
    coords: dict[int, np.ndarray] = {}
    with np.load(coords_path) as data:
        for key in data.files:
            cid = int(key.removeprefix("c"))
            if 1 <= cid < num_classes:
                arr = data[key]
                if arr.ndim == 2 and arr.shape[0] > 0:
                    coords[cid] = arr
    return coords


def compute_intensity_stats(
    cases: Sequence[CaseRecord],
    task_spec: TaskSpec,
    max_cases: int | None = None,
    max_voxels_per_case: int = 200_000,
    seed: int = DEFAULT_SPLIT_SEED,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute foreground CT intensity percentiles (p0.5, p99.5), mean, and std from train split."""
    rng = np.random.default_rng(seed)
    selected = list(cases[:max_cases]) if max_cases is not None else list(cases)
    samples: list[np.ndarray] = []
    for record in selected:
        image = load_array_zyx(record.image_path, dtype=np.float32)
        fg = image[load_case_label(record, task_spec, image.shape) > 0]
        if fg.size == 0:
            continue
        if fg.size > max_voxels_per_case:
            fg = fg[rng.choice(fg.size, size=max_voxels_per_case, replace=False)]
        samples.append(fg.astype(np.float32, copy=False))
    if not samples:
        raise ValueError("No foreground voxels found while computing intensity statistics.")

    all_fg = np.concatenate(samples, axis=0)
    p0_5, p99_5 = np.percentile(all_fg, [0.5, 99.5]).astype(np.float64)
    clipped = np.clip(all_fg, p0_5, p99_5)
    stats = {
        "task": task_spec.name,
        "num_cases": len(selected),
        "clip_bounds": [float(p0_5), float(p99_5)],
        "mean": float(clipped.mean()),
        "std": float(max(clipped.std(), 1e-6)),
    }
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


__all__ = [
    "compute_intensity_stats",
    "extract_class_coords",
    "load_array_zyx",
    "load_case_label",
    "load_nifti_mask_xyz",
    "load_precomputed_coords",
]
