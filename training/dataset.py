from __future__ import annotations

import csv
import json
import random
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, Field, field_validator
from torch.utils.data import DataLoader, Dataset

from lynxseg.io_utils import is_nifti_path, load_nifti_image, read_volume, reorient_to_ras

DEFAULT_PATCH_SIZE: tuple[int, int, int] = (128, 128, 128)
DEFAULT_FG_PROB: float = 0.5
DEFAULT_VAL_HOLDOUT: int = 20
DEFAULT_SPLIT_SEED: int = 42
DEFAULT_CLIP_BOUNDS: tuple[float, float] = (-1000.0, 1000.0)
DEFAULT_MAX_COORDS_PER_CLASS: int = 4096


def load_tasks_yaml(config_path: str | Path) -> dict[str, Any]:
    """Load the full tasks.yaml configuration mapping."""
    import yaml

    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


class TaskSpec(BaseModel):
    """Parsed specification for a single LynxSeg task from configs/tasks.yaml."""

    name: str
    version: str = "0.1.0"
    num_classes: int
    label_map: dict[int, str] = Field(default_factory=dict)
    ts_label_map: dict[int, int] = Field(default_factory=dict)
    weak_organs: list[str] = Field(default_factory=list)
    sampling_weights: dict[int, float] = Field(default_factory=dict)
    spacing: float = 1.5
    patch_size: tuple[int, int, int] = DEFAULT_PATCH_SIZE
    clip_bounds: tuple[float, float] | None = None
    mean: float | None = None
    std: float | None = None
    min_volume_mm3: float = 0.0
    eval_exclude: list[str] = Field(default_factory=list)

    @field_validator("patch_size", mode="before")
    @classmethod
    def validate_patch_size(cls, value: Any) -> tuple[int, int, int]:
        if isinstance(value, int):
            return (value, value, value)
        return (int(value[0]), int(value[1]), int(value[2]))

    @property
    def name_to_id(self) -> dict[str, int]:
        return {name: idx for idx, name in self.label_map.items() if idx > 0}

    @property
    def ts_to_model_id(self) -> dict[int, int]:
        return {int(ts_id): int(model_id) for model_id, ts_id in self.ts_label_map.items()}


def load_task_spec(config_path: str | Path, task_name: str) -> TaskSpec:
    """Parse a single task specification merged with global defaults."""
    data = load_tasks_yaml(config_path)
    defaults = data.get("defaults") or {}
    tasks = data.get("tasks") or {}
    if task_name not in tasks:
        raise KeyError(f"Unknown task '{task_name}'. Available tasks: {', '.join(sorted(tasks))}")
    merged = {**defaults, **tasks[task_name], "name": task_name}
    merged.setdefault("num_classes", len(merged.get("label_map") or {}))
    return TaskSpec.model_validate(merged)


@dataclass
class CaseRecord:
    """Metadata describing a single CT scan case on disk."""

    case_id: str
    image_path: Path
    label_path: Path | None = None
    seg_dir: Path | None = None
    coords_path: Path | None = None
    split: str = "train"


def read_totalseg_meta(meta_path: Path) -> dict[str, str]:
    """Read TotalSegmentator meta.csv mapping image_id -> split ('train'/'val'/'test')."""
    text = meta_path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    if not lines:
        return {}
    delimiter = ";" if ";" in lines[0] else ","
    mapping: dict[str, str] = {}
    for row in csv.DictReader(lines, delimiter=delimiter):
        case_id = (row.get("image_id") or row.get("case_id") or "").strip()
        if case_id:
            mapping[case_id] = (row.get("split") or "train").strip().lower()
    return mapping


def find_case_file(case_dir: Path, candidates: Sequence[str]) -> Path | None:
    return next((case_dir / name for name in candidates if (case_dir / name).is_file()), None)


def discover_totalseg_cases(
    data_root: str | Path,
    split: str = "train",
    val_holdout: int = DEFAULT_VAL_HOLDOUT,
    seed: int = DEFAULT_SPLIT_SEED,
) -> list[CaseRecord]:
    """Discover TotalSegmentator v3 cases and apply official split with train->val holdout."""
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    meta_path = root / "meta.csv"
    meta_splits = read_totalseg_meta(meta_path) if meta_path.is_file() else {}
    all_records: list[CaseRecord] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        image_path = find_case_file(entry, ("ct.nii.gz", "ct.nii", "image.nii.gz", "image.npy", "ct.npy"))
        if image_path is None:
            continue
        label_path = find_case_file(entry, ("label.nii.gz", "label.nii", "seg.nii.gz", "label.npy", "mask.npy"))
        coords_path = find_case_file(entry, ("fg_coords.npz",))
        seg_dir = entry / "segmentations"
        raw_split = meta_splits.get(entry.name, "train")
        all_records.append(
            CaseRecord(
                case_id=entry.name,
                image_path=image_path,
                label_path=label_path,
                seg_dir=seg_dir if seg_dir.is_dir() else None,
                coords_path=coords_path,
                split="train" if raw_split == "val" else raw_split,
            )
        )

    if split == "all":
        return all_records

    train_pool = [r for r in all_records if r.split == "train"]
    test_pool = [r for r in all_records if r.split == "test"]
    if val_holdout > 0 and len(train_pool) > val_holdout:
        shuffled = list(train_pool)
        random.Random(seed).shuffle(shuffled)
        val_ids = {r.case_id for r in shuffled[:val_holdout]}
        val_records = [r for r in train_pool if r.case_id in val_ids]
        train_records = [r for r in train_pool if r.case_id not in val_ids]
        for r in val_records:
            r.split = "val"
    else:
        val_records, train_records = [], train_pool

    pools = {"train": train_records, "val": val_records, "test": test_pool}
    if split not in pools:
        raise ValueError(f"Unsupported split '{split}'. Expected one of: train, val, test, all.")
    return pools[split]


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
    img = load_nifti_image(path)
    dataobj = img.dataobj
    slope = getattr(dataobj, "slope", 1.0)
    inter = getattr(dataobj, "inter", 0.0)
    no_scaling = (slope is None or slope == 1.0) and (inter is None or inter == 0.0)
    if no_scaling and hasattr(dataobj, "get_unscaled"):
        raw = np.asarray(dataobj.get_unscaled())
    else:
        raw = np.asarray(img.get_fdata(dtype=np.float32))
    if raw.ndim == 4 and raw.shape[-1] == 1:
        raw = raw[..., 0]
    return raw, np.asarray(img.affine, dtype=np.float64)


def load_case_label(
    record: CaseRecord,
    task_spec: TaskSpec,
    image_shape_zyx: tuple[int, int, int],
) -> np.ndarray:
    """Load a combined integer label volume matching ``task_spec.label_map``."""
    out_dtype = np.uint8 if task_spec.num_classes <= 256 else np.int16
    if record.label_path is not None and record.label_path.is_file():
        raw_label = load_array_zyx(record.label_path, dtype=np.int32)
        if raw_label.max(initial=0) > task_spec.num_classes - 1 and task_spec.ts_to_model_id:
            mapped = np.zeros(raw_label.shape, dtype=out_dtype)
            for ts_id, model_id in task_spec.ts_to_model_id.items():
                mapped[raw_label == ts_id] = model_id
            return mapped
        return raw_label.astype(out_dtype, copy=False)

    if record.seg_dir is not None and record.seg_dir.is_dir():
        combined_ras: np.ndarray | None = None
        combined_xyz: np.ndarray | None = None
        ref_affine: np.ndarray | None = None
        for class_id, class_name in sorted(task_spec.label_map.items()):
            if class_id == 0:
                continue
            mask_path = find_case_file(record.seg_dir, (f"{class_name}.nii.gz", f"{class_name}.nii", f"{class_name}.npy"))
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
                # Affine or shape differs from previous masks: flush XYZ buffer to RAS to preserve exact class order.
                combined_ras = reorient_to_ras(
                    data_xyz=combined_xyz,
                    affine_ras=ref_affine,
                    source_format="nifti",
                    dtype=out_dtype,
                ).array
                if combined_ras.shape != image_shape_zyx:
                    raise ValueError(f"Mask shape {combined_ras.shape} != image shape {image_shape_zyx}")
                combined_xyz = None
                seg_ras = reorient_to_ras(
                    data_xyz=seg_xyz,
                    affine_ras=seg_affine,
                    source_format="nifti",
                    dtype=np.uint8,
                ).array
                if seg_ras.shape != image_shape_zyx:
                    raise ValueError(f"Mask shape {seg_ras.shape} for {class_name} != image shape {image_shape_zyx}")
                combined_ras[seg_ras > 0] = class_id
                continue

            if combined_ras is None:
                if combined_xyz is not None and ref_affine is not None:
                    combined_ras = reorient_to_ras(
                        data_xyz=combined_xyz,
                        affine_ras=ref_affine,
                        source_format="nifti",
                        dtype=out_dtype,
                    ).array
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
            combined_ras = reorient_to_ras(
                data_xyz=combined_xyz,
                affine_ras=ref_affine,
                source_format="nifti",
                dtype=out_dtype,
            ).array
            if combined_ras.shape != image_shape_zyx:
                raise ValueError(f"Mask shape {combined_ras.shape} != image shape {image_shape_zyx}")
            return combined_ras
        return np.zeros(image_shape_zyx, dtype=out_dtype)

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
    for cls_id, s, e in zip(unique_cls, start_idx, end_idx):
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


def build_fg_class_ratios(num_classes: int, class_weights: dict[int, float] | None) -> list[float]:
    """Return per-class ratios with background=0 so sampling is strictly over present foreground classes."""
    return [0.0, *(max(0.0, float(class_weights.get(c, 1.0))) if class_weights else 1.0 for c in range(1, num_classes))]


def crop_and_pad_patch(
    image: np.ndarray,
    label: np.ndarray,
    starts: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    air_fill: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a patch from ``(Z, Y, X)`` volumes and symmetrically pad short axes with air / background."""
    d, h, w = image.shape
    pd, ph, pw = patch_size
    z0, y0, x0 = starts
    z1 = min(d, z0 + pd)
    y1 = min(h, y0 + ph)
    x1 = min(w, x0 + pw)

    img_slice = np.array(image[z0:z1, y0:y1, x0:x1], dtype=np.float32, copy=True)
    lbl_slice = np.array(label[z0:z1, y0:y1, x0:x1], dtype=np.int64, copy=True)

    sd, sh, sw = img_slice.shape
    if sd == pd and sh == ph and sw == pw:
        return img_slice, lbl_slice

    pad_d = pd - sd
    pad_h = ph - sh
    pad_w = pw - sw
    pad_width = (
        (pad_d // 2, pad_d - pad_d // 2),
        (pad_h // 2, pad_h - pad_h // 2),
        (pad_w // 2, pad_w - pad_w // 2),
    )
    img_padded = np.pad(img_slice, pad_width, mode="constant", constant_values=float(air_fill))
    lbl_padded = np.pad(lbl_slice, pad_width, mode="constant", constant_values=0)
    return img_padded, lbl_padded


class TotalSegmentatorDataset(Dataset):
    """Fast crop-first PyTorch Dataset for TotalSegmentator v3 3D CT patch training.

    Uses memory-mapped ``.npy`` files and precomputed ``fg_coords.npz`` when available,
    pads short axes with physical air (``clip_bounds[0]``) rather than standardized ``0.0``,
    and normalizes only the extracted ``128^3`` patch.
    """

    def __init__(
        self,
        cases: Sequence[CaseRecord],
        task_spec: TaskSpec,
        patch_size: tuple[int, int, int] | None = None,
        fg_prob: float = DEFAULT_FG_PROB,
        use_weak_organ_weights: bool = False,
        normalize: bool = True,
        clip_bounds: tuple[float, float] | None = None,
        mean: float | None = None,
        std: float | None = None,
        cache_in_memory: bool = False,
        cache_max_items: int = 0,
        patches_per_case: int = 1,
        samples_per_epoch: int | None = None,
        seed: int = DEFAULT_SPLIT_SEED,
    ) -> None:
        if not cases:
            raise ValueError("TotalSegmentatorDataset requires at least one case.")
        self.cases = list(cases)
        self.task_spec = task_spec
        self.patch_size = tuple(int(v) for v in (patch_size if patch_size is not None else task_spec.patch_size))
        self.fg_prob = float(fg_prob)
        self.normalize = bool(normalize)
        resolved_clip = clip_bounds if clip_bounds is not None else task_spec.clip_bounds
        resolved_mean = task_spec.mean if mean is None else mean
        resolved_std = task_spec.std if std is None else std
        if self.normalize and (resolved_clip is None or resolved_mean is None or resolved_std is None):
            raise ValueError(
                f"Intensity statistics (clip_bounds, mean, std) are required when normalize=True for task '{task_spec.name}'. "
                "Compute them from the training split via compute_intensity_stats() or pass them explicitly."
            )
        self.clip_bounds = (
            (float(resolved_clip[0]), float(resolved_clip[1]))
            if resolved_clip is not None
            else DEFAULT_CLIP_BOUNDS
        )
        self.mean = float(resolved_mean) if resolved_mean is not None else 0.0
        self.std = float(resolved_std) if resolved_std is not None else 1.0
        if self.std <= 0.0:
            raise ValueError(f"Intensity std must be positive, got {self.std}.")
        self.cache_in_memory = bool(cache_in_memory)
        self.cache_max_items = int(cache_max_items)
        self.patches_per_case = max(1, int(patches_per_case))
        self.samples_per_epoch = samples_per_epoch
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.volume_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]] = OrderedDict()

        weights = dict(task_spec.sampling_weights) if (use_weak_organ_weights and task_spec.sampling_weights) else None
        self.fg_ratios = build_fg_class_ratios(task_spec.num_classes, weights)

    def set_rng_seed(self, seed: int) -> None:
        """Reset per-worker NumPy RNG deterministically."""
        self.rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        if self.samples_per_epoch is not None:
            return int(self.samples_per_epoch)
        return len(self.cases) * self.patches_per_case

    def load_case_data(self, record: CaseRecord) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
        cached = self.volume_cache.get(record.case_id)
        if cached is not None:
            self.volume_cache.move_to_end(record.case_id)
            return cached

        # Fast path: memory-map packed .npy volumes (OS page cache shares them across workers).
        use_mmap = (
            not self.cache_in_memory
            and record.image_path.suffix.lower() == ".npy"
            and record.label_path is not None
            and record.label_path.suffix.lower() == ".npy"
            and record.label_path.is_file()
        )
        if use_mmap:
            image = np.load(record.image_path, mmap_mode="r")
            label = np.load(record.label_path, mmap_mode="r")
        else:
            image = load_array_zyx(record.image_path, dtype=None)
            label = load_case_label(record, self.task_spec, image.shape)

        if record.coords_path is not None and record.coords_path.is_file():
            fg_coords = load_precomputed_coords(record.coords_path, self.task_spec.num_classes)
        else:
            fg_coords = extract_class_coords(
                np.asarray(label), self.task_spec.num_classes, DEFAULT_MAX_COORDS_PER_CLASS, rng=self.rng
            )

        entry = (image, label, fg_coords)
        if self.cache_in_memory or self.cache_max_items > 0:
            self.volume_cache[record.case_id] = entry
            if not self.cache_in_memory and len(self.volume_cache) > self.cache_max_items:
                self.volume_cache.popitem(last=False)
        return entry

    def sample_crop_starts(
        self, shape: tuple[int, int, int], fg_coords: dict[int, np.ndarray]
    ) -> tuple[int, int, int]:
        pd, ph, pw = self.patch_size
        max_z = max(0, shape[0] - pd)
        max_y = max(0, shape[1] - ph)
        max_x = max(0, shape[2] - pw)

        if fg_coords and float(self.rng.random()) < self.fg_prob:
            present_classes = list(fg_coords.keys())
            weights = np.asarray([self.fg_ratios[c] for c in present_classes], dtype=np.float64)
            weight_sum = float(weights.sum())
            probs = (weights / weight_sum) if weight_sum > 0.0 else None
            chosen_cls = int(present_classes[int(self.rng.choice(len(present_classes), p=probs))])
            cls_pts = fg_coords[chosen_cls]
            cz, cy, cx = (int(v) for v in cls_pts[int(self.rng.integers(0, cls_pts.shape[0]))])
            # Center near chosen voxel (random jitter within +/- patch/4 keeps chosen voxel inside patch).
            jz = int(self.rng.integers(-pd // 4, pd // 4 + 1))
            jy = int(self.rng.integers(-ph // 4, ph // 4 + 1))
            jx = int(self.rng.integers(-pw // 4, pw // 4 + 1))
            z0 = max(0, min(max_z, cz - pd // 2 + jz))
            y0 = max(0, min(max_y, cy - ph // 2 + jy))
            x0 = max(0, min(max_x, cx - pw // 2 + jx))
            return (z0, y0, x0)

        z0 = int(self.rng.integers(0, max_z + 1)) if max_z > 0 else 0
        y0 = int(self.rng.integers(0, max_y + 1)) if max_y > 0 else 0
        x0 = int(self.rng.integers(0, max_x + 1)) if max_x > 0 else 0
        return (z0, y0, x0)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Interleave cases across indices so consecutive batches always span distinct patients.
        case_idx = index % len(self.cases)
        image, label, fg_coords = self.load_case_data(self.cases[case_idx])
        starts = self.sample_crop_starts(image.shape, fg_coords)
        low, high = self.clip_bounds
        img_patch, lbl_patch = crop_and_pad_patch(image, label, starts, self.patch_size, air_fill=low)

        if self.normalize:
            np.clip(img_patch, low, high, out=img_patch)
            img_patch -= self.mean
            img_patch /= self.std

        img_tensor = torch.from_numpy(np.ascontiguousarray(img_patch, dtype=np.float32)).unsqueeze(0)
        lbl_tensor = torch.from_numpy(np.ascontiguousarray(lbl_patch, dtype=np.int64))
        return img_tensor, lbl_tensor


def seed_dataloader_worker(worker_id: int) -> None:
    """Initialize distinct RNG streams for each forked DataLoader worker."""
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    worker_seed = int(torch.initial_seed() % (2**32))
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    if isinstance(info.dataset, TotalSegmentatorDataset):
        info.dataset.set_rng_seed(worker_seed + worker_id * 1009)


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 2,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = True,
    persistent_workers: bool | None = None,
    prefetch_factor: int | None = 2,
) -> DataLoader:
    """Create a PyTorch DataLoader configured for LynxSeg 3D patch training."""
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True if persistent_workers is None else bool(persistent_workers)
        kwargs["worker_init_fn"] = seed_dataloader_worker
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **kwargs)


__all__ = [
    "CaseRecord",
    "DEFAULT_CLIP_BOUNDS",
    "DEFAULT_FG_PROB",
    "DEFAULT_MAX_COORDS_PER_CLASS",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_VAL_HOLDOUT",
    "TaskSpec",
    "TotalSegmentatorDataset",
    "build_dataloader",
    "build_fg_class_ratios",
    "compute_intensity_stats",
    "crop_and_pad_patch",
    "discover_totalseg_cases",
    "extract_class_coords",
    "load_case_label",
    "load_precomputed_coords",
    "load_task_spec",
    "load_tasks_yaml",
    "read_totalseg_meta",
    "seed_dataloader_worker",
]
