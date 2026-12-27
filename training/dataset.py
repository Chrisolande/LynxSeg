from __future__ import annotations

import csv
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from fennecseg.io_utils import read_volume

DEFAULT_PATCH_SIZE: tuple[int, int, int] = (128, 128, 128)
DEFAULT_FG_PROB: float = 0.5
DEFAULT_VAL_HOLDOUT: int = 20
DEFAULT_SPLIT_SEED: int = 42
DEFAULT_CLIP_BOUNDS: tuple[float, float] = (-1000.0, 1000.0)


def load_tasks_yaml(config_path: str | Path) -> dict[str, Any]:
    """Load the full tasks.yaml configuration mapping."""
    import yaml

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


@dataclass
class TaskSpec:
    """Parsed specification for a single FennecSeg task from configs/tasks.yaml."""

    name: str
    version: str
    num_classes: int
    label_map: dict[int, str]
    ts_label_map: dict[int, int] = field(default_factory=dict)
    weak_organs: list[str] = field(default_factory=list)
    sampling_weights: dict[int, float] = field(default_factory=dict)
    spacing: float = 1.5
    patch_size: tuple[int, int, int] = DEFAULT_PATCH_SIZE
    clip_bounds: tuple[float, float] = DEFAULT_CLIP_BOUNDS
    mean: float = 0.0
    std: float = 1.0
    min_volume_mm3: float = 0.0
    eval_exclude: list[str] = field(default_factory=list)

    @property
    def name_to_id(self) -> dict[str, int]:
        return {name: idx for idx, name in self.label_map.items() if idx > 0}

    @property
    def ts_to_model_id(self) -> dict[int, int]:
        return {int(ts_id): int(model_id) for model_id, ts_id in self.ts_label_map.items()}


def normalize_int_dict(mapping: Mapping[Any, Any] | None, value_type: type) -> dict[int, Any]:
    if not mapping:
        return {}
    return {int(k): value_type(v) for k, v in mapping.items()}


def load_task_spec(config_path: str | Path, task_name: str) -> TaskSpec:
    """Parse a single task specification merged with global defaults."""
    data = load_tasks_yaml(config_path)
    defaults = data.get("defaults", {}) or {}
    tasks = data.get("tasks", {}) or {}
    if task_name not in tasks:
        available = ", ".join(sorted(tasks.keys()))
        raise KeyError(f"Unknown task '{task_name}'. Available tasks: {available}")
    raw = tasks[task_name]
    label_map = normalize_int_dict(raw.get("label_map", {}), str)
    ts_label_map = normalize_int_dict(raw.get("ts_label_map", {}), int)
    sampling_weights = normalize_int_dict(raw.get("sampling_weights", {}), float)
    raw_patch = raw.get("patch_size", defaults.get("patch_size", DEFAULT_PATCH_SIZE))
    if isinstance(raw_patch, int):
        patch_size = (int(raw_patch), int(raw_patch), int(raw_patch))
    else:
        patch_size = (int(raw_patch[0]), int(raw_patch[1]), int(raw_patch[2]))
    raw_clip = raw.get("clip_bounds", DEFAULT_CLIP_BOUNDS)
    clip_bounds = (float(raw_clip[0]), float(raw_clip[1]))
    return TaskSpec(
        name=task_name,
        version=str(raw.get("version", "0.1.0")),
        num_classes=int(raw.get("num_classes", len(label_map))),
        label_map=label_map,
        ts_label_map=ts_label_map,
        weak_organs=[str(x) for x in raw.get("weak_organs", [])],
        sampling_weights=sampling_weights,
        spacing=float(raw.get("spacing", defaults.get("spacing", 1.5))),
        patch_size=patch_size,
        clip_bounds=clip_bounds,
        mean=float(raw.get("mean", 0.0)),
        std=float(raw.get("std", 1.0)),
        min_volume_mm3=float(raw.get("min_volume_mm3", 0.0)),
        eval_exclude=[str(x) for x in raw.get("eval_exclude", [])],
    )


@dataclass
class CaseRecord:
    """Metadata describing a single CT scan case on disk."""

    case_id: str
    image_path: Path
    label_path: Path | None = None
    seg_dir: Path | None = None
    split: str = "train"


def read_totalseg_meta(meta_path: Path) -> dict[str, str]:
    """Read TotalSegmentator meta.csv mapping image_id -> split ('train'/'val'/'test')."""
    mapping: dict[str, str] = {}
    with meta_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        if reader.fieldnames and len(reader.fieldnames) == 1 and "," in reader.fieldnames[0]:
            f.seek(0)
            reader = csv.DictReader(f, delimiter=",")
        for row in reader:
            case_id = (row.get("image_id") or row.get("case_id") or "").strip()
            split = (row.get("split") or "train").strip().lower()
            if case_id:
                mapping[case_id] = split
    return mapping


def find_case_image(case_dir: Path) -> Path | None:
    for name in ("ct.nii.gz", "ct.nii", "image.nii.gz", "image.npy", "ct.npy"):
        candidate = case_dir / name
        if candidate.is_file():
            return candidate
    return None


def find_case_label(case_dir: Path) -> Path | None:
    for name in ("label.nii.gz", "label.nii", "seg.nii.gz", "label.npy", "mask.npy"):
        candidate = case_dir / name
        if candidate.is_file():
            return candidate
    return None


def discover_totalseg_cases(
    data_root: str | Path,
    split: str = "train",
    val_holdout: int = DEFAULT_VAL_HOLDOUT,
    seed: int = DEFAULT_SPLIT_SEED,
) -> list[CaseRecord]:
    """Discover TotalSegmentator v3 cases and apply official split with train->val holdout.

    Holds out `val_holdout` scans deterministically from the official training split
    for validation monitoring and post-processing threshold selection, keeping the
    official test split untouched.
    """
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    meta_path = root / "meta.csv"
    meta_splits = read_totalseg_meta(meta_path) if meta_path.is_file() else {}

    all_records: list[CaseRecord] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        image_path = find_case_image(entry)
        if image_path is None:
            continue
        label_path = find_case_label(entry)
        seg_dir = entry / "segmentations"
        seg_dir_val = seg_dir if seg_dir.is_dir() else None
        raw_split = meta_splits.get(entry.name, "train")
        if raw_split == "val":
            raw_split = "train"
        all_records.append(
            CaseRecord(
                case_id=entry.name,
                image_path=image_path,
                label_path=label_path,
                seg_dir=seg_dir_val,
                split=raw_split,
            )
        )

    if split == "all":
        return all_records

    train_pool = [r for r in all_records if r.split == "train"]
    test_pool = [r for r in all_records if r.split == "test"]

    if val_holdout > 0 and len(train_pool) > val_holdout:
        rng = random.Random(seed)
        shuffled = list(train_pool)
        rng.shuffle(shuffled)
        val_ids = {r.case_id for r in shuffled[:val_holdout]}
        val_records = [r for r in train_pool if r.case_id in val_ids]
        train_records = [r for r in train_pool if r.case_id not in val_ids]
        for r in val_records:
            r.split = "val"
    else:
        val_records = []
        train_records = train_pool

    if split == "train":
        return train_records
    if split == "val":
        return val_records
    if split == "test":
        return test_pool
    raise ValueError(f"Unsupported split '{split}'. Expected one of: train, val, test, all.")


def load_array_zyx(path: Path, dtype: np.dtype) -> np.ndarray:
    """Load a 3D volume as canonical RAS (Z, Y, X) from .npy/.npz or medical image formats."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
        return np.asarray(arr, dtype=dtype)
    if suffix == ".npz":
        with np.load(path) as data:
            key = data.files[0]
            return np.asarray(data[key], dtype=dtype)
    vol = read_volume(path)
    return np.asarray(vol.array, dtype=dtype)


def load_case_label(
    record: CaseRecord,
    task_spec: TaskSpec,
    image_shape_zyx: tuple[int, int, int],
) -> np.ndarray:
    """Load a combined integer label volume matching `task_spec.label_map`."""
    if record.label_path is not None and record.label_path.is_file():
        raw_label = load_array_zyx(record.label_path, dtype=np.int32)
        ts_map = task_spec.ts_to_model_id
        valid_max = task_spec.num_classes - 1
        if raw_label.max(initial=0) > valid_max and ts_map:
            mapped = np.zeros(raw_label.shape, dtype=np.int16)
            for ts_id, model_id in ts_map.items():
                mapped[raw_label == ts_id] = model_id
            return mapped
        return raw_label.astype(np.int16, copy=False)

    if record.seg_dir is not None and record.seg_dir.is_dir():
        combined = np.zeros(image_shape_zyx, dtype=np.int16)
        for class_id, class_name in sorted(task_spec.label_map.items()):
            if class_id == 0:
                continue
            mask_path = None
            for ext in (".nii.gz", ".nii", ".npy"):
                candidate = record.seg_dir / f"{class_name}{ext}"
                if candidate.is_file():
                    mask_path = candidate
                    break
            if mask_path is None:
                continue
            mask = load_array_zyx(mask_path, dtype=np.uint8)
            if mask.shape != image_shape_zyx:
                raise ValueError(
                    f"Mask shape {mask.shape} for {class_name} in {record.case_id} "
                    f"does not match image shape {image_shape_zyx}"
                )
            combined[mask > 0] = class_id
        return combined

    raise FileNotFoundError(
        f"No label file or segmentations/ directory found for case {record.case_id}"
    )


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
        label = load_case_label(record, task_spec, image.shape)
        fg_values = image[label > 0]
        if fg_values.size == 0:
            continue
        if fg_values.size > max_voxels_per_case:
            idx = rng.choice(fg_values.size, size=max_voxels_per_case, replace=False)
            fg_values = fg_values[idx]
        samples.append(fg_values.astype(np.float32, copy=False))

    if not samples:
        raise ValueError("No foreground voxels found while computing intensity statistics.")

    all_fg = np.concatenate(samples, axis=0)
    p0_5, p99_5 = np.percentile(all_fg, [0.5, 99.5]).astype(np.float64)
    clipped = np.clip(all_fg, p0_5, p99_5)
    stats: dict[str, Any] = {
        "task": task_spec.name,
        "num_cases": len(selected),
        "clip_bounds": [float(p0_5), float(p99_5)],
        "mean": float(clipped.mean()),
        "std": float(max(clipped.std(), 1e-6)),
    }
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    return stats


def normalize_image_hu(
    image_zyx: np.ndarray,
    clip_bounds: tuple[float, float],
    mean: float,
    std: float,
) -> np.ndarray:
    """Clip HU values and apply z-score standardization."""
    low, high = float(clip_bounds[0]), float(clip_bounds[1])
    denom = float(std) if float(std) > 0.0 else 1.0
    clipped = np.clip(image_zyx, low, high)
    return ((clipped - float(mean)) / denom).astype(np.float32, copy=False)


def extract_padded_patch(
    image_zyx: np.ndarray,
    label_zyx: np.ndarray,
    start_zyx: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    pad_value: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a fixed-size 3D patch with constant padding when out of bounds."""
    pz, py, px = patch_size
    sz, sy, sx = start_zyx
    iz, iy, ix = image_zyx.shape

    fill = float(image_zyx.min()) if pad_value is None else float(pad_value)
    img_patch = np.full(patch_size, fill, dtype=np.float32)
    lbl_patch = np.zeros(patch_size, dtype=np.int64)

    src_z0 = max(0, sz)
    src_y0 = max(0, sy)
    src_x0 = max(0, sx)
    src_z1 = min(iz, sz + pz)
    src_y1 = min(iy, sy + py)
    src_x1 = min(ix, sx + px)

    if src_z1 <= src_z0 or src_y1 <= src_y0 or src_x1 <= src_x0:
        return img_patch, lbl_patch

    dst_z0 = src_z0 - sz
    dst_y0 = src_y0 - sy
    dst_x0 = src_x0 - sx
    dst_z1 = dst_z0 + (src_z1 - src_z0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    img_patch[dst_z0:dst_z1, dst_y0:dst_y1, dst_x0:dst_x1] = image_zyx[
        src_z0:src_z1, src_y0:src_y1, src_x0:src_x1
    ]
    lbl_patch[dst_z0:dst_z1, dst_y0:dst_y1, dst_x0:dst_x1] = label_zyx[
        src_z0:src_z1, src_y0:src_y1, src_x0:src_x1
    ]
    return img_patch, lbl_patch


def compute_class_locations(
    label_zyx: np.ndarray,
    num_classes: int,
    max_coords_per_class: int = 10_000,
    rng: np.random.Generator | None = None,
) -> dict[int, np.ndarray]:
    """Collect foreground voxel coordinates per present class for fast centered sampling."""
    generator = rng if rng is not None else np.random.default_rng()
    locations: dict[int, np.ndarray] = {}
    for class_id in range(1, num_classes):
        coords = np.argwhere(label_zyx == class_id)
        if coords.size == 0:
            continue
        if coords.shape[0] > max_coords_per_class:
            idx = generator.choice(coords.shape[0], size=max_coords_per_class, replace=False)
            coords = coords[idx]
        locations[class_id] = coords.astype(np.int32, copy=False)
    return locations


def sample_patch_start(
    volume_shape_zyx: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    class_locations: Mapping[int, np.ndarray],
    fg_prob: float = DEFAULT_FG_PROB,
    class_weights: Mapping[int, float] | None = None,
    jitter_fraction: float = 0.25,
    rng: np.random.Generator | None = None,
) -> tuple[int, int, int]:
    """Sample a 3D patch start coordinate using 50/50 foreground-centered / random policy."""
    generator = rng if rng is not None else np.random.default_rng()
    iz, iy, ix = volume_shape_zyx
    pz, py, px = patch_size

    use_fg = bool(class_locations) and float(generator.random()) < fg_prob
    if use_fg:
        present_classes = list(class_locations.keys())
        if class_weights:
            weights = np.array(
                [max(0.0, float(class_weights.get(c, 1.0))) for c in present_classes],
                dtype=np.float64,
            )
            total = float(weights.sum())
            if total > 0.0:
                probs = weights / total
            else:
                probs = np.full(len(present_classes), 1.0 / len(present_classes), dtype=np.float64)
        else:
            probs = np.full(len(present_classes), 1.0 / len(present_classes), dtype=np.float64)

        chosen_class = int(generator.choice(present_classes, p=probs))
        coords = class_locations[chosen_class]
        coord_idx = int(generator.integers(0, coords.shape[0]))
        cz, cy, cx = (int(coords[coord_idx, 0]), int(coords[coord_idx, 1]), int(coords[coord_idx, 2]))

        jz = int(round(jitter_fraction * pz * float(generator.uniform(-0.5, 0.5))))
        jy = int(round(jitter_fraction * py * float(generator.uniform(-0.5, 0.5))))
        jx = int(round(jitter_fraction * px * float(generator.uniform(-0.5, 0.5))))
        cz += jz
        cy += jy
        cx += jx

        sz = cz - pz // 2
        sy = cy - py // 2
        sx = cx - px // 2
        return (sz, sy, sx)

    sz = int(generator.integers(0, max(1, iz - pz + 1))) if iz > pz else (iz - pz) // 2
    sy = int(generator.integers(0, max(1, iy - py + 1))) if iy > py else (iy - py) // 2
    sx = int(generator.integers(0, max(1, ix - px + 1))) if ix > px else (ix - px) // 2
    return (sz, sy, sx)


class TotalSegmentatorDataset(Dataset):
    """PyTorch Dataset for TotalSegmentator v3 3D CT patch training.

    Supports 50/50 foreground-centered / random `128^3` patch sampling with optional
    per-class foreground sampling weights (e.g., 2x weak-organ weights for abdomen14
    run 2/run 3).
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
        jitter_fraction: float = 0.25,
        cache_in_memory: bool = False,
        samples_per_epoch: int | None = None,
        seed: int = DEFAULT_SPLIT_SEED,
    ) -> None:
        if not cases:
            raise ValueError("TotalSegmentatorDataset requires at least one case.")
        self.cases = list(cases)
        self.task_spec = task_spec
        self.patch_size = patch_size if patch_size is not None else task_spec.patch_size
        self.fg_prob = float(fg_prob)
        self.use_weak_organ_weights = bool(use_weak_organ_weights)
        self.normalize = bool(normalize)
        self.clip_bounds = clip_bounds if clip_bounds is not None else task_spec.clip_bounds
        self.mean = float(task_spec.mean if mean is None else mean)
        self.std = float(task_spec.std if std is None else std)
        self.jitter_fraction = float(jitter_fraction)
        self.cache_in_memory = bool(cache_in_memory)
        self.samples_per_epoch = samples_per_epoch
        self.rng = np.random.default_rng(seed)
        self.volume_cache: dict[str, tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]] = {}

        if self.use_weak_organ_weights and task_spec.sampling_weights:
            self.class_weights: dict[int, float] | None = dict(task_spec.sampling_weights)
        else:
            self.class_weights = None

    def __len__(self) -> int:
        if self.samples_per_epoch is not None:
            return int(self.samples_per_epoch)
        return len(self.cases)

    def load_case_data(
        self, record: CaseRecord
    ) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
        if self.cache_in_memory and record.case_id in self.volume_cache:
            return self.volume_cache[record.case_id]

        image = load_array_zyx(record.image_path, dtype=np.float32)
        label = load_case_label(record, self.task_spec, image.shape)
        if self.normalize:
            image = normalize_image_hu(image, self.clip_bounds, self.mean, self.std)
        locations = compute_class_locations(
            label, num_classes=self.task_spec.num_classes, rng=self.rng
        )
        item = (image, label, locations)
        if self.cache_in_memory:
            self.volume_cache[record.case_id] = item
        return item

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.cases[index % len(self.cases)]
        image, label, locations = self.load_case_data(record)
        start_zyx = sample_patch_start(
            volume_shape_zyx=image.shape,
            patch_size=self.patch_size,
            class_locations=locations,
            fg_prob=self.fg_prob,
            class_weights=self.class_weights,
            jitter_fraction=self.jitter_fraction,
            rng=self.rng,
        )
        img_patch, lbl_patch = extract_padded_patch(
            image_zyx=image,
            label_zyx=label,
            start_zyx=start_zyx,
            patch_size=self.patch_size,
        )
        img_tensor = torch.from_numpy(np.ascontiguousarray(img_patch)).unsqueeze(0)
        lbl_tensor = torch.from_numpy(np.ascontiguousarray(lbl_patch)).long()
        return img_tensor, lbl_tensor


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 2,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Create a PyTorch DataLoader configured for FennecSeg 3D patch training."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


__all__ = [
    "CaseRecord",
    "DEFAULT_CLIP_BOUNDS",
    "DEFAULT_FG_PROB",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_VAL_HOLDOUT",
    "TaskSpec",
    "TotalSegmentatorDataset",
    "build_dataloader",
    "compute_class_locations",
    "compute_intensity_stats",
    "discover_totalseg_cases",
    "extract_padded_patch",
    "load_case_label",
    "load_task_spec",
    "load_tasks_yaml",
    "normalize_image_hu",
    "read_totalseg_meta",
    "sample_patch_start",
]
