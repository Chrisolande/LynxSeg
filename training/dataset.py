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
from monai.transforms import (
    ClassesToIndicesd,
    Compose,
    RandCropByLabelClassesd,
    RandSpatialCropd,
    ScaleIntensityRanged,
    SpatialPadd,
)
from pydantic import BaseModel, Field, field_validator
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
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


class TaskSpec(BaseModel):
    """Parsed specification for a single FennecSeg task from configs/tasks.yaml."""

    name: str
    version: str = "0.1.0"
    num_classes: int
    label_map: dict[int, str] = Field(default_factory=dict)
    ts_label_map: dict[int, int] = Field(default_factory=dict)
    weak_organs: list[str] = Field(default_factory=list)
    sampling_weights: dict[int, float] = Field(default_factory=dict)
    spacing: float = 1.5
    patch_size: tuple[int, int, int] = DEFAULT_PATCH_SIZE
    clip_bounds: tuple[float, float] = DEFAULT_CLIP_BOUNDS
    mean: float = 0.0
    std: float = 1.0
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
        seg_dir = entry / "segmentations"
        raw_split = meta_splits.get(entry.name, "train")
        all_records.append(
            CaseRecord(
                case_id=entry.name,
                image_path=image_path,
                label_path=label_path,
                seg_dir=seg_dir if seg_dir.is_dir() else None,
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


def load_array_zyx(path: Path, dtype: np.dtype) -> np.ndarray:
    """Load a 3D volume as canonical RAS (Z, Y, X) from .npy/.npz or medical image formats."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path), dtype=dtype)
    if suffix == ".npz":
        with np.load(path) as data:
            return np.asarray(data[data.files[0]], dtype=dtype)
    return np.asarray(read_volume(path).array, dtype=dtype)


def load_case_label(
    record: CaseRecord,
    task_spec: TaskSpec,
    image_shape_zyx: tuple[int, int, int],
) -> np.ndarray:
    """Load a combined integer label volume matching ``task_spec.label_map``."""
    if record.label_path is not None and record.label_path.is_file():
        raw_label = load_array_zyx(record.label_path, dtype=np.int32)
        if raw_label.max(initial=0) > task_spec.num_classes - 1 and task_spec.ts_to_model_id:
            mapped = np.zeros(raw_label.shape, dtype=np.int16)
            for ts_id, model_id in task_spec.ts_to_model_id.items():
                mapped[raw_label == ts_id] = model_id
            return mapped
        return raw_label.astype(np.int16, copy=False)

    if record.seg_dir is not None and record.seg_dir.is_dir():
        combined = np.zeros(image_shape_zyx, dtype=np.int16)
        for class_id, class_name in sorted(task_spec.label_map.items()):
            if class_id == 0:
                continue
            mask_path = find_case_file(record.seg_dir, (f"{class_name}.nii.gz", f"{class_name}.nii", f"{class_name}.npy"))
            if mask_path is None:
                continue
            mask = load_array_zyx(mask_path, dtype=np.uint8)
            if mask.shape != image_shape_zyx:
                raise ValueError(f"Mask shape {mask.shape} for {class_name} != image shape {image_shape_zyx}")
            combined[mask > 0] = class_id
        return combined

    raise FileNotFoundError(f"No label file or segmentations/ directory found for case {record.case_id}")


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
    """Return per-class ratios with background=0 so MONAI samples strictly over present foreground classes."""
    return [0.0, *(max(0.0, float(class_weights.get(c, 1.0))) if class_weights else 1.0 for c in range(1, num_classes))]


class TotalSegmentatorDataset(Dataset):
    """PyTorch Dataset for TotalSegmentator v3 3D CT patch training backed by MONAI transforms."""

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
        self.patch_size = patch_size if patch_size is not None else task_spec.patch_size
        self.fg_prob = float(fg_prob)
        self.normalize = bool(normalize)
        self.clip_bounds = clip_bounds if clip_bounds is not None else task_spec.clip_bounds
        self.mean = float(task_spec.mean if mean is None else mean)
        self.std = float(task_spec.std if std is None else std) or 1.0
        self.cache_in_memory = bool(cache_in_memory)
        self.cache_max_items = int(cache_max_items)
        self.patches_per_case = max(1, int(patches_per_case))
        self.samples_per_epoch = samples_per_epoch
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.volume_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

        weights = dict(task_spec.sampling_weights) if (use_weak_organ_weights and task_spec.sampling_weights) else None
        fg_ratios = build_fg_class_ratios(task_spec.num_classes, weights)

        prep_steps: list[Any] = []
        if self.normalize:
            low, high = float(self.clip_bounds[0]), float(self.clip_bounds[1])
            prep_steps.append(
                ScaleIntensityRanged(
                    keys="image",
                    a_min=low,
                    a_max=high,
                    b_min=(low - self.mean) / self.std,
                    b_max=(high - self.mean) / self.std,
                    clip=True,
                )
            )
        prep_steps.append(SpatialPadd(keys=["image", "label"], spatial_size=self.patch_size, mode="constant"))
        prep_steps.append(
            ClassesToIndicesd(keys="label", num_classes=task_spec.num_classes, max_samples_per_class=10_000)
        )
        self.prep_transform = Compose(prep_steps)
        self.fg_crop = RandCropByLabelClassesd(
            keys=["image", "label"],
            label_key="label",
            indices_key="label_cls_indices",
            spatial_size=self.patch_size,
            ratios=fg_ratios,
            num_classes=task_spec.num_classes,
            num_samples=1,
            allow_smaller=True,
            warn=False,
        )
        self.fg_crop.set_random_state(seed=seed)
        self.random_crop = RandSpatialCropd(keys=["image", "label"], roi_size=self.patch_size, random_size=False)
        self.random_crop.set_random_state(seed=seed + 1)

    def reshuffle(self, epoch: int) -> None:
        """Deterministically shuffle case order across all DDP ranks for the given epoch."""
        random.Random(self.seed + epoch).shuffle(self.cases)

    def __len__(self) -> int:
        if self.samples_per_epoch is not None:
            return int(self.samples_per_epoch)
        return len(self.cases) * self.patches_per_case

    def load_case_data(self, record: CaseRecord) -> dict[str, Any]:
        if record.case_id in self.volume_cache:
            self.volume_cache.move_to_end(record.case_id)
            return self.volume_cache[record.case_id]
        image = load_array_zyx(record.image_path, dtype=np.float32)
        label = load_case_label(record, self.task_spec, image.shape)
        item = self.prep_transform({"image": image[None], "label": label[None]})
        if self.cache_in_memory or self.cache_max_items > 0:
            self.volume_cache[record.case_id] = item
            if not self.cache_in_memory and len(self.volume_cache) > self.cache_max_items:
                self.volume_cache.popitem(last=False)
        return item

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        case_idx = (index // self.patches_per_case) % len(self.cases)
        item = self.load_case_data(self.cases[case_idx])
        has_fg = any(len(cls_idx) > 0 for cls_idx in item["label_cls_indices"][1:])
        if has_fg and float(self.rng.random()) < self.fg_prob:
            cropped = self.fg_crop(item)[0]
        else:
            cropped = self.random_crop(item)
        img = torch.as_tensor(np.ascontiguousarray(cropped["image"]), dtype=torch.float32)
        lbl = torch.as_tensor(np.ascontiguousarray(cropped["label"]), dtype=torch.long).squeeze(0)
        return img, lbl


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
    """Create a PyTorch DataLoader configured for FennecSeg 3D patch training."""
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True if persistent_workers is None else bool(persistent_workers)
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **kwargs)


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
    "build_fg_class_ratios",
    "compute_intensity_stats",
    "discover_totalseg_cases",
    "load_case_label",
    "load_task_spec",
    "load_tasks_yaml",
    "read_totalseg_meta",
]
