"""Task YAML schema, case records, and TotalSegmentator v3 split discovery."""

import csv
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

DEFAULT_TASKS_YAML: Path = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"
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


__all__ = [
    "CaseRecord",
    "DEFAULT_CLIP_BOUNDS",
    "DEFAULT_FG_PROB",
    "DEFAULT_MAX_COORDS_PER_CLASS",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_TASKS_YAML",
    "DEFAULT_VAL_HOLDOUT",
    "TaskSpec",
    "discover_totalseg_cases",
    "find_case_file",
    "load_task_spec",
    "load_tasks_yaml",
    "read_totalseg_meta",
]
