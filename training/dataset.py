"""Crop-first PyTorch Dataset and DataLoader utilities for TotalSegmentator v3 3D CT patches."""

import random
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from training.io import (
    compute_intensity_stats,
    extract_class_coords,
    load_array_zyx,
    load_case_label,
    load_nifti_mask_xyz,
    load_precomputed_coords,
)
from training.tasks import (
    DEFAULT_CLIP_BOUNDS,
    DEFAULT_FG_PROB,
    DEFAULT_MAX_COORDS_PER_CLASS,
    DEFAULT_PATCH_SIZE,
    DEFAULT_SPLIT_SEED,
    DEFAULT_TASKS_YAML,
    DEFAULT_VAL_HOLDOUT,
    CaseRecord,
    TaskSpec,
    discover_totalseg_cases,
    find_case_file,
    load_task_spec,
    load_tasks_yaml,
    read_totalseg_meta,
)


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
    z1, y1, x1 = min(d, z0 + pd), min(h, y0 + ph), min(w, x0 + pw)

    img_slice = np.array(image[z0:z1, y0:y1, x0:x1], dtype=np.float32, copy=True)
    lbl_slice = np.array(label[z0:z1, y0:y1, x0:x1], dtype=np.int64, copy=True)
    sd, sh, sw = img_slice.shape
    if sd == pd and sh == ph and sw == pw:
        return img_slice, lbl_slice

    pad_d, pad_h, pad_w = pd - sd, ph - sh, pw - sw
    pad_width = (
        (pad_d // 2, pad_d - pad_d // 2),
        (pad_h // 2, pad_h - pad_h // 2),
        (pad_w // 2, pad_w - pad_w // 2),
    )
    img_padded = np.pad(img_slice, pad_width, mode="constant", constant_values=float(air_fill))
    lbl_padded = np.pad(lbl_slice, pad_width, mode="constant", constant_values=0)
    return img_padded, lbl_padded


class TotalSegmentatorDataset(Dataset):
    """Fast crop-first PyTorch Dataset for TotalSegmentator v3 3D CT patch training."""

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
        max_z, max_y, max_x = max(0, shape[0] - pd), max(0, shape[1] - ph), max(0, shape[2] - pw)

        if fg_coords and float(self.rng.random()) < self.fg_prob:
            present_classes = list(fg_coords.keys())
            weights = np.asarray([self.fg_ratios[c] for c in present_classes], dtype=np.float64)
            weight_sum = float(weights.sum())
            probs = (weights / weight_sum) if weight_sum > 0.0 else None
            chosen_cls = int(present_classes[int(self.rng.choice(len(present_classes), p=probs))])
            cls_pts = fg_coords[chosen_cls]
            cz, cy, cx = (int(v) for v in cls_pts[int(self.rng.integers(0, cls_pts.shape[0]))])
            jz = int(self.rng.integers(-pd // 4, pd // 4 + 1))
            jy = int(self.rng.integers(-ph // 4, ph // 4 + 1))
            jx = int(self.rng.integers(-pw // 4, pw // 4 + 1))
            return (
                max(0, min(max_z, cz - pd // 2 + jz)),
                max(0, min(max_y, cy - ph // 2 + jy)),
                max(0, min(max_x, cx - pw // 2 + jx)),
            )

        return (
            int(self.rng.integers(0, max_z + 1)) if max_z > 0 else 0,
            int(self.rng.integers(0, max_y + 1)) if max_y > 0 else 0,
            int(self.rng.integers(0, max_x + 1)) if max_x > 0 else 0,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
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
    "DEFAULT_TASKS_YAML",
    "DEFAULT_VAL_HOLDOUT",
    "TaskSpec",
    "TotalSegmentatorDataset",
    "build_dataloader",
    "build_fg_class_ratios",
    "compute_intensity_stats",
    "crop_and_pad_patch",
    "discover_totalseg_cases",
    "extract_class_coords",
    "find_case_file",
    "load_array_zyx",
    "load_case_label",
    "load_nifti_mask_xyz",
    "load_precomputed_coords",
    "load_task_spec",
    "load_tasks_yaml",
    "read_totalseg_meta",
    "seed_dataloader_worker",
]
