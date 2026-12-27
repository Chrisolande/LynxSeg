from __future__ import annotations

import math
from collections.abc import Sequence

import cc3d
import numpy as np

DEFAULT_MIN_VOLUME_MM3_BY_TASK: dict[str, float] = {
    "abdomen14": 337.5,
    "spine26": 0.0,
    "thorax7": 0.0,
}


def get_default_min_volume_mm3(task: str) -> float:
    """Return the paper default physical-volume threshold (mm^3) for a task."""
    return float(DEFAULT_MIN_VOLUME_MM3_BY_TASK.get(task.lower(), 0.0))


def compute_min_voxels(min_volume_mm3: float, spacing: Sequence[float]) -> float:
    """Convert a physical volume threshold in mm^3 to a voxel count threshold."""
    if len(spacing) != 3:
        raise ValueError(f"Expected 3-element spacing, got {spacing!r}.")
    sx, sy, sz = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        raise ValueError(f"Voxel spacing values must be positive, got {spacing!r}.")
    return 0.0 if min_volume_mm3 <= 0.0 else float(min_volume_mm3) / (sx * sy * sz)


def filter_small_components(
    label_map: np.ndarray,
    spacing: Sequence[float],
    min_volume_mm3: float = 0.0,
    num_classes: int | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Remove 26-connected foreground components smaller than ``min_volume_mm3``."""
    if label_map.ndim != 3:
        raise ValueError(f"Expected a 3D label map, got shape {label_map.shape}.")
    out = label_map if in_place else np.array(label_map, copy=True)
    min_voxels = compute_min_voxels(min_volume_mm3, spacing)
    if min_voxels <= 0.0:
        return out

    threshold = math.ceil(min_voxels)
    if num_classes is not None and out.size > 0 and int(out.max()) >= int(num_classes):
        keep_extra = out >= int(num_classes)
        saved_extra = out[keep_extra].copy()
        out[keep_extra] = 0
        out = cc3d.dust(out, threshold=threshold, connectivity=26, in_place=True)
        out[keep_extra] = saved_extra
        return out

    return cc3d.dust(out, threshold=threshold, connectivity=26, in_place=in_place)


def keep_largest_component(
    label_map: np.ndarray,
    num_classes: int | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Retain only the largest 26-connected component per foreground class (ablation helper)."""
    if label_map.ndim != 3:
        raise ValueError(f"Expected a 3D label map, got shape {label_map.shape}.")
    out = label_map if in_place else np.array(label_map, copy=True)
    max_class = int(num_classes) - 1 if num_classes is not None else None
    for cls_id in np.unique(out):
        cid = int(cls_id)
        if cid < 1 or (max_class is not None and cid > max_class):
            continue
        mask = out == cid
        largest = cc3d.largest_k(mask, k=1, connectivity=26, binary_image=True)
        out[mask & ~largest] = 0
    return out


def postprocess_prediction(
    label_map: np.ndarray,
    spacing: Sequence[float],
    min_volume_mm3: float = 0.0,
    enabled: bool = True,
    num_classes: int | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Apply optional physical-volume small-component filtering to a prediction."""
    if not enabled or min_volume_mm3 <= 0.0:
        return label_map if in_place else np.array(label_map, copy=True)
    return filter_small_components(
        label_map=label_map,
        spacing=spacing,
        min_volume_mm3=min_volume_mm3,
        num_classes=num_classes,
        in_place=in_place,
    )
