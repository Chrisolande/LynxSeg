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
    if min_voxels <= 0.0 or out.size == 0:
        return out

    # Guard against floating-point representation noise (e.g. 100.00000000001 -> 101).
    threshold = max(1, math.ceil(min_voxels - 1e-9))

    # Crop cc3d.dust to tight nonzero bounding box to skip empty air on clinical grids.
    nz_z = np.flatnonzero(out.any(axis=(1, 2)))
    if nz_z.size == 0:
        return out
    z0, z1 = int(nz_z[0]), int(nz_z[-1]) + 1
    sub_z = out[z0:z1]
    nz_y = np.flatnonzero(sub_z.any(axis=(0, 2)))
    nz_x = np.flatnonzero(sub_z.any(axis=(0, 1)))
    y0, y1 = int(nz_y[0]), int(nz_y[-1]) + 1
    x0, x1 = int(nz_x[0]), int(nz_x[-1]) + 1
    crop = np.ascontiguousarray(out[z0:z1, y0:y1, x0:x1])

    if num_classes is not None and int(crop.max()) >= int(num_classes):
        keep_extra = crop >= int(num_classes)
        saved_extra = crop[keep_extra].copy()
        crop[keep_extra] = 0
        crop = cc3d.dust(crop, threshold=threshold, connectivity=26, in_place=True)
        crop[keep_extra] = saved_extra
    else:
        crop = cc3d.dust(crop, threshold=threshold, connectivity=26, in_place=True)

    out[z0:z1, y0:y1, x0:x1] = crop
    return out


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
