from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:
    import cc3d

    HAS_CC3D = True
except ImportError:
    cc3d = None
    HAS_CC3D = False


DEFAULT_MIN_VOLUME_MM3_BY_TASK: dict[str, float] = {
    "abdomen14": 337.5,
    "spine26": 0.0,
    "thorax7": 0.0,
}

CONNECTIVITY_26_STRUCTURE = np.ones((3, 3, 3), dtype=np.int8)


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
    if min_volume_mm3 <= 0.0:
        return 0.0
    return float(min_volume_mm3) / (sx * sy * sz)


def connected_components_26(binary_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Run 26-connectivity 3D connected-component labeling on a binary mask."""
    if binary_mask.ndim != 3:
        raise ValueError(f"Expected a 3D binary mask, got shape {binary_mask.shape}.")
    mask_bool = np.asarray(binary_mask, dtype=bool)
    if not mask_bool.any():
        return np.zeros(mask_bool.shape, dtype=np.int32), 0

    if HAS_CC3D and cc3d is not None:
        labeled, num_features = cc3d.connected_components(
            mask_bool,
            connectivity=26,
            return_N=True,
        )
        return labeled, int(num_features)

    from scipy import ndimage

    labeled, num_features = ndimage.label(mask_bool, structure=CONNECTIVITY_26_STRUCTURE)
    return labeled, int(num_features)


def get_foreground_classes(
    label_map: np.ndarray,
    num_classes: int | None = None,
) -> list[int]:
    """Return sorted foreground class IDs present in ``label_map``."""
    if num_classes is not None:
        max_class = int(num_classes) - 1
        if max_class < 1:
            return []
        present = np.unique(label_map)
        return [int(c) for c in present if 1 <= int(c) <= max_class]
    present = np.unique(label_map)
    return [int(c) for c in present if int(c) >= 1]


def filter_small_components(
    label_map: np.ndarray,
    spacing: Sequence[float],
    min_volume_mm3: float = 0.0,
    num_classes: int | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Remove 26-connected foreground components smaller than ``min_volume_mm3``.

    Components with voxel count strictly less than ``min_volume_mm3 / (sx * sy * sz)``
    are zeroed out. Multiple valid components per class are always preserved
    (never enforces keep-largest-only).
    """
    if label_map.ndim != 3:
        raise ValueError(f"Expected a 3D label map, got shape {label_map.shape}.")

    out = label_map if in_place else np.array(label_map, copy=True)
    if min_volume_mm3 <= 0.0:
        return out

    min_voxels = compute_min_voxels(min_volume_mm3, spacing)
    if min_voxels <= 0.0:
        return out

    classes = get_foreground_classes(out, num_classes=num_classes)
    for cls_id in classes:
        mask = out == cls_id
        if not mask.any():
            continue
        labeled, num_features = connected_components_26(mask)
        if num_features == 0:
            continue
        counts = np.bincount(labeled.ravel())
        remove_ids = counts < min_voxels
        remove_ids[0] = False
        if remove_ids.any():
            out[remove_ids[labeled]] = 0

    return out


def keep_largest_component(
    label_map: np.ndarray,
    num_classes: int | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Retain only the largest 26-connected component per foreground class.

    Provided strictly for ablation experiments (e.g., demonstrating why
    keep-largest-only hurts ``spine26`` compared with physical-volume filtering).
    """
    if label_map.ndim != 3:
        raise ValueError(f"Expected a 3D label map, got shape {label_map.shape}.")

    out = label_map if in_place else np.array(label_map, copy=True)
    classes = get_foreground_classes(out, num_classes=num_classes)
    for cls_id in classes:
        mask = out == cls_id
        if not mask.any():
            continue
        labeled, num_features = connected_components_26(mask)
        if num_features <= 1:
            continue
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        largest_id = int(np.argmax(counts))
        out[mask & (labeled != largest_id)] = 0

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
