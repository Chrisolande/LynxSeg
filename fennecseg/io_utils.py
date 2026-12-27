from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PathLike = str | Path

NIFTI_SUFFIXES = (".nii.gz", ".nii")
SITK_SUFFIXES = (".nrrd", ".mha", ".mhd")


@dataclass
class VolumeGeometry:
    """Original on-disk geometry and orientation metadata for exact round-trip I/O."""

    source_format: str  # "nifti", "dicom", "nrrd", "mha", "mhd", "array"
    orig_shape_zyx: tuple[int, int, int]
    orig_affine_ras: np.ndarray  # 4x4 affine in RAS (X, Y, Z) index order
    orig_spacing_xyz: tuple[float, float, float]
    ras_shape_zyx: tuple[int, int, int]
    ras_affine_ras: np.ndarray  # 4x4 canonical RAS affine in (X, Y, Z) index order
    ras_spacing_xyz: tuple[float, float, float]
    ornt_to_ras: np.ndarray  # nibabel orientation transform (orig -> RAS) in XYZ
    ornt_from_ras: np.ndarray  # nibabel orientation transform (RAS -> orig) in XYZ
    sitk_origin: tuple[float, float, float] | None = None
    sitk_spacing: tuple[float, float, float] | None = None
    sitk_direction: tuple[float, ...] | None = None
    nifti_header: object | None = None
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def ras_spacing_zyx(self) -> tuple[float, float, float]:
        sx, sy, sz = self.ras_spacing_xyz
        return (sz, sy, sx)

    @property
    def orig_spacing_zyx(self) -> tuple[float, float, float]:
        sx, sy, sz = self.orig_spacing_xyz
        return (sz, sy, sx)


@dataclass
class VolumeData:
    """3D volume tensor in canonical RAS orientation with (Z, Y, X) axis order."""

    array: np.ndarray  # float32 in canonical RAS, shape (Z, Y, X)
    geometry: VolumeGeometry

    @property
    def spacing_xyz(self) -> tuple[float, float, float]:
        return self.geometry.ras_spacing_xyz

    @property
    def spacing_zyx(self) -> tuple[float, float, float]:
        return self.geometry.ras_spacing_zyx


def is_nifti_path(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(sfx) for sfx in NIFTI_SUFFIXES)


def is_sitk_path(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(sfx) for sfx in SITK_SUFFIXES)


def affine_lps_to_ras(affine_lps: np.ndarray) -> np.ndarray:
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ np.asarray(affine_lps, dtype=np.float64)


def affine_ras_to_lps(affine_ras: np.ndarray) -> np.ndarray:
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ np.asarray(affine_ras, dtype=np.float64)


def build_lps_affine_from_sitk(
    origin: Sequence[float],
    spacing: Sequence[float],
    direction: Sequence[float],
) -> np.ndarray:
    dir_mat = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    spacing_vec = np.asarray(spacing, dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = dir_mat * spacing_vec[np.newaxis, :]
    affine[:3, 3] = np.asarray(origin, dtype=np.float64)
    return affine


def spacing_from_affine(affine: np.ndarray) -> tuple[float, float, float]:
    norms = np.linalg.norm(affine[:3, :3], axis=0)
    return (float(norms[0]), float(norms[1]), float(norms[2]))


def numpy_ornt_to_ras(affine_ras: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-numpy fallback returning (ornt_to_ras, ornt_from_ras) of shape (3, 2)."""
    mat = np.asarray(affine_ras[:3, :3], dtype=np.float64)
    norms = np.linalg.norm(mat, axis=0)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit = mat / norms[np.newaxis, :]

    best_perm = (0, 1, 2)
    best_score = -1.0
    for perm in (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ):
        score = abs(unit[perm[0], 0]) + abs(unit[perm[1], 1]) + abs(unit[perm[2], 2])
        if score > best_score:
            best_score = score
            best_perm = perm

    ornt_to_ras = np.zeros((3, 2), dtype=np.float64)
    ornt_from_ras = np.zeros((3, 2), dtype=np.float64)
    for src_ax in range(3):
        dst_ax = best_perm[src_ax]
        sign = 1.0 if unit[dst_ax, src_ax] >= 0.0 else -1.0
        ornt_to_ras[dst_ax, 0] = float(src_ax)
        ornt_to_ras[dst_ax, 1] = sign
        ornt_from_ras[src_ax, 0] = float(dst_ax)
        ornt_from_ras[src_ax, 1] = sign
    return ornt_to_ras, ornt_from_ras


def numpy_apply_orientation(arr: np.ndarray, ornt: np.ndarray) -> np.ndarray:
    """Pure-numpy equivalent of nibabel.orientations.apply_orientation."""
    src_axes = [int(ornt[dst_ax, 0]) for dst_ax in range(3)]
    out = np.transpose(arr, src_axes)
    for dst_ax in range(3):
        if ornt[dst_ax, 1] < 0:
            out = np.flip(out, axis=dst_ax)
    return out


def numpy_inv_ornt_aff(ornt_to_ras: np.ndarray, shape_xyz: tuple[int, int, int]) -> np.ndarray:
    """Pure-numpy equivalent of nibabel.orientations.inv_ornt_aff."""
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = 0.0
    for dst_ax in range(3):
        src_ax = int(ornt_to_ras[dst_ax, 0])
        sign = float(ornt_to_ras[dst_ax, 1])
        aff[src_ax, dst_ax] = sign
        if sign < 0.0:
            aff[src_ax, 3] = float(shape_xyz[src_ax] - 1)
    return aff


def compute_ornt_transforms(affine_ras: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        import nibabel as nib
    except ImportError:
        return numpy_ornt_to_ras(affine_ras)

    orig_ornt = nib.orientations.io_orientation(affine_ras)
    ras_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    ornt_to_ras = nib.orientations.ornt_transform(orig_ornt, ras_ornt)
    ornt_from_ras = nib.orientations.ornt_transform(ras_ornt, orig_ornt)
    return ornt_to_ras, ornt_from_ras


def compute_ras_affine(affine_ras: np.ndarray, shape_xyz: tuple[int, int, int], ornt_to_ras: np.ndarray) -> np.ndarray:
    try:
        import nibabel as nib
    except ImportError:
        inv_affine_shift = numpy_inv_ornt_aff(ornt_to_ras, shape_xyz)
        return np.asarray(affine_ras, dtype=np.float64) @ inv_affine_shift

    inv_affine_shift = nib.orientations.inv_ornt_aff(ornt_to_ras, shape_xyz)
    return np.asarray(affine_ras, dtype=np.float64) @ inv_affine_shift


def reorient_to_ras(
    data_xyz: np.ndarray,
    affine_ras: np.ndarray,
    source_format: str = "array",
    sitk_origin: tuple[float, float, float] | None = None,
    sitk_spacing: tuple[float, float, float] | None = None,
    sitk_direction: tuple[float, ...] | None = None,
    nifti_header: object | None = None,
    dtype: np.dtype | None = np.float32,
) -> VolumeData:
    """Reorient an (X, Y, Z) array + RAS affine to canonical RAS (Z, Y, X)."""
    try:
        import nibabel as nib
    except ImportError:
        nib = None

    arr_xyz = np.asarray(data_xyz)
    if arr_xyz.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {arr_xyz.shape}")

    affine_ras = np.asarray(affine_ras, dtype=np.float64)
    orig_shape_xyz = (int(arr_xyz.shape[0]), int(arr_xyz.shape[1]), int(arr_xyz.shape[2]))
    orig_shape_zyx = (orig_shape_xyz[2], orig_shape_xyz[1], orig_shape_xyz[0])
    orig_spacing_xyz = spacing_from_affine(affine_ras)

    ornt_to_ras, ornt_from_ras = compute_ornt_transforms(affine_ras)
    if nib is not None:
        ras_xyz = nib.orientations.apply_orientation(arr_xyz, ornt_to_ras)
    else:
        ras_xyz = numpy_apply_orientation(arr_xyz, ornt_to_ras)
    ras_affine = compute_ras_affine(affine_ras, orig_shape_xyz, ornt_to_ras)
    ras_spacing_xyz = spacing_from_affine(ras_affine)

    ras_zyx = np.ascontiguousarray(np.transpose(ras_xyz, (2, 1, 0)))
    if dtype is not None:
        ras_zyx = ras_zyx.astype(dtype, copy=False)

    ras_shape_zyx = (int(ras_zyx.shape[0]), int(ras_zyx.shape[1]), int(ras_zyx.shape[2]))
    geometry = VolumeGeometry(
        source_format=source_format,
        orig_shape_zyx=orig_shape_zyx,
        orig_affine_ras=affine_ras.copy(),
        orig_spacing_xyz=orig_spacing_xyz,
        ras_shape_zyx=ras_shape_zyx,
        ras_affine_ras=ras_affine.copy(),
        ras_spacing_xyz=ras_spacing_xyz,
        ornt_to_ras=ornt_to_ras,
        ornt_from_ras=ornt_from_ras,
        sitk_origin=sitk_origin,
        sitk_spacing=sitk_spacing,
        sitk_direction=sitk_direction,
        nifti_header=nifti_header,
    )
    return VolumeData(array=ras_zyx, geometry=geometry)


def reorient_from_ras(ras_zyx: np.ndarray, geometry: VolumeGeometry) -> np.ndarray:
    """Restore a canonical RAS (Z, Y, X) array back to the original (Z, Y, X) grid."""
    try:
        import nibabel as nib
    except ImportError:
        nib = None

    arr_zyx = np.asarray(ras_zyx)
    if arr_zyx.shape != geometry.ras_shape_zyx:
        raise ValueError(
            f"Shape mismatch in reorient_from_ras: expected {geometry.ras_shape_zyx}, got {arr_zyx.shape}"
        )
    ras_xyz = np.transpose(arr_zyx, (2, 1, 0))
    if nib is not None:
        orig_xyz = nib.orientations.apply_orientation(ras_xyz, geometry.ornt_from_ras)
    else:
        orig_xyz = numpy_apply_orientation(ras_xyz, geometry.ornt_from_ras)
    orig_zyx = np.ascontiguousarray(np.transpose(orig_xyz, (2, 1, 0)))
    if orig_zyx.shape != geometry.orig_shape_zyx:
        raise ValueError(
            f"Restored shape mismatch: expected {geometry.orig_shape_zyx}, got {orig_zyx.shape}"
        )
    return orig_zyx


def select_largest_dicom_series(dicom_dir: Path) -> tuple[str, list[str]]:
    """Discover DICOM series inside a folder and return (series_uid, sorted_file_names)."""
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
    if not series_ids:
        raise FileNotFoundError(f"No DICOM series found in directory: {dicom_dir}")

    best_uid = ""
    best_files: list[str] = []
    for uid in series_ids:
        files = list(reader.GetGDCMSeriesFileNames(str(dicom_dir), uid))
        if len(files) > len(best_files):
            best_uid = uid
            best_files = files
    if not best_files:
        raise FileNotFoundError(f"DICOM series found in {dicom_dir}, but none contained readable files.")
    return best_uid, best_files


def read_nifti(path: Path) -> VolumeData:
    import nibabel as nib

    img = nib.load(str(path))
    data_xyz = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    affine_ras = np.asarray(img.affine, dtype=np.float64)
    return reorient_to_ras(
        data_xyz=data_xyz,
        affine_ras=affine_ras,
        source_format="nifti",
        nifti_header=img.header.copy(),
        dtype=np.float32,
    )


def read_sitk_image(img: object, source_format: str) -> VolumeData:
    import SimpleITK as sitk

    if not isinstance(img, sitk.Image):
        raise TypeError(f"Expected SimpleITK.Image, got {type(img)}")

    img_f32 = sitk.Cast(img, sitk.sitkFloat32)
    arr_zyx = sitk.GetArrayFromImage(img_f32)
    data_xyz = np.transpose(arr_zyx, (2, 1, 0))

    origin = tuple(float(v) for v in img.GetOrigin())
    spacing = tuple(float(v) for v in img.GetSpacing())
    direction = tuple(float(v) for v in img.GetDirection())

    affine_lps = build_lps_affine_from_sitk(origin, spacing, direction)
    affine_ras = affine_lps_to_ras(affine_lps)
    return reorient_to_ras(
        data_xyz=data_xyz,
        affine_ras=affine_ras,
        source_format=source_format,
        sitk_origin=origin,
        sitk_spacing=spacing,
        sitk_direction=direction,
        dtype=np.float32,
    )


def read_dicom_series(dicom_dir: Path) -> VolumeData:
    import SimpleITK as sitk

    series_uid, file_names = select_largest_dicom_series(dicom_dir)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(file_names)
    img = reader.Execute()
    vol = read_sitk_image(img, source_format="dicom")
    vol.geometry.extra["series_uid"] = series_uid
    vol.geometry.extra["num_slices"] = len(file_names)
    return vol


def read_volume(path: PathLike) -> VolumeData:
    """Load a 3D CT volume (NIfTI, DICOM directory, NRRD, or MHA/MHD) in canonical RAS (Z, Y, X)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")

    if p.is_dir():
        return read_dicom_series(p)

    if is_nifti_path(p):
        return read_nifti(p)

    if is_sitk_path(p):
        import SimpleITK as sitk

        img = sitk.ReadImage(str(p))
        ext = p.suffix.lower().lstrip(".")
        return read_sitk_image(img, source_format=ext)

    raise ValueError(
        f"Unsupported input format for {p}. Expected .nii/.nii.gz, .nrrd, .mha/.mhd, or a DICOM directory."
    )


def remap_labels(label_map: np.ndarray, ts_label_map: Mapping[int, int]) -> np.ndarray:
    """Remap integer model label IDs to external label IDs (e.g. TotalSegmentator IDs)."""
    src = np.asarray(label_map)
    max_id = int(src.max()) if src.size > 0 else 0
    max_mapped = max((int(v) for v in ts_label_map.values()), default=max_id)
    out_dtype = np.uint8 if max(max_id, max_mapped) <= 255 else np.uint16

    lut_size = max(max_id, max((int(k) for k in ts_label_map.keys()), default=0)) + 1
    lut = np.zeros(lut_size, dtype=out_dtype)
    for idx in range(lut_size):
        lut[idx] = int(ts_label_map.get(idx, idx))
    return lut[src.astype(np.int64, copy=False)]


def strip_known_suffix(path: Path) -> str:
    name = path.name
    low = name.lower()
    for sfx in (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd"):
        if low.endswith(sfx):
            return name[: -len(sfx)]
    return path.stem


def save_nifti_orig_grid(data_orig_zyx: np.ndarray, geometry: VolumeGeometry, out_path: Path) -> Path:
    import nibabel as nib

    data_xyz = np.ascontiguousarray(np.transpose(data_orig_zyx, (2, 1, 0)))
    out_dtype = np.uint8 if (data_xyz.min() >= 0 and data_xyz.max() <= 255 and np.issubdtype(data_xyz.dtype, np.integer)) else data_xyz.dtype
    data_xyz = data_xyz.astype(out_dtype, copy=False)

    header = geometry.nifti_header.copy() if geometry.nifti_header is not None else nib.Nifti1Header()
    header.set_data_dtype(data_xyz.dtype)
    header["scl_slope"] = 1.0
    header["scl_inter"] = 0.0
    img = nib.Nifti1Image(data_xyz, geometry.orig_affine_ras, header=header)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(out_path))
    return out_path


def save_sitk_orig_grid(data_orig_zyx: np.ndarray, geometry: VolumeGeometry, out_path: Path) -> Path:
    import SimpleITK as sitk

    out_dtype = np.uint8 if (data_orig_zyx.min() >= 0 and data_orig_zyx.max() <= 255 and np.issubdtype(data_orig_zyx.dtype, np.integer)) else data_orig_zyx.dtype
    arr_zyx = np.ascontiguousarray(data_orig_zyx.astype(out_dtype, copy=False))
    img = sitk.GetImageFromArray(arr_zyx)

    if geometry.sitk_origin is not None and geometry.sitk_spacing is not None and geometry.sitk_direction is not None:
        img.SetOrigin(geometry.sitk_origin)
        img.SetSpacing(geometry.sitk_spacing)
        img.SetDirection(geometry.sitk_direction)
    else:
        affine_lps = affine_ras_to_lps(geometry.orig_affine_ras)
        spacing = spacing_from_affine(affine_lps)
        dir_mat = affine_lps[:3, :3] / np.asarray(spacing, dtype=np.float64)[np.newaxis, :]
        img.SetOrigin(tuple(float(v) for v in affine_lps[:3, 3]))
        img.SetSpacing(spacing)
        img.SetDirection(tuple(float(v) for v in dir_mat.reshape(-1)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_path))
    return out_path


def save_array_orig_grid(data_orig_zyx: np.ndarray, geometry: VolumeGeometry, out_path: Path) -> Path:
    if is_sitk_path(out_path):
        return save_sitk_orig_grid(data_orig_zyx, geometry, out_path)
    return save_nifti_orig_grid(data_orig_zyx, geometry, out_path)


def save_segmentation(
    label_map_ras_zyx: np.ndarray,
    geometry: VolumeGeometry,
    output_path: PathLike,
    label_names: Mapping[int, str] | None = None,
    ts_label_map: Mapping[int, int] | None = None,
    use_ts_labels: bool = False,
    split_files: bool = False,
) -> list[Path]:
    """Save a canonical RAS (Z, Y, X) segmentation back in the input grid and orientation.

    When `split_files=True`, writes one binary mask file per foreground structure into
    `output_path` (treated as a directory if it has no known image suffix).
    """
    out_path = Path(output_path)
    orig_labels = reorient_from_ras(label_map_ras_zyx, geometry)

    if split_files:
        if is_nifti_path(out_path) or is_sitk_path(out_path):
            out_dir = out_path.parent / strip_known_suffix(out_path)
            ext = out_path.name[len(strip_known_suffix(out_path)) :]
        else:
            out_dir = out_path
            ext = ".nii.gz"
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        if label_names:
            items = sorted((int(k), str(v)) for k, v in label_names.items() if int(k) > 0)
        else:
            unique_ids = [int(v) for v in np.unique(orig_labels) if int(v) > 0]
            items = [(cid, f"label_{cid}") for cid in unique_ids]

        for cid, name in items:
            mask = (orig_labels == cid).astype(np.uint8)
            file_path = out_dir / f"{name}{ext}"
            save_array_orig_grid(mask, geometry, file_path)
            written.append(file_path)
        return written

    if use_ts_labels and ts_label_map:
        orig_labels = remap_labels(orig_labels, ts_label_map)
    elif np.issubdtype(orig_labels.dtype, np.integer) and orig_labels.max(initial=0) <= 255:
        orig_labels = orig_labels.astype(np.uint8, copy=False)

    if not (is_nifti_path(out_path) or is_sitk_path(out_path)):
        out_path = out_path.with_suffix(".nii.gz")
    save_array_orig_grid(orig_labels, geometry, out_path)
    return [out_path]
