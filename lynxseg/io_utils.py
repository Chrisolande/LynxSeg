from __future__ import annotations

import gzip
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

try:
    from isal import igzip as FAST_GZIP
except ImportError:
    FAST_GZIP = None

PathLike = str | Path

NIFTI_SUFFIXES = (".nii.gz", ".nii")
SITK_SUFFIXES = (".nrrd", ".mha", ".mhd")
LPS_RAS_FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])
RAS_ORNT = nib.orientations.axcodes2ornt(("R", "A", "S"))


@dataclass
class VolumeGeometry:
    """Original on-disk geometry and orientation metadata for exact round-trip I/O."""

    source_format: str
    orig_shape_zyx: tuple[int, int, int]
    orig_affine_ras: np.ndarray
    orig_spacing_xyz: tuple[float, float, float]
    ras_shape_zyx: tuple[int, int, int]
    ras_affine_ras: np.ndarray
    ras_spacing_xyz: tuple[float, float, float]
    ornt_to_ras: np.ndarray
    ornt_from_ras: np.ndarray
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

    array: np.ndarray
    geometry: VolumeGeometry

    @property
    def spacing_xyz(self) -> tuple[float, float, float]:
        return self.geometry.ras_spacing_xyz

    @property
    def spacing_zyx(self) -> tuple[float, float, float]:
        return self.geometry.ras_spacing_zyx


def is_nifti_path(path: Path) -> bool:
    return path.name.lower().endswith(NIFTI_SUFFIXES)


def is_sitk_path(path: Path) -> bool:
    return path.name.lower().endswith(SITK_SUFFIXES)


def affine_lps_to_ras(affine_lps: np.ndarray) -> np.ndarray:
    return LPS_RAS_FLIP @ np.asarray(affine_lps, dtype=np.float64)


def affine_ras_to_lps(affine_ras: np.ndarray) -> np.ndarray:
    return LPS_RAS_FLIP @ np.asarray(affine_ras, dtype=np.float64)


def build_lps_affine_from_sitk(
    origin: Sequence[float],
    spacing: Sequence[float],
    direction: Sequence[float],
) -> np.ndarray:
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.asarray(direction, dtype=np.float64).reshape(3, 3) * np.asarray(spacing, dtype=np.float64)
    affine[:3, 3] = np.asarray(origin, dtype=np.float64)
    return affine


def spacing_from_affine(affine: np.ndarray) -> tuple[float, float, float]:
    norms = np.linalg.norm(affine[:3, :3], axis=0)
    return (float(norms[0]), float(norms[1]), float(norms[2]))


def compute_ornt_transforms(affine_ras: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    orig_ornt = nib.orientations.io_orientation(affine_ras)
    return (
        nib.orientations.ornt_transform(orig_ornt, RAS_ORNT),
        nib.orientations.ornt_transform(RAS_ORNT, orig_ornt),
    )


def compute_ras_affine(
    affine_ras: np.ndarray,
    shape_xyz: tuple[int, int, int],
    ornt_to_ras: np.ndarray,
) -> np.ndarray:
    return np.asarray(affine_ras, dtype=np.float64) @ nib.orientations.inv_ornt_aff(ornt_to_ras, shape_xyz)


IDENTITY_ORNT = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]], dtype=np.float64)


def is_identity_ornt(ornt: np.ndarray) -> bool:
    return bool(np.array_equal(ornt, IDENTITY_ORNT))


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
    arr_xyz = np.asarray(data_xyz)
    if arr_xyz.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {arr_xyz.shape}")

    affine_ras = np.asarray(affine_ras, dtype=np.float64)
    orig_shape_xyz = (int(arr_xyz.shape[0]), int(arr_xyz.shape[1]), int(arr_xyz.shape[2]))
    ornt_to_ras, ornt_from_ras = compute_ornt_transforms(affine_ras)
    ras_xyz = arr_xyz if is_identity_ornt(ornt_to_ras) else nib.orientations.apply_orientation(arr_xyz, ornt_to_ras)
    ras_affine = affine_ras.copy() if is_identity_ornt(ornt_to_ras) else compute_ras_affine(affine_ras, orig_shape_xyz, ornt_to_ras)

    # Fortran-contiguous (X, Y, Z) transposed to (Z, Y, X) is already C-contiguous (zero copy).
    ras_zyx = np.transpose(ras_xyz, (2, 1, 0))
    if not ras_zyx.flags.c_contiguous:
        ras_zyx = np.ascontiguousarray(ras_zyx)
    if dtype is not None and ras_zyx.dtype != np.dtype(dtype):
        ras_zyx = ras_zyx.astype(dtype, copy=False)

    geometry = VolumeGeometry(
        source_format=source_format,
        orig_shape_zyx=(orig_shape_xyz[2], orig_shape_xyz[1], orig_shape_xyz[0]),
        orig_affine_ras=affine_ras.copy(),
        orig_spacing_xyz=spacing_from_affine(affine_ras),
        ras_shape_zyx=(int(ras_zyx.shape[0]), int(ras_zyx.shape[1]), int(ras_zyx.shape[2])),
        ras_affine_ras=ras_affine.copy(),
        ras_spacing_xyz=spacing_from_affine(ras_affine),
        ornt_to_ras=ornt_to_ras,
        ornt_from_ras=ornt_from_ras,
        sitk_origin=sitk_origin,
        sitk_spacing=sitk_spacing,
        sitk_direction=sitk_direction,
        nifti_header=nifti_header,
    )
    return VolumeData(array=ras_zyx, geometry=geometry)


def reorient_from_ras_to_xyz(ras_zyx: np.ndarray, geometry: VolumeGeometry) -> np.ndarray:
    """Restore a canonical RAS (Z, Y, X) array directly to original (X, Y, Z) order."""
    arr_zyx = np.asarray(ras_zyx)
    if arr_zyx.shape != geometry.ras_shape_zyx:
        raise ValueError(
            f"Shape mismatch in reorient_from_ras: expected {geometry.ras_shape_zyx}, got {arr_zyx.shape}"
        )
    ras_xyz = np.transpose(arr_zyx, (2, 1, 0))
    orig_xyz = ras_xyz if is_identity_ornt(geometry.ornt_from_ras) else nib.orientations.apply_orientation(ras_xyz, geometry.ornt_from_ras)
    expected_xyz = (geometry.orig_shape_zyx[2], geometry.orig_shape_zyx[1], geometry.orig_shape_zyx[0])
    if orig_xyz.shape != expected_xyz:
        raise ValueError(f"Restored shape mismatch: expected {expected_xyz}, got {orig_xyz.shape}")
    return orig_xyz


def reorient_from_ras(ras_zyx: np.ndarray, geometry: VolumeGeometry) -> np.ndarray:
    """Restore a canonical RAS (Z, Y, X) array back to the original (Z, Y, X) grid."""
    orig_xyz = reorient_from_ras_to_xyz(ras_zyx, geometry)
    orig_zyx = np.transpose(orig_xyz, (2, 1, 0))
    if not orig_zyx.flags.c_contiguous:
        orig_zyx = np.ascontiguousarray(orig_zyx)
    return orig_zyx


def select_largest_dicom_series(dicom_dir: Path) -> tuple[str, list[str]]:
    """Discover DICOM series inside a folder and return (series_uid, sorted_file_names)."""
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
    if not series_ids:
        raise FileNotFoundError(f"No DICOM series found in directory: {dicom_dir}")
    best_uid, best_files = max(
        ((uid, list(reader.GetGDCMSeriesFileNames(str(dicom_dir), uid))) for uid in series_ids),
        key=lambda item: len(item[1]),
    )
    if not best_files:
        raise FileNotFoundError(f"DICOM series found in {dicom_dir}, but none contained readable files.")
    return best_uid, best_files


def load_nifti_image(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI image using Intel ISA-L fast gzip decompression when available."""
    if path.name.lower().endswith(".gz") and FAST_GZIP is not None:
        raw_bytes = path.read_bytes()
        nii_bytes = FAST_GZIP.decompress(raw_bytes)
        return nib.Nifti1Image.from_bytes(nii_bytes)
    return nib.load(str(path))


def read_nifti(path: Path, dtype: np.dtype | None = np.float32) -> VolumeData:
    img = load_nifti_image(path)
    dataobj = img.dataobj
    slope = getattr(dataobj, "slope", 1.0)
    inter = getattr(dataobj, "inter", 0.0)
    no_scaling = (slope is None or slope == 1.0) and (inter is None or inter == 0.0)
    target_dtype = np.dtype(dtype) if dtype is not None else np.dtype(np.float32)
    if no_scaling and hasattr(dataobj, "get_unscaled"):
        raw = np.asarray(dataobj.get_unscaled())
        if raw.ndim == 4 and raw.shape[-1] == 1:
            raw = raw[..., 0]
        data_xyz = raw.astype(target_dtype, copy=False)
    else:
        data_xyz = np.asarray(img.get_fdata(dtype=np.float32), dtype=target_dtype)
        if data_xyz.ndim == 4 and data_xyz.shape[-1] == 1:
            data_xyz = data_xyz[..., 0]
    return reorient_to_ras(
        data_xyz=data_xyz,
        affine_ras=np.asarray(img.affine, dtype=np.float64),
        source_format="nifti",
        nifti_header=img.header.copy(),
        dtype=target_dtype,
    )


def read_sitk_image(img: object, source_format: str) -> VolumeData:
    if not isinstance(img, sitk.Image):
        raise TypeError(f"Expected SimpleITK.Image, got {type(img)}")
    arr_zyx = sitk.GetArrayFromImage(sitk.Cast(img, sitk.sitkFloat32))
    origin = tuple(float(v) for v in img.GetOrigin())
    spacing = tuple(float(v) for v in img.GetSpacing())
    direction = tuple(float(v) for v in img.GetDirection())
    affine_ras = affine_lps_to_ras(build_lps_affine_from_sitk(origin, spacing, direction))
    return reorient_to_ras(
        data_xyz=np.transpose(arr_zyx, (2, 1, 0)),
        affine_ras=affine_ras,
        source_format=source_format,
        sitk_origin=origin,
        sitk_spacing=spacing,
        sitk_direction=direction,
        dtype=np.float32,
    )


def read_dicom_series(dicom_dir: Path) -> VolumeData:
    series_uid, file_names = select_largest_dicom_series(dicom_dir)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(file_names)
    vol = read_sitk_image(reader.Execute(), source_format="dicom")
    vol.geometry.extra["series_uid"] = series_uid
    vol.geometry.extra["num_slices"] = len(file_names)
    return vol


def read_volume(path: PathLike, dtype: np.dtype | None = np.float32) -> VolumeData:
    """Load a 3D CT volume (NIfTI, DICOM directory, NRRD, or MHA/MHD) in canonical RAS (Z, Y, X)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    if p.is_dir():
        return read_dicom_series(p)
    if is_nifti_path(p):
        return read_nifti(p, dtype=dtype)
    if is_sitk_path(p):
        return read_sitk_image(sitk.ReadImage(str(p)), source_format=p.suffix.lower().lstrip("."))
    raise ValueError(
        f"Unsupported input format for {p}. Expected .nii/.nii.gz, .nrrd, .mha/.mhd, or a DICOM directory."
    )


def remap_labels(label_map: np.ndarray, ts_label_map: Mapping[int, int]) -> np.ndarray:
    """Remap integer model label IDs to external label IDs (e.g. TotalSegmentator IDs)."""
    src = np.asarray(label_map)
    max_id = int(src.max()) if src.size > 0 else 0
    max_mapped = max((int(v) for v in ts_label_map.values()), default=max_id)
    out_dtype = np.uint8 if max(max_id, max_mapped) <= 255 else np.uint16
    lut_size = max(max_id, max((int(k) for k in ts_label_map), default=0)) + 1
    lut = np.arange(lut_size, dtype=out_dtype)
    for k, v in ts_label_map.items():
        lut[int(k)] = int(v)
    # Index directly with integer arrays (uint8/uint16/int16/...) to avoid 8x int64 RAM spike.
    idx = src if np.issubdtype(src.dtype, np.integer) else src.astype(np.int32, copy=False)
    return lut[idx]


def strip_known_suffix(path: Path) -> str:
    name, low = path.name, path.name.lower()
    for sfx in (*NIFTI_SUFFIXES, *SITK_SUFFIXES):
        if low.endswith(sfx):
            return name[: -len(sfx)]
    return path.stem


def compact_int_dtype(arr: np.ndarray) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.integer) and arr.min(initial=0) >= 0 and arr.max(initial=0) <= 255:
        return arr.astype(np.uint8, copy=False)
    return arr


def write_nifti_image(nimg: nib.Nifti1Image, out_path: Path, compresslevel: int = 1) -> Path:
    """Save a NIfTI image using fast gzip level 1 (or python-isal) for .nii.gz files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.name.lower().endswith(".nii.gz"):
        opener = FAST_GZIP.open if FAST_GZIP is not None else gzip.open
        with opener(out_path, "wb", compresslevel=compresslevel) as gz:
            nimg.to_file_map({"image": nib.fileholders.FileHolder(fileobj=gz)})
    else:
        nib.save(nimg, str(out_path))
    return out_path


def save_nifti_orig_grid(data_orig_zyx: np.ndarray, geometry: VolumeGeometry, out_path: Path) -> Path:
    data_xyz = compact_int_dtype(np.transpose(data_orig_zyx, (2, 1, 0)))
    if not data_xyz.flags.f_contiguous:
        data_xyz = np.asfortranarray(data_xyz)
    header = geometry.nifti_header.copy() if geometry.nifti_header is not None else nib.Nifti1Header()
    header.set_data_dtype(data_xyz.dtype)
    header["scl_slope"] = 1.0
    header["scl_inter"] = 0.0
    return write_nifti_image(nib.Nifti1Image(data_xyz, geometry.orig_affine_ras, header=header), out_path)


def save_sitk_orig_grid(data_orig_zyx: np.ndarray, geometry: VolumeGeometry, out_path: Path) -> Path:
    img = sitk.GetImageFromArray(np.ascontiguousarray(compact_int_dtype(data_orig_zyx)))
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
    return save_sitk_orig_grid(data_orig_zyx, geometry, out_path) if is_sitk_path(out_path) else save_nifti_orig_grid(data_orig_zyx, geometry, out_path)


def save_segmentation(
    label_map_ras_zyx: np.ndarray,
    geometry: VolumeGeometry,
    output_path: PathLike,
    label_names: Mapping[int, str] | None = None,
    ts_label_map: Mapping[int, int] | None = None,
    use_ts_labels: bool = False,
    split_files: bool = False,
) -> list[Path]:
    """Save a canonical RAS (Z, Y, X) segmentation back in the input grid and orientation."""
    out_path = Path(output_path)
    orig_labels = reorient_from_ras(label_map_ras_zyx, geometry)

    if split_files:
        if is_nifti_path(out_path) or is_sitk_path(out_path):
            stem = strip_known_suffix(out_path)
            out_dir, ext = out_path.parent / stem, out_path.name[len(stem) :]
        else:
            out_dir, ext = out_path, ".nii.gz"
        out_dir.mkdir(parents=True, exist_ok=True)
        items = (
            sorted((int(k), str(v)) for k, v in label_names.items() if int(k) > 0)
            if label_names
            else [(int(v), f"label_{int(v)}") for v in np.unique(orig_labels) if int(v) > 0]
        )
        return [
            save_array_orig_grid((orig_labels == cid).astype(np.uint8), geometry, out_dir / f"{name}{ext}")
            for cid, name in items
        ]

    if use_ts_labels and ts_label_map:
        orig_labels = remap_labels(orig_labels, ts_label_map)
    else:
        orig_labels = compact_int_dtype(orig_labels)
    if not (is_nifti_path(out_path) or is_sitk_path(out_path)):
        out_path = out_path.with_suffix(".nii.gz")
    save_array_orig_grid(orig_labels, geometry, out_path)
    return [out_path]
