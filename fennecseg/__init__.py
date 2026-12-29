"""FennecSeg: Compact 3D CT segmentation models and GPU-resident inference."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from fennecseg.inference import (
    InferenceConfig,
    apply_presence_lut_gating,
    compile_for_streaming,
    predict_array,
    predict_volume,
    streaming_feature_ring_inference,
    supports_feature_ring_streaming,
)
from fennecseg.io_utils import VolumeData, VolumeGeometry, read_volume, save_segmentation
from fennecseg.losses import (
    DEFAULT_DS_WEIGHTS,
    DEFAULT_TUBULAR_CLASSES_BY_TASK,
    AsymmetricUnifiedFocalLoss,
    CWDLoss3D,
    DiceCELoss,
    LynxSegCompositeLoss,
    PresentClassSoftDiceLoss,
    SoftClDice3DLoss,
)
from fennecseg.lynxseg import (
    GRN3D,
    LYNXSEG_PRESETS,
    FastResBlock3D,
    FastUpBlock3D,
    LynxSeg3D,
    LynxSegOutputs,
    build_lynxseg,
    upkern_load_state_dict,
)
from fennecseg.model import (
    DEFAULT_BLOCKS_PER_STAGE,
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    BasicResidualBlock3D,
    DecoderStage3D,
    ResidualEncoderUNet3D,
    count_parameters,
    load_warm_start_weights,
)
from fennecseg.postprocess import (
    DEFAULT_MIN_VOLUME_MM3_BY_TASK,
    compute_min_voxels,
    filter_small_components,
    get_default_min_volume_mm3,
    keep_largest_component,
    postprocess_prediction,
)
from fennecseg.registry import (
    CONFIG_FILENAME,
    DEFAULT_HF_REPO_ID,
    DEFAULT_MODEL_VERSIONS,
    MODEL_FILENAME,
    LoadedModel,
    ModelMetadata,
    load_metadata,
    load_package,
    resolve_device,
    resolve_package_dir,
)

__version__ = "0.3.0"

PathLike = str | Path
InputLike = PathLike | VolumeData | np.ndarray


def load(
    spec: PathLike,
    device: str | torch.device = "auto",
    cache_dir: PathLike | None = None,
    repo_id: str = DEFAULT_HF_REPO_ID,
    local_files_only: bool = False,
) -> LoadedModel:
    """Load a FennecSeg model package from a local path, cache, or Hugging Face Hub."""
    return load_package(
        spec=spec,
        device=device,
        cache_dir=cache_dir,
        repo_id=repo_id,
        local_files_only=local_files_only,
    )


def predict(
    source: InputLike,
    model: LoadedModel | PathLike = "abdomen14",
    output_path: PathLike | None = None,
    spacing_zyx: Sequence[float] | None = None,
    device: str | torch.device = "auto",
    config: InferenceConfig | None = None,
    postprocess: bool = True,
    min_volume_mm3: float | None = None,
    use_ts_labels: bool = False,
    split_files: bool = False,
    cache_dir: PathLike | None = None,
    repo_id: str = DEFAULT_HF_REPO_ID,
    local_files_only: bool = False,
) -> np.ndarray | list[Path]:
    """Run end-to-end CT segmentation on a file path, DICOM directory, VolumeData, or array.

    Args:
        source: Path to NIfTI/NRRD/MHA/DICOM directory, a loaded ``VolumeData``,
            or a canonical RAS ``(Z, Y, X)`` numpy array.
        model: A ``LoadedModel`` instance or a model spec/path (e.g. ``"abdomen14"``
            or ``"abdomen14@0.3.0"``).
        output_path: Optional output file (or directory when ``split_files=True``).
            When provided and geometry is available, writes the segmentation in the
            input grid and orientation and returns the list of written paths.
        spacing_zyx: Required only when ``source`` is a raw numpy array.
        device: Device string or ``torch.device`` used when ``model`` is a spec/path.
        config: Optional ``InferenceConfig`` overriding package metadata defaults.
        postprocess: Enable 26-connectivity physical-volume component filtering.
        min_volume_mm3: Override package default minimum component volume in mm^3.
        use_ts_labels: Remap output IDs to TotalSegmentator IDs when saving.
        split_files: Write one binary mask file per foreground structure when saving.
        cache_dir: Optional local cache directory when loading model from spec.
        repo_id: Hugging Face Hub repository ID when loading model from spec.
        local_files_only: Disallow network access when loading model from spec.

    Returns:
        A ``uint8`` canonical RAS ``(Z, Y, X)`` label map if ``output_path`` is None,
        or the list of written output file paths if ``output_path`` is provided.
    """
    loaded_model = (
        model
        if isinstance(model, LoadedModel)
        else load(
            spec=model,
            device=device,
            cache_dir=cache_dir,
            repo_id=repo_id,
            local_files_only=local_files_only,
        )
    )

    geometry: VolumeGeometry | None = None
    if isinstance(source, VolumeData):
        volume = source
        geometry = volume.geometry
        spacing = volume.spacing_zyx
        pred_ras = predict_volume(loaded_model, volume, config=config)
    elif isinstance(source, np.ndarray):
        if spacing_zyx is None:
            raise ValueError(
                "spacing_zyx must be provided when source is a raw numpy array."
            )
        spacing = tuple(float(s) for s in spacing_zyx)
        pred_ras = predict_array(
            loaded_model,
            volume_ras_zyx=source,
            spacing_zyx=spacing,
            config=config,
        )
    else:
        volume = read_volume(source)
        geometry = volume.geometry
        spacing = volume.spacing_zyx
        pred_ras = predict_volume(loaded_model, volume, config=config)

    threshold = (
        loaded_model.metadata.min_volume_mm3
        if min_volume_mm3 is None
        else float(min_volume_mm3)
    )
    pred_ras = postprocess_prediction(
        label_map=pred_ras,
        spacing=spacing,
        min_volume_mm3=threshold,
        enabled=postprocess,
        num_classes=loaded_model.metadata.num_classes,
    )

    if output_path is not None:
        if geometry is None:
            raise ValueError(
                "Cannot save segmentation to output_path without input VolumeGeometry."
            )
        return save_segmentation(
            label_map_ras_zyx=pred_ras,
            geometry=geometry,
            output_path=output_path,
            label_names=loaded_model.metadata.label_map,
            ts_label_map=loaded_model.metadata.ts_label_map,
            use_ts_labels=use_ts_labels,
            split_files=split_files,
        )

    return pred_ras


__all__ = [
    "__version__",
    "CONFIG_FILENAME",
    "DEFAULT_BLOCKS_PER_STAGE",
    "DEFAULT_CHANNELS",
    "DEFAULT_DS_WEIGHTS",
    "DEFAULT_HF_REPO_ID",
    "DEFAULT_MIN_VOLUME_MM3_BY_TASK",
    "DEFAULT_MODEL_VERSIONS",
    "DEFAULT_STRIDES",
    "DEFAULT_TUBULAR_CLASSES_BY_TASK",
    "LYNXSEG_PRESETS",
    "MODEL_FILENAME",
    "AsymmetricUnifiedFocalLoss",
    "BasicResidualBlock3D",
    "CWDLoss3D",
    "DecoderStage3D",
    "DiceCELoss",
    "FastResBlock3D",
    "FastUpBlock3D",
    "GRN3D",
    "InferenceConfig",
    "LoadedModel",
    "LynxSeg3D",
    "LynxSegCompositeLoss",
    "LynxSegOutputs",
    "ModelMetadata",
    "PresentClassSoftDiceLoss",
    "ResidualEncoderUNet3D",
    "SoftClDice3DLoss",
    "VolumeData",
    "VolumeGeometry",
    "apply_presence_lut_gating",
    "build_lynxseg",
    "compile_for_streaming",
    "compute_min_voxels",
    "count_parameters",
    "filter_small_components",
    "get_default_min_volume_mm3",
    "keep_largest_component",
    "load",
    "load_metadata",
    "load_package",
    "load_warm_start_weights",
    "postprocess_prediction",
    "predict",
    "predict_array",
    "predict_volume",
    "read_volume",
    "resolve_device",
    "resolve_package_dir",
    "save_segmentation",
    "streaming_feature_ring_inference",
    "supports_feature_ring_streaming",
    "upkern_load_state_dict",
]
