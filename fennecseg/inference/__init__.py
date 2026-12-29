"""GPU-resident 3D CT segmentation inference package."""

from __future__ import annotations

from fennecseg.inference.feature_ring import (
    apply_presence_lut_gating,
    compile_for_streaming,
    streaming_feature_ring_inference,
    supports_feature_ring_streaming,
)
from fennecseg.inference.pipeline import predict_array, predict_volume
from fennecseg.inference.preprocess import (
    DEFAULT_BODY_MARGIN,
    DEFAULT_HU_THRESHOLD,
    DEFAULT_RESAMPLE_TOL,
    DEFAULT_SLAB_THICKNESS,
    GAUSSIAN_MIN_WEIGHT,
    MAX_SLAB_BYTES,
    InferenceConfig,
    as_spacing_triple,
    compute_body_bbox,
    compute_resampled_shape,
    needs_resampling,
    normalize_hu,
)
from fennecseg.inference.resample import (
    argmax_cropped_logits,
    assemble_full_logits_slice,
    compute_adaptive_slab_thickness,
    resample_logits_slabwise_to_argmax,
)
from fennecseg.inference.sliding_window import (
    GAUSSIAN_WEIGHT_CACHE,
    compute_tile_starts,
    get_gaussian_weight_map,
    sliding_window_inference,
)

__all__ = [
    "DEFAULT_BODY_MARGIN",
    "DEFAULT_HU_THRESHOLD",
    "DEFAULT_RESAMPLE_TOL",
    "DEFAULT_SLAB_THICKNESS",
    "GAUSSIAN_MIN_WEIGHT",
    "GAUSSIAN_WEIGHT_CACHE",
    "InferenceConfig",
    "MAX_SLAB_BYTES",
    "apply_presence_lut_gating",
    "argmax_cropped_logits",
    "as_spacing_triple",
    "assemble_full_logits_slice",
    "compile_for_streaming",
    "compute_adaptive_slab_thickness",
    "compute_body_bbox",
    "compute_resampled_shape",
    "compute_tile_starts",
    "get_gaussian_weight_map",
    "needs_resampling",
    "normalize_hu",
    "predict_array",
    "predict_volume",
    "resample_logits_slabwise_to_argmax",
    "sliding_window_inference",
    "streaming_feature_ring_inference",
    "supports_feature_ring_streaming",
]
