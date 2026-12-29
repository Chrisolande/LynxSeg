"""Backwards-compatible facade for ``fennecseg.models.fennecseg_unet``."""

from __future__ import annotations

from fennecseg.models.blocks import BasicResidualBlock3D, DecoderStage3D
from fennecseg.models.fennecseg_unet import (
    DEFAULT_BLOCKS_PER_STAGE,
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    ResidualEncoderUNet3D,
    count_parameters,
    load_checkpoint_state,
    load_warm_start_weights,
)

__all__ = [
    "BasicResidualBlock3D",
    "DEFAULT_BLOCKS_PER_STAGE",
    "DEFAULT_CHANNELS",
    "DEFAULT_STRIDES",
    "DecoderStage3D",
    "ResidualEncoderUNet3D",
    "count_parameters",
    "load_checkpoint_state",
    "load_warm_start_weights",
]
