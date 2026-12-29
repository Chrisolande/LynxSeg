"""Model architectures and weight utilities for LynxSeg and FennecSeg."""

from __future__ import annotations

from fennecseg.models.blocks import (
    GRN3D,
    BasicResidualBlock3D,
    DecoderStage3D,
    FastResBlock3D,
    FastUpBlock3D,
)
from fennecseg.models.fennecseg_unet import (
    DEFAULT_BLOCKS_PER_STAGE,
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    ResidualEncoderUNet3D,
    count_parameters,
    load_checkpoint_state,
    load_warm_start_weights,
)
from fennecseg.models.lynxseg import (
    LYNXSEG_PRESETS,
    LynxSeg3D,
    LynxSegOutputs,
    build_lynxseg,
    upkern_load_state_dict,
)

__all__ = [
    "BasicResidualBlock3D",
    "DEFAULT_BLOCKS_PER_STAGE",
    "DEFAULT_CHANNELS",
    "DEFAULT_STRIDES",
    "DecoderStage3D",
    "FastResBlock3D",
    "FastUpBlock3D",
    "GRN3D",
    "LYNXSEG_PRESETS",
    "LynxSeg3D",
    "LynxSegOutputs",
    "ResidualEncoderUNet3D",
    "build_lynxseg",
    "count_parameters",
    "load_checkpoint_state",
    "load_warm_start_weights",
    "upkern_load_state_dict",
]
