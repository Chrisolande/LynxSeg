"""Backwards-compatible facade for ``fennecseg.models.lynxseg``."""

from __future__ import annotations

from fennecseg.models.blocks import GRN3D, FastResBlock3D, FastUpBlock3D
from fennecseg.models.lynxseg import (
    LYNXSEG_PRESETS,
    LynxSeg3D,
    LynxSegOutputs,
    build_lynxseg,
    upkern_load_state_dict,
)

__all__ = [
    "FastResBlock3D",
    "FastUpBlock3D",
    "GRN3D",
    "LYNXSEG_PRESETS",
    "LynxSeg3D",
    "LynxSegOutputs",
    "build_lynxseg",
    "upkern_load_state_dict",
]
