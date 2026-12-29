"""Loss functions for LynxSeg 3D CT segmentation."""

from __future__ import annotations

from lynxseg.losses.cldice import SoftClDice3DLoss, soft_dilate3d, soft_erode3d, soft_skeleton3d
from lynxseg.losses.composite import (
    DEFAULT_DS_WEIGHTS,
    DEFAULT_TUBULAR_CLASSES_BY_TASK,
    LynxSegCompositeLoss,
)
from lynxseg.losses.dice_ce import DiceCELoss, PresentClassSoftDiceLoss
from lynxseg.losses.distill import CWDLoss3D
from lynxseg.losses.focal import AsymmetricUnifiedFocalLoss

__all__ = [
    "AsymmetricUnifiedFocalLoss",
    "CWDLoss3D",
    "DEFAULT_DS_WEIGHTS",
    "DEFAULT_TUBULAR_CLASSES_BY_TASK",
    "DiceCELoss",
    "LynxSegCompositeLoss",
    "PresentClassSoftDiceLoss",
    "SoftClDice3DLoss",
    "soft_dilate3d",
    "soft_erode3d",
    "soft_skeleton3d",
]
