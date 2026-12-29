"""LynxSeg3D: T4/Tensor-Core-native clean-room compact 3D CT segmentation architecture."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fennecseg.models.blocks import FastResBlock3D, FastUpBlock3D


@dataclass(frozen=True)
class LynxSegOutputs:
    """Structured training outputs from ``LynxSeg3D.forward_with_aux``."""

    logits: torch.Tensor
    deep_supervision: tuple[torch.Tensor, ...]
    presence_logits: torch.Tensor
    features: torch.Tensor


LYNXSEG_PRESETS: dict[str, dict[str, Any]] = {
    "base_d": {
        "channels": (16, 32, 80, 160),
        "enc_blocks": (1, 1, 2),
        "trunk_dilations": (1, 2, 3, 5, 3, 2, 1),
        "use_grn_stages": (False, False, True, True),
    },
    "base": {
        "channels": (16, 32, 64, 128),
        "enc_blocks": (1, 1, 2),
        "trunk_dilations": (1, 2, 3, 5, 3, 2, 1),
        "use_grn_stages": (False, False, True, True),
    },
    "nano": {
        "channels": (16, 24, 48, 96),
        "enc_blocks": (1, 1, 1),
        "trunk_dilations": (1, 2, 3, 5, 2, 1),
        "use_grn_stages": (False, False, False, True),
    },
}


class LynxSeg3D(nn.Module):
    """LynxSeg3D 4-stage Tensor-Core-native 3D CT segmentation network."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 15,
        channels: Sequence[int] = (16, 32, 80, 160),
        enc_blocks: Sequence[int] = (1, 1, 2),
        trunk_dilations: Sequence[int] = (1, 2, 3, 5, 3, 2, 1),
        use_grn_stages: Sequence[bool] = (False, False, True, True),
        deep_supervision: bool = True,
        preset: str = "base_d",
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"LynxSeg3D expects 4 channel widths (1.5, 3, 6, 12 mm), got {channels}.")
        if len(enc_blocks) != 3:
            raise ValueError(f"LynxSeg3D expects 3 fine encoder block counts, got {enc_blocks}.")
        if len(use_grn_stages) != 4:
            raise ValueError(f"LynxSeg3D expects 4 stage GRN flags, got {use_grn_stages}.")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)
        self.enc_blocks = tuple(int(b) for b in enc_blocks)
        self.trunk_dilations = tuple(int(d) for d in trunk_dilations)
        self.use_grn_stages = tuple(bool(g) for g in use_grn_stages)
        self.deep_supervision = bool(deep_supervision)
        self.preset = str(preset)

        c0, c1, c2, c3 = self.channels
        g0, g1, g2, g3 = self.use_grn_stages

        self.stem = nn.Sequential(
            nn.Conv3d(self.in_channels, c0, kernel_size=3, stride=1, padding=1, bias=True),
            nn.InstanceNorm3d(c0, affine=True),
            nn.SiLU(inplace=True),
        )
        self.enc0 = nn.Sequential(
            *[FastResBlock3D(c0, c0, stride=1, dilation=1, use_grn=g0) for _ in range(self.enc_blocks[0])]
        )
        self.enc1 = nn.Sequential(
            FastResBlock3D(c0, c1, stride=2, dilation=1, use_grn=g1),
            *[FastResBlock3D(c1, c1, stride=1, dilation=1, use_grn=g1) for _ in range(max(0, self.enc_blocks[1] - 1))],
        )
        self.enc2 = nn.Sequential(
            FastResBlock3D(c1, c2, stride=2, dilation=1, use_grn=g2),
            *[FastResBlock3D(c2, c2, stride=1, dilation=1, use_grn=g2) for _ in range(max(0, self.enc_blocks[2] - 1))],
        )
        trunk_layers: list[nn.Module] = [FastResBlock3D(c2, c3, stride=2, dilation=1, use_grn=g3)]
        for d in self.trunk_dilations:
            trunk_layers.append(FastResBlock3D(c3, c3, stride=1, dilation=d, use_grn=g3))
        self.trunk = nn.Sequential(*trunk_layers)

        self.up2 = FastUpBlock3D(c3, c2, c2, use_grn=g2)
        self.up1 = FastUpBlock3D(c2, c1, c1, use_grn=g1)
        self.up0 = FastUpBlock3D(c1, c0, c0, use_grn=g0)

        self.seg_head = nn.Conv3d(c0, self.num_classes, kernel_size=1, stride=1, padding=0, bias=True)

        self.ds_head1 = nn.Conv3d(c1, self.num_classes, kernel_size=1, bias=True)
        self.ds_head2 = nn.Conv3d(c2, self.num_classes, kernel_size=1, bias=True)
        self.ds_head3 = nn.Conv3d(c3, self.num_classes, kernel_size=1, bias=True)

        fg_classes = max(1, self.num_classes - 1)
        self.presence_head = nn.Linear(c3 * 2, fg_classes, bias=True)
        self.return_aux = False

        self.init_weights()

    @property
    def feature_channels(self) -> int:
        """Decoder output feature width ``F`` entering the pointwise ``seg_head``."""
        return self.channels[0]

    def init_weights(self) -> None:
        """Initialize convolutional, normalization, and linear layers cleanly."""
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.InstanceNorm3d) and module.affine:
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_and_decode(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run encoder, dilated trunk, and decoder returning ``(d0, d1, d2, trunk)``."""
        s0 = self.enc0(self.stem(x))
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        trunk = self.trunk(s2)
        d2 = self.up2(trunk, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1, s0)
        return d0, d1, d2, trunk

    def compute_presence_logits(self, trunk: torch.Tensor) -> torch.Tensor:
        """Predict foreground organ presence logits ``(B, C-1)`` from the 12 mm trunk."""
        avg_pool = trunk.mean(dim=(2, 3, 4))
        max_pool = trunk.amax(dim=(2, 3, 4))
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return self.presence_head(pooled)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-head 1.5 mm decoder features ``(B, F, D, H, W)`` for streaming."""
        d0, _, _, _ = self.encode_and_decode(x)
        return d0

    def forward_features_and_presence(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(decoder_features, presence_logits)`` for streaming + presence gating."""
        d0, _, _, trunk = self.encode_and_decode(x)
        return d0, self.compute_presence_logits(trunk)

    def forward_with_aux(self, x: torch.Tensor) -> LynxSegOutputs:
        """Run full forward pass returning main logits, deep-supervision logits, and presence logits."""
        d0, d1, d2, trunk = self.encode_and_decode(x)
        logits = self.seg_head(d0)
        presence_logits = self.compute_presence_logits(trunk)
        if self.deep_supervision:
            ds_outputs = (self.ds_head1(d1), self.ds_head2(d2), self.ds_head3(trunk))
        else:
            ds_outputs = ()
        return LynxSegOutputs(
            logits=logits,
            deep_supervision=ds_outputs,
            presence_logits=presence_logits,
            features=d0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Return logits ``(B, C, D, H, W)`` or ``(logits, *ds, presence_logits)`` when ``return_aux=True``."""
        if self.return_aux:
            aux = self.forward_with_aux(x)
            return (aux.logits, *aux.deep_supervision, aux.presence_logits)
        d0 = self.forward_features(x)
        return self.seg_head(d0)

    def config_dict(self) -> dict[str, Any]:
        """Return JSON-serializable architecture specification for checkpoints and model.json."""
        return {
            "arch_type": "lynxseg",
            "preset": self.preset,
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "enc_blocks": list(self.enc_blocks),
            "trunk_dilations": list(self.trunk_dilations),
            "use_grn_stages": list(self.use_grn_stages),
            "deep_supervision": self.deep_supervision,
        }


def build_lynxseg(
    preset: str = "base_d",
    num_classes: int = 15,
    in_channels: int = 1,
    deep_supervision: bool = True,
    **overrides: Any,
) -> LynxSeg3D:
    """Instantiate a LynxSeg3D preset (``base_d``, ``base``, or ``nano``)."""
    key = preset.lower().removeprefix("lynxseg_").removeprefix("lynxseg-")
    if key == "lynxseg":
        key = "base_d"
    if key not in LYNXSEG_PRESETS:
        raise ValueError(f"Unknown LynxSeg preset {preset!r}. Choose from {sorted(LYNXSEG_PRESETS)}.")
    cfg = {**LYNXSEG_PRESETS[key], **overrides}
    return LynxSeg3D(
        in_channels=in_channels,
        num_classes=num_classes,
        deep_supervision=deep_supervision,
        preset=key,
        **cfg,
    )


def upkern_load_state_dict(
    model: nn.Module,
    source_state: Mapping[str, torch.Tensor],
    skip_prefixes: Sequence[str] = (),
) -> tuple[list[str], list[str], list[str]]:
    """Load weights with MedNeXt UpKern trilinear kernel upsampling for 5D conv kernels."""
    target_state = model.state_dict()
    loaded: list[str] = []
    upsampled: list[str] = []
    skipped: list[str] = []
    merged: dict[str, torch.Tensor] = {}

    for key, src_tensor in source_state.items():
        if any(key.startswith(prefix) for prefix in skip_prefixes) or key not in target_state:
            skipped.append(key)
            continue
        dst_tensor = target_state[key]
        if dst_tensor.shape == src_tensor.shape:
            merged[key] = src_tensor
            loaded.append(key)
        elif (
            src_tensor.ndim == 5
            and dst_tensor.ndim == 5
            and src_tensor.shape[:2] == dst_tensor.shape[:2]
            and src_tensor.shape[2:] != dst_tensor.shape[2:]
        ):
            merged[key] = F.interpolate(
                src_tensor.float(),
                size=tuple(dst_tensor.shape[2:]),
                mode="trilinear",
                align_corners=False,
            ).to(dtype=dst_tensor.dtype)
            upsampled.append(key)
        else:
            skipped.append(key)

    model.load_state_dict(merged, strict=False)
    return loaded, upsampled, skipped


__all__ = [
    "LYNXSEG_PRESETS",
    "LynxSeg3D",
    "LynxSegOutputs",
    "build_lynxseg",
    "upkern_load_state_dict",
]
