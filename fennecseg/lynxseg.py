"""LynxSeg3D: Clean-room compact 3D CT segmentation architecture.

Synthesizes:
- Fine-scale MedNeXt-v2 depthwise inverted-bottleneck blocks with 3D Global
  Response Normalization (arXiv:2303.09975, arXiv:2512.17774) and GroupNorm.
- Residual inverted-bottleneck downsampling (arXiv:2303.09975) and
  checkerboard-free trilinear upsampling.
- Coarse 12 mm coprime dilated global-context trunk (arXiv:2612.32524) upgraded
  with 3D GRN for whole-organ and spinal receptive fields at low FLOPs.
- 4-scale training-only Deep Supervision + Bottleneck Organ-Presence Head to
  eliminate absent-organ false positives without destructive volume cutoffs.
- Strict pointwise 1x1x1 affine final head for exact Proposition 1 feature-ring
  streaming inference (arXiv:2611.27630).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LynxSegOutputs:
    """Structured training outputs from ``LynxSeg3D.forward_with_aux``."""

    logits: torch.Tensor
    deep_supervision: tuple[torch.Tensor, ...]
    presence_logits: torch.Tensor
    features: torch.Tensor


LYNXSEG_PRESETS: dict[str, dict[str, Any]] = {
    "base_d": {
        "channels": (24, 48, 96, 160),
        "enc_blocks": (1, 2, 2),
        "expansions": (2, 2, 3, 3),
        "trunk_dilations": (1, 2, 3, 5, 3, 2, 1),
        "trunk_dense": True,
        "norm_groups": 8,
    },
    "base": {
        "channels": (24, 48, 96, 320),
        "enc_blocks": (1, 2, 2),
        "expansions": (2, 3, 3, 4),
        "trunk_dilations": (1, 2, 3, 5, 3, 2, 1),
        "trunk_dense": False,
        "norm_groups": 8,
    },
    "nano": {
        "channels": (16, 32, 64, 192),
        "enc_blocks": (1, 1, 2),
        "expansions": (2, 2, 3, 3),
        "trunk_dilations": (1, 2, 3, 5, 2, 1),
        "trunk_dense": False,
        "norm_groups": 8,
    },
}


def resolve_group_count(channels: int, requested_groups: int = 8) -> int:
    """Return the largest divisor of ``channels`` that is <= ``requested_groups``."""
    groups = max(1, min(int(requested_groups), int(channels)))
    while channels % groups != 0:
        groups -= 1
    return groups


class GRN3D(nn.Module):
    """3D Global Response Normalization (MedNeXt-v2, arXiv:2512.17774 Sec. 2.2.1)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.gamma = nn.Parameter(torch.zeros(1, self.channels, 1, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.linalg.vector_norm(x.float(), ord=2, dim=(2, 3, 4), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        scaled = x * nx.to(dtype=x.dtype)
        return self.gamma * scaled + self.beta + x


class MedNeXtV2Block3D(nn.Module):
    """3D depthwise inverted-bottleneck ConvNeXt block with GroupNorm and 3D GRN."""

    def __init__(
        self,
        channels: int,
        expansion: int = 2,
        kernel_size: int = 3,
        dilation: int = 1,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        mid_channels = int(channels) * int(expansion)
        padding = ((int(kernel_size) - 1) // 2) * int(dilation)
        groups = resolve_group_count(channels, norm_groups)

        self.dwconv = nn.Conv3d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=True,
        )
        self.norm = nn.GroupNorm(groups, channels)
        self.pw1 = nn.Conv3d(channels, mid_channels, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.grn = GRN3D(mid_channels)
        self.pw2 = nn.Conv3d(mid_channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw1(h)
        h = self.act(h)
        h = self.grn(h)
        h = self.pw2(h)
        return x + h


class ResDownBlock3D(nn.Module):
    """Residual inverted-bottleneck 2x downsampling block (MedNeXt Sec. 2.2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion: int = 2,
        kernel_size: int = 3,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        mid_channels = int(out_channels) * int(expansion)
        padding = (int(kernel_size) - 1) // 2
        groups = resolve_group_count(in_channels, norm_groups)

        self.dwconv = nn.Conv3d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=2,
            padding=padding,
            groups=in_channels,
            bias=True,
        )
        self.norm = nn.GroupNorm(groups, in_channels)
        self.pw1 = nn.Conv3d(in_channels, mid_channels, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.grn = GRN3D(mid_channels)
        self.pw2 = nn.Conv3d(mid_channels, out_channels, kernel_size=1, bias=True)
        self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw1(h)
        h = self.act(h)
        h = self.grn(h)
        h = self.pw2(h)
        return h + self.skip(x)


class DilatedTrunkBlock3D(nn.Module):
    """Coarse 12 mm dense dilated residual block with GroupNorm and 3D GRN."""

    def __init__(
        self,
        channels: int,
        dilation: int = 1,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        groups = resolve_group_count(channels, norm_groups)
        self.conv1 = nn.Conv3d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=True,
        )
        self.norm1 = nn.GroupNorm(groups, channels)
        self.act1 = nn.GELU()
        self.grn = GRN3D(channels)
        self.conv2 = nn.Conv3d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=True,
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act2 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act1(h)
        h = self.grn(h)
        h = self.conv2(h)
        h = self.norm2(h)
        return self.act2(h + x)


class ResUpBlock3D(nn.Module):
    """Checkerboard-free trilinear upsampling decoder block with skip fusion."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        expansion: int = 2,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        groups = resolve_group_count(out_channels, norm_groups)
        self.proj = nn.Conv3d(in_channels + skip_channels, out_channels, kernel_size=1, bias=True)
        self.proj_norm = nn.GroupNorm(groups, out_channels)
        self.proj_act = nn.GELU()
        self.block = MedNeXtV2Block3D(
            channels=out_channels,
            expansion=expansion,
            kernel_size=3,
            dilation=1,
            norm_groups=norm_groups,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        fused = torch.cat([up, skip], dim=1)
        h = self.proj_act(self.proj_norm(self.proj(fused)))
        return self.block(h)


class LynxSeg3D(nn.Module):
    """LynxSeg3D 4-stage hybrid 3D CT segmentation network.

    Exposes:
    - ``forward_features(x)`` -> ``(B, C0, D, H, W)`` for exact Proposition 1
      feature-ring streaming inference.
    - ``forward_features_and_presence(x)`` -> ``(features, presence_logits)``
      for streaming inference with learned organ-presence gating.
    - ``forward_with_aux(x)`` -> ``LynxSegOutputs`` for 4-scale deep supervision
      and bottleneck presence supervision during training.
    - ``forward(x)`` -> ``(B, num_classes, D, H, W)`` standard logit output.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 15,
        channels: Sequence[int] = (24, 48, 96, 160),
        enc_blocks: Sequence[int] = (1, 2, 2),
        expansions: Sequence[int] = (2, 2, 3, 3),
        trunk_dilations: Sequence[int] = (1, 2, 3, 5, 3, 2, 1),
        trunk_dense: bool = True,
        norm_groups: int = 8,
        deep_supervision: bool = True,
        preset: str = "base_d",
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"LynxSeg3D expects 4 channel widths (1.5, 3, 6, 12 mm), got {channels}.")
        if len(enc_blocks) != 3:
            raise ValueError(f"LynxSeg3D expects 3 fine encoder block counts, got {enc_blocks}.")
        if len(expansions) != 4:
            raise ValueError(f"LynxSeg3D expects 4 stage expansion ratios, got {expansions}.")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)
        self.enc_blocks = tuple(int(b) for b in enc_blocks)
        self.expansions = tuple(int(r) for r in expansions)
        self.trunk_dilations = tuple(int(d) for d in trunk_dilations)
        self.trunk_dense = bool(trunk_dense)
        self.norm_groups = int(norm_groups)
        self.deep_supervision = bool(deep_supervision)
        self.preset = str(preset)

        c0, c1, c2, c3 = self.channels
        r0, r1, r2, r3 = self.expansions

        self.stem = nn.Sequential(
            nn.Conv3d(self.in_channels, c0, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GroupNorm(resolve_group_count(c0, self.norm_groups), c0),
            nn.GELU(),
        )
        self.enc0 = nn.Sequential(
            *[MedNeXtV2Block3D(c0, expansion=r0, norm_groups=self.norm_groups) for _ in range(self.enc_blocks[0])]
        )
        self.down1 = ResDownBlock3D(c0, c1, expansion=r1, norm_groups=self.norm_groups)
        self.enc1 = nn.Sequential(
            *[MedNeXtV2Block3D(c1, expansion=r1, norm_groups=self.norm_groups) for _ in range(self.enc_blocks[1])]
        )
        self.down2 = ResDownBlock3D(c1, c2, expansion=r2, norm_groups=self.norm_groups)
        self.enc2 = nn.Sequential(
            *[MedNeXtV2Block3D(c2, expansion=r2, norm_groups=self.norm_groups) for _ in range(self.enc_blocks[2])]
        )
        self.down3 = ResDownBlock3D(c2, c3, expansion=r3, norm_groups=self.norm_groups)

        if self.trunk_dense:
            trunk_layers = [
                DilatedTrunkBlock3D(c3, dilation=d, norm_groups=self.norm_groups)
                for d in self.trunk_dilations
            ]
        else:
            trunk_layers = [
                MedNeXtV2Block3D(c3, expansion=r3, dilation=d, norm_groups=self.norm_groups)
                for d in self.trunk_dilations
            ]
        self.trunk = nn.Sequential(*trunk_layers)

        self.up2 = ResUpBlock3D(c3, c2, c2, expansion=r2, norm_groups=self.norm_groups)
        self.up1 = ResUpBlock3D(c2, c1, c1, expansion=r1, norm_groups=self.norm_groups)
        self.up0 = ResUpBlock3D(c1, c0, c0, expansion=r0, norm_groups=self.norm_groups)

        # Strict pointwise 1x1x1 affine head for exact Proposition 1 feature-ring streaming.
        self.seg_head = nn.Conv3d(c0, self.num_classes, kernel_size=1, stride=1, padding=0, bias=True)

        # Training-only Deep Supervision heads (1/2, 1/4, 1/8 scales).
        self.ds_head1 = nn.Conv3d(c1, self.num_classes, kernel_size=1, bias=True)
        self.ds_head2 = nn.Conv3d(c2, self.num_classes, kernel_size=1, bias=True)
        self.ds_head3 = nn.Conv3d(c3, self.num_classes, kernel_size=1, bias=True)

        # Bottleneck Organ-Presence Head (global avg + max pooling over 12 mm trunk).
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
            elif isinstance(module, nn.GroupNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_and_decode(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run encoder, dilated trunk, and decoder returning ``(d0, d1, d2, trunk)``."""
        s0 = self.enc0(self.stem(x))
        s1 = self.enc1(self.down1(s0))
        s2 = self.enc2(self.down2(s1))
        trunk = self.trunk(self.down3(s2))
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
            "expansions": list(self.expansions),
            "trunk_dilations": list(self.trunk_dilations),
            "trunk_dense": self.trunk_dense,
            "norm_groups": self.norm_groups,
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
    "DilatedTrunkBlock3D",
    "GRN3D",
    "LYNXSEG_PRESETS",
    "LynxSeg3D",
    "LynxSegOutputs",
    "MedNeXtV2Block3D",
    "ResDownBlock3D",
    "ResUpBlock3D",
    "build_lynxseg",
    "resolve_group_count",
    "upkern_load_state_dict",
]
