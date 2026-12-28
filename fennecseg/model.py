"""Compact 5-stage 3D Residual-Encoder U-Net for FennecSeg.

Matches nnU-Net residual-encoder blocks (~18.0M parameters, ~72 MB FP32)
with zero external nnU-Net dependency.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
import torch.nn as nn

DEFAULT_CHANNELS: tuple[int, ...] = (24, 48, 96, 192, 320)
DEFAULT_BLOCKS_PER_STAGE: tuple[int, ...] = (1, 2, 2, 2, 2)
DEFAULT_STRIDES: tuple[int, ...] = (1, 2, 2, 2, 2)


class BasicResidualBlock3D(nn.Module):
    """3D post-activation residual block following nnU-Net BasicBlockD.

    Structure:
        Conv3d(3x3x3, stride) -> InstanceNorm3d(affine=True) -> LeakyReLU(0.01)
        -> Conv3d(3x3x3, stride=1) -> InstanceNorm3d(affine=True)
        + skip (identity or 1x1x1 stride Conv3d + InstanceNorm3d)
        -> LeakyReLU(0.01)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=True,
        )
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

        if stride != 1 or in_channels != out_channels:
            skip_layers: list[nn.Module] = []
            if stride != 1:
                skip_layers.append(nn.AvgPool3d(kernel_size=stride, stride=stride))
            skip_layers.extend(
                [
                    nn.Conv3d(
                        in_channels,
                        out_channels,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                        bias=True,
                    ),
                    nn.InstanceNorm3d(out_channels, affine=True),
                ]
            )
            self.skip = nn.Sequential(*skip_layers)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = out + residual
        out = self.act2(out)
        return out


class DecoderStage3D(nn.Module):
    """Single decoder upsampling stage with 1 conv block after concatenation."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
            bias=True,
        )
        self.conv = nn.Conv3d(
            out_channels + skip_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )
        self.norm = nn.InstanceNorm3d(out_channels, affine=True)
        self.act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class ResidualEncoderUNet3D(nn.Module):
    """5-stage 3D residual-encoder U-Net (~18.0M parameters).

    Args:
        in_channels: Number of input channels (default: 1 for CT HU).
        num_classes: Total output classes including background
            (15 for abdomen14, 27 for spine26, 8 for thorax7).
        channels: Per-stage feature widths.
        blocks_per_stage: Number of residual blocks per encoder stage.
        strides: Spatial downsampling stride at the start of each encoder stage.
        negative_slope: LeakyReLU negative slope (default: 0.01).
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 15,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        blocks_per_stage: Sequence[int] = DEFAULT_BLOCKS_PER_STAGE,
        strides: Sequence[int] = DEFAULT_STRIDES,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if not (len(channels) == len(blocks_per_stage) == len(strides)):
            raise ValueError(
                "channels, blocks_per_stage, and strides must have identical lengths"
            )
        if len(channels) < 2:
            raise ValueError("At least 2 stages are required for a U-Net")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)
        self.blocks_per_stage = tuple(int(b) for b in blocks_per_stage)
        self.strides = tuple(int(s) for s in strides)
        self.negative_slope = float(negative_slope)

        self.stem = nn.Sequential(
            nn.Conv3d(
                self.in_channels,
                self.channels[0],
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True,
            ),
            nn.InstanceNorm3d(self.channels[0], affine=True),
            nn.LeakyReLU(negative_slope=self.negative_slope, inplace=True),
        )

        encoder_stages = []
        prev_ch = self.channels[0]
        for stage_idx, (out_ch, n_blocks, stride) in enumerate(
            zip(self.channels, self.blocks_per_stage, self.strides)
        ):
            blocks = []
            for block_idx in range(n_blocks):
                block_in = prev_ch if block_idx == 0 else out_ch
                block_stride = stride if block_idx == 0 else 1
                blocks.append(
                    BasicResidualBlock3D(
                        in_channels=block_in,
                        out_channels=out_ch,
                        stride=block_stride,
                        negative_slope=self.negative_slope,
                    )
                )
            encoder_stages.append(nn.Sequential(*blocks))
            prev_ch = out_ch
        self.encoder = nn.ModuleList(encoder_stages)

        decoder_stages = []
        for stage_idx in range(len(self.channels) - 1, 0, -1):
            in_ch = self.channels[stage_idx]
            skip_ch = self.channels[stage_idx - 1]
            out_ch = skip_ch
            decoder_stages.append(
                DecoderStage3D(
                    in_channels=in_ch,
                    skip_channels=skip_ch,
                    out_channels=out_ch,
                    negative_slope=self.negative_slope,
                )
            )
        self.decoder = nn.ModuleList(decoder_stages)

        self.seg_head = nn.Conv3d(
            self.channels[0],
            self.num_classes,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        self.init_weights()

    def init_weights(self) -> None:
        """Kaiming normal initialization matching nnU-Net conventions."""
        for module in self.modules():
            if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(
                    module.weight, a=self.negative_slope, nonlinearity="leaky_relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.InstanceNorm3d) and module.affine:
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def feature_channels(self) -> int:
        """Decoder output feature width ``F`` entering ``seg_head``."""
        return self.channels[0]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-head decoder features ``(B, F, D, H, W)`` for streaming inference."""
        features = []
        h = self.stem(x)
        for stage in self.encoder:
            h = stage(h)
            features.append(h)

        out = features[-1]
        for dec_idx, dec_stage in enumerate(self.decoder):
            skip = features[len(features) - 2 - dec_idx]
            out = dec_stage(out, skip)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.seg_head(self.forward_features(x))

    def config_dict(self) -> dict:
        """Return serializable architecture configuration."""
        return {
            "arch_type": "resenc_unet",
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "blocks_per_stage": list(self.blocks_per_stage),
            "strides": list(self.strides),
            "negative_slope": self.negative_slope,
            "deep_supervision": False,
        }


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint_state(
    ckpt_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """Load state dict and embedded metadata from a ``.pt`` or ``.safetensors`` file."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path), device=str(map_location))), {}

    payload = torch.load(str(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Unsupported checkpoint format in {path}")
    for key in ("model_state_dict", "state_dict"):
        if isinstance(payload.get(key), Mapping):
            return dict(payload[key]), {k: v for k, v in payload.items() if k != key}
    if all(isinstance(v, torch.Tensor) for v in payload.values()):
        return dict(payload), {}
    raise ValueError(f"Could not locate model state dict in checkpoint {path}.")


def load_warm_start_weights(
    model: nn.Module,
    ckpt_path: str | Path,
    map_location: str | torch.device = "cpu",
    skip_prefixes: Sequence[str] | None = None,
    target_task: str | None = None,
) -> tuple[list[str], list[str]]:
    """Load matching weights from a checkpoint or safetensors file.

    When ``skip_prefixes`` is None:
    - If ``target_task`` matches the checkpoint's recorded ``task``, all shape-matching
      weights including ``seg_head`` are loaded (same-task curriculum warm-start).
    - Otherwise ``("seg_head.",)`` is skipped (cross-task warm-start).
    """
    state, meta = load_checkpoint_state(ckpt_path, map_location=map_location)
    if skip_prefixes is None:
        ckpt_task = meta.get("task")
        effective_skip: Sequence[str] = (
            () if (target_task is not None and ckpt_task == target_task) else ("seg_head.",)
        )
    else:
        effective_skip = skip_prefixes

    model_state = model.state_dict()
    loaded_keys: list[str] = []
    skipped_keys: list[str] = []
    filtered: dict[str, torch.Tensor] = {}

    for key, value in state.items():
        if (
            any(key.startswith(prefix) for prefix in effective_skip)
            or key not in model_state
            or model_state[key].shape != value.shape
        ):
            skipped_keys.append(key)
            continue
        filtered[key] = value
        loaded_keys.append(key)

    model.load_state_dict(filtered, strict=False)
    return loaded_keys, skipped_keys
