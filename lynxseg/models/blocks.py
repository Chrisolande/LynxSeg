"""Reusable 3D convolutional, residual, normalization, and upsampling blocks."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRN3D(nn.Module):
    """3D Global Response Normalization (MedNeXt-v2, arXiv:2512.17774 Sec. 2.2.1)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.gamma = nn.Parameter(torch.zeros(1, self.channels, 1, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x_f = x if x.dtype == torch.float32 else x.detach().float()
            gx = torch.linalg.vector_norm(x_f, ord=2, dim=(2, 3, 4), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        weight = (self.gamma.float() * nx + 1.0).to(dtype=x.dtype)
        return x * weight + self.beta.to(dtype=x.dtype)


class FastResBlock3D(nn.Module):
    """Tensor-Core-native 3D residual block with optional dilation and 3D GRN."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dilation: int = 1,
        use_grn: bool = False,
    ) -> None:
        super().__init__()
        pad = int(dilation)
        self.conv1 = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=pad,
            dilation=dilation,
            bias=True,
        )
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.SiLU(inplace=True)
        self.grn: nn.Module = GRN3D(out_channels) if use_grn else nn.Identity()

        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=pad,
            dilation=dilation,
            bias=True,
        )
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.SiLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            skip_layers: list[nn.Module] = []
            if stride != 1:
                skip_layers.append(nn.AvgPool3d(kernel_size=stride, stride=stride))
            skip_layers.extend(
                [
                    nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, bias=True),
                    nn.InstanceNorm3d(out_channels, affine=True),
                ]
            )
            self.skip: nn.Module = nn.Sequential(*skip_layers)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act1(h)
        h = self.grn(h)
        h = self.conv2(h)
        h = self.norm2(h)
        return self.act2(h + residual)


class FastUpBlock3D(nn.Module):
    """Lightweight checkerboard-free trilinear upsampling + skip fusion block."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_grn: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )
        self.norm = nn.InstanceNorm3d(out_channels, affine=True)
        self.act = nn.SiLU(inplace=True)
        self.grn: nn.Module = GRN3D(out_channels) if use_grn else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        h = self.conv(torch.cat([up, skip], dim=1))
        h = self.norm(h)
        h = self.act(h)
        return self.grn(h)


__all__ = [
    "FastResBlock3D",
    "FastUpBlock3D",
    "GRN3D",
]
