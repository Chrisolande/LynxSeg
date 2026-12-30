#!/usr/bin/env python3
"""Render a 3D marching-cubes turntable GIF/MP4 and multi-view PNG from a segmentation mask."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import matplotlib
import numpy as np
import typer
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.measure import marching_cubes

matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = typer.Typer(help="Render 3D marching-cubes anatomy demo from a NIfTI or .npy segmentation volume.")

BG_DARK = "#0f172a"
PALETTE = [
    "#38bdf8",
    "#22c55e",
    "#f97316",
    "#a855f7",
    "#f43f5e",
    "#eab308",
    "#14b8a6",
    "#60a5fa",
    "#fb7185",
    "#4ade80",
    "#facc15",
    "#c084fc",
    "#2dd4bf",
    "#fb923c",
]


def load_mask_zyx(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        return arr, (1.5, 1.5, 1.5)
    from lynxseg.io_utils import read_volume

    vol = read_volume(path, dtype=np.uint8)
    return vol.array, vol.spacing_zyx


def build_synthetic_spine_phantom(shape: tuple[int, int, int] = (96, 72, 72)) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Build a lightweight anatomical spine-column phantom solely for pipeline smoke-testing."""
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.uint8)
    num_vertebrae = 6
    z_centers = np.linspace(14.0, shape[0] - 14.0, num_vertebrae)
    for idx, zc in enumerate(z_centers, start=1):
        # Gentle lumbar-thoracic S-curve in anterior-posterior (Y) axis
        yc = shape[1] * 0.52 + 4.5 * np.sin((idx - 1) * 0.75)
        xc = shape[2] * 0.50
        body = (((zz - zc) / 4.2) ** 2 + ((yy - yc) / 8.5) ** 2 + ((xx - xc) / 10.5) ** 2) <= 1.0
        spinous = (
            (np.abs(zz - (zc - 1.5)) <= 2.3)
            & (yy <= yc - 7.5)
            & (yy >= yc - 18.0)
            & (np.abs(xx - xc) <= 2.8)
        )
        lam_l = (((zz - zc) / 2.6) ** 2 + ((yy - (yc - 7.5)) / 4.0) ** 2 + ((xx - (xc - 8.5)) / 4.0) ** 2) <= 1.0
        lam_r = (((zz - zc) / 2.6) ** 2 + ((yy - (yc - 7.5)) / 4.0) ** 2 + ((xx - (xc + 8.5)) / 4.0) ** 2) <= 1.0
        mask[body | spinous | lam_l | lam_r] = idx
    return mask, (1.5, 1.5, 1.5)


def extract_meshes(
    mask_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    downsample: int = 2,
    smooth_sigma: float = 0.8,
    min_voxels: int = 120,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Extract smoothed marching-cubes surface meshes for each present foreground class."""
    step = max(1, int(downsample))
    sub = mask_zyx[::step, ::step, ::step]
    sp = tuple(float(s) * step for s in spacing_zyx)
    meshes: list[tuple[int, np.ndarray, np.ndarray]] = []
    for cid in sorted(int(v) for v in np.unique(sub) if v > 0):
        binary = sub == cid
        if int(binary.sum()) < max(1, min_voxels // (step**3)):
            continue
        filled = binary_fill_holes(binary).astype(np.float32)
        if smooth_sigma > 0.0:
            filled = gaussian_filter(filled, sigma=smooth_sigma)
        if float(filled.max()) <= 0.5:
            continue
        verts, faces, _, _ = marching_cubes(filled, level=0.5, spacing=sp)
        meshes.append((cid, verts, faces))
    return meshes


def add_meshes_to_axis(
    ax: plt.Axes,
    meshes: list[tuple[int, np.ndarray, np.ndarray]],
    alpha: float = 0.92,
) -> None:
    all_verts = [v for _, v, _ in meshes]
    pts = np.concatenate(all_verts, axis=0)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    centers = 0.5 * (mins + maxs)
    radius = float((maxs - mins).max()) * 0.52

    for cid, verts, faces in meshes:
        color = PALETTE[(cid - 1) % len(PALETTE)]
        # Map (Z, Y, X) -> Matplotlib (X, Y, Z)
        xyz = verts[:, [2, 1, 0]]
        poly = Poly3DCollection(xyz[faces], alpha=alpha, linewidths=0.05, edgecolor=BG_DARK)
        poly.set_facecolor(color)
        ax.add_collection3d(poly)

    ax.set_xlim(centers[2] - radius, centers[2] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[0] - radius, centers[0] + radius)
    ax.set_facecolor(BG_DARK)
    ax.set_axis_off()


def render_turntable(
    meshes: list[tuple[int, np.ndarray, np.ndarray]],
    out_path: Path,
    title: str,
    subtitle: str,
    num_frames: int = 36,
    elev: float = 18.0,
    fps: int = 12,
    dpi: int = 120,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.4, 6.4), facecolor=BG_DARK)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG_DARK)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.88, bottom=0.02)
    fig.text(0.5, 0.94, title, ha="center", color="#f8fafc", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.895, subtitle, ha="center", color="#94a3b8", fontsize=9.5)
    add_meshes_to_axis(ax, meshes)

    frames: list[Image.Image] = []
    for angle in np.linspace(0.0, 360.0, num_frames, endpoint=False):
        ax.view_init(elev=elev, azim=float(angle))
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(Image.fromarray(buf))
    plt.close(fig)

    duration_ms = max(20, int(round(1000.0 / max(1, fps))))
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out_path


def render_multiview_snapshot(
    meshes: list[tuple[int, np.ndarray, np.ndarray]],
    out_path: Path,
    title: str,
    subtitle: str,
    dpi: int = 180,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    views = [("Anterior", 12, 0), ("Lateral", 12, 90), ("Posterior", 12, 180), ("Oblique 3/4", 24, 45)]
    fig = plt.figure(figsize=(14.0, 4.6), facecolor=BG_DARK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.72, bottom=0.02, wspace=0.02)
    fig.text(0.03, 0.90, title, color="#f8fafc", fontsize=15, fontweight="bold")
    fig.text(0.03, 0.835, subtitle, color="#94a3b8", fontsize=10)

    for idx, (label, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(1, 4, idx, projection="3d", facecolor=BG_DARK)
        add_meshes_to_axis(ax, meshes)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(label, color="#cbd5e1", fontsize=10.5, pad=-2)

    fig.savefig(out_path, dpi=dpi, facecolor=BG_DARK)
    plt.close(fig)
    return out_path


@app.command()
def render(
    mask_path: Annotated[Path | None, typer.Option("--mask", help="Path to predicted segmentation (.nii.gz or .npy).")] = None,
    out_gif: Annotated[Path, typer.Option("--out-gif", help="Output turntable GIF path.")] = Path("assets/lynxseg_3d_demo.gif"),
    out_png: Annotated[Path, typer.Option("--out-png", help="Output 4-view static PNG path.")] = Path("assets/lynxseg_3d_multiview.png"),
    title: Annotated[str, typer.Option("--title", help="Figure title.")] = "LynxSeg3D — 3D Marching-Cubes Reconstruction",
    downsample: Annotated[int, typer.Option("--downsample", help="Spatial downsample factor for fast mesh extraction.")] = 2,
    num_frames: Annotated[int, typer.Option("--frames", help="Number of rotation frames in the turntable GIF.")] = 30,
    demo_phantom: Annotated[bool, typer.Option("--demo-phantom", help="Use a built-in synthetic spine phantom for smoke testing.")] = False,
) -> None:
    """Extract 3D marching-cubes surface meshes and render turntable GIF + 4-view PNG."""
    if demo_phantom or mask_path is None:
        mask_zyx, spacing_zyx = build_synthetic_spine_phantom()
        subtitle = "Synthetic 6-vertebra demo phantom (pass --mask <pred.nii.gz> for real patient CT)"
    else:
        mask_zyx, spacing_zyx = load_mask_zyx(mask_path)
        subtitle = f"Source: {mask_path.name}  •  spacing={tuple(round(s, 2) for s in spacing_zyx)} mm"

    meshes = extract_meshes(mask_zyx, spacing_zyx, downsample=downsample)
    if not meshes:
        raise ValueError("No foreground meshes extracted from mask.")

    render_multiview_snapshot(meshes, out_png, title=title, subtitle=subtitle)
    render_turntable(meshes, out_gif, title=title, subtitle=subtitle, num_frames=num_frames)
    print(f"Extracted {len(meshes)} 3D meshes.")
    print(f"Saved PNG: {out_png}")
    print(f"Saved GIF: {out_gif}")


if __name__ == "__main__":
    app()
