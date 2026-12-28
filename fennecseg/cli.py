from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer

from fennecseg import (
    DEFAULT_HF_REPO_ID,
    DEFAULT_MODEL_VERSIONS,
    InferenceConfig,
    __version__,
    load,
    load_metadata,
    predict,
    resolve_package_dir,
)
from fennecseg.registry import normalize_window_size

app = typer.Typer(
    name="fennecseg",
    help="FennecSeg: Compact GPU-resident 3D CT segmentation models (abdomen14, spine26, thorax7).",
    no_args_is_help=True,
)


def version_callback(value: bool) -> None:
    if value:
        print(f"fennecseg {__version__}")
        raise typer.Exit()


@app.callback()
def root_callback(
    version: Annotated[
        bool,
        typer.Option("--version", callback=version_callback, is_eager=True, help="Show version and exit."),
    ] = False,
) -> None:
    _ = version


@app.command("predict")
def run_predict(
    input_pos: Annotated[Path | None, typer.Argument(help="Input CT file or DICOM directory (positional).")] = None,
    input_opt: Annotated[Path | None, typer.Option("-i", "--input", help="Input CT file or DICOM directory (flag alias).")] = None,
    output_path: Annotated[Path, typer.Option("-o", "--output", help="Output segmentation file or directory.")] = Path("segmentation.nii.gz"),
    model: Annotated[str, typer.Option("-m", "--model", help="Model spec or local package directory.")] = "abdomen14",
    device: Annotated[str, typer.Option("--device", help="Inference device: auto, cuda, cuda:0, or cpu.")] = "auto",
    window_size: Annotated[list[int] | None, typer.Option("--window-size", help="Override window size (1 or 3 ints).")] = None,
    step_size: Annotated[float | None, typer.Option("--step-size", help="Override sliding-window step size.")] = None,
    slab_thickness: Annotated[int | None, typer.Option("--slab-thickness", help="Override Z-slab thickness.")] = None,
    no_amp: Annotated[bool, typer.Option("--no-amp", help="Disable CUDA FP16 AMP.")] = False,
    no_body_crop: Annotated[bool, typer.Option("--no-body-crop", help="Disable HU > -500 body crop.")] = False,
    no_postprocess: Annotated[bool, typer.Option("--no-postprocess", help="Disable component filtering.")] = False,
    min_volume_mm3: Annotated[float | None, typer.Option("--min-volume-mm3", help="Override min volume in mm^3.")] = None,
    ts_labels: Annotated[bool, typer.Option("--ts-labels", help="Remap labels to TotalSegmentator IDs.")] = False,
    split_files: Annotated[bool, typer.Option("--split-files", help="Write one binary file per foreground class.")] = False,
    cache_dir: Annotated[str | None, typer.Option("--cache-dir", help="Override local model cache directory.")] = None,
    repo_id: Annotated[str, typer.Option("--repo-id", help="Hugging Face Hub repository ID.")] = DEFAULT_HF_REPO_ID,
    local_files_only: Annotated[bool, typer.Option("--local-files-only", help="Disallow Hub downloads.")] = False,
    quiet: Annotated[bool, typer.Option("-q", "--quiet", help="Suppress informational output.")] = False,
) -> None:
    """Run CT segmentation on a NIfTI, DICOM series directory, NRRD, or MHA file."""
    input_path = input_pos if input_pos is not None else input_opt
    if input_path is None:
        raise typer.BadParameter("Provide an input CT path either positionally or via -i/--input.")
    t_start = time.perf_counter()
    loaded = load(model, device=device, cache_dir=cache_dir, repo_id=repo_id, local_files_only=local_files_only)
    overrides: dict[str, object] = {}
    if window_size is not None:
        overrides["window_size"] = normalize_window_size(window_size)
    if step_size is not None:
        overrides["step_size"] = float(step_size)
    if no_amp:
        overrides["use_amp"] = False
    if no_body_crop:
        overrides["use_body_crop"] = False
    if slab_thickness is not None:
        overrides["slab_thickness"] = int(slab_thickness)

    written_paths = predict(
        source=input_path,
        model=loaded,
        output_path=output_path,
        config=InferenceConfig.from_metadata(loaded.metadata, **overrides),
        postprocess=not no_postprocess,
        min_volume_mm3=min_volume_mm3,
        use_ts_labels=ts_labels,
        split_files=split_files,
    )
    elapsed = time.perf_counter() - t_start
    if not quiet:
        print(f"[fennecseg] {loaded.metadata.task}@{loaded.metadata.version} on {loaded.device} finished in {elapsed:.2f}s")
        for path in written_paths:
            print(f"[fennecseg] wrote {path}")


@app.command("info")
def run_info(
    model: Annotated[str, typer.Argument(help="Model spec or local package directory.")] = "abdomen14",
    cache_dir: Annotated[str | None, typer.Option("--cache-dir", help="Override local cache directory.")] = None,
    repo_id: Annotated[str, typer.Option("--repo-id", help="Hugging Face Hub repo ID.")] = DEFAULT_HF_REPO_ID,
    local_files_only: Annotated[bool, typer.Option("--local-files-only", help="Disallow Hub downloads.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print raw model.json metadata as JSON.")] = False,
) -> None:
    """Inspect metadata and label map of a FennecSeg model package."""
    pkg_dir = resolve_package_dir(model, cache_dir=cache_dir, repo_id=repo_id, local_files_only=local_files_only)
    metadata = load_metadata(pkg_dir)
    if as_json:
        print(json.dumps(metadata.to_dict(), indent=2))
        return

    fields = (
        ("Task", metadata.task),
        ("Version", metadata.version),
        ("Package Dir", pkg_dir),
        ("Num Classes", metadata.num_classes),
        ("Spacing (mm)", metadata.spacing),
        ("Clip Bounds", metadata.clip_bounds),
        ("Mean / Std", f"{metadata.mean} / {metadata.std}"),
        ("Window Size", metadata.window_size),
        ("Step Size", metadata.step_size),
        ("Min Vol (mm^3)", metadata.min_volume_mm3),
    )
    for label, value in fields:
        print(f"{label + ':':16s}{value}")
    print("Label Map:")
    for idx in sorted(metadata.label_map):
        ts_id = metadata.ts_label_map.get(idx)
        suffix = f" (TS ID {ts_id})" if ts_id is not None else ""
        print(f"  {idx:2d}: {metadata.label_map[idx]}{suffix}")
    if metadata.benchmarks:
        print("Benchmarks:")
        for key, value in metadata.benchmarks.items():
            print(f"  {key}: {value}")


@app.command("list-models")
def run_list_models(
    as_json: Annotated[bool, typer.Option("--json", help="Output as JSON.")] = False,
) -> None:
    """List known default FennecSeg model tasks and versions."""
    if as_json:
        print(json.dumps(DEFAULT_MODEL_VERSIONS, indent=2))
        return
    for task, version in sorted(DEFAULT_MODEL_VERSIONS.items()):
        print(f"{task}@{version}")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        app(args=list(argv) if argv is not None else None, standalone_mode=False)
    except typer.Exit as exc:
        return int(exc.exit_code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
