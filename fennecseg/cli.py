from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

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


def parse_window_size_arg(values: Sequence[int]) -> tuple[int, int, int]:
    if len(values) == 1:
        return normalize_window_size(values[0])
    if len(values) == 3:
        return normalize_window_size(values)
    raise ValueError("--window-size accepts either 1 integer or 3 integers (D H W).")


def build_inference_config(metadata: object, args: argparse.Namespace) -> InferenceConfig:
    overrides: dict[str, object] = {}
    if args.window_size is not None:
        overrides["window_size"] = parse_window_size_arg(args.window_size)
    if args.step_size is not None:
        overrides["step_size"] = float(args.step_size)
    if args.no_amp:
        overrides["use_amp"] = False
    if args.no_body_crop:
        overrides["use_body_crop"] = False
    if args.slab_thickness is not None:
        overrides["slab_thickness"] = int(args.slab_thickness)
    return InferenceConfig.from_metadata(metadata, **overrides)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fennecseg",
        description=(
            "FennecSeg: Compact GPU-resident 3D CT segmentation models "
            "(abdomen14, spine26, thorax7)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"fennecseg {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Run CT segmentation on a NIfTI, DICOM series directory, NRRD, or MHA file.",
    )
    predict_parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input CT file (.nii, .nii.gz, .nrrd, .mha, .mhd) or DICOM directory.",
    )
    predict_parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output segmentation file path, or directory when --split-files is set.",
    )
    predict_parser.add_argument(
        "-m",
        "--model",
        default="abdomen14",
        help=(
            "Model spec (e.g., abdomen14, abdomen14@0.3.0, spine26, thorax7) "
            "or local package directory path."
        ),
    )
    predict_parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cuda, cuda:0, or cpu. Default: auto.",
    )
    predict_parser.add_argument(
        "--window-size",
        type=int,
        nargs="+",
        default=None,
        help="Override sliding-window size (1 int or 3 ints: D H W).",
    )
    predict_parser.add_argument(
        "--step-size",
        type=float,
        default=None,
        help="Override sliding-window step size fraction (e.g., 0.8).",
    )
    predict_parser.add_argument(
        "--slab-thickness",
        type=int,
        default=None,
        help="Override Z-slab thickness for GPU logit resampling.",
    )
    predict_parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable FP16 automatic mixed precision on CUDA.",
    )
    predict_parser.add_argument(
        "--no-body-crop",
        action="store_true",
        help="Disable HU > -500 body bounding-box cropping.",
    )
    predict_parser.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Disable 26-connectivity physical-volume small-component filtering.",
    )
    predict_parser.add_argument(
        "--min-volume-mm3",
        type=float,
        default=None,
        help="Override minimum connected-component volume threshold in mm^3.",
    )
    predict_parser.add_argument(
        "--ts-labels",
        action="store_true",
        help="Remap predicted model label IDs to TotalSegmentator label IDs.",
    )
    predict_parser.add_argument(
        "--split-files",
        action="store_true",
        help="Save one binary segmentation file per foreground structure into --output.",
    )
    predict_parser.add_argument(
        "--cache-dir",
        default=None,
        help="Override local model cache directory (defaults to FENNECSEG_CACHE_DIR or ~/.cache/fennecseg).",
    )
    predict_parser.add_argument(
        "--repo-id",
        default=DEFAULT_HF_REPO_ID,
        help=f"Hugging Face Hub repository ID. Default: {DEFAULT_HF_REPO_ID}.",
    )
    predict_parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only search local paths and cache; do not download from Hugging Face Hub.",
    )
    predict_parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress informational output.",
    )

    info_parser = subparsers.add_parser(
        "info",
        help="Inspect metadata and label map of a FennecSeg model package.",
    )
    info_parser.add_argument(
        "model",
        nargs="?",
        default="abdomen14",
        help="Model spec or local package directory path. Default: abdomen14.",
    )
    info_parser.add_argument(
        "--cache-dir",
        default=None,
        help="Override local model cache directory.",
    )
    info_parser.add_argument(
        "--repo-id",
        default=DEFAULT_HF_REPO_ID,
        help=f"Hugging Face Hub repository ID. Default: {DEFAULT_HF_REPO_ID}.",
    )
    info_parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only search local paths and cache; do not download from Hugging Face Hub.",
    )
    info_parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw model.json metadata as formatted JSON.",
    )

    list_parser = subparsers.add_parser(
        "list-models",
        help="List known default FennecSeg model tasks and versions.",
    )
    list_parser.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON.",
    )

    return parser


def run_predict(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    loaded = load(
        args.model,
        device=args.device,
        cache_dir=args.cache_dir,
        repo_id=args.repo_id,
        local_files_only=args.local_files_only,
    )
    config = build_inference_config(loaded.metadata, args)

    written_paths = predict(
        source=Path(args.input),
        model=loaded,
        output_path=Path(args.output),
        config=config,
        postprocess=not args.no_postprocess,
        min_volume_mm3=args.min_volume_mm3,
        use_ts_labels=args.ts_labels,
        split_files=args.split_files,
    )
    elapsed = time.perf_counter() - t_start

    if not args.quiet:
        print(
            f"[fennecseg] {loaded.metadata.task}@{loaded.metadata.version} "
            f"on {loaded.device} finished in {elapsed:.2f}s"
        )
        for path in written_paths:
            print(f"[fennecseg] wrote {path}")
    return 0


def run_info(args: argparse.Namespace) -> int:
    pkg_dir = resolve_package_dir(
        args.model,
        cache_dir=args.cache_dir,
        repo_id=args.repo_id,
        local_files_only=args.local_files_only,
    )
    metadata = load_metadata(pkg_dir)
    if args.json:
        print(json.dumps(metadata.to_dict(), indent=2))
        return 0

    print(f"Task:           {metadata.task}")
    print(f"Version:        {metadata.version}")
    print(f"Package Dir:    {pkg_dir}")
    print(f"Num Classes:    {metadata.num_classes}")
    print(f"Spacing (mm):   {metadata.spacing}")
    print(f"Clip Bounds:    {metadata.clip_bounds}")
    print(f"Mean / Std:     {metadata.mean} / {metadata.std}")
    print(f"Window Size:    {metadata.window_size}")
    print(f"Step Size:      {metadata.step_size}")
    print(f"Min Vol (mm^3): {metadata.min_volume_mm3}")
    print("Label Map:")
    for idx in sorted(metadata.label_map):
        name = metadata.label_map[idx]
        ts_id = metadata.ts_label_map.get(idx)
        suffix = f" (TS ID {ts_id})" if ts_id is not None else ""
        print(f"  {idx:2d}: {name}{suffix}")
    if metadata.benchmarks:
        print("Benchmarks:")
        for key, value in metadata.benchmarks.items():
            print(f"  {key}: {value}")
    return 0


def run_list_models(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps(DEFAULT_MODEL_VERSIONS, indent=2))
        return 0
    for task, version in sorted(DEFAULT_MODEL_VERSIONS.items()):
        print(f"{task}@{version}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        return run_predict(args)
    if args.command == "info":
        return run_info(args)
    if args.command == "list-models":
        return run_list_models(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
