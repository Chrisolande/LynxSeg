#!/usr/bin/env python3
"""Download, selectively extract, and optionally pack TotalSegmentator v3.0.0 into fast .npy files."""

from __future__ import annotations

import concurrent.futures
import html
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from training.dataset import (
    DEFAULT_SPLIT_SEED,
    DEFAULT_VAL_HOLDOUT,
    TaskSpec,
    discover_totalseg_cases,
    load_array_zyx,
    load_case_label,
    load_task_spec,
    load_tasks_yaml,
)

ZENODO_RECORD_ID = "22688904"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "tasks.yaml"

app = typer.Typer(help="Pull and prepare TotalSegmentator v3.0.0 for FennecSeg training.")


def fetch_zenodo_metadata(record_id: str = ZENODO_RECORD_ID) -> dict[str, Any]:
    """Query Zenodo REST API for TotalSegmentator v3.0.0 archive size and mirror URLs."""
    url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "FennecSeg-DataPull/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    files = data.get("files") or []
    zip_entry = next((f for f in files if str(f.get("key", "")).endswith(".zip")), None)
    if zip_entry is None:
        raise RuntimeError(f"No zip archive found in Zenodo record {record_id}")

    desc = html.unescape(str(data.get("metadata", {}).get("description", "")))
    dropbox_match = re.search(r"https://www\.dropbox\.com/[^\s\"'<>]+", desc)
    dropbox_url: str | None = None
    if dropbox_match:
        raw_dbx = dropbox_match.group(0).rstrip(".,);")
        if "dl=0" in raw_dbx:
            dropbox_url = raw_dbx.replace("dl=0", "dl=1")
        elif "dl=1" in raw_dbx:
            dropbox_url = raw_dbx
        else:
            sep = "&" if "?" in raw_dbx else "?"
            dropbox_url = f"{raw_dbx}{sep}dl=1"

    return {
        "record_id": record_id,
        "filename": str(zip_entry["key"]),
        "size_bytes": int(zip_entry["size"]),
        "checksum": str(zip_entry.get("checksum", "")),
        "zenodo_url": str(zip_entry["links"]["self"]),
        "dropbox_url": dropbox_url,
    }


def is_valid_zip_archive(path: Path, expected_size: int | None = None) -> bool:
    """Return True if path exists, starts with ZIP magic bytes, and matches expected size."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        return False
    if size < 64:
        return False
    with path.open("rb") as handle:
        magic = handle.read(4)
    return magic == b"PK\x03\x04" and zipfile.is_zipfile(path)


def download_with_tool(url: str, dest: Path, expected_size: int | None = None) -> bool:
    """Download a large archive with resume support using aria2c (if present) or curl."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_valid_zip_archive(dest, expected_size):
        print(f"[download] Verified existing archive: {dest} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
        return True

    # If a previous partial attempt wrote an HTML error page, remove it before resuming.
    if dest.is_file() and dest.stat().st_size < 10_000_000:
        with dest.open("rb") as handle:
            if handle.read(4) != b"PK\x03\x04":
                dest.unlink(missing_ok=True)

    aria2 = shutil.which("aria2c")
    if aria2:
        cmd = [
            aria2,
            "-x",
            "8",
            "-s",
            "8",
            "-k",
            "8M",
            "-c",
            "--max-tries=10",
            "--retry-wait=5",
            "--summary-interval=30",
            "--console-log-level=notice",
            "-d",
            str(dest.parent),
            "-o",
            dest.name,
            url,
        ]
    else:
        cmd = [
            "curl",
            "-L",
            "-C",
            "-",
            "--fail",
            "--retry",
            "10",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "-o",
            str(dest),
            url,
        ]

    print(f"[download] Running: {' '.join(cmd[:-1])} <url>", flush=True)
    t0 = time.monotonic()
    result = subprocess.run(cmd, check=False)
    elapsed = time.monotonic() - t0
    if result.returncode != 0:
        print(f"[download] Command exited with code {result.returncode} after {elapsed:.1f}s", flush=True)
        return False

    if is_valid_zip_archive(dest, expected_size):
        print(f"[download] Completed & verified in {elapsed:.1f}s ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
        return True

    actual = dest.stat().st_size if dest.is_file() else 0
    print(f"[download] Size/ZIP check failed (got {actual}, expected {expected_size})", flush=True)
    return False


def resolve_required_structures(config_path: Path, tasks_arg: str) -> set[str] | None:
    """Return set of required TotalSegmentator structure names, or None for all structures."""
    cleaned = tasks_arg.strip().lower()
    if cleaned in ("all", "*"):
        return None
    all_cfg = load_tasks_yaml(config_path).get("tasks") or {}
    selected = [t.strip() for t in tasks_arg.split(",") if t.strip()]
    structures: set[str] = set()
    for name in selected:
        if name not in all_cfg:
            raise KeyError(f"Unknown task '{name}'. Available: {', '.join(sorted(all_cfg))}")
        spec = load_task_spec(config_path, name)
        for cls_id, cls_name in spec.label_map.items():
            if cls_id > 0:
                structures.add(cls_name)
    return structures


def extract_zip_selective(
    zip_path: Path,
    extract_dir: Path,
    required_structures: set[str] | None = None,
) -> Path:
    """Extract TotalSegmentator zip (all files or only CT + required structure masks)."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    extracted_count = 0
    skipped_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        top_prefixes = {m.filename.split("/", 1)[0] for m in members if "/" in m.filename}
        strip_prefix = next(iter(top_prefixes)) + "/" if len(top_prefixes) == 1 and not next(iter(top_prefixes)).startswith("s") else ""

        for info in members:
            if info.is_dir():
                continue
            rel = info.filename[len(strip_prefix) :] if strip_prefix and info.filename.startswith(strip_prefix) else info.filename
            if not rel or rel.startswith("__MACOSX"):
                continue

            if required_structures is not None:
                parts = rel.split("/")
                is_meta = len(parts) == 1 and parts[0].endswith(".csv")
                is_ct = len(parts) == 2 and parts[1] in ("ct.nii.gz", "ct.nii")
                is_needed_seg = (
                    len(parts) == 3
                    and parts[1] == "segmentations"
                    and parts[2].removesuffix(".nii.gz").removesuffix(".nii") in required_structures
                )
                if not (is_meta or is_ct or is_needed_seg):
                    continue

            target = extract_dir / rel
            if target.is_file() and target.stat().st_size == info.file_size:
                skipped_count += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted_count += 1
            if extracted_count % 5000 == 0:
                print(f"[extract] extracted={extracted_count:,} skipped={skipped_count:,} ({time.monotonic() - t0:.1f}s)", flush=True)

    print(
        f"[extract] Done in {time.monotonic() - t0:.1f}s: extracted={extracted_count:,}, skipped={skipped_count:,} -> {extract_dir}",
        flush=True,
    )
    return extract_dir


def pack_single_case(args: tuple[str, str, str | None, str, dict[str, Any], bool, int, int]) -> tuple[str, np.ndarray | None]:
    """Worker function: convert one NIfTI case into RAS float32 ct.npy + uint8 label.npy and sample fg voxels."""
    case_id, image_path_str, seg_dir_str, out_case_dir_str, task_dict, collect_fg, max_voxels, seed = args
    out_dir = Path(out_case_dir_str)
    ct_out = out_dir / "ct.npy"
    lbl_out = out_dir / "label.npy"
    task_spec = TaskSpec.model_validate(task_dict)

    if ct_out.is_file() and lbl_out.is_file():
        if not collect_fg:
            return case_id, None
        image = np.load(ct_out, mmap_mode="r")
        label = np.load(lbl_out, mmap_mode="r")
        fg = np.asarray(image[label > 0], dtype=np.float32)
    else:
        from training.dataset import CaseRecord

        record = CaseRecord(
            case_id=case_id,
            image_path=Path(image_path_str),
            seg_dir=Path(seg_dir_str) if seg_dir_str else None,
        )
        image = load_array_zyx(record.image_path, dtype=np.float32)
        label = load_case_label(record, task_spec, image.shape).astype(np.uint8, copy=False)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_ct = out_dir / "ct.tmp.npy"
        tmp_lbl = out_dir / "label.tmp.npy"
        np.save(tmp_ct, image)
        np.save(tmp_lbl, label)
        os.replace(tmp_ct, ct_out)
        os.replace(tmp_lbl, lbl_out)
        fg = image[label > 0] if collect_fg else None
        del image, label

    if fg is None or fg.size == 0:
        return case_id, None
    if fg.size > max_voxels:
        rng = np.random.default_rng(seed)
        fg = fg[rng.choice(fg.size, size=max_voxels, replace=False)]
    return case_id, fg.astype(np.float32, copy=False)


def pack_task_to_npy(
    raw_dir: Path,
    packed_dir: Path,
    task_name: str,
    config_path: Path,
    workers: int = 4,
    val_holdout: int = DEFAULT_VAL_HOLDOUT,
    split_seed: int = DEFAULT_SPLIT_SEED,
    max_voxels_per_case: int = 100_000,
) -> Path:
    """Pack extracted NIfTI scans into fast uncompressed RAS .npy files and compute train intensity stats."""
    task_spec = load_task_spec(config_path, task_name)
    packed_dir.mkdir(parents=True, exist_ok=True)
    meta_src = raw_dir / "meta.csv"
    if meta_src.is_file():
        shutil.copy2(meta_src, packed_dir / "meta.csv")

    all_cases = discover_totalseg_cases(raw_dir, split="all", val_holdout=val_holdout, seed=split_seed)
    train_ids = {c.case_id for c in discover_totalseg_cases(raw_dir, split="train", val_holdout=val_holdout, seed=split_seed)}
    task_dict = task_spec.model_dump()

    work_items = [
        (
            rec.case_id,
            str(rec.image_path),
            str(rec.seg_dir) if rec.seg_dir else None,
            str(packed_dir / rec.case_id),
            task_dict,
            rec.case_id in train_ids,
            max_voxels_per_case,
            split_seed + idx,
        )
        for idx, rec in enumerate(all_cases)
    ]

    print(f"[pack] Packing {len(work_items)} cases for task={task_name} using {workers} workers -> {packed_dir}", flush=True)
    t0 = time.monotonic()
    fg_samples: list[np.ndarray] = []
    done = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers), max_tasks_per_child=50) as pool:
        for _, fg in pool.map(pack_single_case, work_items, chunksize=1):
            done += 1
            if fg is not None and fg.size > 0:
                fg_samples.append(fg)
            if done % 100 == 0 or done == len(work_items):
                print(f"[pack] {done}/{len(work_items)} cases ({time.monotonic() - t0:.1f}s)", flush=True)

    stats_path = packed_dir / "intensity_stats.json"
    if fg_samples:
        all_fg = np.concatenate(fg_samples, axis=0)
        p0_5, p99_5 = np.percentile(all_fg, [0.5, 99.5]).astype(np.float64)
        clipped = np.clip(all_fg, p0_5, p99_5)
        stats = {
            "task": task_name,
            "num_cases": len(train_ids),
            "clip_bounds": [float(p0_5), float(p99_5)],
            "mean": float(clipped.mean()),
            "std": float(max(clipped.std(), 1e-6)),
        }
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"[stats] Saved {stats_path}: {stats}", flush=True)
    return stats_path


@app.command("pull")
def cmd_pull(
    dest_root: Annotated[Path, typer.Option("--dest-root", help="Root directory for dataset download and extraction.")] = Path("/tmp/totalseg_v3"),
    tasks: Annotated[str, typer.Option("--tasks", help="Comma-separated tasks to extract (or 'all').")] = "abdomen14",
    config_path: Annotated[Path, typer.Option("--config-path", help="Path to configs/tasks.yaml.")] = DEFAULT_CONFIG_PATH,
    pack_task: Annotated[str | None, typer.Option("--pack-task", help="Optional task name to pre-pack into fast .npy volumes + intensity stats.")] = None,
    workers: Annotated[int, typer.Option("--workers", help="CPU worker processes for .npy packing.")] = max(1, min(2, os.cpu_count() or 2)),
    prefer_mirror: Annotated[bool, typer.Option("--prefer-mirror/--no-prefer-mirror", help="Try official Dropbox mirror before Zenodo.")] = True,
    keep_zip: Annotated[bool, typer.Option("--keep-zip/--no-keep-zip", help="Keep downloaded zip archive after extraction.")] = False,
    record_id: Annotated[str, typer.Option("--record-id", help="Zenodo record ID.")] = ZENODO_RECORD_ID,
) -> None:
    """Download TotalSegmentator v3.0.0, extract required files, and optionally pack to .npy."""
    meta = fetch_zenodo_metadata(record_id)
    print(
        f"[zenodo] record={meta['record_id']} file={meta['filename']} size={meta['size_bytes'] / 1e9:.2f} GB "
        f"mirror={'yes' if meta['dropbox_url'] else 'no'}",
        flush=True,
    )

    zip_path = dest_root / meta["filename"]
    urls: list[tuple[str, str]] = []
    if prefer_mirror and meta["dropbox_url"]:
        urls.append(("dropbox", meta["dropbox_url"]))
    urls.append(("zenodo", meta["zenodo_url"]))
    if not prefer_mirror and meta["dropbox_url"]:
        urls.append(("dropbox", meta["dropbox_url"]))

    downloaded = is_valid_zip_archive(zip_path, meta["size_bytes"])
    if not downloaded:
        for label, url in urls:
            print(f"[download] Trying source={label}...", flush=True)
            if download_with_tool(url, zip_path, meta["size_bytes"]):
                downloaded = True
                break
    if not downloaded:
        raise typer.Exit(code=1)

    required_structures = resolve_required_structures(config_path, tasks)
    raw_dir = dest_root / "raw"
    extract_zip_selective(zip_path, raw_dir, required_structures=required_structures)

    if not keep_zip:
        zip_path.unlink(missing_ok=True)
        print(f"[cleanup] Removed archive {zip_path}", flush=True)

    train_cases = discover_totalseg_cases(raw_dir, split="train")
    val_cases = discover_totalseg_cases(raw_dir, split="val")
    test_cases = discover_totalseg_cases(raw_dir, split="test")
    print(f"[verify] Discovered raw cases: train={len(train_cases)} val={len(val_cases)} test={len(test_cases)}", flush=True)

    if pack_task:
        packed_dir = dest_root / f"packed_{pack_task}"
        pack_task_to_npy(raw_dir, packed_dir, pack_task, config_path, workers=workers)
        p_train = discover_totalseg_cases(packed_dir, split="train")
        p_val = discover_totalseg_cases(packed_dir, split="val")
        p_test = discover_totalseg_cases(packed_dir, split="test")
        print(f"[verify] Discovered packed cases: train={len(p_train)} val={len(p_val)} test={len(p_test)}", flush=True)


if __name__ == "__main__":
    app()
