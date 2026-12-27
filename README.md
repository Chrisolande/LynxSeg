# FennecSeg

Compact 3D CT segmentation models and GPU-resident inference for TotalSegmentator v3.0.0 tasks (`abdomen14`, `spine26`, `thorax7`).

## Installation

```bash
pip install -e .
```

For training and running the test suite:

```bash
pip install -e ".[dev]"
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

## Tasks and Benchmarks

Target benchmarks defined in `configs/tasks.yaml`:

| Task | Version | Classes (incl. bg) | Default Min Volume (mm³) | Dice | NSD 2mm | Time / Scan | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `abdomen14` | `0.3.0` | 15 | 337.5 | 0.884 | 0.900 | 1.16 s | 4.2 GB |
| `spine26` | `0.1.0` | 27 | 0.0 | 0.894 | 0.934 | 1.20 s | 6.2 GB |
| `thorax7` | `0.1.0` | 8 | 0.0 | 0.917 | 0.903 | 1.10 s | 3.2 GB |

`spine26` excludes `vertebrae_L6` from the 25-structure evaluation mean.

## Quick Start

### CLI

```bash
# List default models and versions
fennecseg list-models

# Inspect package metadata and label map
fennecseg info abdomen14

# Run CT segmentation on a NIfTI, NRRD, MHA, or DICOM directory
fennecseg predict -i input_ct.nii.gz -o segmentation.nii.gz -m abdomen14
```

Common `predict` options:

- `--device auto|cuda|cuda:0|cpu`: Select inference device (default: `auto`).
- `--window-size D H W` (or single int): Override sliding-window size (default: `160`).
- `--step-size`: Override sliding-window step size fraction (default: `0.8`).
- `--slab-thickness`: Override Z-slab thickness for GPU logit resampling.
- `--no-amp`: Disable FP16 automatic mixed precision on CUDA.
- `--no-body-crop`: Disable HU > -500 body bounding-box cropping.
- `--no-postprocess`: Disable 26-connectivity small-component filtering.
- `--min-volume-mm3`: Override minimum connected-component volume in mm³.
- `--ts-labels`: Remap output IDs to TotalSegmentator IDs.
- `--split-files`: Write one binary mask per foreground structure to `--output`.
- `--cache-dir`, `--repo-id`, `--local-files-only`: Control model package resolution.

### Python API

```python
import fennecseg

model = fennecseg.load("abdomen14", device="auto")
written_paths = fennecseg.predict(
    source="input_ct.nii.gz",
    model=model,
    output_path="segmentation.nii.gz",
)
```

## Repository Layout

- `fennecseg/`: Core package (`model.py`, `inference.py`, `io_utils.py`, `losses.py`, `augment.py`, `postprocess.py`, `registry.py`, `cli.py`).
- `training/`: Training pipeline (`train.py`, `dataset.py`, `scheduler.py`).
- `scripts/`: Package export, evaluation, and benchmarking (`export_package.py`, `eval_metrics.py`, `benchmark.py`).
- `configs/tasks.yaml`: Task specs, label maps, TotalSegmentator ID mappings, training curriculum, and benchmarks.
- `tests/test_parity.py`: Unit, parity, and integration tests.

## Testing

```bash
pytest -v
```
