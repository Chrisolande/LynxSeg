# LynxSeg

Compact, T4-Tensor-Core-native 3D CT segmentation models (`LynxSeg3D`) with exact Proposition 1 Feature-Ring Streaming Inference, Organ-Presence FP gating, and single-session Progressive Patch Scaling (PGPS) for TotalSegmentator v3.0.0 tasks (`abdomen14`, `spine26`, `thorax7`).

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

## Model Family & `abdomen14` Results (109 Test Scans)

| Model | Training | Params | Dice ↑ | NSD 2mm ↑ | NSD 3mm ↑ | Absent FPs ↓ | Streaming VRAM (15/27/47 cl) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **LynxSeg `BaseD` (Raw)** | 1 run (9.5h, Kaggle 2×T4) | **12.03M** | **0.8713** | **0.8889** | **0.9317** | 18 | **3.14 / 3.14 / 3.15 GB** |
| **LynxSeg `BaseD` + Presence Gate (`0.5`)** | 1 run (9.5h, Kaggle 2×T4) | **12.03M** | **0.8779** | **0.8941** | **0.9357** | **6** | **3.14 / 3.14 / 3.15 GB** |

Presets: `base_d` (`12.03M`), `base` (`7.76M`), `nano` (`3.76M`).

## Quick Start

### CLI

```bash
# List default models and versions
lynxseg list-models

# Inspect package metadata and label map
lynxseg info abdomen14

# Run CT segmentation on a NIfTI, NRRD, MHA, or DICOM directory
lynxseg predict -i input_ct.nii.gz -o segmentation.nii.gz -m abdomen14
```

### Python API

```python
import lynxseg

model = lynxseg.load("abdomen14", device="auto")
written_paths = lynxseg.predict(
    source="input_ct.nii.gz",
    model=model,
    output_path="segmentation.nii.gz",
)
```

## Repository Layout

- `lynxseg/`: Core package
  - `models/`: `blocks.py`, `lynxseg.py` (`LynxSeg3D`), `resenc_unet.py`
  - `losses/`: `focal.py`, `cldice.py`, `distill.py`, `composite.py`, `dice_ce.py`
  - `inference/`: `preprocess.py`, `sliding_window.py`, `resample.py`, `feature_ring.py`, `pipeline.py`
  - `io_utils.py`, `augment.py`, `postprocess.py`, `registry.py`, `cli.py`
- `training/`: Training pipeline (`train.py`, `dataset.py`, `scheduler.py`, `wandb_utils.py`)
- `scripts/`: Data pull, Kaggle launchers, evaluation, export, and GPU benchmarking
- `configs/tasks.yaml`: Task specs, label maps, TotalSegmentator ID mappings, and weak-organ weights
- `knowledge/`: Research paper dossiers and `synthesis_spec.md`
- `tests/`: Unit, parity, streaming, and PGPS integration tests

## Testing

```bash
pytest -v
```
