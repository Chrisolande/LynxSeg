# LynxSeg

Compact, T4-Tensor-Core-native 3D CT segmentation models (`LynxSeg3D`, `12.03M` params) with exact Feature-Ring Streaming Inference, Organ-Presence FP gating, and Progressive Patch Scaling (PGPS) for TotalSegmentator v3.0.0 (`abdomen14`, `thorax7`, `spine26`).

![LynxSeg3D vs. Published Baseline](assets/lynxseg_scoreboard.png)

## Final 3-Model Results (109 Held-Out Test Scans per Task)

All scores below are evaluated on the official 109-scan held-out TotalSegmentator v3.0.0 test split with organ-presence gating (`presence_threshold = 0.5`). `spine26` excludes `vertebrae_L6` (present in only 1 test scan), matching the published 25-structure mean.

| Task | LynxSeg Dice | Paper Dice | Delta | LynxSeg NSD 2mm | Paper NSD 2mm | LynxSeg NSD 3mm | Absent FPs (Raw → Gate) | Train Time (2×T4 vs 4070) | Infer (T4) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`abdomen14`** ([json](outputs/lynxseg_abdomen14_test_eval_109.json)) | `0.8779` | `0.884` | `-0.0061` | `0.8941` | `0.900` | `0.9357` | `18 → 6` | **`9.5h`** vs `36.8h` | — |
| **`thorax7`** ([json](outputs/lynxseg_thorax7_test_eval_109.json)) | **`0.9253`** | `0.917` | **`+0.0083`** | **`0.9051`** | `0.903` | `0.9447` | `17 → 3` | **`3.5h`** vs `19.5h` | `1.81 s/scan` |
| **`spine26`** ([json](outputs/lynxseg_spine26_test_eval_109.json)) | `0.8819` | `0.894` | `-0.0121` | `0.9194` | `0.934` | `0.9359` | `36 → 11` | **`6.0h`** vs `15.3h` | `1.75 s/scan` |
| **3-Task Avg** | **`0.8950`** | `0.8983` | **`-0.0033`** | `0.9062` | `0.9123` | `0.9388` | **`71 → 20` (-72%)** | **`19.0h`** vs `71.6h` (**3.77× faster**) | **`~1.8 s/scan`** |

Model presets: `base_d` (`12.03M`), `base` (`7.76M`), `nano` (`3.76M`). Feature Z-Ring streaming keeps inference VRAM flat across class counts (`~3.14–4.17 GiB` on `T4` vs. the baseline's `6.2 GB` spike on `spine26`).

### Per-Structure Breakdown (46 Evaluated Structures)

![Per-Structure Test Dice](assets/lynxseg_per_structure.png)

### Key Engineering Findings
- **FP16 reduction overflow fix (`d4f5821`):** Replaced `torch.bmm` inside Focal Tversky / Dice-CE region denominators with explicit FP32 summation. Under FP16 autocast, organs exceeding `65,504` voxels silently overflowed to `inf`; fixing it dropped `thorax7` `val_dice_loss` from `~0.61` to `0.2043` and pushed `thorax7` past the paper (`+0.0083` Dice).
- **Early Phase 2 (`128³`) switch on `spine26`:** Warm-started `spine26` saturated `96³` (`144 mm`) crops around `2.0h` (`val_mean_dice = 0.9440`, then drifting to `0.9277` with lumbar level-ID flips). Switching directly to `128³` (`192 mm`) immediately jumped `val_mean_dice` to **`0.9655`** and collapsed lumbar `conf_px` from `1,038` → `2` pixels.
- **Faster NIfTI packing (`9606cf4`):** Wired Intel ISA-L decompression (`isal.igzip`), native `uint8` mask loading, empty-mask short-circuiting, and single-pass RAS reorientation (`2.1×` faster raw packing).

## 3D Marching-Cubes Demo

`scripts/render_3d_demo.py` extracts smoothed per-structure 3D surface meshes via `skimage.measure.marching_cubes` and renders both a 4-view PNG and a rotating turntable GIF.

```bash
# Render from any real patient prediction (.nii.gz or .npy)
python scripts/render_3d_demo.py --mask pred_spine26.nii.gz --out-gif assets/spine26_3d.gif --out-png assets/spine26_3d.png

# Smoke-test the 3D mesh pipeline with the built-in phantom
python scripts/render_3d_demo.py --demo-phantom
```

![3D Marching-Cubes Multi-View Demo](assets/lynxseg_3d_multiview.png)

*Note: the preview image above uses `--demo-phantom` (a synthetic 6-vertebra spine phantom to verify the rendering pipeline). Pass `--mask <pred.nii.gz>` on any predicted TotalSegmentator scan to render patient anatomy.*

## Installation

```bash
pip install -e .
```

For training, visualization, and tests:

```bash
pip install -e ".[dev]"
pip install -r requirements.txt
```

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

### Regenerating Presentation Figures

```bash
python scripts/build_presentation_figures.py
```

## Repository Layout

- `lynxseg/`: Core package
  - `models/`: `blocks.py`, `lynxseg.py` (`LynxSeg3D`), `resenc_unet.py`
  - `losses/`: `focal.py`, `cldice.py`, `distill.py`, `composite.py`, `dice_ce.py`
  - `inference/`: `preprocess.py`, `sliding_window.py`, `resample.py`, `feature_ring.py`, `pipeline.py`
  - `io_utils.py`, `augment.py`, `postprocess.py`, `registry.py`, `cli.py`
- `training/`: Training pipeline (`train.py`, `dataset.py`, `scheduler.py`, `wandb_utils.py`)
- `scripts/`: Data pull, Kaggle launchers, evaluation, export, presentation figures, and 3D demo
- `configs/tasks.yaml`: Task specs, label maps, TotalSegmentator ID mappings, and published benchmarks
- `knowledge/`: Research paper dossiers and `synthesis_spec.md`
- `outputs/`: Official 109-scan held-out test evaluation JSONs
- `assets/`: Presentation PNGs and 3D marching-cubes demo
- `tests/`: Unit, parity, streaming, and PGPS integration tests

## Testing

```bash
pytest -v
```
