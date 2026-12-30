# LynxSeg

![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)
[![W&B Report](https://img.shields.io/badge/W%26B-Report-ffbe00?logo=weightsandbiases&logoColor=black)](https://forge.coreweave.com/wandb/olandechris-/lynxseg/reports/LynxSeg-Multi-anatomy-Segmentation-Study--VmlldzoxODQ4OTU4MQ?accessToken=n4s45g8y0ci26osiwqo8omg5mwhpfkf8p2en2gyylszyi36b998mqti38cu25csg)
![License](https://img.shields.io/badge/License-MIT-22c55e)

Compact, T4-Tensor-Core-native 3D CT segmentation (`LynxSeg3D`, `12.03M` params) with Feature-Ring Streaming Inference, Organ-Presence False-Positive Gating, and Progressive Patch Scaling (PGPS) for **TotalSegmentator v3.0.0** tasks (`abdomen14`, `thorax7`, `spine26`).

![LynxSeg3D 3-Model Evaluation](assets/lynxseg_scoreboard.png)

## 1. Project Overview

LynxSeg provides three specialist 3D segmentation models trained on free Kaggle 2×T4 GPUs in **19.0 hours total**, evaluated on the official **109 held-out TotalSegmentator v3.0.0 test scans** per task:

| Task | Evaluated Structures | Raw Dice | Gated Dice (`0.5`) | NSD @ 2mm | NSD @ 3mm | Absent FPs (Raw → Gate) | Train Time (2×T4) | Infer (T4) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`abdomen14`** ([json](outputs/lynxseg_abdomen14_test_eval_109.json)) | 14 | `0.8713` | **`0.8779`** | `0.8941` | `0.9357` | `18 → 6` | `9.5h` | n/a |
| **`thorax7`** ([json](outputs/lynxseg_thorax7_test_eval_109.json)) | 7 | `0.9035` | **`0.9253`** | `0.9051` | `0.9447` | `17 → 3` | `3.5h` | `1.81 s/scan` |
| **`spine26`** ([json](outputs/lynxseg_spine26_test_eval_109.json)) | 25 (`L6` excluded) | `0.8803` | **`0.8819`** | `0.9194` | `0.9359` | `36 → 11` | `6.0h` | `1.75 s/scan` |
| **3-Task Macro Avg** | **46** | `0.8850` | **`0.8950`** | `0.9062` | `0.9388` | **`71 → 20` (-72%)** | **`19.0h` total** | **`~1.8 s/scan`** |

`vertebrae_L6` is excluded from the `spine26` macro mean because it appears in only 1 official test scan. Model presets: `base_d` (`12.03M`), `base` (`7.76M`), and `nano` (`3.76M`).

![Per-Structure Test Dice](assets/lynxseg_per_structure.png)

## 2. Core Architectural Features

- **Tensor-Core-native 3D backbone (`LynxSeg3D`):** Dense `FastResBlock3D` encoder-decoder `(16, 32, 80, 160)` with Global Response Normalization (`GRN3D`) on coarse stages and a coprime dilated `12 mm` bottleneck trunk `d = (1, 2, 3, 5, 3, 2, 1)` for long-range multi-organ and multi-vertebra context.
- **Feature-Ring Streaming Inference (`lynxseg/inference/feature_ring.py`):** Maintains a `wd + 1` Z-ring feature buffer, defers the `1×1×1` classification projection, and streams slices directly into online trilinear resampling + argmax. Keeps peak VRAM flat (`~3.14–4.17 GiB` on T4) regardless of scan length or class count.
- **Organ-Presence False-Positive Gating:** Auxiliary presence head trained jointly with the segmentation head; at inference time, classes whose scan-level max probability falls below `0.5` are suppressed, cutting absent-organ false positives by **72%** (`71 → 20`).
- **Progressive Patch Scaling (PGPS):** Fast Phase 1 warm-up (`96³`, `bs=4`) transitioning into high-context Phase 2 (`128³`, `bs=2`).
- **High-throughput NIfTI data pipeline (`scripts/pull_totalseg_v3.py`):** Intel ISA-L fast gzip decompression (`isal.igzip`), native `uint8` mask loading, empty-mask short-circuiting, single-pass RAS reorientation, and memory-mapped `.npy` volumes with precomputed foreground sampling coordinates (`fg_coords.npz`).

### Key Engineering Findings
- **FP16 reduction overflow fix (`d4f5821`):** Replaced `torch.bmm` inside region-loss denominators with explicit FP32 summation. Under FP16 autocast, large organs (`>65,504` voxels) silently overflowed to `inf`; fixing it dropped `thorax7` `val_dice_loss` from `~0.61` to `0.2043`.
- **Early Phase 2 (`128³`) switch on `spine26`:** Warm-started `spine26` saturated `96³` (`144 mm`) crops around `2.0h` (`val_mean_dice = 0.9440`, then drifting to `0.9277` with lumbar level-ID flips). Switching directly to `128³` (`192 mm`) lifted `val_mean_dice` to **`0.9655`** and reduced lumbar `conf_px` from `1,038` to `2` pixels.

## 3. Project Structure

```text
LynxSeg/
├── configs/
│   └── tasks.yaml                 # Task specs, label maps, TotalSegmentator IDs
├── lynxseg/
│   ├── models/                    # blocks.py, lynxseg.py, resenc_unet.py
│   ├── losses/                    # focal.py, cldice.py, distill.py, composite.py, dice_ce.py
│   ├── inference/                 # preprocess.py, sliding_window.py, resample.py, feature_ring.py, pipeline.py
│   ├── augment.py                 # GPU 3D spatial & FOV augmentations
│   ├── io_utils.py                # NIfTI / DICOM / NRRD / MHA I/O with ISA-L gzip
│   ├── postprocess.py             # Connected-component & presence gating helpers
│   ├── registry.py                # Model packaging (safetensors + model.json)
│   └── cli.py                     # lynxseg CLI entrypoint
├── training/
│   ├── dataset.py                 # Memory-mapped patch dataset & coordinate sampling
│   ├── scheduler.py               # Wall-clock poly & warmup-cosine schedulers
│   ├── wandb_utils.py             # 3-plane error-map tables & artifact logging
│   └── train.py                   # DDP + AMP + EMA + PGPS training loop
├── scripts/
│   ├── pull_totalseg_v3.py        # Download, extract, and pack TotalSegmentator v3.0.0
│   ├── eval_metrics.py            # Dice and multi-tolerance NSD evaluation
│   ├── export_package.py          # Export checkpoint to safetensors + model.json
│   ├── build_presentation_figures.py
│   ├── render_3d_demo.py          # 3D marching-cubes turntable GIF & 4-view PNG
│   ├── kaggle_runner.py           # Remote Kaggle kernel runner
│   └── bench_lynxseg_gpu.py       # GPU throughput & VRAM benchmarking
├── outputs/                       # Official 109-scan held-out test evaluation JSONs
├── assets/                        # Presentation figures
└── tests/                         # Unit, parity, streaming, and loss regression tests
```

## 4. Mathematical Formulations

### Asymmetric Unified Focal Loss
Given predicted class probabilities $p_c$, ground-truth indicator $y_c \in \{0,1\}$, asymmetry weight $\delta = 0.6$, and focusing parameter $\gamma = 0.5$ (`lynxseg/losses/focal.py`):

$$\mathcal{L}_{\text{CE}}^{\text{asym}} = \frac{1}{N} \sum_{i} w_i \left(-\log p_{i, y_i}\right), \qquad w_i = \begin{cases} (1 - \delta)(1 - p_{i, y_i})^{\gamma} & y_i = 0 \\ \delta & y_i > 0 \end{cases}$$

For each foreground class $c \ge 1$ present in the batch, the modified Tversky index and region loss are computed in FP32 to prevent FP16 summation overflow:

$$\text{mTI}_c = \frac{\text{TP}_c + \epsilon}{\text{TP}_c + \delta\,\text{FP}_c + (1 - \delta)\,\text{FN}_c + \epsilon}, \qquad \mathcal{L}_{\text{Tversky}} = \frac{1}{|\mathcal{C}_{\text{present}}|} \sum_{c \in \mathcal{C}_{\text{present}}} (1 - \text{mTI}_c)^{1 - \gamma}$$

$$\mathcal{L}_{\text{UF}} = \lambda\,\mathcal{L}_{\text{CE}}^{\text{asym}} + (1 - \lambda)\,\mathcal{L}_{\text{Tversky}}, \qquad \lambda = 0.5$$

### Composite Multi-Scale Objective
The full training loss (`lynxseg/losses/composite.py`) combines deep supervision with normalized weights $w_s \propto (1.0, 0.5, 0.25, 0.125)$, optional tubular soft-clDice ($\lambda_{\text{cl}} = 0.15$ for `abdomen14` vessels/esophagus and `thorax7` trachea; disabled for `spine26`), and binary cross-entropy on the organ-presence head ($\lambda_{\text{pres}} = 0.20$):

$$\mathcal{L}_{\text{total}} = \sum_{s} w_s\,\mathcal{L}_{\text{UF}}^{(s)} + \lambda_{\text{cl}}\,\mathcal{L}_{\text{clDice}} + \lambda_{\text{pres}}\,\mathcal{L}_{\text{BCE}}^{\text{presence}}$$

## 5. Getting Started

### Installation

```bash
pip install -e .
```

For training, evaluation, and tests:

```bash
pip install -e ".[dev]"
pip install -r requirements.txt
```

### Environment Variables

```bash
export WANDB_API_KEY=<your-wandb-key>
export HF_TOKEN=<your-hf-token>
```

## 6. Usage & Workflows

### CLI Inference

```bash
lynxseg list-models
lynxseg info abdomen14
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

### Data Preparation

```bash
python3 -m scripts.pull_totalseg_v3 \
  --tasks spine26 --pack-task spine26 --workers 4 --delete-raw-after-pack
```

### Training (2×GPU DDP + FP16 + PGPS)

```bash
python3 -m accelerate.commands.launch --num_processes=2 --mixed_precision=fp16 \
  -m training.train \
  --data-root /path/to/packed_spine26 \
  --output-dir runs/lynxseg_spine26 \
  --task spine26 --model-arch lynxseg_base_d --loss-name lynxseg \
  --optimizer-name adamw --scheduler-name cosine \
  --budget-hours 6.0 --phase1-patch-size 96 96 96 --phase1-batch-size 4 --phase1-fraction 0.6 \
  --batch-size 2 --initial-lr 0.0015 --ema-decay 0.999 --compile-model --wandb-project lynxseg
```

### Evaluation & Visualization

```bash
# Regenerate standalone presentation PNGs from outputs/
python scripts/build_presentation_figures.py

# Render 3D marching-cubes turntable GIF and 4-view PNG from a real CT prediction
python scripts/render_3d_demo.py --mask pred_spine26.nii.gz --out-gif assets/spine26_3d.gif --out-png assets/spine26_3d.png

# Run test suite
pytest -v
```

## 7. Weights & Biases Integration

**Full Report:** [LynxSeg Multi-anatomy Segmentation Study](https://forge.coreweave.com/wandb/olandechris-/lynxseg/reports/LynxSeg-Multi-anatomy-Segmentation-Study--VmlldzoxODQ4OTU4MQ?accessToken=n4s45g8y0ci26osiwqo8omg5mwhpfkf8p2en2gyylszyi36b998mqti38cu25csg)

Each training run logs validation curves (`val/loss`, `val/ce`, `val/dice`, `val/mean_dice`), a sortable 3-plane `val/predictions_table` (`raw_ct`, interactive `ground_truth` and `prediction` masks, RGB `error_map` with FN=red, FP=cyan, class confusion=amber), held-out test tables (`test/per_structure_table`, `test/per_case_table`, `test/predictions_table`), and a final model artifact (`lynxseg-<task>:best,final`):

| Task | W&B Run | Best `val_mean_dice` | Checkpoints |
| --- | --- | :---: | --- |
| **`abdomen14`** | [`3g8z55pq`](https://wandb.ai/olandechris-/lynxseg/runs/3g8z55pq) | `0.9237` | `ChrisOlande/lynxseg-ckpts/abdomen14` |
| **`thorax7`** | [`j804eysf`](https://wandb.ai/olandechris-/lynxseg/runs/j804eysf) | `0.9741` | `ChrisOlande/lynxseg-ckpts/thorax7` |
| **`spine26`** | [`rlguxc5l`](https://wandb.ai/olandechris-/lynxseg/runs/rlguxc5l) | `0.9655` | `ChrisOlande/lynxseg-ckpts/spine26` |

## 8. License

Released under the [MIT License](LICENSE). Dataset (`TotalSegmentator v3.0.0`) is subject to its own CC BY 4.0 license terms.
