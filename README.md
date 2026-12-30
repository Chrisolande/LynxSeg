<h1 align="center">LynxSeg</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776ab?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://huggingface.co/ChrisOlande/lynxseg-ckpts"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20models-ChrisOlande%2Flynxseg--ckpts-yellow" alt="Hugging Face Models"></a>
  <a href="https://forge.coreweave.com/wandb/olandechris-/lynxseg/reports/LynxSeg-Multi-anatomy-Segmentation-Study--VmlldzoxODQ4OTU4MQ?accessToken=n4s45g8y0ci26osiwqo8omg5mwhpfkf8p2en2gyylszyi36b998mqti38cu25csg"><img src="https://img.shields.io/badge/W%26B-Report-ffbe00?logo=weightsandbiases&logoColor=black" alt="W&B Report"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License"></a>
</p>

<p align="center"><img src="assets/lynxseg_hero.png" alt="LynxSeg3D predictions on CT scan s0505: axial and coronal ground truth vs prediction (Dice 0.9593)" width="100%"></p>

Compact, T4-Tensor-Core-native 3D CT segmentation models (`LynxSeg3D`, `12.03M` params) and a GPU-resident streaming inference library for **TotalSegmentator v3.0.0**. No TotalSegmentator or nnU-Net installation needed at inference time.

| Model | Structures | Dice (raw) | Dice (gated `0.5`) | NSD 2 mm | NSD 3 mm | Absent FPs | Train (2×T4) | Infer (T4) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`abdomen14`** ([json](outputs/lynxseg_abdomen14_test_eval_109.json)) | 14 | `0.8713` | **`0.8779`** | `0.8941` | `0.9357` | `18 → 6` | `9.5h` | n/a |
| **`thorax7`** ([json](outputs/lynxseg_thorax7_test_eval_109.json)) | 7 | `0.9035` | **`0.9253`** | `0.9051` | `0.9447` | `17 → 3` | `3.5h` | `1.81 s/scan` |
| **`spine26`** ([json](outputs/lynxseg_spine26_test_eval_109.json)) | 25\* | `0.8803` | **`0.8819`** | `0.9194` | `0.9359` | `36 → 11` | `6.0h` | `1.75 s/scan` |
| **3-Task Macro Avg** | **46** | `0.8850` | **`0.8950`** | `0.9062` | `0.9388` | **`71 → 20` (-72%)** | **`19.0h`** | **`~1.8 s/scan`** |

All scores are on the official **109 held-out TotalSegmentator v3.0.0 test scans** per task. \* `vertebrae_L6` is excluded from the `spine26` macro mean because it appears in only 1 official test scan. Available presets: `base_d` (`12.03M`), `base` (`7.76M`), and `nano` (`3.76M`).

## Install

```bash
pip install -e .
```

For training and evaluation scripts:

```bash
pip install -e ".[dev]"
```

## Use

### Python

```python
import lynxseg

model = lynxseg.load("abdomen14", device="auto")
lynxseg.predict("input_ct.nii.gz", model=model, output_path="segmentation.nii.gz")
```

### CLI

```bash
lynxseg list-models
lynxseg info abdomen14
lynxseg predict -i input_ct.nii.gz -o segmentation.nii.gz -m abdomen14
```

Reads NIfTI (`.nii`/`.nii.gz`), DICOM series directories, NRRD, and MHA/MHD in any orientation or spacing, and writes predictions back in the original input grid. Optional flags: `--ts-labels` (TotalSegmentator IDs), `--split-files` (one binary mask per structure), `--no-postprocess`.

## Per-Structure Performance

<p align="center"><img src="assets/lynxseg_per_structure.png" alt="Per-structure held-out test Dice for abdomen14, thorax7, and spine26" width="100%"></p>

### What makes it fast and small
- **Feature-ring streaming inference:** maintains a `wd + 1` Z-ring feature buffer, defers the `1×1×1` classification head, and streams slices directly into online trilinear resampling + argmax — keeping peak VRAM flat (`~3.14–4.17 GiB` on T4) regardless of scan length or class count.
- **Organ-presence gating:** an auxiliary presence head suppresses classes whose scan-level max probability falls below `0.5`, cutting absent-organ false positives by **72%** (`71 → 20`).
- **Progressive Patch Scaling (PGPS):** trains Phase 1 on `96³` (`bs=4`) crops before switching to `128³` (`bs=2`) for full anatomical context.
- **Tensor-Core-native backbone:** 4-stage `FastResBlock3D` encoder-decoder `(16, 32, 80, 160)` with `GRN3D` on coarse stages and a coprime dilated bottleneck trunk `d = (1, 2, 3, 5, 3, 2, 1)`.

### Notable training findings
- **FP16 reduction overflow fix (`d4f5821`):** replacing `torch.bmm` in region-loss denominators with FP32 summation prevented silent `inf` overflow on organs `>65,504` voxels under FP16 AMP, dropping `thorax7` `val_dice_loss` from `~0.61` to `0.2043`.
- **Early Phase 2 switch on `spine26`:** `96³` (`144 mm`) crops saturated around `2.0h` (`val_mean_dice = 0.9440`, drifting to `0.9277` with lumbar level-ID flips). Switching directly to `128³` (`192 mm`) lifted `val_mean_dice` to **`0.9655`** and cut lumbar `conf_px` from `1,038` to `2` pixels.

## Reproducing Data, Training & Evaluation

Environment variables (`WANDB_API_KEY`, `HF_TOKEN`) are **optional** and only needed when logging to W&B or pushing private checkpoints.

```bash
# 1. Download and stream-pack TotalSegmentator v3.0.0 directly to .npy
python3 -m scripts.pull_totalseg_v3 --task spine26 --workers 4

# 2. Train (2xGPU DDP + FP16 + PGPS)
python3 -m accelerate.commands.launch --num_processes=2 --mixed_precision=fp16 \
  -m training.train \
  --data-root /path/to/packed_spine26 \
  --output-dir runs/lynxseg_spine26 \
  --task spine26 --model-arch lynxseg_base_d \
  --budget-hours 6.0 --phase1-patch-size 96 96 96 --phase1-batch-size 4 --phase1-fraction 0.6 \
  --batch-size 2 --initial-lr 0.0015 --ema-decay 0.999 --compile-model --wandb-project lynxseg

# 3. Evaluate Dice & multi-tolerance NSD
python3 -m scripts.eval_metrics --pred-dir /path/to/preds --data-root /path/to/data --task spine26
```

## Weights & Biases

**Full study & qualitative tables:** [LynxSeg Multi-anatomy Segmentation Study](https://forge.coreweave.com/wandb/olandechris-/lynxseg/reports/LynxSeg-Multi-anatomy-Segmentation-Study--VmlldzoxODQ4OTU4MQ?accessToken=n4s45g8y0ci26osiwqo8omg5mwhpfkf8p2en2gyylszyi36b998mqti38cu25csg)

| Task | W&B Run | Best `val_mean_dice` | Checkpoints |
| --- | --- | :---: | --- |
| **`abdomen14`** | [`3g8z55pq`](https://wandb.ai/olandechris-/lynxseg/runs/3g8z55pq) | `0.9237` | `ChrisOlande/lynxseg-ckpts/abdomen14` |
| **`thorax7`** | [`j804eysf`](https://wandb.ai/olandechris-/lynxseg/runs/j804eysf) | `0.9741` | `ChrisOlande/lynxseg-ckpts/thorax7` |
| **`spine26`** | [`rlguxc5l`](https://wandb.ai/olandechris-/lynxseg/runs/rlguxc5l) | `0.9655` | `ChrisOlande/lynxseg-ckpts/spine26` |

## License & Attribution

Code and weights are released under the [MIT License](LICENSE). Training data comes from [TotalSegmentator v3.0.0](https://zenodo.org/records/22688904) (CC BY 4.0).

*LynxSeg is intended for research and exploratory use only. It is not a certified medical device and should not be used for primary clinical diagnosis.*
