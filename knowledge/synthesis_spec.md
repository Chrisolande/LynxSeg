# Clean-Room Replacement Architecture & Fast Training Specification

> **Status:** Implemented & Verified on Kaggle T4×2 (`LynxSeg3D`, `abdomen14` 109-scan test evaluated)  
> **Grounded In:** Full LaTeX source extractions of 7 papers in `knowledge/papers/` + audit of `fennecseg/` & `training/` + live Kaggle T4 silicon profiling + empirical 109-scan `abdomen14` results.

---

## 1. Executive Summary & Target Scoreboard

Your empirical Run 1 (`abdomen14`, 4.5h) proved the training/eval pipeline is healthy and exposed the exact two flaws of FennecSeg's 18M dense `ResidualEncoderUNet3D`:
1. **Absent-organ FP bleed (`+0.0200` Dice gap raw → filtered):** `PresentClassSoftDiceLoss(present_only=True)` produces small false-positive speckles on absent organs, forcing FennecSeg to rely on a destructive `337.5 mm³` connected-component cutoff that deletes real small organs (adrenals, partial organs).
2. **Slow convergence & fine-boundary lag (`NSD 2mm: -0.0346` vs `NSD 3mm: -0.0219`):** FennecSeg burns **`662.0 GFLOPs`** per `128³` patch on dense `3×3×3` convolutions with `deep_supervision=False` and plain SGD (`mom=0.99`), requiring 37h on an RTX 4070 (50–70h+ on Kaggle T4×2) and spiking to **6.2 GB VRAM** on `spine26`.

### Target Scoreboard (`abdomen14` / `spine26` / `thorax7`)

| Metric | Your Run 1 Raw | Your Run 1 + Filter | FennecSeg 0.3.0 (37h 4070) | **New Clean-Room Target (1 Kaggle Session)** |
| :--- | :---: | :---: | :---: | :---: |
| **Params** | 17.98M | 17.98M | 17.98M | **10.14M** (`BaseD`) / **6.76M** (`Base`) / **1.69M** (`Nano`) |
| **GFLOPs @ `128³`** | 662.0 | 662.0 | 662.0 | **157.5** (`4.20×` less) / **139.2** (`4.75×` less) |
| **GFLOPs @ `96³` (Phase 1)** | 279.3 | 279.3 | — | **66.4** (`9.96×` less than FS `128³`) |
| **`abdomen14` Dice (Raw / Gated)** | 0.8376 | 0.8576 | 0.869 / 0.884 | **≥ 0.885–0.895** (without blind `337.5 mm³` cutoff) |
| **`abdomen14` NSD 2mm** | 0.8469 | 0.8654 | 0.900 | **≥ 0.905** |
| **Peak Inference VRAM (`spine26` / Unified)** | ~4.2–6.2 GB | ~4.2–6.2 GB | 4.2 / 6.2 GB | **≤ 2.5–3.0 GB flat** (15, 27, or 117 classes) |
| **Kaggle T4×2 Training Time** | 4.5h (partial) | — | ~50–70h (3 runs) | **~6–10h total** (1 single Kaggle 10.5h session) |

---

## 2. Cross-Paper Conflict Resolution Matrix

Every design conflict across the 7 papers is resolved explicitly below:

| Design Axis | Competing Paper Choices | Resolution for Our Model | Exact Justification & Citation |
| :--- | :--- | :--- | :--- |
| **High-Res vs. Coarse Compute** | **SegLite-CT** (`2612.32524`): 3mm + 24k-param 1.5mm head (caps at 0.842 Dice, 0.854 NSD 1.5mm). **FennecSeg**: full 5-stage dense `3×3×3` at 1.5mm (662 GFLOPs). | **4-stage `1.5 / 3 / 6 / 12 mm` hybrid:** thin `MedNeXt-v2` DW-GRN stages at `1.5/3/6mm` + high-capacity dilated `12mm` trunk. | Keeps `1.5mm` NSD 2mm sharpness (fixes SegLite-CT's weak 24k detail head [seglite_ct.md §4.1]) while cutting FLOPs **4.20×** vs FennecSeg (`157.5` vs `662.0` GFLOPs). |
| **Large Receptive Field Mechanism** | **MedNeXt-v1** (`2303.09975`): `5×5×5` DW conv + UpKern (**3.1× slower/epoch** in PyTorch cuDNN! [mednext.md Table 3]). **SegLite-CT** (`2612.32524`): coprime dilated `3×3×3` trunk at `12mm`. | **Coprime dilated `3×3×3` trunk at `12mm`** with `d = (1, 2, 3, 5, 3, 2, 1)` (7 blocks, 14 convs). Optional `k=5` UpKern *only* on coarse stages if ever needed. | Avoids `3.1×` `5³` DW slowdown on T4. Max kernel span `2·5 + 1 = 11 ≤ 12` fits cleanly inside `96³ / 8 = 12³` with zero excess border padding; cumulative RF = **69 voxels @ 12mm = 828 mm** (`4.3×` full `128³` patch!), fixing `spine26` C1–C6/sacrum and heart/lobes. |
| **Trunk Block: Dense vs. DW** | **MedNeXt-v2** (`2512.17774`): DW inverted-bottleneck + 3D GRN. **SegLite-CT** (`2612.32524`): Dense `3×3×3` dilated ResBlocks at `12mm`. | **Primary (`BaseD`, 10.14M):** Dense `3×3×3` dilated ResBlocks (`C=160`) + 3D GRN at `12mm` (`16³` voxels). **Alt (`Base`, 6.76M):** DW-GRN trunk (`C=320, R=4`). | At `12mm` (`16³ = 4,096` voxels, `512×` fewer than `128³`), dense `3×3×3` dilated convs run at peak **T4 FP16 Tensor Core** utilization (unlike bandwidth-bound 3D DW convs) and match MedNeXt-B's proven ~10.5M parameter sweet spot (`157.5` GFLOPs). |
| **Normalization Layer** | **MedNeXt-v1**: `GroupNorm`. **MedNeXt-v2 / SegLite-CT**: `InstanceNorm3d` (SegLite-CT Table E2 shows `-0.041` Dice collapse on padded FOVs without body crop). | **`GroupNorm(G=8)`** in fine/trunk blocks + **`3D GRN`** after GELU + mandatory `> -500 HU` body crop. | Batch-size invariant (`bs=1,2,4,8`), immune to single-channel empty-air stats collapse, and paired with **3D GRN** (`2512.17774` §2.2.1) to prevent dead/saturated channels. |
| **Loss Function & Absent-Organ FPs** | **FennecSeg**: `CE + PresentClassSoftDice` (35 FPs; `+0.020` bleed in Run 1). **Unified Focal** (`2102.04525`): didn't evaluate empty scans! **clDice** (`2003.07311`): binary tubular only. | **Asymmetric Unified Focal ($\lambda=0.5, \delta=0.6, \gamma=0.5$)** + **Bottleneck Organ-Presence Head (`BCE`, `0.2`)** + **Tubular-only `soft-clDice` (`k=5`, `0.15`)** + **4-scale Deep Supervision**. | Pixel-wise focal CE penalizes absent-organ FPs; Asymmetric Focal Tversky enhances rare/small organs; **Presence Head** suppresses absent organs at scan level without deleting tiny real adrenals; **clDice** boosts portal/splenic vein, esophagus, trachea, aorta, IVC with 0% inference cost. |
| **Inference Memory Wall** | **FennecSeg `inference.py`**: materializes full `(C, dp, hp, wp)` logit volume (`6.2 GB` on `spine26`). **Isensee et al.** (`2611.27630`): exact Feature Z-Ring Streaming. | **Feature Z-Ring (`F=24` fp16 features, `r = W_d + 1` slices)** + FP32 slicewise `1×1×1` linear head + fused slabwise trilinear resample/argmax. | Mathematically exact (Proposition 1 of `2611.27630`), cuts VRAM to **~2.2–2.8 GB flat** regardless of scan length or class count (`C=15, 27, 47, 117`), and supports **multi-group class routing** by slicing rows of `W`. |
| **Optimizer & Schedule** | **FennecSeg**: 3-run SGD (`mom=0.99`, `37h`). **MedNeXt-v2 / SegLite-CT**: 1-run **AdamW (`1e-3`) + warmup + cosine + EMA (`0.999`)**. **Isensee et al.**: **PGPS** (Progressive Growing of Patch Size). | **1-run Progressive Training (`96³ bs=4/GPU` → `128³ bs=2/GPU`)** + **AdamW (`1e-3`, `wd=1e-4`)** + **Warmup + Cosine** + **EMA (`0.999`)** + **`channels_last_3d` + `patches_per_case=4`**. | Eliminates FennecSeg's wasted Run 1 & Run 2; `96³` cuts Phase-1 FLOPs to `66.4 GFLOPs` (`10×` less than FennecSeg `128³`!); Deep Supervision + AdamW converge in **3–4× fewer steps**. |
| **Optional Fast Distillation** | **Channel-wise KD** (`2011.13256`): spatial softmax per channel + asymmetric KL ($\mathcal{T}=4, \alpha=3$ on logits). | Optional **3D Logits-CWD** (`softmax` over flattened `D·H·W` per channel) to distill `Nano (1.69M)` from your trained `BaseD (10.14M)` (or from open teachers). | `+5.8%–7.4%` mIoU on tiny scratch students with **0% inference overhead** [channelwise_kd.md Table 2 & 4]. |

---

## 3. Exact Clean-Room Architecture Specification

Working name: **`MedDilate3D`** *(placeholder — rename to your own brand before Step 4)*.

### 3.1 Core Building Blocks

1. **`GRN3D(channels)`** — 3D Global Response Normalization (`2512.17774` §2.2.1):
   ```text
   gx = ||x||_2 over spatial dims (D, H, W)          # shape (B, C, 1, 1, 1), computed in FP32
   nx = gx / (mean_c(gx) + 1e-6)                     # L2 channel competition
   out = gamma * (x * nx) + beta + x                 # gamma, beta initialized to 0 (identity start)
   ```
2. **`MedNeXtV2Block3D(C, expansion=R, groups=8)`** — Fine-scale encoder/decoder block (`2303.09975` §2.1 + `2512.17774` App. B):
   ```text
   DWConv3d(C, C, k=3, pad=1, groups=C)
   -> GroupNorm(8, C)
   -> Conv3d(C, C*R, k=1) -> GELU -> GRN3D(C*R)
   -> Conv3d(C*R, C, k=1)
   + Identity skip
   ```
3. **`ResDownBlock3D(C_in, C_out, expansion=R)`** — Residual inverted-bottleneck downsampler (`2303.09975` §2.2; dropping the residual shortcut hurt MedNeXt-B by `-0.88` DSC [mednext.md Table 1]):
   ```text
   Main: DWConv3d(C_in, C_in, k=3, stride=2, pad=1, groups=C_in)
         -> GroupNorm(8, C_in) -> Conv3d(C_in, C_out*R, k=1) -> GELU -> GRN3D(C_out*R)
         -> Conv3d(C_out*R, C_out, k=1)
   Skip: Conv3d(C_in, C_out, k=1, stride=2)
   Out:  Main + Skip
   ```
4. **`DilatedTrunkBlock3D(C, dilation=d)`** — Coarse `12mm` global-context block (`2612.32524` App. E1 upgraded with `2512.17774` 3D GRN):
   ```text
   Conv3d(C, C, k=3, pad=d, dilation=d) -> GroupNorm(8, C) -> GELU -> GRN3D(C)
   -> Conv3d(C, C, k=3, pad=d, dilation=d) -> GroupNorm(8, C)
   + Identity skip -> GELU
   ```
5. **`ResUpBlock3D(C_in, C_skip, C_out, expansion=R)`** — Checkerboard-free trilinear upsampler (`2612.32524` App. E1 + `2303.09975`):
   ```text
   TrilinearUpsample(x, size=skip.shape[2:])
   -> Concat([x_up, skip], dim=1)
   -> Conv3d(C_in + C_skip, C_out, k=1) -> GroupNorm(8, C_out) -> GELU
   -> MedNeXtV2Block3D(C_out, expansion=R)
   ```

### 3.2 Stage-by-Stage Macro Topology & Exact Tensor Shapes (`Tier-BaseD`, Primary)

| Stage | Resolution (`1.5mm` input) | Channels | Modules | Shape @ `96³` | Shape @ `128³` | Shape @ `160³` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Stem + Enc0** | `1.5 mm` (`1×`) | `24` | `Conv3d(1→24, k=3) + GN + GELU` + `1 × MedNeXtV2Block(R=2)` | `(B, 24, 96³)` | `(B, 24, 128³)` | `(B, 24, 160³)` |
| **Down1 + Enc1** | `3.0 mm` (`1/2`) | `48` | `ResDown(24→48, R=2)` + `2 × MedNeXtV2Block(R=2)` | `(B, 48, 48³)` | `(B, 48, 64³)` | `(B, 48, 80³)` |
| **Down2 + Enc2** | `6.0 mm` (`1/4`) | `96` | `ResDown(48→96, R=3)` + `2 × MedNeXtV2Block(R=3)` | `(B, 96, 24³)` | `(B, 96, 32³)` | `(B, 96, 40³)` |
| **Down3 + Dilated Trunk** | `12.0 mm` (`1/8`) | `160` | `ResDown(96→160, R=3)` + `7 × DilatedTrunkBlock(d=1,2,3,5,3,2,1)` | `(B, 160, 12³)` | `(B, 160, 16³)` | `(B, 160, 20³)` |
| **Dec2 (+ DS2)** | `6.0 mm` (`1/4`) | `96` | `ResUp(160+96→96, R=3)` + train-only `Conv1x1(96→C)` | `(B, 96, 24³)` | `(B, 96, 32³)` | `(B, 96, 40³)` |
| **Dec1 (+ DS1)** | `3.0 mm` (`1/2`) | `48` | `ResUp(96+48→48, R=2)` + train-only `Conv1x1(48→C)` | `(B, 48, 48³)` | `(B, 48, 64³)` | `(B, 48, 80³)` |
| **Dec0 (Feature Out)** | `1.5 mm` (`1×`) | `24` | `ResUp(48+24→24, R=2)` → **`forward_features(x)`** | `(B, 24, 96³)` | `(B, 24, 128³)` | `(B, 24, 160³)` |
| **Linear Seg Head** | `1.5 mm` (`1×`) | `C` | **Strict pointwise affine `Conv3d(24→C, k=1)`** | `(B, C, 96³)` | `(B, C, 128³)` | `(B, C, 160³)` |
| **Trunk Aux Head** *(train)* | `12.0 mm` (`1/8`) | `C` | Train-only `Conv3d(160→C, k=1)` (DS3, SegLite-CT §3.1) | `(B, C, 12³)` | `(B, C, 16³)` | `(B, C, 20³)` |
| **Organ-Presence Head** | Global | `C - 1` | `Concat(GlobalAvgPool3d, GlobalMaxPool3d)(trunk) → Linear(320→C-1)` | `(B, C-1)` | `(B, C-1)` | `(B, C-1)` |

### 3.3 Analytical Compute Family Comparison (`C = 15` classes)

| Tier | Config Summary | Params | GFLOPs @ `128³` | GFLOPs @ `96³` | FLOP Ratio vs FennecSeg `128³` | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **FennecSeg Baseline** | 5-stage dense ResEnc `(24,48,96,192,320)` | `17.98M` | `662.0` | `279.3` | `1.00×` | Reference baseline |
| **`Tier-Nano`** | DW-GRN `(16,32,64,192)`, 6-blk trunk | `1.69M` | `47.3` | `19.9` | **`14.0×` / `33.2×`** | CPU / browser / CWD-distilled edge tier |
| **`Tier-Base`** | DW-GRN `(24,48,96,320)`, 7-blk DW trunk | `6.76M` | `139.2` | `58.7` | **`4.75×` / `11.3×`** | Ultra-lightweight GPU tier |
| **`Tier-BaseD` (Recommended)** | DW-GRN fine + **Dense dilated `160` trunk** | **`10.14M`** | **`157.5`** | **`66.4`** | **`4.20×` / `9.96×`** | **Flagship accuracy/speed sweet spot on T4×2** |

---

## 4. Exact Loss Function & Presence-Gating Formulation

### 4.1 Total Training Objective
$$\mathcal{L}_{\text{total}} = \sum_{s=0}^{3} w_s \, \mathcal{L}_{\text{seg}}^{(s)} + \lambda_{\text{cl}} \, \mathcal{L}_{\text{clDice}}^{(0)} + \lambda_{\text{pres}} \, \mathcal{L}_{\text{pres}}$$

with exact deep-supervision weights (normalized to sum to 1, matching `nnU-Net` / `MedNeXt` decay):
$$w = (w_0, w_1, w_2, w_3) = \frac{(1.0,\; 0.5,\; 0.25,\; 0.125)}{1.875} = (0.5333,\; 0.2667,\; 0.1333,\; 0.0667)$$
and auxiliary weights $\lambda_{\text{cl}} = 0.15$ (full-res only), $\lambda_{\text{pres}} = 0.20$.

### 4.2 Component Definitions
1. **Per-Scale Segmentation Loss $\mathcal{L}_{\text{seg}}^{(s)}$ (Asymmetric Unified Focal, `2102.04525` Eq. 20–22):**
   - Defaults verified from [unified_focal_loss.md](file:///home/olande/Documents/GitHub/FennecSeg/knowledge/papers/unified_focal_loss.md): $\lambda = 0.5$, $\delta = 0.6$, $\gamma = 0.5$.
   - **Distribution term ($\mathcal{L}_{\text{maF}}$):** Pixel-wise focal cross-entropy over **all classes** (including absent foreground classes!), applying $(1 - p_{t,c})^\gamma$ suppression to background ($c = 0$) and leaving rare/foreground classes un-suppressed (`1.0`). Zero-onehot, sync-free implementation matching [losses.py](file:///home/olande/Documents/GitHub/FennecSeg/fennecseg/losses.py).
   - **Region term ($\mathcal{L}_{\text{maFT}}$):** Modified Tversky Index over **present foreground classes** (prevents empty-class collapse on `spine26` / `abdomen14`):
     $$\operatorname{mTI}_c = \frac{\sum p_{c,i} g_{c,i} + \epsilon}{\sum p_{c,i} g_{c,i} + \delta \sum p_{c,i} (1 - g_{c,i}) + (1 - \delta) \sum (1 - p_{c,i}) g_{c,i} + \epsilon}$$
     $$\mathcal{L}_{\text{maFT}} = \frac{1}{|P|} \sum_{c \in P} (1 - \operatorname{mTI}_c)^{1 - \gamma}$$
     where $P = \{c \ge 1 : \sum_i g_{c,i} > 0\}$.
2. **Tubular Topology Loss $\mathcal{L}_{\text{clDice}}^{(0)}$ (`2003.07311` Alg. 1–2, App. G.3 + `2612.32524` App. E3):**
   - Applied **only** to the tubular class subset $T$:
     - `abdomen14`: `{esophagus (10), aorta (12), inferior_vena_cava (13), portal_vein_and_splenic_vein (14)}` (4 channels)
     - `thorax7`: `{trachea (6)}` (1 channel)
     - `spine26`: disabled ($\lambda_{\text{cl}} = 0$, vertebrae are non-tubular).
   - Uses 3D separable `F.max_pool3d` `soft_erode` / `soft_dilate` with **$k = 5$ iterations** (balances SegLite-CT's `k=3` speed with full `1.5mm` vessel radii). Computed only on present tubular classes in the batch.
3. **Bottleneck Organ-Presence Loss $\mathcal{L}_{\text{pres}}$ (Kills Absent-Organ FPs Without `337.5 mm³` Cutoff):**
   - Target $y_{\text{pres}, c} = \mathbb{I}\!\left[\sum_i g_{c,i} > 0\right] \in \{0, 1\}$ for each foreground class $c \in \{1, \dots, C-1\}$.
   - Loss: `F.binary_cross_entropy_with_logits(pres_logits, y_pres)`.
   - **Inference Gating (Proposition 1 Compatible!):** During sliding-window streaming, each window yields a tiny `(C-1,)` vector $p_w = \sigma(\text{pres\_logits}_w)$ (`60 bytes`!). Taking scan-level $p_{\text{scan}}(c) = \max_w p_w(c)$:
     - **Option A (Exact Streaming, Zero Extra Passes):** After the feature ring finishes streaming to the scanner-grid `uint8` label map, zero out any class $c$ with $p_{\text{scan}}(c) < \tau$ (where $\tau \in [0.05, 0.25]$ is tuned once on the 20 validation scans).
     - *Why this beats `337.5 mm³`:* A tiny real adrenal gland (`< 337.5 mm³`) sitting at the anatomical upper renal pole still triggers high global trunk confidence ($p_{\text{scan}} \approx 0.9+$) and is **kept**, whereas an isolated 40-voxel liver speckle in a chest-only CT has $p_{\text{scan}} < 0.05$ and is **cleanly eliminated**.

---

## 5. Exact Feature-Ring Streaming Inference (`arXiv:2611.27630`)

In current [inference.py](file:///home/olande/Documents/GitHub/FennecSeg/fennecseg/inference.py#L195-L216), `sliding_window_inference` allocates a full cropped logit volume `output = torch.zeros((C, dp, hp, wp))` + `weight_sum` in GPU VRAM before calling `resample_logits_slabwise_to_argmax`. That is the exact cause of `spine26`'s **6.2 GB VRAM** spike.

### Replacement Streaming Engine (Exact Proposition 1 Implementation)
1. **Split Model Interface:** Expose `model.forward_features(patch) -> (B, 24, W_d, W_h, W_w)` and `model.seg_head` (`Conv3d(24, C, kernel_size=1)`).
2. **Stream Along Longest Axis (Z after optional axis permute):**
   - Allocate a **circular feature ring** of only **`r = W_d + 1`** slices (e.g., `161` slices for a `160³` window) holding `F = 24` FP16 channels + `1` weight channel:
     $$\text{Ring VRAM} = (24 + 1) \times 161 \times H_{\text{crop}} \times W_{\text{crop}} \times 2\text{ bytes}$$
     For a typical `280 × 280` cropped CT at `1.5mm`: **`~630 MB`** (and even on a huge `320 × 320` whole-body CT: **`~825 MB`**, completely **independent of Z length and class count `C`**!).
3. **Slicewise Export as Windows Finish Each Z-Slab:**
   - As soon as no remaining window touches working slice $z$, divide `ring[z % r]` by `weight[z % r]`, cast that 1 slice to **FP32**, apply `seg_head` (`Conv1x1` on 1 slice — or **only the requested task's rows of `W`** for a unified multi-group model!), and keep only **2 consecutive working logit slices** (`(2, C, H, W)` — `< 40 MB` even at `C = 117`!).
   - Feed those 2 slices directly into the existing separable Z-blend + 2D bilinear + `argmax` kernel to write `out_labels[z_out]` (`uint8`) on the native scanner grid.
4. **Result:** Peak inference VRAM drops to **~2.0–2.8 GB** for `abdomen14`, `spine26`, `thorax7`, or a **unified 47/117-class model** (vs. FennecSeg's 6.2 GB on `spine26`), with mathematically identical (`±0–3` tie voxels in FP32, **1.7–1.9× more accurate** in FP16 than canonical logit accumulation [streaming_inference.md §2.4]).

---

## 6. Fast Single-Session Kaggle T4×2 Training Plan (Target: ~6–10h Total)

All GPU benchmarking and training runs **strictly on Kaggle GPUs** via [kaggle_runner.py](file:///home/olande/Documents/GitHub/FennecSeg/scripts/kaggle_runner.py) / [kaggle_overnight.py](file:///home/olande/Documents/GitHub/FennecSeg/scripts/kaggle_overnight.py) (zero heavy CPU benchmarking locally).

### 6.1 Single-Run Progressive Growing Schedule (PGPS)

| Phase | Budget Share (10h Session) | Patch Size | Per-GPU `bs` (Global `bs`) | Peak LR (`AdamW`, `wd=1e-4`) | GFLOPs / Patch | Purpose |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 1 (Fast Coarse+Global)** | **60% (~6.0 h)** | **`96³`** | `4` (`8` across 2× T4) | `1.5e-3` (500-step linear warmup → cosine to `3e-4`) | **`66.4`** (`10×` < FS `128³`) | Rapidly learns organ layout, dilated trunk RF, presence head, and deep-supervision features at **~3–5× higher patch throughput**. |
| **Phase 2 (Full-Context Refine)** | **40% (~4.0 h)** | **`128³`** | `2` (`4` across 2× T4) | `4e-4` (200-step warmup → cosine to `1e-5`) | **`157.5`** (`4.2×` < FS `128³`) | Expands spatial context (`2.37×` volume, inspired by MedNeXt-v2 §4.1 & PGPS `2611.27630` §4) and sharpens `1.5mm` NSD 2mm boundaries + EMA (`0.999`). |

### 6.2 Throughput & Quality Engineering Upgrades (In `training/` & `fennecseg/augment.py`)
1. **No 3-Run Waste:** Enable `use_weak_organ_weights=True` and the full Unified Focal + Presence + clDice loss **from Step 0**.
2. **GPU & I/O Throughput:**
   - Default `channels_last_3d=True` (`NDHWC` unlocks T4 FP16 Tensor Core 3D conv kernels).
   - Default `patches_per_case=4` (eliminates disk/mmap thrashing while keeping diverse batches).
   - **Argmax $C \times C$ Confusion-Matrix Validation** (`2611.27630` §4): logs **exact per-organ validation Dice** alongside val loss on W&B with negligible VRAM!
3. **Clinical Robustness Augmentation (`augment.py`):**
   - Keep GPU rotation ($\pm 20^\circ, p=0.4$), isotropic scale (`0.75–1.3, p=0.4`), intensity jitter/gamma/noise, no mirroring (`2612.32524` App. E3).
   - Add **Random FOV Truncation (`p=0.15`)** (`2612.32524` App. E3) — directly trains the **Organ-Presence Head** on partial-body scans!
   - Add **Random Z-Axis Thick-Slice Simulation (`p=0.20`)** (`2107.09559` SynthSeg-style: downsample Z by `1.5×–3.0×` and upsample back on GPU) so clinical `2.5mm–5mm` CT scans don't lose 4 Dice points.
4. **Remote Kaggle Pre-Flight Benchmark (`kaggle_runner.py`):**
   - Before launching a full 10h run, run a **2-minute Kaggle T4×2 micro-benchmark** measuring real `it/s`, `patches/s`, peak training VRAM (`96³ bs=4` & `128³ bs=2`), and streaming inference VRAM (`spine26` / `abdomen14`) on live T4 hardware.

---

## 7. Open Decisions for You Before Step 4 (Implementation)

Please confirm these **4 choices** so we lock the spec cleanly before writing code:

1. **Model / Architecture Name:** What do you want to name your new model family (replacing `FennecSeg` / `MedDilate3D`)?
2. **Backbone Tier:** Start with **`Tier-BaseD` (10.14M params, 157.5 GFLOPs — best accuracy/T4-speed sweet spot)**, or ultra-compact **`Tier-Base` (6.76M, 139.2 GFLOPs)**?
3. **Task Scope:** Train **`abdomen14` first** (direct apples-to-apples test against your `0.8576` Run 1 and Paper `0.884`!), OR go straight to **one unified 47-class model** (`abdomen14 + spine26 + thorax7` together)?
4. **Pure From-Scratch vs. CWD Distillation:** Start **100% pure from-scratch** (zero external weights, ~6–10h on T4×2), or also wire optional **3D Logits-CWD** (`2011.13256`) so you can distill a `Nano (1.69M)` CPU model afterward?

---

## 8. Hardware-Verified Implementation & Empirical `abdomen14` Results

### 8.1 T4 Silicon Profiling Corrections (Overruling Paper FLOPs)
Live benchmarking on Kaggle `Tesla T4` (`scripts/bench_lynxseg_gpu.py`) revealed three critical hardware realities that shaped the final shipped **`LynxSeg3D`** (`fennecseg/models/lynxseg.py`):
1. **Dense `FastResBlock3D` > 3D Depthwise Convs on T4:** 3D depthwise `groups=C` convolutions missed T4 FP16 Tensor Cores (`900 ms / 8.22 GB`). Replacing them with dense `FastResBlock3D` + `InstanceNorm3d` + `SiLU(inplace=True)` + `GRN3D` on `6/12 mm` cut VRAM in half and delivered **2.53× faster Phase-1 throughput** (`base_d`: `12.03M`, `base`: `7.76M`, `nano`: `3.76M`).
2. **`NCDHW` > `channels_last_3d` on T4:** `channels_last_3d=True` (`NDHWC`) measured `1.49×` slower on Tesla T4 (`890 ms` vs `598 ms`); `channels_last_3d=False` is the default.
3. **`3mm` `soft-clDice (k=3)`:** Moving `SoftClDice3DLoss` from `1.5mm` (`128³`) to the `3mm` (`1/2`) deep-supervision head avoided ~`6 GB` of `int64` `max_pool3d` backward index VRAM (`+0.07 GB` overhead).

### 8.2 Single-T4 Benchmark & 109-Scan `abdomen14` Test Scoreboard
- **Training throughput (1× T4, `NCDHW`):** FennecSeg `128³ bs=2` = `3.00 patch/s` (`4.55 GB`); LynxSeg `BaseD` P1 `96³ bs=4` = **`7.60 patch/s`** (`3.81 GB`), P2 `128³ bs=2` = `2.96 patch/s` (`4.48 GB`).
- **Feature-Ring Streaming Inference (`300×256×256 @ 1.5mm`, `160³`, `step=0.8`):** `2.06 / 2.09 / 2.15 s` at **`3.14 / 3.14 / 3.15 GB`** flat across `15 / 27 / 47` classes.
- **109-Scan `abdomen14` Held-Out Test Results (`best.pt`, `step=43250`, 1 single 9.5h Kaggle T4×2 run, `outputs/lynxseg_abdomen14_test_eval_109.json`):**

| Model | Training | Params | Dice ↑ | NSD 2mm ↑ | NSD 3mm ↑ | Absent FPs ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| FennecSeg Run 1 Raw | 1 run (5.6h, T4×2) | 17.98M | 0.8376 | 0.8469 | 0.8957 | 35 |
| FennecSeg Run 1 + `337.5 mm³` Filter | 1 run (5.6h, T4×2) | 17.98M | 0.8576 | 0.8654 | 0.9141 | — |
| FennecSeg Paper `0.3.0` (no filter) | 3 runs (37h, RTX 4070) | 17.98M | 0.869 | 0.886 | — | — |
| **LynxSeg `BaseD` Raw** | **1 run (9.5h, T4×2)** | **12.03M** | **0.8713** | **0.8889** | **0.9317** | 18 |
| **LynxSeg `BaseD` + Presence Gate (`0.5`)** | **1 run (9.5h, T4×2)** | **12.03M** | **0.8779** | **0.8941** | **0.9357** | **6** |
| FennecSeg Paper `0.3.0` (`337.5 mm³` filter) | 3 runs (37h, RTX 4070) | 17.98M | 0.884 | 0.900 | 0.936 | — |
