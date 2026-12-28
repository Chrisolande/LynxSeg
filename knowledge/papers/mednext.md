# Technical Dossier: MedNeXt (arXiv:2303.09975)

## 1. Metadata
- **Title:** MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation
- **Authors:** Saikat Roy, Gregor Koehler, Constantin Ulrich, Michael Baumgartner, Jens Petersen, Fabian Isensee, Paul F. Jaeger, Klaus Maier-Hein (DKFZ Heidelberg)
- **arXiv ID:** `2303.09975`
- **URL:** https://arxiv.org/abs/2303.09975
- **Code URL:** https://github.com/MIC-DKFZ/MedNeXt

---

## 2. Exact Architecture & Equations
- **Macro Architecture [Sec. 2.1, Fig. 1(a)]:** 4 Encoder stages, 1 Bottleneck, 4 Decoder stages (9 stages). Base channels $C = 32$. Additive residuals everywhere.
- **MedNeXt Block [Sec. 2.1]:**
  1. Depthwise 3D conv ($k\times k\times k$, $k\in\{3,5\}$) + channel-wise **GroupNorm**
  2. Expansion $1\times 1\times 1$ conv ($C \to CR$) + **GELU**
  3. Compression $1\times 1\times 1$ conv ($CR \to C$) + residual add
- **Residual Inverted Bottleneck Up/Downsampling [Sec. 2.2, Fig. 1(a)]:** Strided DWConv / DWConvTranspose3d + stride-2 $1\times 1\times 1$ residual shortcut.
- **UpKern Initialization [Sec. 2.3, Alg. 1]:** Initializes $k=5$ from trained $k=3$ via `F.interpolate(pretrn_dct[k], size=spt_dims1, mode='trilinear')`.
- **Deep Supervision [Fig. 1(a)]:** Applied at every decoder resolution with lower loss weights at coarser scales.
- **Model Variants ($C=32$, $128^3$ patch, `bs=2`, 250 batches/epoch) [Table 1, Table 3]:**
  - **MedNeXt-S ($k=3, 5$):** $B_{all}=2, R_{all}=2$ | **5.6M / 5.9M** params | **130 / 169** GFLOPs | **117s / 364s** per epoch
  - **MedNeXt-B ($k=3, 5$):** $B_{all}=2, R=(2,3,4,4,4,4,4,3,2)$ | **10.5M / 11.0M** params | **170 / 208** GFLOPs | **120s / 381s** per epoch
  - **MedNeXt-M ($k=3, 5$):** $B=(3,4,\dots,4,3), R=(2,3,4\dots)$ | **17.6M / 18.3M** params | **248 / 308** GFLOPs | **213s / 668s** per epoch
  - **MedNeXt-L ($k=3, 5$):** $B=(3,4,8\dots), R=(3,4,8\dots)$ | **61.8M / 63.0M** params | **500 / 564** GFLOPs | **267s / 735s** per epoch

---

## 3. Loss Function & Training Recipe [Sec. 3.1]
- **Framework:** `nnUNet` (`3d_fullres`), `1.0 mm` isotropic, `$128^3$` patch, `bs=2`, `1000` epochs × `250` batches.
- **Optimizer:** **AdamW**, `lr=1e-3` (except $k=5$ on KiTS19 using `1e-4`), AMP + Gradient Checkpointing.

---

## 4. Key Benchmarks & Ablations [Table 1, Table 2]
- **5-Fold CV Avg (BTCV, AMOS22, KiTS19, BraTS21) [Table 2]:**
  - nnUNet baseline: `88.39 DSC / 88.78 SDC`
  - MedNeXt-S ($k=3$): `88.66 / 89.21`
  - MedNeXt-B ($k=3$): `88.87 / 89.41` | ($k=5$ + UpKern): `88.85 / 89.38`
  - MedNeXt-M ($k=3$): `88.98 / 89.66` | ($k=5$ + UpKern): `89.09 / 89.74`
  - MedNeXt-L ($k=5$ + UpKern): `89.22 / 89.85`
- **UpKern & Resampling Ablations on MedNeXt-B [Table 1]:**
  - Standard (non-residual) resampling drops BTCV from `84.01` to `83.13` (below nnUNet's `83.56`).
  - $5\times 5\times 5$ + UpKern (`84.23 / 89.38`) beats both from-scratch $5\times 5\times 5$ (`84.03 / 89.12`) and $2\times$-trained $3\times 3\times 3$ (`84.00 / 89.18`).

---

## 5. Explicit `NOT STATED` Flags
- Exact loss formula and numerical deep supervision weights; GroupNorm group count; AdamW $\beta_1, \beta_2, \text{wd}$ and LR decay schedule; GPU hardware for Table 3 epoch times; exact channel widths beyond $C=32$.

---

## 6. Concrete Takeaways for Replacing FennecSeg
1. **Use $k=3$ for Phase 1 (3.1× faster than $k=5$)**, then **UpKern** (`F.interpolate(..., mode='trilinear')`) to $k=5$ in Phase 2 — gets large-kernel organ accuracy without $5\times 5\times 5$ scratch saturation.
2. **Keep Residual Inverted Bottleneck resampling + Deep Supervision** at every decoder scale.
3. **MedNeXt-B (~10.5M) or S (~5.6M)** already beats nnUNet at half FennecSeg's parameters.
