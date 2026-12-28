# Technical Dossier: MedNeXt-v2 (`arXiv:2512.17774`)

## 1. Metadata
- **Title:** MedNeXt-v2: Scaling 3D ConvNeXts for Large-Scale Supervised Representation Learning in Medical Image Segmentation
- **Authors:** Saikat Roy\*, Yannick Kirchhoff\*, Constantin Ulrich, Maximillian Rokuss, Tassilo Wald, Fabian Isensee, Klaus Maier-Hein (DKFZ Heidelberg)
- **arXiv ID:** `2512.17774`
- **URL:** https://arxiv.org/abs/2512.17774
- **Code & Weights:** https://www.github.com/MIC-DKFZ/nnUNet

---

## 2. Exact Architecture & Equations
- **Differences vs. MedNeXt-v1 [Sec. 2.2, Fig. 2a, Fig. 7]:**
  1. **3D Global Response Normalization (GRN)** added to *all* MedNeXt blocks (standard, up, down) immediately after GELU to eliminate dead/collapsed channels [Sec. 2.2.1, Fig. 3].
  2. **Compound Scaling Variants:** Base (52-layer L, 62M params, $128^3$), Patch $\times 1.5$ ($192^3$ fine-tuning), Width $\times 2.0$ (247M params) [Sec. 2.2.2].
- **3D GRN Equation [Sec. 2.2.1]:**
  $$X_i = \gamma * X_i * \mathcal{N}(X_i) + \beta + X_i \in \mathbb{R}^{H \times W \times D}, \quad \mathcal{N}(X_i) = \frac{\|X_i\|_2}{\sum_{j=1}^C \|X_j\|_2}$$
- **MedNeXt-v2 Block Sequence [Appendix B, Fig. 2a, Fig. 7]:**
  `DWConv3d(k=3) -> InstanceNorm3d -> Conv1x1(C -> R*C) -> GELU -> 3D GRN -> Conv1x1(R*C -> C) + Residual`

---

## 3. Loss Function & Training Recipe [Sec. 2.3]
- **Pretraining:** 18k CT volumes (`CADS-sub`, 44 structures), $4\times$ A100 DDP, 1,500 epochs × 250 batches (`bs=8`, $128^3$), AdamW (`lr=1e-3`, linear weight decay).
- **Fine-Tuning:** 300 epochs × 250 batches (`bs=2`), AdamW with **50-epoch Linear Warmup to `lr=1e-3`**.

---

## 4. Key Benchmarks & Ablations [Table 2, Table 3, Table 4]
- **From-Scratch Backbone Mean DSC (BTCV, AMOS, KiTS, ACDC) [Table 2 & 3]:**
  - nnUNet: `87.20` | ResEncL: `87.62` | MedNeXt-v1 (no GRN): `87.74` | **MedNeXt-v2 (with GRN): `88.03`**
- **6-Dataset / 144-Structure 5-Fold CV Mean (`DSC / NSD 1mm`) [Table 4]:**
  - From Scratch: nnUNet `80.57/78.49`, ResEncL `81.65/79.72`, MedNeXt-v1 `82.05/80.32`, **MedNeXt-v2 `82.31/80.34`**
  - Pretrained: Base `82.95/81.06`, **Patch $\times 1.5$ ($192^3$) `83.70/81.77`**, Width $\times 2.0$ (247M) `82.74/80.84`

---

## 5. Explicit `NOT STATED` Flags
- Exact loss formula; exact per-stage $C, B_i, R$ numbers; exact LR decay schedule; wall-clock time, VRAM, and FLOPs.

---

## 6. Concrete Takeaways for Replacing FennecSeg
1. **Add 3D GRN after GELU** in every inverted-bottleneck block (including Up/Down) to prevent feature collapse.
2. **Scale context ($96^3 \to 128^3$ or $192^3$) rather than blindly doubling width** (Width $\times 2$ hurt generalization vs Base).
3. **AdamW (`1e-3`) + Linear Warmup** stabilizes ConvNeXt-3D convergence vs plain SGD.
