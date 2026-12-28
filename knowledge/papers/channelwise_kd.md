# Technical Dossier: Channel-wise Knowledge Distillation for Dense Prediction (arXiv:2011.13256)

## 1. Metadata
- **Title:** Channel-wise Knowledge Distillation for Dense Prediction
- **Authors:** Changyong Shu, Yifan Liu, Jianfei Gao, Zheng Yan, Chunhua Shen (ICCV 2021)
- **arXiv ID:** `2011.13256`
- **URL:** https://arxiv.org/abs/2011.13256
- **Code URL:** https://git.io/Distiller

---

## 2. Exact Mathematical Formulation
- **Total Objective [Sec. 3.1, Eq. (1)]:** $\mathcal{L}_{\text{total}} = \ell(y, y^S) + \alpha \cdot \varphi(\phi(y^T), \phi(y^S))$
- **Channel-wise Spatial Softmax [Sec. 3.2, Eq. (2)–(3)]:**
  $$\phi(y_c) = \frac{\exp(y_{c,i} / \mathcal{T})}{\sum_{i=1}^{W \cdot H} \exp(y_{c,i} / \mathcal{T})}$$
  Normalizes across all spatial voxels $i$ *within each channel $c$*, removing teacher-student magnitude mismatch.
- **Asymmetric KL Divergence [Sec. 3.2, Eq. (4)]:**
  $$\varphi(y^T, y^S) = \frac{\mathcal{T}^2}{C} \sum_{c=1}^{C} \sum_{i=1}^{W \cdot H} \phi(y^T_{c,i}) \log \left[ \frac{\phi(y^T_{c,i})}{\phi(y^S_{c,i})} \right]$$
  Focuses student capacity on foreground saliency regions where $\phi(y^T_{c,i})$ is high.
- **Defaults [Sec. 4.1, Fig. 3]:** $\mathcal{T} = 4$; $\alpha = 3$ (logits map) or $\alpha = 50$ (feature map).

---

## 3. Training Setup & Compute Overhead
- **Complexity [Table 2]:** $O(H \cdot W \cdot C)$ (linear in voxels and channels; $O(D \cdot H \cdot W \cdot C)$ in 3D).
- **Inference Overhead:** **Zero** (same student architecture, FLOPs, and FPS at test time [Table 4, Table 5]).

---

## 4. Key Benchmarks & Ablations [Table 2, Table 3, Table 4]
- **Cityscapes Val mIoU (PSPNet-R101 78.56% $\to$ PSPNet-R18 69.10%) [Table 2]:**
  - Pixel-wise KL (PI): `71.74%` | Attention Transfer (AT): `72.32%` | **CWD (logits): `74.87%` (+5.77%)** | CWD (feature): `74.27%` (+5.17%).
- **Small Scratch Student (`PSPNet-R18(0.5)`, 3.27M params) [Table 4]:** `61.17%` $\to$ **`68.57%`** (+7.40% mIoU).

---

## 5. Explicit `NOT STATED` Flags
- Epochs-to-convergence / wall-clock training speedup; optimizer/LR schedule; 3D volumetric segmentation experiments.

---

## 6. Concrete Takeaways for Replacing FennecSeg
1. **3D Volumetric CWD:** Flatten $(D, H, W)$ per channel $c$ and apply `softmax(dim=-1)` + asymmetric KL with $\mathcal{T}=4, \alpha=3$ on logits.
2. **Foreground-Focused Distillation:** Ideal for 3D CT where background dominates, letting you distill a compact `Nano` tier (~2–4M) from your `Base` model (or distill from an open teacher) with **zero inference overhead**.
