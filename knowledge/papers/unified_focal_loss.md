# Technical Dossier: Unified Focal Loss (arXiv:2102.04525)

## 1. Metadata
- **Title:** Unified Focal loss: Generalising Dice and cross entropy-based losses to handle class imbalanced medical image segmentation [Title page]
- **Authors:** Michael Yeung, Evis Sala, Carola-Bibiane Schönlieb, Leonardo Rundo [Title page]
- **arXiv ID:** `2102.04525`
- **URL:** https://arxiv.org/abs/2102.04525
- **Official Code Repository (stated in Abstract):** https://github.com/mlyg/unified-focal-loss

---

## 2. Exact Mathematical Formulation

### 2.1 Modified Focal Loss ($\mathcal{L}_{mF}$) and Modified Asymmetric Focal Loss ($\mathcal{L}_\text{maF}$)
- **Modified Focal Loss** [Sec. 2.8, Eq. (16)]:
  $$\mathcal{L}_{mF(p_t)} = \delta (1 - p_t)^{1 - \gamma} \cdot \mathcal{L}_{\text{BCE}(p, y)}$$
  where $\mathcal{L}_{\text{BCE}(p, y)} = -\log(p_t)$ [Sec. 2.2, Eq. (5)] and $p_t = p$ if $y=1$, else $1-p$ [Sec. 2.2, Eq. (4)].
- **Modified Asymmetric Focal Loss** [Sec. 2.8, Eq. (20)]:
  $$\mathcal{L}_\text{maF} = -\frac{\delta}{N} y_{i:r} \log(p_{t, r}) - \frac{1-\delta}{N} \sum_{c \neq r} (1 - p_{t, c})^{\gamma} \log(p_{t, r})$$

### 2.2 Modified Focal Tversky Loss ($\mathcal{L}_\text{mFT}$) and Modified Asymmetric Focal Tversky Loss ($\mathcal{L}_\text{maFT}$)
- **Modified Tversky Index ($\operatorname{mTI}$)** [Sec. 2.8, Eq. (18)]:
  $$\operatorname{mTI} = \frac{\sum_{i=1}^{N} p_{0i} g_{0i}}{\sum_{i=1}^{N} p_{0i} g_{0i} + \delta \sum_{i=1}^{N} p_{0i} g_{1i} + (1 - \delta) \sum_{i=1}^{N} p_{1i} g_{0i}}$$
  where $\sum p_{0i} g_{1i}$ corresponds to False Positives (FP) and $\sum p_{1i} g_{0i}$ corresponds to False Negatives (FN) [Sec. 2.4, Eq. (10)].
- **Modified Focal Tversky Loss** [Sec. 2.8, Eq. (17)]:
  $$\mathcal{L}_\text{mFT} = \sum_{c=1}^{C} (1 - \operatorname{mTI})^{\gamma}$$
- **Modified Asymmetric Focal Tversky Loss** [Sec. 2.8, Eq. (21)]:
  $$\mathcal{L}_\text{maFT} = \sum_{c \neq r} (1 - \operatorname{mTI}) + \sum_{c = r} (1 - \operatorname{mTI})^{1 - \gamma}$$

### 2.3 Unified Focal Loss ($\mathcal{L}_\text{sUF}$ and $\mathcal{L}_\text{aUF}$)
- **Symmetric Unified Focal Loss** [Sec. 2.8, Eq. (19)]:
  $$\mathcal{L}_\text{sUF} = \lambda \mathcal{L}_\text{mF} + (1 - \lambda) \mathcal{L}_\text{mFT}$$
- **Asymmetric Unified Focal Loss** [Sec. 2.8, Eq. (22)]:
  $$\mathcal{L}_\text{aUF} = \lambda \mathcal{L}_\text{maF} + (1 - \lambda) \mathcal{L}_\text{maFT}$$

### 2.4 Exact Roles of $\delta$, $\gamma$, and $\lambda$
- **$\delta$ (FP vs. FN weighting):** Higher $\delta$ places greater weight on FP in $\operatorname{mTI}$ ($\delta \sum p_{0i} g_{1i}$) and greater weight on the rare class in $\mathcal{L}_\text{maF}$; lower $\delta$ increases FN weight $(1-\delta)$ in $\operatorname{mTI}$ [Sec. 2.8].
- **$\gamma$ (Focal modulation):** In $\mathcal{L}_\text{aUF}$, background ($c \neq r$) in $\mathcal{L}_\text{maF}$ is suppressed by $(1 - p_{t,c})^\gamma$ while rare class $r$ has no focal suppression; in $\mathcal{L}_\text{maFT}$, rare class $r$ is enhanced by $(1 - \operatorname{mTI})^{1-\gamma}$ while background has no focal exponent [Sec. 2.8, Fig. 2].
- **$\lambda \in [0, 1]$ (Component balance):** Balances distribution-based ($\mathcal{L}_\text{maF}$) vs. region-based ($\mathcal{L}_\text{maFT}$) loss [Sec. 2.8].

---

## 3. Recommended Hyperparameters & Training Setup
- **Recommended defaults** [Sec. 2.8, Sec. 3.2, Supp. Table 1]:
  - **$\lambda = 0.5$** (equal component weighting)
  - **$\delta = 0.6$** (corrects Dice high-precision/low-recall bias; peak DSC on BUS2017)
  - **$\gamma = 0.5$** (used for all 3D tasks: BraTS20 and KiTS19) [Sec. 3.2, Table 5, Table 6]

---

## 4. Key Benchmarks & Ablations

### 4.1 3D Multiclass CT Benchmark: KiTS19 [Sec. 4.3, Table 6] ($\gamma = 0.5$)
| Loss Function | Kidney DSC | Kidney Precision | Kidney Recall | Tumour DSC | Tumour Precision | Tumour Recall |
|---|---|---|---|---|---|---|
| CE | $0.928 \pm 0.016$ | $0.933 \pm 0.010$ | $0.928 \pm 0.026$ | $0.336 \pm 0.107$ | $0.585 \pm 0.133$ | $0.303 \pm 0.103$ |
| DSC | $0.931 \pm 0.015$ | $0.936 \pm 0.012$ | $0.930 \pm 0.024$ | $0.536 \pm 0.074$ | $0.594 \pm 0.089$ | $0.585 \pm 0.077$ |
| Combo | $0.935 \pm 0.015$ | **0.954±0.008** | $0.920 \pm 0.025$ | $0.554 \pm 0.081$ | $0.616 \pm 0.091$ | $0.586 \pm 0.088$ |
| Unified Focal (Sym) | **0.943±0.013** | $0.949 \pm 0.007$ | $0.940 \pm 0.021$ | $0.614 \pm 0.079$ | **0.667±0.082** | $0.657 \pm 0.084$ |
| Unified Focal (Asym) | **0.943±0.011** | $0.942 \pm 0.015$ | $0.946 \pm 0.014$ | **0.634±0.079** | $0.656 \pm 0.083$ | **0.695±0.084** |

### 4.2 3D Binary MRI Benchmark: BraTS20 [Sec. 4.2, Table 5] ($\gamma = 0.5$)
- **Unified Focal (Asym):** DSC **0.787±0.049**, IoU **0.683±0.050**, Precision $0.795 \pm 0.048$, Recall $0.800 \pm 0.056$ (vs. DSC loss $0.620 \pm 0.054$, Combo $0.686 \pm 0.056$).

### 4.3 Hyperparameter Ablation on BUS2017 [Supp. Table 1]
- Varying $\delta \in [0.1, 0.9]$ ($\gamma=0, \lambda=0.5$): Precision $0.872 \to 0.672$, Recall $0.639 \to 0.902$, peak DSC at $\delta=0.6$ ($0.793 \pm 0.035$).
- Varying $\lambda \in [0, 1]$ ($\delta=0.6, \gamma=0.2$): $\lambda=0$ DSC $0.555 \pm 0.138$, $\lambda=1$ DSC $0.744 \pm 0.042$, peak DSC at $\lambda=0.5$ ($0.814 \pm 0.027$).

---

## 5. Explicit `NOT STATED` Flags
- **Empty-volume / absent-organ false positive evaluation:** `NOT STATED` (authors excluded 27 BraTS20 scans without enhancing tumour [Sec. 3.1.4]).
- **Per-class $\gamma$ tuning strategy for multiclass:** `NOT STATED` [Sec. 5].
- **Wall-clock training time / exact epoch counts:** `NOT STATED`.

---

## 6. Concrete Takeaways for Replacing FennecSeg
1. **Gradient Stability via $\lambda = 0.5$:** Pairing $\mathcal{L}_\text{maFT}$ with $\mathcal{L}_\text{maF}$ anchors gradient stability through the pixel-wise focal cross-entropy term [Sec. 5, Supp. Table 1].
2. **FP vs. FN Control via $\delta$:** $\delta$ directly weights FPs ($\delta \sum p_{0i} g_{1i}$) vs. FNs ($(1-\delta)\sum p_{1i} g_{0i}$) in $\operatorname{mTI}$ [Eq. (18)].
3. **Asymmetry Protects Small Organs:** Removing $(1-p_{t,c})^\gamma$ from rare classes in $\mathcal{L}_\text{maF}$ and enhancing them via $(1-\operatorname{mTI})^{1-\gamma}$ in $\mathcal{L}_\text{maFT}$ preserves small organs (adrenals, gallbladder, veins) while suppressing background FPs [Sec. 2.8, Table 6].
4. **Absent-Organ Caveat:** Because the paper did not evaluate empty-volume FP rates, pair Asymmetric Unified Focal Loss ($\lambda=0.5, \delta \approx 0.5\text{–}0.6, \gamma=0.5$) with an explicit bottleneck organ-presence head or empty-scan validation.
