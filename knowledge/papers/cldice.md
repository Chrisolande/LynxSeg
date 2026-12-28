# Technical Dossier: clDice (arXiv:2003.07311)

## 1. Metadata
- **Title:** clDice - a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation [main.tex]
- **Authors:** Suprosanna Shit\*, Johannes C. Paetzold\*, Anjany Sekuboyina, Ivan Ezhov, Alexander Unger, Andrey Zhylka, Josien P. W. Pluim, Ulrich Bauer, Bjoern H. Menze (\*equal contribution; Technical University of Munich & Eindhoven University of Technology) [main.tex]
- **Venue:** CVPR 2021 (Paper ID 2257) [main.tex]
- **arXiv ID:** `2003.07311`
- **URL:** https://arxiv.org/abs/2003.07311
- **Official Code URL (from paper):** https://github.com/jocpae/clDice [Sec. 4, fn. 2]

---

## 2. Exact Mathematical Formulation

### 2.1 Topology Precision, Topology Sensitivity, and clDice (Binary Masks)
Given a ground truth binary mask $V_L$ and a predicted binary segmentation mask $V_P$, with extracted morphological skeletons $S_L$ and $S_P$ respectively [Sec. 2]:

- **Topology Precision ($\operatorname{Tprec}$)** — fraction of $S_P$ lying within $V_L$ (susceptible to false positives) [Sec. 2, Eq. 1]:
  $$\operatorname{Tprec}(S_P, V_L) = \frac{|S_P \cap V_L|}{|S_P|}$$

- **Topology Sensitivity ($\operatorname{Tsens}$)** — fraction of $S_L$ lying within $V_P$ (susceptible to false negatives) [Sec. 2, Eq. 1]:
  $$\operatorname{Tsens}(S_L, V_P) = \frac{|S_L \cap V_P|}{|S_L|}$$

- **centerlineDice ($\operatorname{clDice}$)** — harmonic mean (F1) of $\operatorname{Tprec}$ and $\operatorname{Tsens}$ [Sec. 2, Eq. 2]:
  $$\operatorname{clDice}(V_P, V_L) = 2 \times \frac{\operatorname{Tprec}(S_P, V_L) \times \operatorname{Tsens}(S_L, V_P)}{\operatorname{Tprec}(S_P, V_L) + \operatorname{Tsens}(S_L, V_P)}$$
  *(Extended continuously with value $0$ when $\operatorname{Tprec} = 0$ and $\operatorname{Tsens} = 0$ [Sec. 2].)*

- **Theoretical Guarantee:** Under the assumption that both foreground and background admit skeleta (homotopy-equivalent to 1D topological graphs in $S^3$), $\operatorname{clDice} = 1$ on both foreground and background implies homotopy equivalence between $V_L$ and $V_P$ [Sec. 3, Theorem 1, Corollary 1.1].

### 2.2 Differentiable Soft-Skeletonization via Iterative Min/Max Pooling
Because morphological thinning is a sequence of erosion and dilation operations, min- and max-pooling are used as grey-scale differentiable proxies [Sec. 4.1, Alg. 1]:

- **Algorithm 1 (`soft-skeleton(I, k)`):** [Sec. 4.1, Alg. 1]
  1. $I' \gets \textit{maxpool}(\textit{minpool}(I))$
  2. $S \gets \textit{ReLU}(I - I')$
  3. **For** $i \gets 0$ **to** $k$:
     - $I \gets \textit{minpool}(I)$
     - $I' \gets \textit{maxpool}(\textit{minpool}(I))$
     - $S \gets S + (1 - S) \circ \textit{ReLU}(I - I')$
  4. **Output:** $S$ (where $\circ$ is the Hadamard product).

- **3D PyTorch Implementation Details (`06_appendix.tex`, App. G.3):** [App. G.3]
  - `soft_erode(img)`: separable 1D min-pooling along each spatial axis via negated `F.max_pool3d` with kernels `(3,1,1)`, `(1,3,1)`, `(1,1,3)` (stride 1, padding `(1,0,0)`, `(0,1,0)`, `(0,0,1)`), taking elementwise `torch.min(torch.min(p1, p2), p3)`.
  - `soft_dilate(img)`: `F.max_pool3d(img, (3,3,3), (1,1,1), (1,1,1))`.
  - `soft_open(img)`: `soft_dilate(soft_erode(img))`.
  - Iterative accumulation in `soft_skel(img, iter_)`: `delta = F.relu(img - img1); skel = skel + F.relu(delta - skel * delta)`.

### 2.3 Soft-clDice & Combined Loss Function
- **Algorithm 2 (`soft-clDice(V_P, V_L)`):** [Sec. 4.1, Alg. 2]
  Given real-valued probabilistic prediction $V_P$ and ground-truth mask $V_L$:
  1. $S_P \gets \textit{soft-skeleton}(V_P)$, $S_L \gets \textit{soft-skeleton}(V_L)$
  2. $\operatorname{Tprec}(S_P, V_L) \gets \frac{|S_P \circ V_L| + \epsilon}{|S_P| + \epsilon}$
  3. $\operatorname{Tsens}(S_L, V_P) \gets \frac{|S_L \circ V_P| + \epsilon}{|S_L| + \epsilon}$
  4. $\operatorname{clDice} \gets 2 \times \frac{\operatorname{Tprec}(S_P, V_L) \times \operatorname{Tsens}(S_L, V_P)}{\operatorname{Tprec}(S_P, V_L) + \operatorname{Tsens}(S_L, V_P)}$

- **Combined Cost Function ($\mathcal{L}_c$):** [Sec. 4.2, Eq. 3]
  $$\mathcal{L}_{c} = (1 - \alpha)(1 - \textit{softDice}) + \alpha(1 - \textit{softclDice})$$
  where $\alpha \in [0, 0.5]$ [Sec. 4.2]. (In App. I, Table 3, $\mathcal{L}_c$ is also tested by replacing `soft-Dice` with BCE or MSE [App. I, Table 3].)

- **Foreground-Only Adaptation for Imbalanced Data:** Although theory requires computing `clDice` on both foreground and background, for sparse/imbalanced tubular datasets it is computed **only on the underrepresented foreground class** [Sec. 4.3, App. A.1].

---

## 3. Hyperparameters & Compute Cost
- **Iteration count $k$ (`soft-skeleton`):**
  - Must be $\ge$ the maximum observed tubular radius (in pixels/voxels) [Sec. 4.1].
  - Range used in experiments: **$k = 5 \dots 25$** [Sec. 4.1].
  - Too low $k$ causes incomplete skeletonization; larger $k$ does not reduce performance but increases computation time [Sec. 4.1].
- **Loss weighting $\alpha$:**
  - Tested in $\alpha \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$ in main benchmarks [Sec. 4.2, Sec. 5.2, Table 1], plus $\{0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5\}$ on 3D synthetic vessels [App. I, Table 3].
  - Treated as a dataset-specific hyperparameter; authors restrict $\alpha \le 0.5$ because the goal is topology-preserving segmentation, not centerline-only prediction [Sec. 4.2, Sec. 5.3].
- **Computational Complexity & Runtime Overhead:**
  - Asymptotic training complexity of `soft-skeleton` on an $n \times n$ 2D image: **$O(k n^2)$** [Sec. 5.3].
  - Empirical training step overhead: For **batch size 4 at $1024 \times 1024$ resolution on an NVIDIA RTX-8000**, `soft-clDice` averages **1.35 s** vs. **1.24 s** for `soft-Dice` (**$< 10\%$ increase**) [Sec. 5.3].
  - Inference overhead: **0%** (identical network architecture at test time) [Sec. 5.3].

---

## 4. Key Benchmarks & Ablations (3D Vessel / Tubular Improvements)

### 4.1 3D Vessap Dataset (Multi-Channel Brain Vessels) [Sec. 5.2, Table 1]
Comparing `soft-Dice` baseline vs. best $\mathcal{L}_c$ ($\alpha \in [0.1, 0.5]$):

| Architecture | Loss | Dice | Accuracy | clDice | $\beta_0$ Error | $\beta_1$ Error | SMD | $\chi_{\text{error}}$ | Opt-J F1 |
|---|---|---|---|---|---|---|---|---|---|
| FCN (1 ch) | `soft-dice` | 85.21 | **96.03** | 90.88 | 3.385 | 4.458 | 0.00459 | 5.850 | 0.862 |
| FCN (1 ch) | $\mathcal{L}_c, \alpha=0.5$ | **85.44** | 95.91 | **91.32** | **2.292** | **3.677** | **0.00417** | **5.620** | **0.864** |
| FCN (2 ch) | `soft-dice` | 85.31 | 95.82 | 90.10 | 2.833 | 4.771 | 0.00629 | 6.080 | 0.849 |
| FCN (2 ch) | $\mathcal{L}_c$ (best $\alpha$) | **86.45** ($\alpha=0.2$) | **96.11** ($\alpha=0.2$) | **91.65** ($\alpha=0.4$) | **2.615** ($\alpha=0.5$) | **4.156** ($\alpha=0.1$) | **0.00423** ($\alpha=0.3/0.4$) | **5.320** ($\alpha=0.5$) | **0.870** ($\alpha=0.5$) |
| U-Net (1 ch) | `soft-dice` | 87.46 | 96.35 | 91.18 | 3.094 | 5.042 | 0.00549 | 5.300 | 0.863 |
| U-Net (1 ch) | $\mathcal{L}_c, \alpha=0.5$ | **87.82** | **96.52** | **93.03** | **2.656** | **4.615** | **0.00533** | **4.910** | **0.872** |
| U-Net (2 ch) | `soft-dice` | 87.98 | 96.56 | 90.16 | 2.344 | 4.323 | 0.00507 | 5.550 | 0.855 |
| U-Net (2 ch) | $\mathcal{L}_c$ (best $\alpha$) | **88.57** ($\alpha=0.4$) | **96.87** ($\alpha=0.4$) | **93.25** ($\alpha=0.4$) | **2.115** ($\alpha=0.3$) | **3.979** ($\alpha=0.2$) | **0.00309** ($\alpha=0.3$) | **4.830** ($\alpha=0.2$) | **0.872** ($\alpha=0.1$) |

Key 3D U-Net (2 ch) gains at $\alpha=0.4$: **+0.59 Dice**, **+3.09 clDice**, and large reductions in $\beta_0$/$\beta_1$ Betti errors and StreetmoverDistance (SMD: $0.00507 \to 0.00327$, or $0.00309$ at $\alpha=0.3$). Qualitatively in 3D Vessap, `soft-clDice` both recovers missed connections and eliminates false-positive vessel over-segmentation/merging seen with `soft-Dice` [Sec. 5.3, Fig. 4, App. B Fig. 7].

### 4.2 3D Synthetic Vessel Dataset (Ablation Across Base Losses) [App. I, Table 3]
- **BCE** ($99.81$ Dice / $98.24$ clDice) $\to$ $\mathcal{L}_c$ ($\alpha=0.001$): **99.85 Dice / 98.42 clDice** ($\alpha=0.01$ gives **98.46 clDice**).
- **soft-Dice** ($99.74$ Dice / $97.07$ clDice) $\to$ $\mathcal{L}_c$ ($\alpha=0.3$): **99.80 Dice / 98.13 clDice**.
- **MSE** ($99.71$ Dice / $97.03$ clDice) $\to$ $\mathcal{L}_c$ ($\alpha=0.001$): **99.84 Dice / 98.37 clDice**.

---

## 5. Explicit `NOT STATED` Flags
- **Exact $k$ per dataset:** `NOT STATED` (only the overall range $k = 5 \dots 25$ is reported [Sec. 4.1]).
- **Smoothing constant $\epsilon$ in Algorithm 2:** `NOT STATED` [Sec. 4.1, Alg. 2].
- **Exact `soft-Dice` equation:** `NOT STATED` in the `.tex` (cited to Milletari et al. and Sudre et al. [Sec. 4.2]).
- **Training hyperparameters (optimizer, LR, schedule, epochs, augmentation, training patch/batch size):** `NOT STATED`.
- **3D runtime overhead:** `NOT STATED` (timing benchmark is 2D $1024 \times 1024$ only [Sec. 5.3]).
- **Multi-class `clDice` formulation or multi-class experiments:** `NOT STATED` (explicitly deferred to future work [Sec. 5.3]).

---

## 6. Concrete Takeaways for Replacing / Boosting FennecSeg
1. **Apply `soft-clDice` Channel-Wise Only on Tubular Organ Channels:** Compute 3D `soft-clDice` on softmax probabilities $V_P^{(c)}$ and one-hot GT $V_L^{(c)}$ for tubular structures (portal/splenic vein, esophagus, trachea, aorta, IVC) — not globular organs [Sec. 4.3, App. A.1].
2. **Additive Weighting:** Combine via $\mathcal{L}_c = (1-\alpha)\mathcal{L}_{\text{vol}} + \alpha(1 - \textit{soft-clDice})$ with $\alpha \in [0.1, 0.4]$ [Table 1, App. I Table 3].
3. **3D `soft_skel` Iterations:** Set $k \ge$ max tubular radius in voxels ($k \approx 10\text{--}25$ [Sec. 4.1]) using separable `F.max_pool3d` [App. G.3].
4. **Zero Inference Cost:** 0% inference overhead [Sec. 5.3]. Ensure hollow tubular masks (trachea, esophagus) are filled in GT since `clDice` assumes no internal cavities [Sec. 4.3, App. A.1].
