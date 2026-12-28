# Technical Dossier: Segment Everything, Materialize Nothing (arXiv:2611.27630)

## 1. Metadata
- **Title:** Segment Everything, Materialize Nothing: Exact Streaming Inference for Many-Class 3D Segmentation
- **Authors:** Fabian Isensee, Jakob Wasserthal, Lalith Kumar Shiyam Sundar, Maximilian Rokuss, Moritz Langenberg, Constantin Ulrich Harsy, Stefan Michael Happold, Klaus H. Maier-Hein
- **arXiv ID:** `2611.27630`
- **URL:** https://arxiv.org/abs/2611.27630
- **Code:** Integrated into `nnU-Net` (from v2.9.0, https://github.com/MIC-DKFZ/nnUNet)

---

## 2. Exact Streaming Algorithm & Math
- **Canonical Pipeline [Sec. 3.1, Eq. (1)]:** $\hat{\ell} = \operatorname{arg} \circ R \circ B \circ H(f)$ where $f \in \mathbb{R}^F$ are decoder features, $H(f) = Wf + b$ ($W \in \mathbb{R}^{C \times F}$), $B$ is Gaussian blending, and $R$ is trilinear resampling to scanner grid. Memory: $O(C(N+M))$ (**76 GB** at $C=125$ on median whole-body CT).
- **Proposition 1 (Commutativity) [Sec. 3.3, Eq. (2)]:** Any linear operator $A$ acting identically per channel with $\sum_x a_{yx} = 1$ (Gaussian blending $B$, mirroring, linear/B-spline resampling $R$) commutes with pointwise affine head $H$: $A(Wf + b) = W(Af) + b$.
  $$\hat{\ell} = \operatorname{arg} \circ R \circ B \circ H(f) = \operatorname{arg} \circ R \circ H \circ B(f) = \operatorname{arg} \circ H \circ R \circ B(f)$$
- **Exact Feature-Ring Execution [Sec. 3.4]:**
  1. Stream sliding-window inference along the **longest axis** into a ring buffer of **$r = W_\text{patch} + 1$** slices holding **$F$ fp16 features** ($B(f)$).
  2. Apply $H$ in **fp32** once per finished working slice, keeping only **2 logit slices** in memory.
  3. Run a **fused GPU kernel** that trilinearly resamples those 2 working slices to the scanner grid while maintaining a running argmax, writing the integer label map directly.
- **Memory Complexity [Sec. 3.4]:** $O((Fr + 2C)S)$ (**1.3 GB** at $C=125$, $+0.8\text{ MB/class}$ vs $76\text{ GB}$ canonical and $4.6\text{ GB}$ logit ring).
- **Constraints [Sec. 3.3, Suppl. S10]:** Requires a fixed pointwise $1\times 1\times 1$ affine final layer and blending on logits (not post-softmax probabilities).

---

## 3. Training Optimizations (nnU-Net 2.8.1 Fixes) [Sec. 4, Table 1, Suppl. S7]
1. Argmax $C \times C$ confusion matrix for validation (replaces `(B, C, patch)` one-hot).
2. Nearest-neighbor label-map resampling in augmentation instead of $C$-channel one-hot linear interpolation (**0.4–0.6s vs 4.6s/sample**).
3. Fused softmax + one-hot + soft-Dice kernels (saves **6.3 GB VRAM** and **77 ms/step** at 117 classes).
4. Chunked CE backward + compact foreground coordinate store (**42–44× smaller**).
5. **PGPS** (Progressive Growing of Patch Size): 1.64× cost of 1000-epoch dense run; 79–80 L40S GPU-hours for 117–125 classes.

---

## 4. Key Benchmarks & Ablations [Table 2, Table 4, Suppl. Table S3]
- **RTX 4090, 125 classes (ENHANCE 0484 head-to-toe) [Suppl. Table S3]:**
  - Logit ring (`torch.compile`): `10.1 s`, `10.9 GB` VRAM
  - **Feature ring (`torch.compile`): `8.8 s`, `6.2 GB` VRAM** (and `2.7–4.4 GB` VRAM with 31M plain U-Net [Table 2])
- **117-class TotalSegmentator Single ResEnc U-Net:** **88.73** FP-penalized Dice (+0.52 over 5 specialists' 88.21) [Table 3].

---

## 5. Explicit `NOT STATED` Flags
- Cold `torch.compile` duration; per-layer forward activation breakdown; consumer 8–24 GB training VRAM for $192^3$.

---

## 6. Concrete Takeaways for Replacing FennecSeg
1. **Fixes `spine26` 6.2 GB VRAM Spike:** `fennecseg/inference.py` materializes full `(C, dp, hp, wp)` logits before slab resampling. Switching to a **feature Z-ring** ($F=24$ or $32$, $r = W_\text{patch}+1$) + fp32 slicewise head + fused resample/argmax drops buffer VRAM to **~2–3 GB flat** even for 27 or 117+ classes.
2. **Enables Unified Multi-Group Head:** One shared backbone can carry a `1×1×1` linear head for all groups (`abdomen14 + spine26 + thorax7`), slicing rows of $W$ for whichever task the user requests.
3. **Training Speedups:** Use argmax confusion-matrix validation, NN label-map spatial augs, and fused Dice+CE kernels.
