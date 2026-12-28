# SegLite-CT (arXiv:2612.32524) Technical Dossier

---

## 1. Metadata
* **Title:** SegLite-CT: Resource-Efficient Whole-Body CT Segmentation
* **Authors:** Alan McMillan (University of Wisconsin–Madison)
* **arXiv ID:** `2612.32524`
* **URL:** https://arxiv.org/abs/2612.32524
* **Code / Weights:** https://github.com/uw-rad-mitrp/seglite-ct

---

## 2. Exact Architecture & Equations

### 2.1 Preprocessing & Input Representation [Appendix E1, E2, E9]
* **Orientation & Resampling:** Reoriented to canonical RAS. Resampled to **3 mm isotropic** (Gaussian $\sigma = 0.5$ input voxels for 2× reduction + trilinear resampling) [Appendix E1]. 1.5 mm stage resamples to **1.5 mm** [Appendix E5].
* **Intensity Normalization:** Clipped to $[-1024, 1500]$ HU, standardized with fixed mean $-370$ HU and SD $436.6$ HU [Appendix E1].
* **Body Crop & Padding:** Bounding box of voxels $> -500$ HU enlarged by $20$ mm [Appendix E2, E9]. Volumes $< 112 \times 112 \times 128$ at 3 mm centered in air to stabilize whole-volume InstanceNorm [Appendix E2].

### 2.2 3 mm Network Architecture [Fig. 1, Appendix E1, E2]
* **Level 1 (3 mm):** Single $3\times3\times3$ conv, **16 channels** [Fig. 1, Appendix E1].
* **Level 2 (6 mm):** Stride-2 conv + 1 residual block, **32 channels** [Fig. 1, Appendix E1].
* **Level 3 (12 mm):** Stride-2 conv + trunk of **8 dilated residual blocks**, **96 channels** [Fig. 1, Appendix E1, Table E1].
  * **Dilation Schedule:** $d = 1, 2, 3, 5, 8, 5, 2, 1$ (coprime successive rates) [Fig. 1, Appendix E1].
  * **Receptive Field:** **109 voxels** at 12 mm ($\approx 1.3$ m) [Appendix E1].
* **Upsampling & Decoder:** Two lightweight upsampling steps ($1\times1\times1$ conv + trilinear upsampling): $12\text{ mm} \to 6\text{ mm}$ (add skip + 1 residual block, 32 ch) and $6\text{ mm} \to 3\text{ mm}$ (concat skip + $3\times3\times3$ conv, 24 ch) [Fig. 1, Appendix E1].
* **Classifier Head:** Linear $1\times1\times1$ conv ($24 \to 118$ classes) [Fig. 1, Appendix E1].
* **Norm & Activation:** Instance Normalization + Leaky ReLU on all 3 mm network convs except classifier [Fig. 1, Appendix E1].
* **Parameter Count:** **4.2M** parameters (3 mm) [Table 2].

### 2.3 1.5 mm Detail Stage (`SegLite-CT 1.5 mm`) [Fig. 1, Appendix E5]
* **Stem:** 1.5 mm CT $\to$ $3\times3\times3$ conv, **8 channels** + Leaky ReLU [Fig. 1, Appendix E5].
* **Fusion & Head:** Upsampled 24-ch 3 mm features concatenated with 8-ch 1.5 mm features $\to$ $3\times3\times3$ conv (24 ch) + Leaky ReLU $\to$ linear $1\times1\times1$ classifier (**118 classes**), **no normalization layers**, last conv zero-initialized [Fig. 1, Appendix E3, E5]. Adds **24,000 params** (**4.26M total**) [Table 2].

---

## 3. Loss Function & Training Recipe
* **Loss [Appendix E2, E3]:** Cross-entropy + soft Batch Dice (slab-wise, 8-voxel slabs) + **0.4 × auxiliary CE** on 12 mm trunk + **0.3 × soft-clDice** (3 skeletonization iters on 6 randomly drawn arterial/venous classes per iter).
* **Optimizer & Schedule [Appendix E3, E5]:** AdamW (`wd=1e-4`), peak LR `1e-3`, 500-iter linear warmup, cosine decay to `1e-5` over **90,000 iters** (3 mm); 1.5 mm detail stage trains 20k iters frozen + 40k iters unfrozen (`lr=1e-4`). Batch size 2, AMP, grad clip 5, EMA `0.999`.
* **Sampling & Augs [Appendix E3]:** 50% random / 50% foreground-centered; 15% smaller crop, 15% truncated FOV; rotation $\pm 20^\circ$ ($p=0.4$), scale $0.75\text{--}1.3$ ($p=0.4$), noise/brightness/contrast/gamma/sim-low-res. No mirroring.
* **Hardware & Time [Appendix E3]:** Single 12 GB **NVIDIA TITAN V**, **6.8 GB** VRAM, **~11 hours** for 90k iters (3 mm).

---

## 4. Key Benchmarks & Ablations [Table 2, Table 4, Table E1, Table E2]
* **Test Set (89 exams, TITAN V):**
  * TS 3 mm (49.1M): Dice `0.806`, NSD 3mm `0.933`, **13.5 s**, **5.04 GB**
  * **SegLite-CT 3 mm (4.2M):** Dice `0.812`, NSD 3mm `0.902`, **0.55 s**, **1.03 GB** (Xeon CPU: **7.8 s**)
  * **SegLite-CT 1.5 mm (4.26M):** Dice `0.842`, NSD 3mm `0.907`, NSD 1.5mm `0.854`, **0.67 s**, **1.86 GB**
  * TS 1.5 mm (443M): Dice `0.930`, NSD 3mm `0.957`, NSD 1.5mm `0.942`, **86 s**, **9.01 GB**
* **Width Sweep (30k iters) [Table E1]:** 64 ch (2.0M): 0.790; **96 ch (4.2M): 0.800**; 128 ch (7.3M): 0.803; 160 ch (11.4M): 0.808 test Dice.
* **Body Crop [Table E2]:** Prevents `-0.041` Dice collapse on 700mm air-padded scans.

---

## 5. Explicit `NOT STATED` Flags
* Leaky ReLU negative slope; stride-2 downsampling kernel sizes; exact inference slab thickness; auxiliary classifier architecture; AdamW $\beta_1, \beta_2$; 1.5 mm stage training hours/VRAM; dilation schedule ablation.

---

## 6. Concrete Takeaways for Replacing FennecSeg
1. Push **8 dilated residual blocks** ($1,2,3,5,8,5,2,1$) to `12 mm` (64× fewer voxels) for ~1.3 m whole-body receptive field at ~4–8M params.
2. Pair with a **stronger 1.5 mm detail stage** (24k params was too thin for 1.5mm NSD) and **128–160 trunk channels** to bridge the 0.842 → 0.90+ Dice gap.
3. Keep `> -500 HU` body crop + FOV truncation augs + normalization-free 1.5 mm head.
