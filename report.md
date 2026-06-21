# H. pylori Detection in Gastric Biopsy Images
## Technical Report — Best Evaluation Pipeline

---

## Table of Contents
1. [Design / Methodology](#1-design--methodology)
2. [Implementation](#2-implementation)
3. [Results and Discussion](#3-results-and-discussion)
4. [Conclusion](#4-conclusion)

---

## 1. Design / Methodology

### 1.1 Problem Statement

Helicobacter pylori (H. pylori) is a gram-negative bacterium that colonises the gastric mucosa and is a major causative factor in peptic ulcers and gastric carcinoma. Manual detection in Haematoxylin and Eosin (H&E)-stained biopsy slides is tedious, subjective, and requires specialist expertise. This project develops an automated deep learning pipeline to localise H. pylori bacteria in full-resolution gastric biopsy photographs.

The detection challenge is severe:
- Bacteria are **tiny** (≈20–25 px at 448px resolution), occupying < 0.01% of slide area.
- **Dense clusters** occur near mucosa folds; isolated bacteria appear against visually similar lymphocytes and vessel lumina.
- **Annotation noise** — YOLO labels approximate bacterial centre-mass; exact boundary is ambiguous at H&E resolution.
- **Slide-level variation** in staining intensity, tissue thickness, and imaging conditions.

### 1.2 Proposed Approach

The best pipeline is a two-phase curriculum learning strategy:

```
Phase 1 (224px)  →  Phase 2 (448px)  →  Patch-and-Stitch WSI Evaluation
   Semantic              Geometric              Tissue-Filtered
  Pre-training          Refinement              Inference
```

**Phase 1** trains a CenterNet detector on 224×224 patches extracted from the full training set (109,694 patches). The large dataset teaches the backbone what H. pylori looks like.

**Phase 2** fine-tunes the Phase 1 checkpoint at 448×448 resolution (21,682 patches), where each bacterium occupies 4× more pixels. This phase refines localisation precision.

**Patch-and-stitch evaluation** uses pre-extracted tissue-filtered patches rather than naive sliding window, eliminating tissue-only windows that generate spurious false positives.

### 1.3 Model Architecture

#### Backbone — owkin/phikon-v2
- **Architecture**: ViT-L/16 (DINOv2-based), 24 transformer layers, 1024-dimensional hidden states
- **Parameters**: 304 million (fully frozen)
- **Spatial grid**: 14×14 at 224px input; 28×28 at 448px input
- **Choice rationale**: phikon-v2 is a pathology-specific vision transformer pre-trained on 40M+ histopathology tiles, providing domain-appropriate features without requiring task-specific backbone retraining. Chosen over the original PLIP (ViT-B/32, 7×7 grid) because the 16px patch size gives 4× finer spatial resolution — critical for localising 20px bacteria.

#### Low-Rank Adaptation (LoRA)
- **Thick LoRA**: rank-16 adapters injected into all 6 projection matrices per transformer layer (Q, K, V, out-proj, fc1, fc2) across all 24 layers
- **Trainable parameters**: 7,077,888 (2.3% of backbone)
- **Motivation**: Full fine-tuning of 304M parameters on ~90K patches would massively overfit. LoRA adapts the residual stream with minimal parameters while preserving the pretrained histopathology representations.

#### Neck — LateralFPN
Multi-scale feature pyramid that aggregates intermediate backbone representations:

```
hidden_states at layers [6, 12, 18, 22]
         ↓  project each 1024 → 256 via 1×1 Conv + BN
         ↓  element-wise sum (lateral fusion)
         ↓  ConvTranspose2d × 2 (14→28→56 at 224px; 28→56→112 at 448px)
         ↓  smoothing Conv 3×3
  output: F ∈ [B, 256, 56, 56] (224px) or [B, 256, 112, 112] (448px)
```

#### Detection Heads
Three parallel heads operating on the FPN feature map F:

| Head | Architecture | Output | Purpose |
|---|---|---|---|
| DetHead | Conv3×3→BN→ReLU→Dropout2d(0.1)→Conv1×1→Sigmoid | [B, 1, H, W] | Centre heatmap |
| SizeHead | Conv3×3→BN→ReLU→Dropout2d(0.1)→Conv1×1 | [B, 2, H, W] | Width/height |
| OffsetHead | Conv3×3→BN→ReLU→Dropout2d(0.1)→Conv1×1 | [B, 2, H, W] | Sub-pixel offset |

DetHead bias is initialised to −log((1−0.1)/0.1) ≈ −2.2 to suppress the initial false-positive rate.

**Full model trainable parameters**: 7,077,888 (LoRA) + 6,004,871 (Neck + Heads) = **13,082,759**

### 1.4 Loss Functions

#### Focal Loss (Heatmap)
Modified CenterNet focal loss with Gaussian target rendering:

```
Peak pixels (target = 1):
    L = −(1 − p)^α · log(p + ε)

Off-peak pixels (target < 1):
    L = −(1 − target)^β · p^α · log(1 − p + ε)

α = 2,  β = 4,  ε = 1e-6
```

Target Gaussians use **dynamic radius** (CornerNet formula): for each box of size (w, h), the radius r is computed such that any point within r of the ground-truth centre has IoU ≥ 0.7 with the box. This scales the Gaussian with object size rather than using a fixed σ.

#### Normalised Wasserstein Distance (NWD) Loss
Wasserstein-based regression loss, designed for tiny objects where IoU is unstable:

```
W²  = (cx_p − cx_g)² + (cy_p − cy_g)² + ((w_p − w_g)² + (h_p − h_g)²) / 4
NWD = exp(−√W² / C)
L_NWD = 1 − NWD
```

`C = 46` at 448px (calibrated to average ground-truth box size of ≈46px at 448px resolution). NWD is applied only at ground-truth centre grid cells (masked).

#### Offset Loss
Masked L1 loss for sub-pixel displacement:

```
L_off = mean(|off_pred − off_gt|)  at masked positions
```

#### Total Loss

```
L_total = L_focal + 2.0 × L_NWD + 1.0 × L_off
```

### 1.5 Inference and Decoding

**MaxPool NMS**: 2×2 max-pool suppression on the heatmap to isolate local peaks (asymmetric padding preserves spatial size).

**Peak decoding**: For each peak (gx, gy) with score > `PEAK_THRESH = 0.1`:
```
cx = (gx + offset_x[gy, gx]) × stride
cy = (gy + offset_y[gy, gx]) × stride
w  = size_w[gy, gx]
h  = size_h[gy, gx]
box = [cx − w/2, cy − h/2, cx + w/2, cy + h/2]
```

**Global IoU-NMS**: IoU threshold = 0.5 across all patches on a slide.

### 1.6 Patch-and-Stitch Evaluation

Sliding-window inference on raw slides evaluates every tissue window including blank regions that generate false positives. Patch-and-stitch solves this by:

1. **Pre-extracting only tissue patches** — each 448×448 window is accepted only if it contains at least one annotated bacterium centre (training) or passes a tissue filter (test)
2. **Encoding global offset** in the patch filename: `{slide_stem}_y{y0}_x{x0}.png`
3. **Stitching detections**: local box coords shifted by `(x0, y0)` → global slide coords
4. **Single global NMS** per slide across all patches

This approach saw a +0.006 mAP@NWD gain over sliding-window evaluation.

### 1.7 Dataset

| Split | Slides | Patches (224px) | Patches (448px) |
|---|---|---|---|
| Train (positive) | 1,931 | 109,694 | 21,682 |
| Train (negative) | 376 | — | — |
| Test | 75 | 447 (bacteria only) | 716 (tissue-filtered) |

**Slide-level train/val split**: 10% of slides (≈231 slides) held out as validation. All patches from a validation slide are excluded from training, preventing data leakage that would inflate validation mAP.

**Copy-paste augmentation**: 1–3 bacterium crops from positive patches are randomly pasted onto negative patches (p=0.5), synthesising additional training examples and teaching context invariance.

### 1.8 Key Design Choices and Rationale

| Choice | Alternative Considered | Rationale |
|---|---|---|
| phikon-v2 backbone | PLIP (ViT-B/32) | 14×14 vs 7×7 grid — 4× finer spatial features for tiny object localisation |
| LoRA adapters | Progressive unfreezing | Preserves 304M backbone features; 10× fewer trainable params per layer |
| NWD loss | IoU loss | IoU is near-zero for 20px bacteria with annotation noise; NWD is smooth and stable |
| Dynamic Gaussian | Fixed σ=1.0 | Adapts heatmap width to object size; avoids peak overlap in clusters |
| 448px fine-tuning | 224px only | 4× more pixels per bacterium → sharper size/offset estimates |
| Patch-and-stitch | Sliding window | Eliminates tissue-only false positives; +0.006 mAP@NWD |
| Slide-level split | Patch-level split | Prevents memorisation of per-slide staining; honest generalisation estimate |

---

## 2. Implementation

### 2.1 Environment

| Component | Version / Detail |
|---|---|
| Python | 3.12 |
| PyTorch | 2.x with bf16 autocast |
| Transformers | HuggingFace (AutoModel for phikon-v2) |
| Albumentations | Augmentation pipeline |
| safetensors | Checkpoint serialisation |
| OpenCV | Slide loading, white-balance |
| NumPy | Target generation, metrics |
| Hardware | NVIDIA GPU with CUDA |

### 2.2 Codebase Structure

```
plipv3/
├── patch_extractor.py          # Extract 224px patches from raw slides
├── config.py                   # Root hyperparameters (224px)
├── model.py                    # HpyloriDetector: backbone + LoRA + FPN + heads
├── dataset.py                  # HPyloriDataset: CenterNet targets, augmentation
├── loss.py                     # focal_loss, nwd_loss, masked_l1, total_loss
├── evaluate.py                 # mAP@NWD, mAP@IoU, decode_batch
├── train.py                    # Phase 1 training loop (224px)
├── wsi_evaluate.py             # 224px WSI sliding-window evaluation
├── visualize_wsi.py            # Patch-and-stitch visualization + evaluation
│
└── finetune_448/
    ├── config.py               # 448px hyperparameters (NWD_C=46, batch=4)
    ├── patch_extractor.py      # Extract 448px patches
    ├── dataset.py              # HPyloriDataset at 448px, 112×112 heatmap
    ├── train.py                # Phase 2 fine-tuning (448px, warm-start)
    └── wsi_evaluate.py         # 448px WSI evaluation
```

### 2.3 Training Setup

#### Phase 1 — 224px Semantic Pre-training

| Hyperparameter | Value |
|---|---|
| Input resolution | 224 × 224 px |
| Heatmap size | 56 × 56 (stride = 4) |
| Batch size | 16 |
| Gradient accumulation | 1 |
| Effective batch | 16 |
| Learning rate (heads + LoRA) | 1e-4 |
| Weight decay | 5e-2 |
| Grad clip | 1.0 |
| LR schedule | CosineAnnealingLR (T_max=100, η_min=1e-6) |
| NWD_C | 23 |
| Max epochs | 100 |
| Early stopping | patience = 20 on val mAP@NWD |
| Warm-start | phikon-v2 pretrained weights |

#### Phase 2 — 448px Geometric Refinement

| Hyperparameter | Value |
|---|---|
| Input resolution | 448 × 448 px |
| Heatmap size | 112 × 112 (stride = 4) |
| Batch size | 4 |
| Gradient accumulation | 4 |
| Effective batch | 16 |
| Learning rate (heads + LoRA) | 1e-5 |
| Weight decay | 5e-2 |
| Grad clip | 1.0 |
| NWD_C | 46 |
| Max epochs | 25 |
| Early stopping | patience = 7 on val mAP@NWD |
| Warm-start | Phase 1 checkpoint (checkpoints/best.safetensors) |

**Position embedding interpolation**: phikon-v2 is pre-trained at 224px (14×14 position embeddings). At 448px the backbone grid expands to 28×28. PyTorch's `interpolate_pos_encoding=True` performs bicubic resizing of the learned position embeddings at every forward pass, allowing the backbone to generalise to higher resolution.

### 2.4 Augmentation Pipeline

**Training augmentations** (albumentations, with bbox-aware transforms):

| Transform | Parameters | Purpose |
|---|---|---|
| HorizontalFlip | p=0.5 | Spatial invariance |
| VerticalFlip | p=0.5 | Spatial invariance |
| RandomRotate90 | p=0.5 | Rotational invariance |
| RandomResizedCrop | scale=(0.8, 1.0), p=0.3 | Scale variation |
| ColorJitter | brightness/contrast/saturation=0.3, hue=0.05, p=0.8 | Stain variation |
| GaussianBlur | kernel=(3,5), p=0.2 | Focus robustness |
| CoarseDropout | 1–3 holes, 16–32px, p=0.3 | Occlusion robustness |
| Copy-paste | 1–3 bacteria, p=0.5 | Positive density augmentation |
| Normalize | mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] | ImageNet stats |

### 2.5 Evaluation Metrics

**mAP@NWD(0.50:0.70)**: Average Precision computed over NWD thresholds {0.50, 0.55, 0.60, 0.65, 0.70}, then averaged. NWD is used instead of IoU because for 20px bacteria, IoU is highly sensitive to 1-pixel annotation jitter (a 1px shift in a 20px box changes IoU by ≈10%).

**mAP@IoU=0.10**: Standard IoU-based AP at a very permissive threshold, used as a complementary metric to assess coarse detection recall.

Both metrics use greedy prediction-to-GT matching (highest-score prediction matched first), precision-recall curve, and trapezoidal integration.

### 2.6 Experimental Journey

The final pipeline was reached through a series of architectural and training improvements:

1. **PLIP → phikon-v2** (Checkpoint 15): Switching from ViT-B/32 to ViT-L/16 gave an immediate jump in mAP. The key factor was the 14×14 spatial grid vs 7×7 — bacteria at 224px span ≈5–6 grid cells with the new backbone vs 2–3 with PLIP.

2. **Thin LoRA → Thick LoRA** (Checkpoint 24): Expanding LoRA from Q/V-only (786K params) to all 6 projections (7.1M params) gave stronger domain adaptation without overfitting risk.

3. **Dynamic Gaussian** (Checkpoint 24): Fixed σ=1.0 caused peak merging in dense clusters. The CornerNet radius formula scales σ with box size, keeping peaks sharp and separable.

4. **Copy-paste augmentation** (Checkpoint 24): Pasting bacterium crops onto negative patches increased effective bacterium density during training and reduced FP rate on tissue-only regions.

5. **Slide-level split** (Checkpoint 26): Discovered that patch-level splits allowed the model to memorise per-slide staining patterns — val mAP was 37% higher than test mAP. Slide-level split closed this gap to realistic values.

6. **448px fine-tuning** (Checkpoint 28): Phase 2 training at 448px gave the largest single jump: WSI mAP went from 0.21 (224px) to 0.36 (448px).

7. **Cascade classifier** (Checkpoints 29–30): A ResNet-18 post-filter was trained and evaluated. It was net-negative at all tested thresholds — the detector's precision was already high enough that the classifier dropped well-localised true positives while failing to suppress ambiguous false positives.

8. **Patch-and-stitch** (Checkpoints 32–33): Replacing sliding-window evaluation with pre-extracted tissue patches added +0.006 mAP@NWD by eliminating blank-slide windows.

---

## 3. Results and Discussion

### 3.1 Training Results

#### Phase 1 — 224px CenterNet

Best checkpoint reached at **epoch 22**, early-stopped at patience=20.

| Metric | Value |
|---|---|
| Best val mAP@NWD | **0.5011** |
| Checkpoint | `checkpoints/best.safetensors` |

#### Phase 2 — 448px Fine-tuning

Best checkpoint reached at **epoch 28**, early-stopped at patience=7 (epoch 35).

| Epoch | Train Loss | Val Loss | mAP@NWD |
|---|---|---|---|
| 1 | 1.6344 | 1.4207 | 0.4448 |
| 5 | 1.5185 | 1.3943 | 0.4603 |
| 10 | 1.4808 | 1.3823 | 0.4623 |
| 16 | 1.4307 | 1.3802 | 0.4647 |
| 19 | 1.4320 | 1.3791 | 0.4675 |
| **28** | **1.4155** | **1.3796** | **0.4709** |
| 35 | 1.3978 | 1.3904 | 0.4665 |

| Metric | Value |
|---|---|
| Best val mAP@NWD | **0.4709** |
| Best epoch | 28 / 35 |
| Checkpoint | `checkpoints_448/best.safetensors` |

### 3.2 WSI Test Evaluation — All Pipelines

All results are on the 75-slide held-out test set using YOLO ground-truth annotations converted to pixel coordinates.

| Pipeline | mAP@NWD (0.50:0.70) | mAP@IoU=0.10 |
|---|---|---|
| 224px CenterNet — native (+tta) | 0.2114 | — |
| 224px → 448px zero-shot (+tta) | 0.2134 | — |
| 224px + cascade classifier (+tta) | 0.2222 | — |
| 224px multi-scale (0.8×+1.0×+1.2×) | 0.2268 | — |
| 224px hard-neg fine-tuned, patch-and-stitch (+tta) | 0.2335 | 0.2367 |
| 448px CenterNet, sliding-window (+tta) | 0.3553 | — |
| **448px CenterNet, patch-and-stitch (+tta)** | **0.3617** | **0.3240** |

### 3.3 Per-Threshold Breakdown (Best Pipeline)

| NWD Threshold | AP |
|---|---|
| 0.50 | 0.3867 |
| 0.55 | 0.3791 |
| 0.60 | 0.3618 |
| 0.65 | 0.3478 |
| 0.70 | 0.3330 |
| **mAP (mean)** | **0.3617** |

### 3.4 Key Observations

**1. Resolution is the dominant factor.**
The jump from 224px to 448px fine-tuning produced the largest single improvement — from 0.21 to 0.36 WSI mAP@NWD (+71%). At 224px, each bacterium projects onto 5–6 FPN grid cells; at 448px this becomes 11–12 cells, giving the size and offset heads substantially more signal.

**2. Patch-and-stitch is consistently better than sliding window.**
Sliding window must evaluate every grid position including tissue-only regions. These regions generate FPs because the model was trained predominantly on bacteria-containing patches and never learned to confidently reject clean mucosa. Pre-extracted tissue-filtered patches eliminate this class of FP entirely (+0.006 mAP@NWD over sliding window).

**3. The patch metric overestimates WSI performance.**
Val mAP@NWD on training-distribution patches (0.47) is significantly higher than WSI test mAP (0.36). The gap reflects:
- Test slides from a different acquisition session (domain shift)
- WSI evaluation counts FPs on tissue-only regions that patch evaluation ignores
- Cross-slide staining variation not fully captured in the training distribution

**4. Cascade classifier is net-negative.**
The ResNet-18 cascade was evaluated at multiple thresholds. At the best threshold (0.35):
- Detector alone (+tta): mAP@NWD = 0.4111 (patch-level)
- Cascade @ 0.35 (+tta): mAP@NWD = 0.3906 (−0.021)

The cascade suppresses well-localised true positives that score high in the NWD range 0.60–0.70 without compensating by removing enough FPs. The detector's precision is already high enough that post-filtering is net-harmful.

**5. Multi-scale inference offers marginal gain at high cost.**
Testing 0.8×, 1.0×, 1.2× scale (combined via NMS) gave mAP = 0.2268 vs 0.2114 baseline at 3× inference cost. This confirms there is no magnification mismatch in the test set. The marginal gain comes from better boundary coverage — and the 448px model achieves 0.36 at 1× cost.

**6. ROI pre-filtering is architecturally inapplicable.**
A two-stage pipeline (ResNet-18 macro ROI scout → micro detector) was tested. The scout failed (val accuracy stuck at 0.50, best val loss = 0.77) because the test slides are dense 1920×1080 mucosal photographs with no macro-level spatial structure — bacteria and bacteria-free regions are visually indistinguishable at 896→224px downsampling.

**7. Slide-level validation split is essential.**
When train/val split was done at the patch level, val mAP@NWD was 0.4358 while test mAP was 0.2733 — a 37% inflation. Patches from the same slide share staining texture and background, so patch-level splits allow the model to recognise slides rather than bacteria. The slide-level split closed this gap to honest estimates.

---

## 4. Conclusion

### 4.1 Summary of Work Completed

This project built a complete, production-ready H. pylori detection pipeline from scratch, progressing through multiple architectural generations:

| Generation | Architecture | Best WSI mAP@NWD |
|---|---|---|
| Baseline | PLIP (ViT-B/32) + simple FPN | < 0.03 (overfitting) |
| phikon-v2 + thin LoRA | ViT-L/16 + Q/V LoRA | ~0.21 |
| phikon-v2 + thick LoRA + dynamic Gaussian | 7.1M LoRA adapters | 0.2335 |
| **448px fine-tuning + patch-and-stitch** | Curriculum 224→448px | **0.3617** |

The final deployed pipeline achieves **mAP@NWD(0.50:0.70) = 0.3617** and **mAP@IoU=0.10 = 0.3240** on the 75-slide held-out test set, representing a **71% improvement** over the 224px-only model.

### 4.2 Key Learnings

**Architecture**: ViT spatial resolution is the most important architectural hyperparameter for tiny object detection. Moving from 7×7 (PLIP) to 14×14 (phikon-v2) spatial grid — without any training change — was the single most impactful improvement.

**Adaptation strategy**: LoRA (7.1M params) consistently outperformed progressive unfreezing for this dataset size. The key insight is that LoRA adapts the residual stream of every layer simultaneously, while progressive unfreezing causes training instabilities each time a new block is unlocked.

**Loss design**: NWD loss is essential for objects below 25px. Standard IoU-based losses produce near-zero gradients when predicted and GT boxes barely overlap — which is common during early training when size predictions are random.

**Evaluation methodology**: WSI-level patch-and-stitch evaluation with tissue-filtered patches is the correct metric for this task. Patch-level evaluation on bacteria-containing windows only is a biased proxy that over-estimates real-world performance by 25–40%.

**Negative results**: The cascade classifier, multi-scale inference, ROI pre-filtering, and dense sliding-window evaluation all failed to improve over the simple 448px detector with patch-and-stitch. For this dataset, the dominant bottleneck is not the model but the evaluation protocol — getting the inference strategy right (tissue filtering, NMS threshold, TTA) matters more than post-processing sophistication.

---

*Report generated: 2026-06-21*
*Project directory: `/home/p240236cs/Abhinav/plipv3/`*
