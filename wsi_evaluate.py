"""
wsi_evaluate.py
Evaluate the root 224px checkpoint on raw test slides via sliding-window inference.

Steps per slide:
  1. White-balance the image
  2. Sliding window (224 or 448 px) at matching stride, batched
  3. Detector inference (+ optional TTA per patch)
  4. Local → global coordinate conversion
  5. Global IoU-NMS across all patches
  6. Compare against YOLO GT annotations in global pixel coords

Metrics: mAP@NWD(0.50:0.70, NWD_C=23) and mAP@IoU=0.10

Run:
    python wsi_evaluate.py --tta
    python wsi_evaluate.py --patch448 --tta           # zero-train 448px trick
    python wsi_evaluate.py --cascade --tta
    python wsi_evaluate.py --adaptive-bn --tta        # adaptive BN test
    python wsi_evaluate.py --multiscale --tta         # magnification mismatch test
"""

import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from pathlib import Path
from safetensors.torch import load_file

from patch_extractor import white_balance, parse_yolo
from model import HpyloriDetector
from evaluate import _detect_ckpt_arch, evaluate_at_threshold, iou
from config import (
    DATASET_TEST_IMG, DATASET_TEST_LABELS,
    CHECKPOINT_DIR, PATCH_SIZE, STRIDE,
    DOWNSAMPLE, NORM_MEAN, NORM_STD,
    PEAK_THRESH, NMS_IOU, NMS_KERNEL, NWD_C, BATCH,
)

CKPT_PATH = CHECKPOINT_DIR / "best.safetensors"


# ── NWD ───────────────────────────────────────────────────────────────────────

def nwd_score(b1, b2):
    cx1 = (b1[0] + b1[2]) / 2;  cy1 = (b1[1] + b1[3]) / 2
    w1  =  b1[2] - b1[0];        h1  =  b1[3] - b1[1]
    cx2 = (b2[0] + b2[2]) / 2;  cy2 = (b2[1] + b2[3]) / 2
    w2  =  b2[2] - b2[0];        h2  =  b2[3] - b2[1]
    w2_sq = ((cx1-cx2)**2 + (cy1-cy2)**2
             + ((w1-w2)**2 + (h1-h2)**2) / 4)
    return math.exp(-math.sqrt(max(w2_sq, 0) + 1e-6) / NWD_C)


# ── Preprocessing ─────────────────────────────────────────────────────────────

def _normalise(patch: np.ndarray) -> torch.Tensor:
    x    = patch.astype(np.float32) / 255.0
    mean = np.array(NORM_MEAN, dtype=np.float32)
    std  = np.array(NORM_STD,  dtype=np.float32)
    return torch.from_numpy((x - mean) / std).permute(2, 0, 1).unsqueeze(0)


# ── Heatmap NMS ───────────────────────────────────────────────────────────────

def _maxpool_nms(hm: torch.Tensor) -> torch.Tensor:
    k = NMS_KERNEL
    if k % 2 == 0:
        p      = k // 2
        padded = F.pad(hm, (p, p-1, p, p-1))
        hmax   = F.max_pool2d(padded, kernel_size=k, stride=1, padding=0)
    else:
        hmax   = F.max_pool2d(hm, kernel_size=k, stride=1, padding=k // 2)
    return hm * (hm == hmax).float()


# ── Per-patch decoding ────────────────────────────────────────────────────────

def _decode(hm_2d: np.ndarray, sz_np: np.ndarray, off_np: np.ndarray,
            x0: int, y0: int, scale: float = 1.0) -> list:
    """Decode one heatmap into global bounding boxes.

    scale: the crop-size multiplier used for this pass (1/s where s is the
    scale factor). Coordinates decoded from the resized patch are divided by
    `scale` to map back to original slide pixels.
    """
    ys, xs = np.where(hm_2d > PEAK_THRESH)
    dets   = []
    for gx, gy in zip(xs, ys):
        ox  = float(off_np[0, gy, gx])
        oy  = float(off_np[1, gy, gx])
        w   = float(sz_np[0, gy, gx])
        h   = float(sz_np[1, gy, gx])
        cx  = (gx + ox) * DOWNSAMPLE / scale + x0
        cy  = (gy + oy) * DOWNSAMPLE / scale + y0
        w  /= scale
        h  /= scale
        dets.append({
            "score": float(hm_2d[gy, gx]),
            "box":   [cx - w/2, cy - h/2, cx + w/2, cy + h/2],
        })
    return dets


# ── Global NMS ────────────────────────────────────────────────────────────────

def _global_nms(dets: list) -> list:
    if not dets:
        return []
    dets       = sorted(dets, key=lambda d: -d["score"])
    kept       = []
    suppressed = [False] * len(dets)
    for i, d in enumerate(dets):
        if suppressed[i]:
            continue
        kept.append(d)
        for j in range(i + 1, len(dets)):
            if not suppressed[j] and iou(d["box"], dets[j]["box"]) > NMS_IOU:
                suppressed[j] = True
    return kept


# ── Per-slide detection ───────────────────────────────────────────────────────

@torch.no_grad()
def detect_slide(model: HpyloriDetector, img_rgb: np.ndarray,
                 device: torch.device, tta: bool = False,
                 patch_size: int = PATCH_SIZE, stride: int = STRIDE,
                 batch: int = BATCH,
                 scales: tuple = (1.0,)) -> list:
    """Sliding-window detection over a full slide.

    scales: tuple of floats, e.g. (0.8, 1.0, 1.2).  For each scale s, a crop of
    round(patch_size / s) pixels is extracted and resized to patch_size before the
    network.  Coordinates are unprojected by dividing by s.  All scales share the
    same grid positions; detections are merged with a single global NMS pass.
    """
    H, W = img_rgb.shape[:2]

    def _starts(size):
        s = list(range(0, max(size - patch_size + 1, 1), stride))
        if not s or s[-1] + patch_size < size:
            s.append(max(0, size - patch_size))
        return s

    coords   = [(y0, x0) for y0 in _starts(H) for x0 in _starts(W)]
    all_dets = []

    for scale in scales:
        crop_size = round(patch_size / scale)   # slide pixels to crop

        for start in range(0, len(coords), batch):
            batch_coords = coords[start:start + batch]
            tensors      = []

            for y0, x0 in batch_coords:
                patch = img_rgb[y0:y0 + crop_size, x0:x0 + crop_size]
                if patch.shape[:2] != (crop_size, crop_size):
                    ph = crop_size - patch.shape[0]
                    pw = crop_size - patch.shape[1]
                    patch = np.pad(patch, ((0, ph), (0, pw), (0, 0)))
                if crop_size != patch_size:
                    patch = cv2.resize(patch, (patch_size, patch_size),
                                       interpolation=cv2.INTER_LINEAR)
                tensors.append(_normalise(patch))

            inp = torch.cat(tensors, dim=0).to(device)

            if tta:
                hm,    sz, off, _ = model(inp)
                hm_hf, _,  _,  _ = model(inp.flip(dims=[3]))
                hm_vf, _,  _,  _ = model(inp.flip(dims=[2]))
                hm = (hm + hm_hf.flip(dims=[3]) + hm_vf.flip(dims=[2])) / 3
            else:
                hm, sz, off, _ = model(inp)

            hm = _maxpool_nms(hm)

            for bi, (y0, x0) in enumerate(batch_coords):
                dets = _decode(
                    hm[bi, 0].cpu().numpy(),
                    sz[bi].cpu().numpy(),
                    off[bi].cpu().numpy(),
                    x0, y0, scale,
                )
                all_dets.extend(dets)

    return _global_nms(all_dets)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="WSI-level evaluation of the root 224px checkpoint")
    parser.add_argument("--tta",      action="store_true",
                        help="Per-patch TTA: average heatmaps from original + "
                             "h-flip + v-flip before NMS")
    parser.add_argument("--cascade",  action="store_true",
                        help="Apply ResNet-18 classifier cascade after global NMS")
    parser.add_argument("--patch448", action="store_true",
                        help="Zero-train 448px trick: feed 448×448 patches to the "
                             "224px checkpoint. The backbone emits a 28×28 grid; "
                             "2× ConvTranspose upsamples give a 112×112 heatmap. "
                             "No fine-tuning required — FPN and heads are fully "
                             "convolutional and size-agnostic.")
    parser.add_argument("--adaptive-bn", action="store_true",
                        help="Adaptive BN test: keep neck BN in train() mode during "
                             "inference so running stats are computed from the current "
                             "slide's patches instead of stale training statistics.")
    parser.add_argument("--multiscale", action="store_true",
                        help="Multi-scale TTA: run inference at crop sizes "
                             "round(patch/0.8), patch, round(patch/1.2) and merge. "
                             "Diagnoses magnification mismatch between training and "
                             "test slides — if 0.8× or 1.2× improves mAP the test "
                             "scan was at a different effective magnification.")
    parser.add_argument("--scale", type=float, default=None,
                        help="Single-scale override for isolation testing, e.g. "
                             "--scale 0.8 runs only the 280px crop pass. "
                             "Overrides --multiscale.")
    parser.add_argument("--dense", action="store_true",
                        help="50%% overlap stride (112px instead of 179px). "
                             "Covers patch-border bacteria without multi-scale cost.")
    parser.add_argument("--ckpt",     type=str, default=None,
                        help="Override checkpoint path")
    args = parser.parse_args()

    # ── Resolution config ─────────────────────────────────────────────────────
    if args.patch448:
        patch_size   = 448
        stride       = int(448 * 0.20 * 4)   # 358, same 20% overlap ratio
        image_size   = 448
        heatmap_size = 112
        batch        = 4    # 4× VRAM per image vs 224px
    else:
        patch_size   = PATCH_SIZE   # 224
        stride       = STRIDE       # 179 (20% overlap)
        image_size   = None         # native
        heatmap_size = None
        batch        = BATCH        # 16

    if args.dense:
        stride = patch_size // 2    # 50% overlap: 112px for 224px, 224px for 448px

    ckpt_path = Path(args.ckpt) if args.ckpt else CKPT_PATH
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lora_rank, lora_thick = _detect_ckpt_arch(ckpt_path)
    model = HpyloriDetector(
        lora_rank=lora_rank, lora_thick=lora_thick,
        image_size=image_size, heatmap_size=heatmap_size,
    ).to(device)
    model.load_state_dict(load_file(str(ckpt_path)))
    model.eval()
    if args.adaptive_bn:
        model.neck.train()   # per-batch BN stats from slide patches; heads stay eval
    if args.scale is not None:
        scales = (args.scale,)
    elif args.multiscale:
        scales = (0.8, 1.0, 1.2)
    else:
        scales = (1.0,)
    mode_str = "zero-train 448px" if args.patch448 else "native 224px"
    print(f"Checkpoint : {ckpt_path}  [{mode_str}]")
    print(f"Patch size : {patch_size}×{patch_size}  stride={stride}")
    print(f"Scales     : {scales}  (crop sizes: {[round(patch_size/s) for s in scales]}px)")
    print(f"NWD_C      : {NWD_C}")

    clf = None
    if args.cascade:
        from classifier import load_classifier, CLF_CKPT, classify_crops
        if not CLF_CKPT.exists():
            print(f"[WARN] {CLF_CKPT} not found — cascade disabled.")
        else:
            clf = load_classifier(CLF_CKPT).to(device)
            clf.eval()
            print(f"Cascade    : {CLF_CKPT}")

    img_paths = sorted(
        list(DATASET_TEST_IMG.glob("*.jpg")) +
        list(DATASET_TEST_IMG.glob("*.JPG")) +
        list(DATASET_TEST_IMG.glob("*.png"))
    )
    if not img_paths:
        raise FileNotFoundError(f"No test images found in {DATASET_TEST_IMG}")
    print(f"Test slides: {len(img_paths)}\n")

    all_preds, all_gts = [], []

    for idx, img_path in enumerate(img_paths):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  [WARN] Cannot read {img_path.name} — skipping")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = white_balance(img_rgb)
        H, W    = img_rgb.shape[:2]

        lbl_path = DATASET_TEST_LABELS / (img_path.stem + ".txt")
        gt_boxes = []
        if lbl_path.exists():
            for cx, cy, w, h in parse_yolo(lbl_path, W, H):
                gt_boxes.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])

        def _starts(size):
            s = list(range(0, max(size - patch_size + 1, 1), stride))
            if not s or s[-1] + patch_size < size:
                s.append(max(0, size - patch_size))
            return s

        n_patches  = len(_starts(H)) * len(_starts(W))
        dets       = detect_slide(model, img_rgb, device, tta=args.tta,
                                  patch_size=patch_size, stride=stride,
                                  batch=batch, scales=scales)
        n_raw      = len(dets)

        if clf is not None:
            from classifier import classify_crops
            dets = classify_crops(clf, img_rgb, dets, device, tta=args.tta)

        all_preds.append(dets)
        all_gts.append(gt_boxes)

        cascade_str = f"  →{len(dets)} after clf" if clf is not None else ""
        print(f"  [{idx+1:2d}/{len(img_paths)}] {img_path.name}"
              f"  {W}×{H}  patches={n_patches}"
              f"  GT={len(gt_boxes)}  pred={n_raw}{cascade_str}",
              flush=True)

    label  = " (+448px)"      if args.patch448    else ""
    label += " (+cascade)"   if args.cascade     else ""
    label += " (+adaptBN)"   if args.adaptive_bn else ""
    if args.scale is not None:
        label += f" (+scale={args.scale})"
    elif args.multiscale:
        label += " (+multiscale)"
    if args.dense:
        label += " (+dense)"
    label += " (+tta)"       if args.tta         else ""
    nwd_thresholds = [round(t, 2) for t in np.arange(0.50, 0.75, 0.05)]

    print(f"\n── mAP@NWD (NWD_C={NWD_C}){label} [WSI] ──")
    nwd_aps = []
    for t in nwd_thresholds:
        ap = evaluate_at_threshold(all_preds, all_gts, nwd_score, t)
        nwd_aps.append(ap)
        print(f"  AP@NWD={t:.2f} : {ap:.4f}")
    map_nwd = float(np.mean(nwd_aps))
    print(f"mAP@NWD(0.50:0.70){label} [WSI] = {map_nwd:.4f}")

    ap_iou10 = evaluate_at_threshold(all_preds, all_gts, iou, 0.10)
    print(f"mAP@IoU=0.10      {label} [WSI] = {ap_iou10:.4f}")

    return map_nwd, ap_iou10


if __name__ == "__main__":
    main()
