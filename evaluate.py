"""
evaluate.py
Evaluates the trained detector on test patches.

Metrics:
  - mAP@NWD  (thresholds 0.50 → 0.70, step 0.05)
  - mAP@IoU  = 0.10

Run:
    python evaluate.py
Run (with ResNet-18 cascade classifier):
    python evaluate.py --cascade
"""

import argparse
import math
import numpy as np
import torch
from torch.utils.data import DataLoader
from safetensors.torch import load_file
from tqdm import tqdm

from dataset import HPyloriDataset
from model import HpyloriDetector
from config import (
    TEST_PATCHES_DIR, CHECKPOINT_DIR,
    PEAK_THRESH, DOWNSAMPLE, BATCH, NORM_MEAN, NORM_STD, NMS_KERNEL, NWD_C,
)

CKPT_PATH = CHECKPOINT_DIR / "best.safetensors"


# ── Checkpoint Architecture Detection ────────────────────────────────────────

def _detect_ckpt_arch(path):
    """Inspect a safetensors checkpoint to determine LoRA rank and thick/thin.

    Old checkpoints (Q/V only, rank-8): key.lora_A absent, query.lora_A shape [8, 1024]
    New checkpoints (Q/K/V/O/fc1/fc2, rank-16): key.lora_A present, shape [16, 1024]
    """
    state = load_file(str(path))
    query_key = "backbone.encoder.layer.0.attention.attention.query.lora_A"
    thick_key  = "backbone.encoder.layer.0.attention.attention.key.lora_A"
    if query_key not in state:
        return None, True   # unrecognised — use config defaults
    rank  = int(state[query_key].shape[0])
    thick = thick_key in state
    return rank, thick


# ── CenterNet Decoding ────────────────────────────────────────────────────────

def _maxpool_nms(heatmap: torch.Tensor, kernel: int = NMS_KERNEL) -> torch.Tensor:
    """Suppress non-peak pixels via max-pooling NMS.

    Even kernels (e.g. 2×2) use asymmetric pre-padding to preserve spatial size.
    """
    import torch.nn.functional as F
    if kernel % 2 == 0:
        p = kernel // 2
        padded = F.pad(heatmap, (p, p - 1, p, p - 1))
        hmax = F.max_pool2d(padded, kernel_size=kernel, stride=1, padding=0)
    else:
        hmax = F.max_pool2d(heatmap, kernel_size=kernel, stride=1, padding=kernel // 2)
    return heatmap * (heatmap == hmax).float()


def decode_batch(heatmap, size, offset, peak_thresh=PEAK_THRESH):
    """
    Decode CenterNet dense-map outputs for one batch.

    Returns list of length B; each element is a list of dicts:
        {"score": float, "box": [x1, y1, x2, y2]}
    """
    B = heatmap.shape[0]
    heatmap = _maxpool_nms(heatmap)
    results = []

    for b in range(B):
        hm  = heatmap[b, 0].cpu().numpy()    # (56, 56)
        sz  = size[b].cpu().numpy()           # (2, 56, 56)
        off = offset[b].cpu().numpy()         # (2, 56, 56)

        ys, xs = np.where(hm > peak_thresh)
        dets = []
        for gx, gy in zip(xs, ys):
            score = float(hm[gy, gx])
            ox    = float(off[0, gy, gx])
            oy    = float(off[1, gy, gx])
            w     = float(sz[0, gy, gx])
            h     = float(sz[1, gy, gx])

            cx = (gx + ox) * DOWNSAMPLE
            cy = (gy + oy) * DOWNSAMPLE
            box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            dets.append({"score": score, "box": box})

        dets.sort(key=lambda d: -d["score"])
        results.append(dets)
    return results


# ── Similarity Functions ──────────────────────────────────────────────────────

def iou(b1, b2):
    x1 = max(b1[0], b2[0]);  y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]);  y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)


def nwd_score(b1, b2, C=NWD_C):
    cx1 = (b1[0] + b1[2]) / 2;  cy1 = (b1[1] + b1[3]) / 2
    w1  =  b1[2] - b1[0];        h1  =  b1[3] - b1[1]
    cx2 = (b2[0] + b2[2]) / 2;  cy2 = (b2[1] + b2[3]) / 2
    w2  =  b2[2] - b2[0];        h2  =  b2[3] - b2[1]
    w2_sq = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 + ((w1 - w2) ** 2 + (h1 - h2) ** 2) / 4
    return math.exp(-math.sqrt(max(w2_sq, 0) + 1e-6) / C)


# ── AP Computation ────────────────────────────────────────────────────────────

def compute_ap(all_scores, all_tp, n_gt):
    if n_gt == 0:
        return 0.0
    order      = np.argsort(-np.array(all_scores))
    tp         = np.array(all_tp)[order].astype(float)
    fp         = 1 - tp
    tp_cum     = np.cumsum(tp)
    fp_cum     = np.cumsum(fp)
    recalls    = tp_cum / n_gt
    precisions = tp_cum / (tp_cum + fp_cum + 1e-6)

    recalls    = np.concatenate([[0], recalls,    [1]])
    precisions = np.concatenate([[1], precisions, [0]])
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    return np.trapezoid(precisions, recalls)


def evaluate_at_threshold(all_preds, all_gts, match_fn, thresh):
    """
    all_preds : list of per-image lists of {"score", "box"}
    all_gts   : list of per-image lists of [x1,y1,x2,y2]
    """
    scores, tps = [], []
    n_gt = sum(len(g) for g in all_gts)

    for preds, gts in zip(all_preds, all_gts):
        matched = [False] * len(gts)
        for det in preds:
            best_sim, best_j = -1, -1
            for j, gt_box in enumerate(gts):
                sim = match_fn(det["box"], gt_box)
                if sim > best_sim:
                    best_sim, best_j = sim, j
            tp = 0
            if best_sim >= thresh and best_j >= 0 and not matched[best_j]:
                tp = 1
                matched[best_j] = True
            scores.append(det["score"])
            tps.append(tp)

    return compute_ap(scores, tps, n_gt)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_uint8(img_tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalised CHW float tensor back to uint8 HWC RGB."""
    arr = img_tensor.cpu().permute(1, 2, 0).numpy()
    arr = arr * np.array(NORM_STD) + np.array(NORM_MEAN)
    return (arr * 255).clip(0, 255).astype(np.uint8)


# ── Main Evaluation ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate H. pylori detector")
    parser.add_argument("--cascade", action="store_true",
                        help="Apply ResNet-18 classifier as a hard-gate filter")
    parser.add_argument("--rerank", action="store_true",
                        help="Re-rank all detections by combined detector+classifier score "
                             "(no boxes dropped; use --alpha to control blend)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Re-rank blend: score = alpha*det + (1-alpha)*clf  [default 0.5]")
    parser.add_argument("--tta", action="store_true",
                        help="Test-time augmentation: average heatmaps from original, "
                             "h-flip, and v-flip passes before NMS")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lora_rank, lora_thick = _detect_ckpt_arch(CKPT_PATH)
    model = HpyloriDetector(lora_rank=lora_rank, lora_thick=lora_thick).to(device)
    model.load_state_dict(load_file(str(CKPT_PATH)))
    model.eval()
    print(f"Detector: {CKPT_PATH}")

    clf = None
    if args.cascade or args.rerank:
        from classifier import load_classifier, CLF_CKPT, classify_crops
        if not CLF_CKPT.exists():
            print(f"[WARN] {CLF_CKPT} not found — cascade/rerank disabled.")
        else:
            clf = load_classifier(CLF_CKPT).to(device)
            clf.eval()
            mode = "rerank" if args.rerank else "cascade"
            print(f"Classifier ({mode}):  {CLF_CKPT}")
            if args.rerank:
                print(f"  alpha={args.alpha:.2f}  "
                      f"(score = {args.alpha:.2f}*det + {1-args.alpha:.2f}*clf)")

    test_ds = HPyloriDataset(TEST_PATCHES_DIR, split="test")
    loader  = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=2)

    all_preds, all_gts = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            imgs, gt_hm, gt_sz, gt_off, gt_mask, _ = [t.to(device) for t in batch]
            if args.tta:
                hm, sz, off, _ = model(imgs)
                hm_hf, _, _, _ = model(imgs.flip(dims=[3]))
                hm_vf, _, _, _ = model(imgs.flip(dims=[2]))
                hm = (hm + hm_hf.flip(dims=[3]) + hm_vf.flip(dims=[2])) / 3
            else:
                hm, sz, off, _ = model(imgs)
            batch_preds = decode_batch(hm, sz, off)

            if clf is not None:
                processed = []
                for b, preds in enumerate(batch_preds):
                    img_np = _to_uint8(imgs[b])
                    preds  = classify_crops(
                        clf, img_np, preds, device,
                        tta=args.tta,
                        rerank=args.rerank,
                        rerank_alpha=args.alpha,
                    )
                    processed.append(preds)
                batch_preds = processed

            all_preds.extend(batch_preds)

            B = imgs.shape[0]
            for b in range(B):
                mask_np = gt_mask[b, 0].cpu().numpy()
                sz_np   = gt_sz[b].cpu().numpy()
                off_np  = gt_off[b].cpu().numpy()
                ys, xs  = np.where(mask_np == 1)
                gts = []
                for gx, gy in zip(xs, ys):
                    ox = float(off_np[0, gy, gx])
                    oy = float(off_np[1, gy, gx])
                    w  = float(sz_np[0, gy, gx])
                    h  = float(sz_np[1, gy, gx])
                    cx = (gx + ox) * DOWNSAMPLE
                    cy = (gy + oy) * DOWNSAMPLE
                    gts.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                all_gts.append(gts)

    label = ""
    if args.rerank:
        label += f" (+rerank α={args.alpha:.2f})"
    elif args.cascade:
        label += " (+cascade)"
    if args.tta:
        label += " (+tta)"

    print(f"\n── mAP@NWD{label} ──")
    nwd_thresholds = [round(t, 2) for t in np.arange(0.50, 0.75, 0.05)]
    nwd_aps = []
    for t in nwd_thresholds:
        ap = evaluate_at_threshold(all_preds, all_gts, nwd_score, t)
        nwd_aps.append(ap)
        print(f"  AP@NWD={t:.2f} : {ap:.4f}")
    map_nwd = float(np.mean(nwd_aps))
    print(f"mAP@NWD(0.50:0.70){label} = {map_nwd:.4f}")

    ap_iou10 = evaluate_at_threshold(all_preds, all_gts, iou, 0.10)
    print(f"mAP@IoU=0.10      {label} = {ap_iou10:.4f}")

    return map_nwd, ap_iou10


if __name__ == "__main__":
    main()
