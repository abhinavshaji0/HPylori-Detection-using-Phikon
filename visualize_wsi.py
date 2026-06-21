"""
visualize_wsi.py

Patch-and-stitch detection visualization and evaluation for test slides.

Prerequisites (224px):
    python patch_extractor.py --extract-test-all

Prerequisites (448px):
    data/test_patches_448/ already exists from finetune_448 extraction.

Produces annotated slide images:
  Green  = GT boxes
  Blue   = True positives (correct detections)
  Red    = False positives (spurious detections)
  Yellow = False negatives (missed GT boxes)

Usage:
    python visualize_wsi.py --all                              # 224px model
    python visualize_wsi.py --all --tta                       # 224px + TTA
    python visualize_wsi.py --all --patch448                  # 448px model
    python visualize_wsi.py --all --patch448 --tta            # 448px + TTA
    python visualize_wsi.py --slide STEM                      # single slide
    python visualize_wsi.py --all --ckpt PATH                 # custom checkpoint
"""

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from evaluate import _detect_ckpt_arch, evaluate_at_threshold, iou
from model import HpyloriDetector
from patch_extractor import parse_yolo

BASE = Path(__file__).parent

NWD_THRESHOLDS   = [round(t, 2) for t in np.arange(0.50, 0.75, 0.05)]
MATCH_IOU_THRESH = 0.10

# BGR colors
_GREEN  = (  0, 200,   0)
_BLUE   = (255,  80,   0)
_RED    = (  0,   0, 220)
_YELLOW = (  0, 220, 220)

from config import (
    DATASET_TEST_IMG, DATASET_TEST_LABELS,
    NORM_MEAN, NORM_STD, NMS_IOU, NMS_KERNEL,
)


# ── Per-run Configuration ─────────────────────────────────────────────────────

@dataclass
class RunCfg:
    patch_size:   int   = 224
    downsample:   int   = 4
    batch:        int   = 16
    nwd_c:        float = 23.0
    peak_thresh:  float = 0.2
    image_size:   int   = None   # None = native 224px
    heatmap_size: int   = None
    ckpt_path:    Path  = None
    patches_dir:  Path  = None
    viz_dir:      Path  = None
    label:        str   = "224px"


def _make_cfg(args) -> RunCfg:
    if args.patch448:
        ckpt = Path(args.ckpt) if args.ckpt else BASE / "checkpoints_448/best.safetensors"
        return RunCfg(
            patch_size   = 448,
            downsample   = 4,
            batch        = 4,
            nwd_c        = 46.0,
            peak_thresh  = 0.2,
            image_size   = 448,
            heatmap_size = 112,
            ckpt_path    = ckpt,
            patches_dir  = BASE / "data/test_patches_448",
            viz_dir      = BASE / "visualizations_448",
            label        = "448px",
        )
    else:
        ckpt = Path(args.ckpt) if args.ckpt else BASE / "checkpoints/best.safetensors"
        return RunCfg(
            patch_size   = 224,
            downsample   = 4,
            batch        = 16,
            nwd_c        = 23.0,
            peak_thresh  = 0.2,
            image_size   = None,
            heatmap_size = None,
            ckpt_path    = ckpt,
            patches_dir  = BASE / "data/test_patches_full",
            viz_dir      = BASE / "visualizations",
            label        = "224px",
        )


# ── NWD Score ─────────────────────────────────────────────────────────────────

def _nwd_score(b1, b2, nwd_c: float):
    cx1 = (b1[0] + b1[2]) / 2;  cy1 = (b1[1] + b1[3]) / 2
    w1  =  b1[2] - b1[0];        h1  =  b1[3] - b1[1]
    cx2 = (b2[0] + b2[2]) / 2;  cy2 = (b2[1] + b2[3]) / 2
    w2  =  b2[2] - b2[0];        h2  =  b2[3] - b2[1]
    w2_sq = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
             + ((w1 - w2) ** 2 + (h1 - h2) ** 2) / 4)
    return math.exp(-math.sqrt(max(w2_sq, 0) + 1e-6) / nwd_c)


# ── Image Preprocessing ───────────────────────────────────────────────────────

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
        padded = F.pad(hm, (p, p - 1, p, p - 1))
        hmax   = F.max_pool2d(padded, kernel_size=k, stride=1, padding=0)
    else:
        hmax   = F.max_pool2d(hm, kernel_size=k, stride=1, padding=k // 2)
    return hm * (hm == hmax).float()


# ── Per-patch Decode → Global Coords ─────────────────────────────────────────

def _decode(hm_2d: np.ndarray, sz_np: np.ndarray, off_np: np.ndarray,
            x0: int, y0: int, cfg: RunCfg) -> list:
    ys, xs = np.where(hm_2d > cfg.peak_thresh)
    dets   = []
    for gx, gy in zip(xs, ys):
        ox = float(off_np[0, gy, gx])
        oy = float(off_np[1, gy, gx])
        w  = float(sz_np[0, gy, gx])
        h  = float(sz_np[1, gy, gx])
        cx = (gx + ox) * cfg.downsample + x0
        cy = (gy + oy) * cfg.downsample + y0
        dets.append({
            "score": float(hm_2d[gy, gx]),
            "box":   [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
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


# ── Filename Coord Parsing ────────────────────────────────────────────────────

_COORD_RE = re.compile(r"_y(\d+)_x(\d+)$")


def _parse_coords(stem: str):
    m = _COORD_RE.search(stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _slide_from_stem(stem: str) -> str:
    return _COORD_RE.sub("", stem)


# ── Model Loading ─────────────────────────────────────────────────────────────

def load_model(cfg: RunCfg, device: torch.device) -> HpyloriDetector:
    lora_rank, lora_thick = _detect_ckpt_arch(cfg.ckpt_path)
    model = HpyloriDetector(
        lora_rank    = lora_rank,
        lora_thick   = lora_thick,
        image_size   = cfg.image_size,
        heatmap_size = cfg.heatmap_size,
    ).to(device)
    model.load_state_dict(load_file(str(cfg.ckpt_path)))
    model.eval()
    return model


# ── Batch Detector Over Pre-extracted Patches ─────────────────────────────────

@torch.no_grad()
def detect_patches(model: HpyloriDetector,
                   patch_paths: list,
                   device: torch.device,
                   cfg: RunCfg,
                   tta: bool = False) -> list:
    all_dets = []

    for start in range(0, len(patch_paths), cfg.batch):
        chunk   = patch_paths[start:start + cfg.batch]
        tensors = []
        coords  = []

        for p in chunk:
            pair = _parse_coords(p.stem)
            if pair is None:
                continue
            y0, x0 = pair
            coords.append((y0, x0))

            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                patch = np.zeros((cfg.patch_size, cfg.patch_size, 3), dtype=np.uint8)
            else:
                patch = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            tensors.append(_normalise(patch))

        if not tensors:
            continue

        inp = torch.cat(tensors, dim=0).to(device)

        if tta:
            hm,    sz, off, _ = model(inp)
            hm_hf, _,  _,  _ = model(inp.flip(dims=[3]))
            hm_vf, _,  _,  _ = model(inp.flip(dims=[2]))
            hm = (hm + hm_hf.flip(dims=[3]) + hm_vf.flip(dims=[2])) / 3
        else:
            hm, sz, off, _ = model(inp)

        hm = _maxpool_nms(hm)

        for bi, (y0, x0) in enumerate(coords):
            dets = _decode(
                hm[bi, 0].cpu().numpy(),
                sz[bi].cpu().numpy(),
                off[bi].cpu().numpy(),
                x0, y0, cfg,
            )
            all_dets.extend(dets)

    return _global_nms(all_dets)


# ── TP / FP / FN Matching ────────────────────────────────────────────────────

def match_detections(preds: list, gt_boxes: list):
    preds_sorted = sorted(preds, key=lambda d: -d["score"])
    matched_gt   = [False] * len(gt_boxes)
    tp_preds, fp_preds = [], []

    for pred in preds_sorted:
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gt_boxes):
            if matched_gt[j]:
                continue
            s = iou(pred["box"], gt)
            if s > best_iou:
                best_iou, best_j = s, j
        if best_iou >= MATCH_IOU_THRESH and best_j >= 0:
            matched_gt[best_j] = True
            tp_preds.append(pred)
        else:
            fp_preds.append(pred)

    fn_boxes = [gt for j, gt in enumerate(gt_boxes) if not matched_gt[j]]
    return tp_preds, fp_preds, fn_boxes


# ── Drawing ───────────────────────────────────────────────────────────────────

def _draw_box(img, box, color, thickness=2, label=None):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(img, label, (x1, max(0, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)


def draw_visualization(img_bgr, tp_preds, fp_preds, fn_boxes, gt_boxes):
    out = img_bgr.copy()
    for box in gt_boxes:
        _draw_box(out, box, _GREEN, thickness=1)
    for box in fn_boxes:
        _draw_box(out, box, _YELLOW, thickness=2)
    for pred in fp_preds:
        _draw_box(out, pred["box"], _RED, thickness=2, label=f"{pred['score']:.2f}")
    for pred in tp_preds:
        _draw_box(out, pred["box"], _BLUE, thickness=2, label=f"{pred['score']:.2f}")

    H = out.shape[0]
    for i, (color, text) in enumerate([(_GREEN, "GT"), (_BLUE, "TP"),
                                        (_RED, "FP"), (_YELLOW, "FN")]):
        y = H - 10 - i * 22
        cv2.rectangle(out, (8, y - 14), (24, y), color, -1)
        cv2.putText(out, text, (28, y - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


# ── Per-slide Processing ──────────────────────────────────────────────────────

def process_slide(model: HpyloriDetector, slide_name: str,
                  device: torch.device, cfg: RunCfg, tta: bool = False):
    """Detect, visualize, return (preds, gt_boxes) for mAP accumulation."""
    patch_dir   = cfg.patches_dir / "images"
    patch_paths = sorted(patch_dir.glob(f"{slide_name}_y*_x*.png"))

    if not patch_paths:
        hint = ("python patch_extractor.py --extract-test-all"
                if cfg.patch_size == 224
                else "python -m finetune_448.patch_extractor")
        print(f"  [SKIP] {slide_name}: no patches in {patch_dir}")
        print(f"         Run: {hint}")
        return None, None

    preds = detect_patches(model, patch_paths, device, cfg, tta=tta)

    img_bgr = None
    for suffix in (".jpg", ".JPG", ".png"):
        cand = DATASET_TEST_IMG / f"{slide_name}{suffix}"
        if cand.exists():
            img_bgr = cv2.imread(str(cand))
            break

    if img_bgr is None:
        all_coords = [c for c in (_parse_coords(p.stem) for p in patch_paths) if c]
        max_y = max(y + cfg.patch_size for y, x in all_coords)
        max_x = max(x + cfg.patch_size for y, x in all_coords)
        img_bgr = np.full((max_y, max_x, 3), 240, dtype=np.uint8)

    H, W = img_bgr.shape[:2]

    lbl_path = DATASET_TEST_LABELS / f"{slide_name}.txt"
    gt_boxes = []
    if lbl_path.exists():
        for cx, cy, w, h in parse_yolo(lbl_path, W, H):
            gt_boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    tp_preds, fp_preds, fn_boxes = match_detections(preds, gt_boxes)

    out = draw_visualization(img_bgr, tp_preds, fp_preds, fn_boxes, gt_boxes)

    cfg.viz_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.viz_dir / f"{slide_name}_pred.jpg"
    cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, 90])

    n_gt  = len(gt_boxes)
    n_tp  = len(tp_preds)
    n_fp  = len(fp_preds)
    n_fn  = len(fn_boxes)
    prec  = n_tp / max(n_tp + n_fp, 1)
    rec   = n_tp / max(n_gt, 1)
    print(f"  {slide_name:<40s}  patches={len(patch_paths):4d}  "
          f"GT={n_gt:3d}  pred={len(preds):3d}  "
          f"TP={n_tp} FP={n_fp} FN={n_fn}  "
          f"P={prec:.2f} R={rec:.2f}  → {out_path.name}")

    return preds, gt_boxes


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Patch-and-stitch visualization + mAP evaluation for test slides")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--slide", type=str,
                     help="Stem name of one test slide (without extension)")
    grp.add_argument("--all", action="store_true",
                     help="Process all test slides with available patches")
    parser.add_argument("--patch448", action="store_true",
                        help="Use 448px model (checkpoints_448/best.safetensors) "
                             "and patches from data/test_patches_448/. "
                             "NWD_C=46, batch=4.")
    parser.add_argument("--tta", action="store_true",
                        help="Per-patch TTA: average h-flip + v-flip heatmaps")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Override checkpoint path")
    args = parser.parse_args()

    cfg = _make_cfg(args)

    if not cfg.ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt_path}")

    patch_img_dir = cfg.patches_dir / "images"
    if not patch_img_dir.exists():
        hint = ("python patch_extractor.py --extract-test-all"
                if cfg.patch_size == 224
                else "python -m finetune_448.patch_extractor")
        raise FileNotFoundError(f"{patch_img_dir} not found.\nRun: {hint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device    : {device}")
    print(f"Model     : {cfg.label}")
    print(f"Checkpoint: {cfg.ckpt_path}")
    print(f"Patches   : {patch_img_dir}")
    print(f"NWD_C     : {cfg.nwd_c}")
    print(f"TTA       : {args.tta}\n")

    model = load_model(cfg, device)

    all_preds, all_gts = [], []

    if args.all:
        slide_names = sorted({_slide_from_stem(p.stem)
                               for p in patch_img_dir.glob("*.png")})
        print(f"Slides    : {len(slide_names)}\n")
        for slide_name in slide_names:
            preds, gt_boxes = process_slide(model, slide_name, device, cfg, tta=args.tta)
            if preds is not None:
                all_preds.append(preds)
                all_gts.append(gt_boxes)
    else:
        preds, gt_boxes = process_slide(model, args.slide, device, cfg, tta=args.tta)
        if preds is not None:
            all_preds.append(preds)
            all_gts.append(gt_boxes)

    print(f"\nVisualizations saved to {cfg.viz_dir}/")

    if len(all_preds) > 1:
        tta_str = " +tta" if args.tta else ""
        tag     = f"{cfg.label}{tta_str} [patch-and-stitch]"
        nwd_fn  = lambda b1, b2: _nwd_score(b1, b2, cfg.nwd_c)

        print(f"\n── mAP@NWD (NWD_C={cfg.nwd_c}) {tag} ──")
        nwd_aps = []
        for t in NWD_THRESHOLDS:
            ap = evaluate_at_threshold(all_preds, all_gts, nwd_fn, t)
            nwd_aps.append(ap)
            print(f"  AP@NWD={t:.2f} : {ap:.4f}")
        map_nwd = float(np.mean(nwd_aps))
        print(f"mAP@NWD(0.50:0.70) {tag} = {map_nwd:.4f}")

        ap_iou10 = evaluate_at_threshold(all_preds, all_gts, iou, 0.10)
        print(f"mAP@IoU=0.10       {tag} = {ap_iou10:.4f}")


if __name__ == "__main__":
    main()
