"""
finetune_448/patch_extractor.py
Extracts 448×448 patches for the HR fine-tuning phase.

Reuses root patch_extractor helpers (white_balance, parse_yolo, is_tissue).
Outputs:
  data/patches_448/images/ + pascal/  — train/val patches
  data/test_patches_448/images/ + pascal/ — test patches

Run:
  python -m finetune_448.patch_extractor
"""

if __name__ == '__main__' and __package__ is None:
    import sys, runpy
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    runpy.run_module('finetune_448.patch_extractor', run_name='__main__', alter_sys=True)
    raise SystemExit(0)

import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from patch_extractor import white_balance, parse_yolo, is_tissue
from .config import (
    DATASET_POSITIVE_IMG, DATASET_POSITIVE_LABELS,
    DATASET_NEGATIVE, DATASET_TEST_IMG, DATASET_TEST_LABELS,
    PATCHES_DIR, TEST_PATCHES_DIR,
    PATCH_SIZE, STRIDE, TISSUE_THRESH,
)

SEED = 42


def extract_patches(img_path: Path, label_path: Path | None,
                    out_img_dir: Path, out_lbl_dir: Path):
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return 0, 0
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = white_balance(img_rgb)
    H, W    = img_rgb.shape[:2]

    boxes = parse_yolo(label_path, W, H) if label_path else []

    n_pos = n_neg = 0
    for y0 in range(0, max(H - PATCH_SIZE + 1, 1), STRIDE):
        y0 = min(y0, H - PATCH_SIZE)
        for x0 in range(0, max(W - PATCH_SIZE + 1, 1), STRIDE):
            x0 = min(x0, W - PATCH_SIZE)
            patch = img_rgb[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE]

            patch_boxes = [
                (cx, cy, w, h) for (cx, cy, w, h) in boxes
                if x0 < cx < x0 + PATCH_SIZE and y0 < cy < y0 + PATCH_SIZE
            ]

            if not patch_boxes and not is_tissue(patch, TISSUE_THRESH):
                continue

            stem = f"{img_path.stem}_y{y0}_x{x0}"
            cv2.imwrite(str(out_img_dir / f"{stem}.png"),
                        cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))

            with open(out_lbl_dir / f"{stem}.txt", "w") as f:
                for (cx, cy, w, h) in patch_boxes:
                    cx_l = cx - x0;  cy_l = cy - y0
                    x1 = max(0.0, cx_l - w / 2);  y1 = max(0.0, cy_l - h / 2)
                    x2 = min(float(PATCH_SIZE), cx_l + w / 2)
                    y2 = min(float(PATCH_SIZE), cy_l + h / 2)
                    if x2 > x1 and y2 > y1:
                        f.write(f"0 {x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f}\n")

            if patch_boxes:
                n_pos += 1
            else:
                n_neg += 1

    return n_pos, n_neg


def main():
    rng = random.Random(SEED)

    for split, img_dir, lbl_dir, out_dir in [
        ("train", DATASET_POSITIVE_IMG, DATASET_POSITIVE_LABELS, PATCHES_DIR),
        ("test",  DATASET_TEST_IMG,     DATASET_TEST_LABELS,     TEST_PATCHES_DIR),
    ]:
        out_img = out_dir / "images";  out_img.mkdir(parents=True, exist_ok=True)
        out_lbl = out_dir / "pascal";  out_lbl.mkdir(parents=True, exist_ok=True)

        pos_total = neg_total = 0

        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            p, n = extract_patches(img_path, lbl_path, out_img, out_lbl)
            pos_total += p;  neg_total += n

        if split == "train":
            neg_imgs = [p for p in out_img.glob("*.png")
                        if not open(out_lbl / f"{p.stem}.txt").read().strip()]
            neg_dir_src = DATASET_NEGATIVE
            if neg_dir_src.exists():
                for img_path in sorted(neg_dir_src.glob("*.jpg")):
                    p, n = extract_patches(img_path, None, out_img, out_lbl)
                    neg_total += n

            all_pos = [p for p in out_img.glob("*.png")
                       if open(out_lbl / f"{p.stem}.txt").read().strip()]
            all_neg = [p for p in out_img.glob("*.png")
                       if not open(out_lbl / f"{p.stem}.txt").read().strip()]

            if len(all_neg) > len(all_pos):
                remove = rng.sample(all_neg, len(all_neg) - len(all_pos))
                for p in remove:
                    p.unlink()
                    (out_lbl / f"{p.stem}.txt").unlink(missing_ok=True)
                neg_total = len(all_pos)

        print(f"[{split}] pos={pos_total}  neg={neg_total}  "
              f"total={pos_total+neg_total}  → {out_dir}/")


if __name__ == "__main__":
    main()
