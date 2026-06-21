"""
patch_extractor.py
Extracts 224×224 patches from full-resolution H&E slides.

Output label format (patches/pascal/*.txt):
    class_id  x_min  y_min  x_max  y_max   (absolute patch-local pixels)

Run:
    python patch_extractor.py                        # full extraction (first run)
    python patch_extractor.py --add-hard-negatives   # append hard negatives only
    python patch_extractor.py --extract-test-all     # all tissue patches for visualization
"""

import argparse
import os
import random
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from config import (
    DATASET_POSITIVE_IMG, DATASET_POSITIVE_LABELS,
    DATASET_NEGATIVE, DATASET_TEST_IMG, DATASET_TEST_LABELS,
    PATCHES_DIR, TEST_PATCHES_DIR, TEST_PATCHES_FULL_DIR,
    PATCH_SIZE, STRIDE, TISSUE_THRESH, WHITE_PIXEL_MIN, SEED,
)

HARD_NEG_PER_SLIDE = 10   # bacteria-free tissue patches to add per positive slide


# ── White Balancing ───────────────────────────────────────────────────────────

def white_balance(img: np.ndarray) -> np.ndarray:
    out = img.copy().astype(np.float32)
    for c in range(3):
        ref = np.percentile(out[:, :, c], 95)
        if ref > 1e-3:
            out[:, :, c] = np.clip(out[:, :, c] / ref * 255.0, 0, 255)
    return out.astype(np.uint8)


# ── YOLO Label Parsing ────────────────────────────────────────────────────────

def parse_yolo(label_path: Path, img_w: int, img_h: int,
               min_box_px: float = 2.0) -> list:
    """Returns list of (cx_px, cy_px, w_px, h_px) in absolute pixel coords."""
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx = float(parts[1]) * img_w
            cy = float(parts[2]) * img_h
            w  = float(parts[3]) * img_w
            h  = float(parts[4]) * img_h
            if w < min_box_px or h < min_box_px:
                continue
            boxes.append((cx, cy, w, h))
    return boxes


# ── Tissue Check ──────────────────────────────────────────────────────────────

def is_tissue(patch: np.ndarray, threshold: float = TISSUE_THRESH) -> bool:
    white_mask = np.all(patch >= WHITE_PIXEL_MIN, axis=2)
    non_white_frac = 1.0 - white_mask.mean()
    return non_white_frac >= threshold


# ── Patch Extraction ──────────────────────────────────────────────────────────

def extract_patches(
    img_path: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    label_path: Path = None,
) -> int:
    """
    Extract sliding-window patches from one image.
    Returns number of patches saved.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  [WARN] cannot read {img_path.name}")
        return 0
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = white_balance(img)
    H, W = img.shape[:2]

    boxes = []
    if label_path is not None:
        boxes = parse_yolo(label_path, W, H)

    is_positive = (label_path is not None)
    stem = img_path.stem
    count = 0

    for y0 in range(0, max(H - PATCH_SIZE + 1, 1), STRIDE):
        y0 = min(y0, H - PATCH_SIZE)
        for x0 in range(0, max(W - PATCH_SIZE + 1, 1), STRIDE):
            x0 = min(x0, W - PATCH_SIZE)
            patch = img[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE]

            if is_positive:
                # Keep patch if at least one bacteria center is strictly inside
                inside = [
                    (cx, cy, w, h) for (cx, cy, w, h) in boxes
                    if x0 < cx < x0 + PATCH_SIZE and y0 < cy < y0 + PATCH_SIZE
                ]
                if not inside:
                    continue
                local_annots = []
                for (cx, cy, w, h) in inside:
                    cx_l = cx - x0
                    cy_l = cy - y0
                    xmin = max(0.0, cx_l - w / 2)
                    ymin = max(0.0, cy_l - h / 2)
                    xmax = min(float(PATCH_SIZE), cx_l + w / 2)
                    ymax = min(float(PATCH_SIZE), cy_l + h / 2)
                    local_annots.append((xmin, ymin, xmax, ymax))
            else:
                if not is_tissue(patch):
                    continue
                local_annots = []

            tag = f"y{y0}_x{x0}"
            out_name = f"{stem}_{tag}"
            cv2.imwrite(
                str(out_img_dir / f"{out_name}.png"),
                cv2.cvtColor(patch, cv2.COLOR_RGB2BGR),
            )
            lbl_file = out_lbl_dir / f"{out_name}.txt"
            with open(lbl_file, "w") as lf:
                for (xmin, ymin, xmax, ymax) in local_annots:
                    lf.write(f"0 {xmin:.4f} {ymin:.4f} {xmax:.4f} {ymax:.4f}\n")
            count += 1

    return count


# ── Hard-Negative Extraction ──────────────────────────────────────────────────

def extract_hard_negatives(
    out_img_dir: Path,
    out_lbl_dir: Path,
    n_per_slide: int = HARD_NEG_PER_SLIDE,
    seed: int = SEED,
) -> int:
    """
    For each positive slide, randomly sample up to n_per_slide bacteria-free
    tissue windows and save them as negative patches (empty label files).

    A window qualifies if:
      1. No bacterium centre falls strictly inside it (bacteria-free).
      2. It passes the tissue check (is_tissue).
      3. The output file does not already exist (idempotent).

    Returns the number of new patches written.
    """
    rng = random.Random(seed)
    pos_paths = sorted(DATASET_POSITIVE_IMG.glob("*.jpg")) + \
                sorted(DATASET_POSITIVE_IMG.glob("*.JPG")) + \
                sorted(DATASET_POSITIVE_IMG.glob("*.png"))

    total = 0
    print(f"Extracting hard negatives ({n_per_slide}/slide) from "
          f"{len(pos_paths)} positive slides …")

    for img_path in tqdm(pos_paths, unit="slide"):
        lbl_path = DATASET_POSITIVE_LABELS / (img_path.stem + ".txt")
        img_bgr  = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = white_balance(img_rgb)
        H, W    = img_rgb.shape[:2]

        bacteria = parse_yolo(lbl_path, W, H)
        bact_centers = [(cx, cy) for cx, cy, _, _ in bacteria]

        # Collect all candidate windows then shuffle for random sampling
        candidates = []
        for y0 in range(0, max(H - PATCH_SIZE + 1, 1), STRIDE):
            y0 = min(y0, H - PATCH_SIZE)
            for x0 in range(0, max(W - PATCH_SIZE + 1, 1), STRIDE):
                x0 = min(x0, W - PATCH_SIZE)
                # Skip if any bacterium centre is inside this window
                has_bact = any(
                    x0 < cx < x0 + PATCH_SIZE and y0 < cy < y0 + PATCH_SIZE
                    for cx, cy in bact_centers
                )
                if not has_bact:
                    candidates.append((y0, x0))

        rng.shuffle(candidates)
        saved = 0
        for y0, x0 in candidates:
            if saved >= n_per_slide:
                break
            tag      = f"y{y0}_x{x0}"
            out_name = f"{img_path.stem}_{tag}"
            img_out  = out_img_dir / f"{out_name}.png"
            lbl_out  = out_lbl_dir / f"{out_name}.txt"
            if img_out.exists():
                saved += 1   # already written in a previous run
                continue
            patch = img_rgb[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE]
            if not is_tissue(patch):
                continue
            cv2.imwrite(str(img_out), cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
            lbl_out.write_text("")   # empty label = no bacteria
            saved += 1
            total += 1

    return total


# ── Full Test Extraction (for visualization) ──────────────────────────────────

def extract_test_all(
    out_img_dir: Path,
    out_lbl_dir: Path,
) -> tuple:
    """
    Extract ALL tissue patches from test slides (not just bacteria-containing).
    Used by visualize_wsi.py to stitch detections back onto the full slide.

    For bacteria-containing windows: saves label with local Pascal coords.
    For bacteria-free tissue windows: saves empty label (negative).

    Returns (n_pos, n_neg) patches written.
    """
    test_images = (
        sorted(DATASET_TEST_IMG.glob("*.jpg")) +
        sorted(DATASET_TEST_IMG.glob("*.JPG")) +
        sorted(DATASET_TEST_IMG.glob("*.png"))
    )
    print(f"Extracting ALL tissue patches from {len(test_images)} test slides "
          f"→ {out_img_dir} …")

    total_pos = total_neg = 0

    for img_path in tqdm(test_images, unit="slide"):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  [WARN] cannot read {img_path.name}")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = white_balance(img_rgb)
        H, W    = img_rgb.shape[:2]

        lbl_path = DATASET_TEST_LABELS / (img_path.stem + ".txt")
        boxes    = parse_yolo(lbl_path, W, H) if lbl_path.exists() else []
        stem     = img_path.stem

        for y0 in range(0, max(H - PATCH_SIZE + 1, 1), STRIDE):
            y0 = min(y0, H - PATCH_SIZE)
            for x0 in range(0, max(W - PATCH_SIZE + 1, 1), STRIDE):
                x0 = min(x0, W - PATCH_SIZE)
                patch = img_rgb[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE]

                if not is_tissue(patch):
                    continue

                tag      = f"y{y0}_x{x0}"
                out_name = f"{stem}_{tag}"
                img_out  = out_img_dir / f"{out_name}.png"
                lbl_out  = out_lbl_dir / f"{out_name}.txt"

                if img_out.exists():
                    continue

                inside = [
                    (cx, cy, w, h) for (cx, cy, w, h) in boxes
                    if x0 < cx < x0 + PATCH_SIZE and y0 < cy < y0 + PATCH_SIZE
                ]

                cv2.imwrite(str(img_out), cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))

                local_annots = []
                for (cx, cy, w, h) in inside:
                    cx_l = cx - x0
                    cy_l = cy - y0
                    xmin = max(0.0, cx_l - w / 2)
                    ymin = max(0.0, cy_l - h / 2)
                    xmax = min(float(PATCH_SIZE), cx_l + w / 2)
                    ymax = min(float(PATCH_SIZE), cy_l + h / 2)
                    local_annots.append((xmin, ymin, xmax, ymax))

                with open(lbl_out, "w") as lf:
                    for (xmin, ymin, xmax, ymax) in local_annots:
                        lf.write(f"0 {xmin:.4f} {ymin:.4f} {xmax:.4f} {ymax:.4f}\n")

                if inside:
                    total_pos += 1
                else:
                    total_neg += 1

    return total_pos, total_neg


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--add-hard-negatives", action="store_true",
                        help="Append bacteria-free patches from positive slides to "
                             "data/patches/ without re-extracting existing patches. "
                             f"Adds up to {HARD_NEG_PER_SLIDE} patches per slide.")
    parser.add_argument("--extract-test-all", action="store_true",
                        help="Extract ALL tissue patches (not just bacteria-containing) "
                             "from test slides into data/test_patches_full/. "
                             "Required before running visualize_wsi.py.")
    args = parser.parse_args()

    out_img = PATCHES_DIR / "images"
    out_lbl = PATCHES_DIR / "pascal"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    if args.add_hard_negatives:
        n = extract_hard_negatives(out_img, out_lbl)
        print(f"\nAdded {n} hard-negative patches → {out_img}")
        print("Re-run train.py (or fine-tune from last checkpoint) to use them.")
        return

    if args.extract_test_all:
        full_img = TEST_PATCHES_FULL_DIR / "images"
        full_lbl = TEST_PATCHES_FULL_DIR / "pascal"
        full_img.mkdir(parents=True, exist_ok=True)
        full_lbl.mkdir(parents=True, exist_ok=True)
        n_pos, n_neg = extract_test_all(full_img, full_lbl)
        print(f"\nExtracted {n_pos + n_neg} patches  "
              f"(pos={n_pos}  neg={n_neg}) → {full_img}")
        print("Run: python visualize_wsi.py --all")
        return

    # ── Training patches ──────────────────────────────────────────────────────

    print("Extracting POSITIVE training patches …")
    pos_images = sorted(DATASET_POSITIVE_IMG.glob("*.jpg")) + \
                 sorted(DATASET_POSITIVE_IMG.glob("*.png"))
    n_pos = 0
    for img_path in tqdm(pos_images):
        lbl_path = DATASET_POSITIVE_LABELS / img_path.with_suffix(".txt").name
        n_pos += extract_patches(img_path, out_img, out_lbl, lbl_path)

    print("Extracting NEGATIVE training patches …")
    neg_images = sorted(DATASET_NEGATIVE.glob("*.jpg")) + \
                 sorted(DATASET_NEGATIVE.glob("*.png"))
    n_neg = 0
    for img_path in tqdm(neg_images):
        n_neg += extract_patches(img_path, out_img, out_lbl, label_path=None)

    print(f"\nTraining patches — positive: {n_pos}  negative: {n_neg}  total: {n_pos + n_neg}")
    print("(Balancing is handled at training time via WeightedRandomSampler)")

    # ── Test patches ──────────────────────────────────────────────────────────
    test_img = TEST_PATCHES_DIR / "images"
    test_lbl = TEST_PATCHES_DIR / "pascal"
    test_img.mkdir(parents=True, exist_ok=True)
    test_lbl.mkdir(parents=True, exist_ok=True)

    print("\nExtracting test patches …")
    test_images = sorted(DATASET_TEST_IMG.glob("*.jpg")) + \
                  sorted(DATASET_TEST_IMG.glob("*.png"))
    n_test_pos = n_test_neg = 0
    for img_path in tqdm(test_images):
        lbl_path = DATASET_TEST_LABELS / img_path.with_suffix(".txt").name
        if lbl_path.exists():
            n_test_pos += extract_patches(img_path, test_img, test_lbl, lbl_path)
        else:
            n_test_neg += extract_patches(img_path, test_img, test_lbl, None)

    print(f"\nTest patches — positive: {n_test_pos}  negative: {n_test_neg}  "
          f"total: {n_test_pos + n_test_neg}")
    print("\nDone.")


if __name__ == "__main__":
    main()
