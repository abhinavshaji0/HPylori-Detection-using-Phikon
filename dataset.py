"""
dataset.py
PyTorch Dataset for H. pylori CenterNet training.

Each sample returns:
    image      [3, 224, 224]  — PLIP-normalised patch
    heatmap    [1,  56,  56]  — Gaussian center heatmap
    size_map   [2,  56,  56]  — (w, h) at object grid cells
    offset_map [2,  56,  56]  — sub-pixel offsets (ox, oy)
    mask       [1,  56,  56]  — 1 at annotated grid cells, 0 elsewhere
    sr_target  [3,  56,  56]  — bilinear-downsampled image (for SR loss)
"""

import math
import random
import warnings
from pathlib import Path

import cv2
import numpy as np

# albumentations computes remaining_area/box_area inside CoarseDropout before
# min_area filtering runs; suppress the harmless NaN warning that results when
# RandomResizedCrop clips a box to zero area earlier in the pipeline.
warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in divide",
    category=RuntimeWarning,
    module="albumentations",
)
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import (
    HEATMAP_SIZE, DOWNSAMPLE, MIN_GAUSSIAN_OVERLAP, COPY_PASTE_PROB,
    NORM_MEAN, NORM_STD, VAL_SPLIT, SEED, PATCH_SIZE,
)


# ── Dynamic Gaussian Radius (CornerNet/CenterNet formula) ─────────────────────

def gaussian_radius(h: float, w: float,
                    min_overlap: float = MIN_GAUSSIAN_OVERLAP) -> int:
    """
    Return the minimum integer radius r (in heatmap grid cells) such that any
    point within r of the GT centre has IoU ≥ min_overlap with the GT box.
    Three geometric cases from the CornerNet paper; minimum enforced = 1.
    """
    a1, b1 = 1, h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    sq1 = math.sqrt(max(b1 ** 2 - 4 * a1 * c1, 0))
    r1 = (b1 + sq1) / 2

    a2, b2 = 4, 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    sq2 = math.sqrt(max(b2 ** 2 - 4 * a2 * c2, 0))
    r2 = (b2 + sq2) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    sq3 = math.sqrt(max(b3 ** 2 - 4 * a3 * c3, 0))
    r3 = (b3 + sq3) / 2

    return max(1, int(min(r1, r2, r3)))


# ── Gaussian Rendering ────────────────────────────────────────────────────────

def _render_gaussian(heatmap: np.ndarray, gx: int, gy: int, radius: int):
    """Render a 2-D Gaussian of the given radius centred at (gx, gy) in-place.
    sigma = radius / 3 follows the CornerNet convention (6-sigma kernel)."""
    size  = HEATMAP_SIZE
    sigma = max(radius, 1) / 3.0
    x0 = max(0, gx - radius);  x1 = min(size - 1, gx + radius)
    y0 = max(0, gy - radius);  y1 = min(size - 1, gy + radius)

    xs = np.arange(x0, x1 + 1) - gx
    ys = np.arange(y0, y1 + 1) - gy
    xx, yy = np.meshgrid(xs, ys)
    gauss  = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))

    heatmap[y0:y1 + 1, x0:x1 + 1] = np.maximum(
        heatmap[y0:y1 + 1, x0:x1 + 1], gauss
    )


# ── Label Parsing ─────────────────────────────────────────────────────────────

def _parse_pascal(lbl_path: Path) -> list:
    """Returns list of (cx, cy, w, h) in absolute patch-local pixels."""
    boxes = []
    if not lbl_path.exists() or lbl_path.stat().st_size == 0:
        return boxes
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            xmin, ymin, xmax, ymax = map(float, parts[1:5])
            cx = (xmin + xmax) / 2.0
            cy = (ymin + ymax) / 2.0
            w  = xmax - xmin
            h  = ymax - ymin
            if w > 0 and h > 0:
                boxes.append((cx, cy, w, h))
    return boxes


# ── Target Generation ─────────────────────────────────────────────────────────

def _make_targets(boxes: list):
    """
    Build CenterNet supervision tensors for one patch.

    Returns numpy arrays (pre-tensor-conversion):
        heatmap    [56, 56]
        size_map   [2, 56, 56]   channel 0 = w, channel 1 = h
        offset_map [2, 56, 56]   channel 0 = ox, channel 1 = oy
        mask       [1, 56, 56]
    """
    size = HEATMAP_SIZE
    heatmap    = np.zeros((size, size),    dtype=np.float32)
    size_map   = np.zeros((2, size, size), dtype=np.float32)
    offset_map = np.zeros((2, size, size), dtype=np.float32)
    mask       = np.zeros((1, size, size), dtype=np.float32)

    for (cx, cy, w, h) in boxes:
        gx = int(math.floor(cx / DOWNSAMPLE))
        gy = int(math.floor(cy / DOWNSAMPLE))
        gx = max(0, min(size - 1, gx))
        gy = max(0, min(size - 1, gy))

        ox = cx / DOWNSAMPLE - gx
        oy = cy / DOWNSAMPLE - gy

        # Dynamic radius: contours to exact box dimensions (CornerNet formula)
        r = gaussian_radius(h / DOWNSAMPLE, w / DOWNSAMPLE)
        _render_gaussian(heatmap, gx, gy, r)

        size_map[0, gy, gx] = w
        size_map[1, gy, gx] = h
        offset_map[0, gy, gx] = ox
        offset_map[1, gy, gx] = oy
        mask[0, gy, gx] = 1.0

    return heatmap[np.newaxis], size_map, offset_map, mask


# ── Copy-Paste Helper ────────────────────────────────────────────────────────

def _extract_crop(img: np.ndarray, cx: float, cy: float,
                  w: float, h: float, margin: int = 5):
    """Cut a bacteria crop from img with a small pixel margin.
    Returns (crop_rgb, bacteria_cx_in_crop, bacteria_cy_in_crop)."""
    H, W = img.shape[:2]
    x1 = max(0, int(cx - w / 2) - margin)
    y1 = max(0, int(cy - h / 2) - margin)
    x2 = min(W, int(cx + w / 2) + margin)
    y2 = min(H, int(cy + h / 2) + margin)
    return img[y1:y2, x1:x2], float(cx - x1), float(cy - y1)


# ── Augmentation Pipelines ────────────────────────────────────────────────────

def _build_train_augment() -> A.Compose:
    """
    Bbox-aware augmentation for training.
    Spatial transforms (flip, rotate) are passed bboxes so they stay in sync
    with the image — fixes the prior bug where boxes were not transformed.
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomResizedCrop(
                size=(PATCH_SIZE, PATCH_SIZE),
                scale=(0.8, 1.0), ratio=(0.9, 1.1), p=0.3,
            ),
            A.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05, p=0.8
            ),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.35),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 3),
                hole_height_range=(16, 32),
                hole_width_range=(16, 32),
                fill=0, p=0.3,
            ),
            A.Normalize(mean=NORM_MEAN, std=NORM_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["class_labels"],
            min_area=1.0,        # drop degenerate zero-area boxes before CoarseDropout
            min_visibility=0.1,
        ),
    )


def _build_val_augment() -> A.Compose:
    return A.Compose([
        A.Normalize(mean=NORM_MEAN, std=NORM_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class HPyloriDataset(Dataset):
    def __init__(self, patches_dir: Path, split: str = "train"):
        """
        split: "train" | "val" | "test"
        "test" uses every patch in patches_dir with no augmentation.
        """
        assert split in ("train", "val", "test")
        img_dir = patches_dir / "images"
        lbl_dir = patches_dir / "pascal"

        all_stems = sorted(p.stem for p in img_dir.glob("*.png"))

        if split == "test":
            stems = all_stems
        else:
            # Slide-level split: all patches from a given slide go to one split only.
            # Patch stems follow the pattern {slide_name}_y{row}_x{col}; extract
            # the slide ID by stripping the _y…_x… suffix.
            def _slide_id(stem: str) -> str:
                return stem.rsplit("_y", 1)[0]

            slide_ids = sorted({_slide_id(s) for s in all_stems})
            rng = random.Random(SEED)
            rng.shuffle(slide_ids)
            n_val     = max(1, int(len(slide_ids) * VAL_SPLIT))
            val_set   = set(slide_ids[-n_val:])
            if split == "val":
                stems = [s for s in all_stems if _slide_id(s) in val_set]
            else:
                stems = [s for s in all_stems if _slide_id(s) not in val_set]

        self.samples = []
        for stem in stems:
            img_path = img_dir / f"{stem}.png"
            lbl_path = lbl_dir / f"{stem}.txt"
            boxes = _parse_pascal(lbl_path)
            self.samples.append((img_path, boxes))

        self.is_train = (split == "train")
        self.train_aug = _build_train_augment() if self.is_train else None
        self.val_aug   = _build_val_augment()

        # Copy-paste: keep a reference list of positive patches for crop sourcing
        self.pos_samples = [(p, b) for p, b in self.samples if b] \
                           if self.is_train else []

    def __len__(self):
        return len(self.samples)

    def _copy_paste(self, img: np.ndarray, boxes: list) -> tuple:
        """Paste 1-3 random H. pylori crops from positive patches onto img.
        Only called on negative patches (boxes == []) with probability COPY_PASTE_PROB."""
        if not self.pos_samples or random.random() >= COPY_PASTE_PROB:
            return img, boxes

        new_boxes = []
        for _ in range(random.randint(1, 3)):
            src_path, src_boxes = random.choice(self.pos_samples)
            if not src_boxes:
                continue
            src_img = cv2.imread(str(src_path))
            if src_img is None:
                continue
            src_img = cv2.cvtColor(src_img, cv2.COLOR_BGR2RGB)

            cx, cy, w, h = random.choice(src_boxes)
            crop, off_x, off_y = _extract_crop(src_img, cx, cy, w, h)
            ch, cw = crop.shape[:2]
            if ch < 3 or cw < 3:
                continue

            px = random.randint(0, max(0, PATCH_SIZE - cw))
            py = random.randint(0, max(0, PATCH_SIZE - ch))
            img[py:py + ch, px:px + cw] = crop
            new_boxes.append((float(px + off_x), float(py + off_y), float(w), float(h)))

        return img, new_boxes

    def __getitem__(self, idx):
        img_path, boxes = self.samples[idx]

        img = cv2.imread(str(img_path))
        if img is None:
            img = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.is_train:
            # Copy-paste augmentation: paste bacteria crops onto negative patches
            if not boxes:
                img, boxes = self._copy_paste(img, boxes)

            # Convert (cx, cy, w, h) → pascal_voc (x_min, y_min, x_max, y_max)
            pascal_boxes, class_labels = [], []
            for (cx, cy, w, h) in boxes:
                x_min = max(0.0, cx - w / 2)
                y_min = max(0.0, cy - h / 2)
                x_max = min(float(PATCH_SIZE), cx + w / 2)
                y_max = min(float(PATCH_SIZE), cy + h / 2)
                if x_max > x_min and y_max > y_min:
                    pascal_boxes.append([x_min, y_min, x_max, y_max])
                    class_labels.append(0)

            aug_out = self.train_aug(
                image=img, bboxes=pascal_boxes, class_labels=class_labels
            )
            image_t = aug_out["image"].float()

            # Convert back from pascal_voc to (cx, cy, w, h)
            transformed_boxes = []
            for (x_min, y_min, x_max, y_max) in aug_out["bboxes"]:
                cx = (x_min + x_max) / 2.0
                cy = (y_min + y_max) / 2.0
                w  = x_max - x_min
                h  = y_max - y_min
                transformed_boxes.append((cx, cy, w, h))
            boxes = transformed_boxes

        else:
            aug_out = self.val_aug(image=img)
            image_t = aug_out["image"].float()

        # SR target: bilinear downsample of the already-normalised image
        sr_target = torch.nn.functional.interpolate(
            image_t.unsqueeze(0),
            size=(HEATMAP_SIZE, HEATMAP_SIZE),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)  # [3, 56, 56]

        heatmap, size_map, offset_map, mask = _make_targets(boxes)

        return (
            image_t,
            torch.from_numpy(heatmap),
            torch.from_numpy(size_map),
            torch.from_numpy(offset_map),
            torch.from_numpy(mask),
            sr_target,
        )

    def make_sampler(self) -> WeightedRandomSampler:
        """Balanced sampler: positive and negative patches get equal weight."""
        n_pos = sum(1 for _, b in self.samples if b)
        n_neg = len(self.samples) - n_pos
        w_pos = 1.0 / max(n_pos, 1)
        w_neg = 1.0 / max(n_neg, 1)
        weights = [w_pos if b else w_neg for _, b in self.samples]
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


# ── Quick Sanity Check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    from config import PATCHES_DIR

    for split in ("train", "val"):
        ds = HPyloriDataset(PATCHES_DIR, split=split)
        print(f"{split:5s}: {len(ds)} samples")

    img, hm, sm, om, mk, sr = ds[0]
    print(f"image:      {tuple(img.shape)}")
    print(f"heatmap:    {tuple(hm.shape)}  max={hm.max():.3f}")
    print(f"size_map:   {tuple(sm.shape)}")
    print(f"offset_map: {tuple(om.shape)}")
    print(f"mask:       {tuple(mk.shape)}  n_objects={int(mk.sum())}")
    print(f"sr_target:  {tuple(sr.shape)}")
