"""
finetune_448/dataset.py
Dataset for 448×448 HR fine-tuning phase.
Identical logic to root dataset.py but uses finetune_448/config constants.
"""

import math
import random
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2

warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in divide",
    category=RuntimeWarning,
    module="albumentations",
)

from .config import (
    HEATMAP_SIZE, DOWNSAMPLE, MIN_GAUSSIAN_OVERLAP, COPY_PASTE_PROB,
    NORM_MEAN, NORM_STD, VAL_SPLIT, SEED, PATCH_SIZE,
)


# ── Dynamic Gaussian Radius ───────────────────────────────────────────────────

def gaussian_radius(h: float, w: float,
                    min_overlap: float = MIN_GAUSSIAN_OVERLAP) -> int:
    a1, b1 = 1, h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(b1 ** 2 - 4 * a1 * c1, 0))) / 2

    a2, b2 = 4, 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(max(b2 ** 2 - 4 * a2 * c2, 0))) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(max(b3 ** 2 - 4 * a3 * c3, 0))) / 2

    return max(1, int(min(r1, r2, r3)))


def _render_gaussian(heatmap: np.ndarray, gx: int, gy: int, radius: int):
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
    boxes = []
    if not lbl_path.exists() or lbl_path.stat().st_size == 0:
        return boxes
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        xmin, ymin, xmax, ymax = map(float, parts[1:5])
        w = xmax - xmin;  h = ymax - ymin
        if w > 0 and h > 0:
            boxes.append(((xmin + xmax) / 2, (ymin + ymax) / 2, w, h))
    return boxes


# ── Target Generation ─────────────────────────────────────────────────────────

def _make_targets(boxes: list):
    size = HEATMAP_SIZE   # 112 for 448px
    heatmap    = np.zeros((size, size),    dtype=np.float32)
    size_map   = np.zeros((2, size, size), dtype=np.float32)
    offset_map = np.zeros((2, size, size), dtype=np.float32)
    mask       = np.zeros((1, size, size), dtype=np.float32)

    for (cx, cy, w, h) in boxes:
        gx = max(0, min(size - 1, int(math.floor(cx / DOWNSAMPLE))))
        gy = max(0, min(size - 1, int(math.floor(cy / DOWNSAMPLE))))
        ox = cx / DOWNSAMPLE - gx
        oy = cy / DOWNSAMPLE - gy

        r = gaussian_radius(h / DOWNSAMPLE, w / DOWNSAMPLE)
        _render_gaussian(heatmap, gx, gy, r)

        size_map[0, gy, gx]   = w
        size_map[1, gy, gx]   = h
        offset_map[0, gy, gx] = ox
        offset_map[1, gy, gx] = oy
        mask[0, gy, gx]       = 1.0

    return heatmap[np.newaxis], size_map, offset_map, mask


# ── Copy-Paste ────────────────────────────────────────────────────────────────

def _extract_crop(img: np.ndarray, cx: float, cy: float,
                  w: float, h: float, margin: int = 5):
    H, W = img.shape[:2]
    x1 = max(0, int(cx - w / 2) - margin)
    y1 = max(0, int(cy - h / 2) - margin)
    x2 = min(W, int(cx + w / 2) + margin)
    y2 = min(H, int(cy + h / 2) + margin)
    return img[y1:y2, x1:x2], float(cx - x1), float(cy - y1)


# ── Augmentation ──────────────────────────────────────────────────────────────

def _build_train_augment() -> A.Compose:
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomResizedCrop(
            size=(PATCH_SIZE, PATCH_SIZE), scale=(0.8, 1.0), ratio=(0.9, 1.1), p=0.3,
        ),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05, p=0.8),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.35),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.CoarseDropout(
            num_holes_range=(1, 3), hole_height_range=(24, 48),
            hole_width_range=(24, 48), fill=0, p=0.3,
        ),
        A.Normalize(mean=NORM_MEAN, std=NORM_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format="pascal_voc", label_fields=["class_labels"],
        min_area=1.0, min_visibility=0.1,
    ))


def _build_val_augment() -> A.Compose:
    return A.Compose([
        A.Normalize(mean=NORM_MEAN, std=NORM_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class HPyloriDataset448(Dataset):
    def __init__(self, patches_dir: Path, split: str = "train"):
        assert split in ("train", "val", "test")
        img_dir = patches_dir / "images"
        lbl_dir = patches_dir / "pascal"

        all_stems = sorted(p.stem for p in img_dir.glob("*.png"))

        if split == "test":
            stems = all_stems
        else:
            def _slide_id(stem: str) -> str:
                return stem.rsplit("_y", 1)[0]

            slide_ids = sorted({_slide_id(s) for s in all_stems})
            rng = random.Random(SEED)
            rng.shuffle(slide_ids)
            n_val   = max(1, int(len(slide_ids) * VAL_SPLIT))
            val_set = set(slide_ids[-n_val:])
            if split == "val":
                stems = [s for s in all_stems if _slide_id(s) in val_set]
            else:
                stems = [s for s in all_stems if _slide_id(s) not in val_set]

        self.samples = []
        for stem in stems:
            boxes = _parse_pascal(lbl_dir / f"{stem}.txt")
            self.samples.append((img_dir / f"{stem}.png", boxes))

        self.is_train  = (split == "train")
        self.train_aug = _build_train_augment() if self.is_train else None
        self.val_aug   = _build_val_augment()
        self.pos_samples = [(p, b) for p, b in self.samples if b] if self.is_train else []

    def __len__(self):
        return len(self.samples)

    def _copy_paste(self, img: np.ndarray, boxes: list) -> tuple:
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
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None \
              else np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)

        if self.is_train:
            if not boxes:
                img, boxes = self._copy_paste(img, boxes)

            pascal, labels = [], []
            for (cx, cy, w, h) in boxes:
                xmin = max(0.0, cx - w / 2);  ymin = max(0.0, cy - h / 2)
                xmax = min(float(PATCH_SIZE), cx + w / 2)
                ymax = min(float(PATCH_SIZE), cy + h / 2)
                if xmax > xmin and ymax > ymin:
                    pascal.append([xmin, ymin, xmax, ymax])
                    labels.append(0)

            out   = self.train_aug(image=img, bboxes=pascal, class_labels=labels)
            img_t = out["image"].float()
            boxes = [
                ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                for (x1, y1, x2, y2) in out["bboxes"]
            ]
        else:
            img_t = self.val_aug(image=img)["image"].float()

        heatmap, size_map, offset_map, mask = _make_targets(boxes)
        sr_target = torch.zeros(3, HEATMAP_SIZE, HEATMAP_SIZE)  # inactive

        return (
            img_t,
            torch.from_numpy(heatmap),
            torch.from_numpy(size_map),
            torch.from_numpy(offset_map),
            torch.from_numpy(mask),
            sr_target,
        )

    def make_sampler(self) -> WeightedRandomSampler:
        n_pos = sum(1 for _, b in self.samples if b)
        n_neg = len(self.samples) - n_pos
        w_pos = 1.0 / max(n_pos, 1)
        w_neg = 1.0 / max(n_neg, 1)
        weights = [w_pos if b else w_neg for _, b in self.samples]
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
