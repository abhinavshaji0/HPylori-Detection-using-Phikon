"""
finetune_448/evaluate.py
Evaluate the 448px HR fine-tuned checkpoint on 448px test patches.

Metrics (NWD_C=46, calibrated for ~46px avg box at 448px input):
  - mAP@NWD (0.50:0.70, step 0.05)
  - mAP@IoU = 0.10

Run:
    python -m finetune_448.evaluate
Run (with TTA):
    python -m finetune_448.evaluate --tta
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import HpyloriDetector
from evaluate import decode_batch, evaluate_at_threshold, iou, compute_ap

from .dataset import HPyloriDataset448
from .config import (
    TEST_PATCHES_DIR, CHECKPOINT_DIR,
    BATCH, PEAK_THRESH, NWD_C_EVAL,
    IMAGE_SIZE, HEATMAP_SIZE, LORA_RANK,
)

CKPT_PATH = CHECKPOINT_DIR / "best.safetensors"


def nwd_score_448(b1, b2):
    cx1 = (b1[0] + b1[2]) / 2;  cy1 = (b1[1] + b1[3]) / 2
    w1  =  b1[2] - b1[0];        h1  =  b1[3] - b1[1]
    cx2 = (b2[0] + b2[2]) / 2;  cy2 = (b2[1] + b2[3]) / 2
    w2  =  b2[2] - b2[0];        h2  =  b2[3] - b2[1]
    w2_sq = (cx1 - cx2)**2 + (cy1 - cy2)**2 + ((w1 - w2)**2 + (h1 - h2)**2) / 4
    return math.exp(-math.sqrt(max(w2_sq, 0) + 1e-6) / NWD_C_EVAL)


def main():
    parser = argparse.ArgumentParser(description="Evaluate 448px HR fine-tuned checkpoint")
    parser.add_argument("--tta", action="store_true",
                        help="Test-time augmentation (h-flip + v-flip average)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Override checkpoint path")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt) if args.ckpt else CKPT_PATH
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HpyloriDetector(
        lora_rank=LORA_RANK, lora_thick=True,
        image_size=IMAGE_SIZE, heatmap_size=HEATMAP_SIZE,
    ).to(device)
    model.load_state_dict(load_file(str(ckpt_path)))
    model.eval()
    print(f"Checkpoint: {ckpt_path}")

    if not (TEST_PATCHES_DIR / "images").exists():
        print("Test patches not found — run: python -m finetune_448.patch_extractor")
        raise SystemExit(1)

    test_ds = HPyloriDataset448(TEST_PATCHES_DIR, split="test")
    loader  = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=2)
    print(f"Test patches: {len(test_ds)}")

    all_preds, all_gts = [], []
    DOWNSAMPLE = IMAGE_SIZE // HEATMAP_SIZE  # 4

    with torch.no_grad():
        for i, batch in enumerate(loader):
            imgs, gt_hm, gt_sz, gt_off, gt_mask, _ = [t.to(device) for t in batch]

            if args.tta:
                hm, sz, off, _ = model(imgs)
                hm_hf, _, _, _ = model(imgs.flip(dims=[3]))
                hm_vf, _, _, _ = model(imgs.flip(dims=[2]))
                hm = (hm + hm_hf.flip(dims=[3]) + hm_vf.flip(dims=[2])) / 3
            else:
                hm, sz, off, _ = model(imgs)

            all_preds.extend(decode_batch(hm, sz, off, peak_thresh=PEAK_THRESH))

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

            if (i + 1) % 50 == 0:
                print(f"  Evaluated {(i+1)*BATCH}/{len(test_ds)} patches", flush=True)

    label = " (+tta)" if args.tta else ""

    nwd_thresholds = [round(t, 2) for t in np.arange(0.50, 0.75, 0.05)]
    print(f"\n── mAP@NWD (NWD_C={NWD_C_EVAL}){label} ──")
    nwd_aps = []
    for t in nwd_thresholds:
        ap = evaluate_at_threshold(all_preds, all_gts, nwd_score_448, t)
        nwd_aps.append(ap)
        print(f"  AP@NWD={t:.2f} : {ap:.4f}")
    map_nwd = float(np.mean(nwd_aps))
    print(f"mAP@NWD(0.50:0.70){label} = {map_nwd:.4f}")

    ap_iou10 = evaluate_at_threshold(all_preds, all_gts, iou, 0.10)
    print(f"mAP@IoU=0.10      {label} = {ap_iou10:.4f}")

    return map_nwd, ap_iou10


if __name__ == "__main__":
    main()
