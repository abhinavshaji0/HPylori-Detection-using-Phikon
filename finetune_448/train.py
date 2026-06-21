"""
finetune_448/train.py
HR fine-tuning phase: 448×448 patches, static LR, bf16, gradient accumulation.

Warm-starts from the 0.4648 mAP root checkpoint (checkpoints/best.safetensors).
Saves to checkpoints_448/best.safetensors.

Run (warm-start from root best):
    python -m finetune_448.train
Run (resume mid-run):
    python -m finetune_448.train --resume
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

# root-level imports (project root is on sys.path when run as -m)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from loss import focal_loss, nwd_loss, masked_l1, sr_loss
from model import HpyloriDetector
from evaluate import decode_batch, evaluate_at_threshold, nwd_score

from .dataset import HPyloriDataset448
from .config import (
    PATCHES_DIR, TEST_PATCHES_DIR, CHECKPOINT_DIR,
    BATCH, GRAD_ACCUM, EPOCHS, LR, WEIGHT_DECAY, GRAD_CLIP,
    LAMBDA_NWD, LAMBDA_OFF, LAMBDA_SR,
    EARLY_STOP_PATIENCE, DOWNSAMPLE,
    IMAGE_SIZE, HEATMAP_SIZE, LORA_RANK,
    NWD_C, NWD_C_EVAL,
)

ROOT_CKPT    = Path(__file__).resolve().parent.parent / "checkpoints" / "best.safetensors"
RESUME_PATH  = CHECKPOINT_DIR / "resume.pt"
LOG_INTERVAL = 200

NWD_THRESHOLDS = [round(t, 2) for t in np.arange(0.50, 0.75, 0.05)]


# ── Loss ──────────────────────────────────────────────────────────────────────

def _finetune_loss(hm, sz, off, sr_out, gt_hm, gt_sz, gt_off, gt_mask, sr_tgt):
    l_det = focal_loss(hm, gt_hm)
    l_nwd = nwd_loss(sz, off, gt_sz, gt_off, gt_mask, C=NWD_C)
    l_off = masked_l1(off, gt_off, gt_mask)
    l_sr  = sr_loss(sr_out, sr_tgt)
    total = l_det + LAMBDA_NWD * l_nwd + LAMBDA_OFF * l_off + LAMBDA_SR * l_sr
    return total, {
        "det": l_det.item(), "nwd": l_nwd.item(),
        "off": l_off.item(), "sr":  l_sr.item(),
    }


def _nwd_score_448(b1, b2):
    return nwd_score(b1, b2, C=NWD_C_EVAL)


# ── Training Epoch ────────────────────────────────────────────────────────────

def _train_epoch(model, loader, optimizer, device, epoch, use_bf16):
    model.train()
    total, comps = 0.0, {"det": 0.0, "nwd": 0.0, "off": 0.0, "sr": 0.0}
    n_batches = 0

    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16 else contextlib.nullcontext()
    )

    n_total = len(loader)
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        imgs, gt_hm, gt_sz, gt_off, gt_mask, sr_tgt = [t.to(device) for t in batch]

        with autocast_ctx:
            hm, sz, off, sr_out = model(imgs)
            loss, c = _finetune_loss(hm, sz, off, sr_out,
                                     gt_hm, gt_sz, gt_off, gt_mask, sr_tgt)

        (loss / GRAD_ACCUM).backward()

        if (step + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g["params"]
                 if p.requires_grad],
                GRAD_CLIP,
            )
            optimizer.step()
            optimizer.zero_grad()

        total += loss.item()
        for k in comps:
            comps[k] += c[k]
        n_batches += 1

        if n_batches % LOG_INTERVAL == 0:
            print(f"  Epoch {epoch:03d} [train] {n_batches}/{n_total}  "
                  f"loss={loss.item():.4f}", flush=True)

    # flush any remaining accumulated gradients
    if n_batches % GRAD_ACCUM != 0:
        torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]
             if p.requires_grad],
            GRAD_CLIP,
        )
        optimizer.step()
        optimizer.zero_grad()

    n = max(n_batches, 1)
    return total / n, {k: v / n for k, v in comps.items()}


# ── Validation Epoch ──────────────────────────────────────────────────────────

def _val_epoch(model, loader, device):
    model.eval()
    total, comps = 0.0, {"det": 0.0, "nwd": 0.0, "off": 0.0, "sr": 0.0}
    n_batches = 0
    all_preds, all_gts = [], []

    with torch.no_grad():
        for batch in loader:
            imgs, gt_hm, gt_sz, gt_off, gt_mask, sr_tgt = [t.to(device) for t in batch]
            hm, sz, off, sr_out = model(imgs)

            loss, c = _finetune_loss(hm, sz, off, sr_out,
                                     gt_hm, gt_sz, gt_off, gt_mask, sr_tgt)
            total += loss.item()
            for k in comps:
                comps[k] += c[k]
            n_batches += 1

            all_preds.extend(decode_batch(hm, sz, off))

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

    n       = max(n_batches, 1)
    val_loss = total / n
    val_comps = {k: v / n for k, v in comps.items()}
    map_nwd = float(np.mean([
        evaluate_at_threshold(all_preds, all_gts, _nwd_score_448, t)
        for t in NWD_THRESHOLDS
    ]))
    return val_loss, val_comps, map_nwd


# ── Checkpoint Helpers ────────────────────────────────────────────────────────

def _build_optimizer(model):
    return torch.optim.AdamW([
        {"params": model.head_params(), "lr": LR},
        {"params": model.lora_params(), "lr": LR},
    ], weight_decay=WEIGHT_DECAY)


def _save_resume(model, optimizer, epoch, best_map, patience_counter, history):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":            epoch,
        "model_state":      model.state_dict(),
        "optimizer_state":  optimizer.state_dict(),
        "best_map":         best_map,
        "patience_counter": patience_counter,
        "history":          history,
    }, str(RESUME_PATH))


def _load_resume(model, device):
    ckpt = torch.load(str(RESUME_PATH), map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer = _build_optimizer(model)
    optimizer.load_state_dict(ckpt["optimizer_state"])
    print(f"Resumed from epoch {ckpt['epoch']}  "
          f"best mAP@NWD={ckpt['best_map']:.4f}  "
          f"patience={ckpt['patience_counter']}/{EARLY_STOP_PATIENCE}")
    return (
        ckpt["epoch"] + 1,
        optimizer,
        ckpt["best_map"],
        ckpt["patience_counter"],
        ckpt["history"],
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoints_448/resume.pt")
    args = parser.parse_args()

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    print(f"Device: {device}  bf16={use_bf16}")

    if not (PATCHES_DIR / "images").exists():
        print("448px patches not found — run: python -m finetune_448.patch_extractor")
        raise SystemExit(1)

    train_ds = HPyloriDataset448(PATCHES_DIR, split="train")
    val_ds   = HPyloriDataset448(PATCHES_DIR, split="val")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    sampler = train_ds.make_sampler()
    train_loader = DataLoader(
        train_ds, batch_size=BATCH, sampler=sampler,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    model = HpyloriDetector(
        lora_rank=LORA_RANK, lora_thick=True,
        image_size=IMAGE_SIZE, heatmap_size=HEATMAP_SIZE,
    ).to(device)

    if args.resume:
        if not RESUME_PATH.exists():
            raise FileNotFoundError(
                f"--resume set but {RESUME_PATH} not found. "
                "Run without --resume to warm-start from root checkpoint."
            )
        start_epoch, optimizer, best_map, patience_counter, history = \
            _load_resume(model, device)
    else:
        if ROOT_CKPT.exists():
            print(f"Warm-starting from {ROOT_CKPT}")
            model.load_state_dict(load_file(str(ROOT_CKPT)))
        else:
            print(f"[WARN] Root checkpoint not found: {ROOT_CKPT} — starting cold.")
        optimizer        = _build_optimizer(model)
        start_epoch      = 1
        best_map         = 0.0
        patience_counter = 0
        history          = {"train_loss": [], "val_loss": [], "map_nwd": [], "components": []}

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_path    = CHECKPOINT_DIR / "best.safetensors"
    last_path    = CHECKPOINT_DIR / "last.safetensors"
    history_path = CHECKPOINT_DIR / "history.json"

    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss, train_comps = _train_epoch(
            model, train_loader, optimizer, device, epoch, use_bf16
        )
        val_loss, val_comps, map_nwd = _val_epoch(model, val_loader, device)

        print(
            f"Epoch {epoch:3d}/{EPOCHS}  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"mAP@NWD={map_nwd:.4f}  "
            f"patience={patience_counter}/{EARLY_STOP_PATIENCE}  "
            f"lr={LR:.2e}  "
            f"[det={train_comps['det']:.3f} "
            f"nwd={train_comps['nwd']:.3f} "
            f"off={train_comps['off']:.3f}]"
        )

        state = {k: v.cpu() for k, v in model.state_dict().items()}
        save_file(state, str(last_path))

        if map_nwd > best_map:
            best_map         = map_nwd
            patience_counter = 0
            save_file(state, str(best_path))
            print(f"  ✓ New best mAP@NWD: {best_map:.4f}")
        else:
            patience_counter += 1

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["map_nwd"].append(round(map_nwd, 5))
        history["components"].append({
            "epoch": epoch,
            "train": {k: round(v, 5) for k, v in train_comps.items()},
            "val":   {k: round(v, 5) for k, v in val_comps.items()},
        })
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        _save_resume(model, optimizer, epoch, best_map, patience_counter, history)

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
            break

    print(f"\nTraining complete. Best val mAP@NWD: {best_map:.4f}")
    print(f"Checkpoints in {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
