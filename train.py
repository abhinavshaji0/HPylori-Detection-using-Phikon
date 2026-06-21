"""
train.py
Training loop for the H. pylori CenterNet detector.

Features:
  - Resume from any epoch via --resume flag (saves state to checkpoints/resume.pt)
  - Early stopping: patience = 20 epochs with no mAP@NWD improvement
  - Best model selected by highest val mAP@NWD(0.50:0.70)
  - tqdm progress bar per batch

Run (fresh):
    python train.py
Run (resume):
    python train.py --resume
"""

import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from safetensors.torch import save_file
LOG_INTERVAL = 500  # print progress every N train batches

import patch_extractor
from dataset import HPyloriDataset
from model import HpyloriDetector
from loss import total_loss
from evaluate import decode_batch, nwd_score, evaluate_at_threshold
from config import (
    PATCHES_DIR, CHECKPOINT_DIR,
    BATCH, EPOCHS, LR_HEAD, LR_BACKBONE, WEIGHT_DECAY, GRAD_CLIP,
    LAMBDA_NWD, LAMBDA_OFF, LAMBDA_SR,
    UNFREEZE_SCHEDULE, DOWNSAMPLE,
)

NWD_THRESHOLDS      = [round(t, 2) for t in np.arange(0.50, 0.75, 0.05)]
EARLY_STOP_PATIENCE = 20
RESUME_PATH         = CHECKPOINT_DIR / "resume.pt"
LR_MIN              = 1e-6


# ── Training Epoch ────────────────────────────────────────────────────────────

def _train_epoch(model, loader, optimizer, device, epoch):
    model.train()
    total, comps = 0.0, {"det": 0.0, "nwd": 0.0, "off": 0.0, "sr": 0.0}
    n_batches = 0

    n_total = len(loader)
    for batch in loader:
        imgs, gt_hm, gt_sz, gt_off, gt_mask, sr_tgt = [
            t.to(device) for t in batch
        ]
        hm, sz, off, sr_out = model(imgs)
        loss, c = total_loss(
            hm, sz, off, sr_out,
            gt_hm, gt_sz, gt_off, gt_mask, sr_tgt,
            lambda_nwd=LAMBDA_NWD,
            lambda_off=LAMBDA_OFF,
            lambda_sr=LAMBDA_SR,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]
             if p.requires_grad],
            GRAD_CLIP,
        )
        optimizer.step()

        total += loss.item()
        for k in comps:
            comps[k] += c[k]
        n_batches += 1
        if n_batches % LOG_INTERVAL == 0:
            print(f"  Epoch {epoch:03d} [train] {n_batches}/{n_total}  loss={loss.item():.4f}", flush=True)

    n = max(n_batches, 1)
    return total / n, {k: v / n for k, v in comps.items()}


# ── Validation Epoch ──────────────────────────────────────────────────────────

def _val_epoch(model, loader, device, epoch):
    model.eval()
    total, comps = 0.0, {"det": 0.0, "nwd": 0.0, "off": 0.0, "sr": 0.0}
    n_batches = 0
    all_preds, all_gts = [], []

    with torch.no_grad():
        for batch in loader:
            imgs, gt_hm, gt_sz, gt_off, gt_mask, sr_tgt = [
                t.to(device) for t in batch
            ]
            hm, sz, off, sr_out = model(imgs)

            loss, c = total_loss(
                hm, sz, off, sr_out,
                gt_hm, gt_sz, gt_off, gt_mask, sr_tgt,
                lambda_nwd=LAMBDA_NWD,
                lambda_off=LAMBDA_OFF,
                lambda_sr=LAMBDA_SR,
            )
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

    n        = max(n_batches, 1)
    val_loss  = total / n
    val_comps = {k: v / n for k, v in comps.items()}
    map_nwd   = float(np.mean([
        evaluate_at_threshold(all_preds, all_gts, nwd_score, t)
        for t in NWD_THRESHOLDS
    ]))
    return val_loss, val_comps, map_nwd


# ── Optimizer Builder ─────────────────────────────────────────────────────────

def _build_optimizer(model):
    return torch.optim.AdamW([
        {"params": model.head_params(), "lr": LR_HEAD},
        {"params": model.lora_params(), "lr": LR_BACKBONE},
    ], weight_decay=WEIGHT_DECAY)


# ── Checkpoint Save/Load ──────────────────────────────────────────────────────

def _save_resume(model, optimizer, scheduler, epoch, best_map, patience_counter, history):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":            epoch,
        "model_state":      model.state_dict(),
        "optimizer_state":  optimizer.state_dict(),
        "scheduler_state":  scheduler.state_dict(),
        "best_map":         best_map,
        "patience_counter": patience_counter,
        "history":          history,
    }, str(RESUME_PATH))


def _load_resume(model, device):
    ckpt = torch.load(str(RESUME_PATH), map_location=device)

    model.load_state_dict(ckpt["model_state"])

    optimizer = _build_optimizer(model)
    optimizer.load_state_dict(ckpt["optimizer_state"])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=LR_MIN
    )
    if "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])

    print(f"Resumed from epoch {ckpt['epoch']}  "
          f"best mAP@NWD={ckpt['best_map']:.4f}  "
          f"patience={ckpt['patience_counter']}/{EARLY_STOP_PATIENCE}")

    return (
        ckpt["epoch"] + 1,
        optimizer,
        scheduler,
        ckpt["best_map"],
        ckpt["patience_counter"],
        ckpt["history"],
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from checkpoints/resume.pt")
    parser.add_argument("--finetune", action="store_true",
                        help="Fine-tune best.safetensors on the current dataset "
                             "with a fresh low-LR optimizer. Use after adding "
                             "hard negatives with: "
                             "python patch_extractor.py --add-hard-negatives")
    parser.add_argument("--lr-scale", type=float, default=0.1,
                        help="LR multiplier for --finetune  [default 0.1 = 10× lower]")
    parser.add_argument("--ft-epochs", type=int, default=30,
                        help="Max epochs for --finetune  [default 30]")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not (PATCHES_DIR / "images").exists():
        print("Patches not found — running patch extractor …")
        patch_extractor.main()

    train_ds = HPyloriDataset(PATCHES_DIR, split="train")
    val_ds   = HPyloriDataset(PATCHES_DIR, split="val")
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

    model = HpyloriDetector().to(device)

    if args.finetune:
        from safetensors.torch import load_file
        import shutil
        best_path_existing = CHECKPOINT_DIR / "best.safetensors"
        if not best_path_existing.exists():
            raise FileNotFoundError(f"--finetune requires {best_path_existing}")
        # Back up original checkpoint before fine-tuning overwrites it
        pretrain_backup = CHECKPOINT_DIR / "best_pretrain.safetensors"
        if not pretrain_backup.exists():
            shutil.copy2(str(best_path_existing), str(pretrain_backup))
            print(f"Backed up original best → {pretrain_backup}")
        model.load_state_dict(load_file(str(best_path_existing)))
        print(f"Loaded weights from {best_path_existing}")
        optimizer = torch.optim.AdamW([
            {"params": model.head_params(), "lr": LR_HEAD  * args.lr_scale},
            {"params": model.lora_params(), "lr": LR_BACKBONE * args.lr_scale},
        ], weight_decay=WEIGHT_DECAY)
        n_epochs = args.ft_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=n_epochs, eta_min=LR_MIN)
        start_epoch      = 1
        best_map         = 0.0
        patience_counter = 0
        history          = {
            "train_loss": [], "val_loss": [], "map_nwd": [], "components": []
        }
        print(f"Fine-tuning: LR_HEAD={LR_HEAD*args.lr_scale:.1e}  "
              f"LR_BACKBONE={LR_BACKBONE*args.lr_scale:.1e}  "
              f"epochs={n_epochs}")

    elif args.resume:
        if not RESUME_PATH.exists():
            raise FileNotFoundError(
                f"--resume flag set but {RESUME_PATH} not found. "
                "Run without --resume to start fresh."
            )
        start_epoch, optimizer, scheduler, best_map, patience_counter, history = \
            _load_resume(model, device)
        n_epochs = EPOCHS
    else:
        optimizer        = _build_optimizer(model)
        scheduler        = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=LR_MIN
        )
        start_epoch      = 1
        best_map         = 0.0
        patience_counter = 0
        history          = {
            "train_loss": [], "val_loss": [], "map_nwd": [], "components": []
        }
        n_epochs = EPOCHS

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_path    = CHECKPOINT_DIR / "best.safetensors"
    last_path    = CHECKPOINT_DIR / "last.safetensors"
    history_path = CHECKPOINT_DIR / "history.json"

    for epoch in range(start_epoch, n_epochs + 1):

        if epoch in UNFREEZE_SCHEDULE:
            new_params = model.unfreeze_layers(UNFREEZE_SCHEDULE[epoch])
            if new_params:
                optimizer.add_param_group({"params": new_params, "lr": LR_BACKBONE})
                print(f"  [Epoch {epoch}] Unfrozen: {UNFREEZE_SCHEDULE[epoch]}")

        train_loss, train_comps = _train_epoch(model, train_loader, optimizer, device, epoch)
        val_loss, val_comps, map_nwd = _val_epoch(model, val_loader, device, epoch)
        scheduler.step()

        lr_now = optimizer.param_groups[0]['lr']
        print(
            f"Epoch {epoch:3d}/{EPOCHS}  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"mAP@NWD={map_nwd:.4f}  "
            f"patience={patience_counter}/{EARLY_STOP_PATIENCE}  "
            f"{'[finetune] ' if args.finetune else ''}"
            f"lr={lr_now:.2e}  "
            f"[det={train_comps['det']:.3f} "
            f"nwd={train_comps['nwd']:.3f} "
            f"off={train_comps['off']:.3f} "
            f"sr={train_comps['sr']:.3f}]"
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

        _save_resume(model, optimizer, scheduler, epoch, best_map, patience_counter, history)

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
            break

    print(f"\nTraining complete. Best val mAP@NWD: {best_map:.4f}")
    print(f"Checkpoints in {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
