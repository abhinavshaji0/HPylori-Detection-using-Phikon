"""
loss.py
Loss functions for the H. pylori CenterNet detector.

    L_total = L_det  +  λ_nwd * L_NWD  +  λ_off * L_off  +  λ_sr * L_sr
"""

import torch
import torch.nn.functional as F

from config import (
    FOCAL_ALPHA, FOCAL_BETA, NWD_C,
    LAMBDA_NWD, LAMBDA_OFF, LAMBDA_SR, DOWNSAMPLE,
)

EPS = 1e-6


# ── CenterNet Focal Loss ──────────────────────────────────────────────────────

def focal_loss(pred: torch.Tensor, target: torch.Tensor,
               alpha: int = FOCAL_ALPHA, beta: int = FOCAL_BETA) -> torch.Tensor:
    """
    CenterNet-style focal loss over a full heatmap.

    pred   : (B, 1, H, W) in [0, 1]
    target : (B, 1, H, W) in [0, 1]  — Gaussian heatmap, peaks == 1
    """
    pred   = pred.clamp(EPS, 1 - EPS)
    target = target.clamp(0, 1)

    peak_mask = (target == 1).float()

    pos_loss = -((1 - pred) ** alpha) * torch.log(pred)
    neg_loss = -((1 - target) ** beta) * (pred ** alpha) * torch.log(1 - pred)

    loss = peak_mask * pos_loss + (1 - peak_mask) * neg_loss

    n_objects = peak_mask.sum().clamp(min=1)
    return loss.sum() / n_objects


# ── NWD Loss ──────────────────────────────────────────────────────────────────

def nwd_loss(
    pred_size:   torch.Tensor,   # (B, 2, H, W)  channel 0=w, 1=h
    pred_offset: torch.Tensor,   # (B, 2, H, W)  channel 0=ox, 1=oy
    gt_size:     torch.Tensor,   # (B, 2, H, W)
    gt_offset:   torch.Tensor,   # (B, 2, H, W)
    mask:        torch.Tensor,   # (B, 1, H, W)  1 at object cells
    C: float = NWD_C,
) -> torch.Tensor:
    """Normalized Wasserstein Distance loss."""
    B, _, H, W = pred_size.shape
    device = pred_size.device

    gy_idx = torch.arange(H, dtype=torch.float32, device=device)
    gx_idx = torch.arange(W, dtype=torch.float32, device=device)
    grid_y, grid_x = torch.meshgrid(gy_idx, gx_idx, indexing="ij")

    cx_p = (grid_x.unsqueeze(0).unsqueeze(0) + pred_offset[:, 0:1]) * DOWNSAMPLE
    cy_p = (grid_y.unsqueeze(0).unsqueeze(0) + pred_offset[:, 1:2]) * DOWNSAMPLE
    w_p  = pred_size[:, 0:1]
    h_p  = pred_size[:, 1:2]

    cx_g = (grid_x.unsqueeze(0).unsqueeze(0) + gt_offset[:, 0:1]) * DOWNSAMPLE
    cy_g = (grid_y.unsqueeze(0).unsqueeze(0) + gt_offset[:, 1:2]) * DOWNSAMPLE
    w_g  = gt_size[:, 0:1]
    h_g  = gt_size[:, 1:2]

    w2_sq = (
        (cx_p - cx_g) ** 2 +
        (cy_p - cy_g) ** 2 +
        ((w_p - w_g) ** 2 + (h_p - h_g) ** 2) / 4.0
    )

    nwd  = torch.exp(-torch.sqrt(w2_sq.clamp(min=0) + EPS) / C)
    loss = 1.0 - nwd

    m = mask.float()
    n_objects = m.sum().clamp(min=1)
    return (loss * m).sum() / n_objects


# ── Masked L1 ────────────────────────────────────────────────────────────────

def masked_l1(pred: torch.Tensor, target: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
    """L1 loss averaged over masked positions only."""
    m = mask.expand_as(pred).float()
    n = m.sum().clamp(min=1)
    return (F.l1_loss(pred, target, reduction="none") * m).sum() / n


# ── SR Loss ───────────────────────────────────────────────────────────────────

def sr_loss(pred_sr: torch.Tensor, target_sr: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred_sr, target_sr)


# ── Combined Loss ─────────────────────────────────────────────────────────────

def total_loss(
    heatmap:    torch.Tensor,
    size:       torch.Tensor,
    offset:     torch.Tensor,
    sr_out:     torch.Tensor,
    gt_heatmap: torch.Tensor,
    gt_size:    torch.Tensor,
    gt_offset:  torch.Tensor,
    gt_mask:    torch.Tensor,
    sr_target:  torch.Tensor,
    lambda_nwd: float = LAMBDA_NWD,
    lambda_off: float = LAMBDA_OFF,
    lambda_sr:  float = LAMBDA_SR,
) -> tuple:
    """Returns (total_loss, component_dict). Keys: 'det', 'nwd', 'off', 'sr'."""
    l_det = focal_loss(heatmap, gt_heatmap)
    l_nwd = nwd_loss(size, offset, gt_size, gt_offset, gt_mask)
    l_off = masked_l1(offset, gt_offset, gt_mask)
    l_sr  = sr_loss(sr_out, sr_target)

    total = l_det + lambda_nwd * l_nwd + lambda_off * l_off + lambda_sr * l_sr

    return total, {
        "det": l_det.item(),
        "nwd": l_nwd.item(),
        "off": l_off.item(),
        "sr":  l_sr.item(),
    }
