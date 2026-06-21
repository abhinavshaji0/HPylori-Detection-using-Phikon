"""
model.py
Single-backbone CenterNet detector on Phikon-v2.

Architecture:
  Backbone : owkin/phikon-v2 (ViT-L/16 via DINOv2, 24 layers, 14×14 grid at 224px)
  LoRA     : rank-16, alpha-32 on Q, K, V, out-proj, fc1, fc2 of every encoder
             layer ("thick" LoRA — ~7.1M trainable params, ≈2.3% of backbone)
  Neck     : LateralFPN — hidden states at [6,12,18,22], projected 1024→256,
             summed, 14→28→56 via 2× ConvTranspose, smooth 3×3 conv
  Heads    : DetHead    → sigmoid heatmap [B, 1, 56, 56]
             SizeHead   → [B, 2, 56, 56]  (w, h)
             OffsetHead → [B, 2, 56, 56]  (δx, δy)
             SRHead     → [B, 3, 56, 56]  (auxiliary; LAMBDA_SR=0.0, inactive)
"""

import math
import torch
import torch.nn as nn
from transformers import AutoModel

from config import (
    PLIP_MODEL_ID, FPN_CHANNELS, HEATMAP_SIZE,
    LORA_RANK, LORA_ALPHA,
)


# ── LoRA ──────────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """Frozen nn.Linear + low-rank adapter. lora_B zero-init → identity at epoch 0."""
    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.linear = linear
        d_in, d_out = linear.in_features, linear.out_features
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.linear(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scale


def _inject_lora(backbone, rank: int, alpha: float, thick: bool = True) -> list:
    """
    Inject LoRA into encoder layers.

    thick=True  (default): Q, K, V, out-proj, fc1, fc2 per layer (~7.1M params at rank-16)
    thick=False (legacy) : Q, V only                              (~786K params at rank-8)

    DINOv2 layer paths:
      Q/K/V    : layer.attention.attention.{query, key, value}  Linear(1024, 1024)
      out-proj : layer.attention.output.dense                   Linear(1024, 1024)
      fc1      : layer.mlp.fc1                                  Linear(1024, 4096)
      fc2      : layer.mlp.fc2                                  Linear(4096, 1024)
    """
    new_params = []
    for layer in backbone.encoder.layer:
        attn = layer.attention.attention
        attn.query = LoRALinear(attn.query, rank, alpha)
        attn.value = LoRALinear(attn.value, rank, alpha)
        new_params += [attn.query.lora_A, attn.query.lora_B,
                       attn.value.lora_A, attn.value.lora_B]

        if thick:
            attn.key = LoRALinear(attn.key, rank, alpha)
            new_params += [attn.key.lora_A, attn.key.lora_B]

            out_proj = layer.attention.output
            out_proj.dense = LoRALinear(out_proj.dense, rank, alpha)
            new_params += [out_proj.dense.lora_A, out_proj.dense.lora_B]

            layer.mlp.fc1 = LoRALinear(layer.mlp.fc1, rank, alpha)
            layer.mlp.fc2 = LoRALinear(layer.mlp.fc2, rank, alpha)
            new_params += [layer.mlp.fc1.lora_A, layer.mlp.fc1.lora_B,
                           layer.mlp.fc2.lora_A, layer.mlp.fc2.lora_B]
    return new_params


# ── Lateral FPN ───────────────────────────────────────────────────────────────

def _conv_bn_relu(in_c, out_c, k=3):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(),
    )


def _deconv_bn_gelu(in_c, out_c):
    return nn.Sequential(
        nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, bias=False),
        nn.BatchNorm2d(out_c),
        nn.GELU(),
    )


class LateralFPN(nn.Module):
    """
    Extracts hidden states at [n//4, n//2, 3n//4, -2] = [6,12,18,22] for 24 layers.
    Projects each 1024→256 with 1×1 Conv+BN, sums, upsamples backbone_grid → heatmap_size.
    """
    def __init__(self, backbone_dim: int, out_channels: int = FPN_CHANNELS,
                 backbone_grid: int = 14, num_layers: int = 24,
                 heatmap_size: int = HEATMAP_SIZE):
        super().__init__()
        n_ups = round(math.log2(heatmap_size / backbone_grid))
        n = num_layers
        self.lat_indices = [n // 4, n // 2, 3 * n // 4, -2]

        self.lats = nn.ModuleList([
            nn.Conv2d(backbone_dim, out_channels, 1, bias=False)
            for _ in self.lat_indices
        ])
        self.lat_norms = nn.ModuleList([
            nn.BatchNorm2d(out_channels) for _ in self.lat_indices
        ])

        ups = [_deconv_bn_gelu(out_channels, out_channels) for _ in range(n_ups)]
        self.ups = nn.Sequential(*ups)

        self.smooth = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, hidden_states: tuple, backbone_grid: int) -> torch.Tensor:
        fused = None
        for idx, lat, norm in zip(self.lat_indices, self.lats, self.lat_norms):
            tokens = hidden_states[idx][:, 1:]           # drop CLS
            B, N, C = tokens.shape
            feat = tokens.permute(0, 2, 1).reshape(B, C, backbone_grid, backbone_grid)
            feat = norm(lat(feat))
            fused = feat if fused is None else fused + feat
        return self.smooth(self.ups(fused))              # [B, 256, 56, 56]


# ── Detection Heads ───────────────────────────────────────────────────────────

class DetHead(nn.Module):
    def __init__(self, in_c: int = FPN_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            _conv_bn_relu(in_c, 256, 3),
            _conv_bn_relu(256, 128, 3),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, 1, 1),
        )
        nn.init.constant_(self.net[-1].bias, -math.log((1 - 0.1) / 0.1))

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class SizeHead(nn.Module):
    def __init__(self, in_c: int = FPN_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            _conv_bn_relu(in_c, 256, 3),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, 2, 1),
        )

    def forward(self, x):
        return self.net(x)


class OffsetHead(nn.Module):
    def __init__(self, in_c: int = FPN_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            _conv_bn_relu(in_c, 256, 3),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, 2, 1),
        )

    def forward(self, x):
        return self.net(x)


class SRHead(nn.Module):
    def __init__(self, in_c: int = FPN_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 3, 1),
        )

    def forward(self, x):
        return self.net(x)


# ── Full Detector ─────────────────────────────────────────────────────────────

class HpyloriDetector(nn.Module):
    def __init__(self, lora_rank: int = None, lora_thick: bool = True,
                 image_size: int = None, heatmap_size: int = None):
        """
        lora_rank    : override LORA_RANK from config (for loading old checkpoints)
        lora_thick   : False → legacy Q/V-only LoRA; True → Q,K,V,O,fc1,fc2
        image_size   : override input resolution (e.g. 448 for HR fine-tuning);
                       position embeddings are interpolated at runtime via
                       interpolate_pos_encoding=True in the backbone forward pass.
        heatmap_size : override output heatmap resolution (e.g. 112 for 448px input)
        """
        super().__init__()

        self.backbone = AutoModel.from_pretrained(PLIP_MODEL_ID)

        for p in self.backbone.parameters():
            p.requires_grad_(False)

        cfg            = self.backbone.config
        backbone_dim   = cfg.hidden_size
        num_layers     = cfg.num_hidden_layers
        vit_patch_size = cfg.patch_size
        native_grid    = cfg.image_size // vit_patch_size

        self._interp_pos = image_size is not None and image_size != cfg.image_size
        self.backbone_grid = (image_size // vit_patch_size) if image_size else native_grid

        _heatmap_size = heatmap_size if heatmap_size is not None else HEATMAP_SIZE

        rank = lora_rank if lora_rank is not None else LORA_RANK
        self._lora_params = _inject_lora(self.backbone, rank, LORA_ALPHA,
                                         thick=lora_thick)

        self.neck       = LateralFPN(backbone_dim, FPN_CHANNELS,
                                     self.backbone_grid, num_layers,
                                     heatmap_size=_heatmap_size)
        self.det_head   = DetHead(FPN_CHANNELS)
        self.size_head  = SizeHead(FPN_CHANNELS)
        self.off_head   = OffsetHead(FPN_CHANNELS)
        self.sr_head    = SRHead(FPN_CHANNELS)

        n_lora = sum(p.numel() for p in self._lora_params)
        n_head = sum(p.numel() for p in self.head_params())
        lora_desc = "Q,K,V,O,fc1,fc2" if lora_thick else "Q,V"
        res_str = f"{image_size}px" if image_size else f"{cfg.image_size}px"
        print(
            f"[HpyloriDetector] phikon-v2 ViT-L/16  {res_str}  grid={self.backbone_grid}×{self.backbone_grid}  heatmap={_heatmap_size}×{_heatmap_size}\n"
            f"  LoRA ({lora_desc} × {num_layers} layers, rank={rank}): {n_lora:,} trainable params\n"
            f"  Neck + heads:                                          {n_head:,} trainable params"
        )

    def forward(self, x: torch.Tensor):
        """Returns (heatmap, size, offset, sr_out)."""
        out      = self.backbone(x, output_hidden_states=True,
                                 interpolate_pos_encoding=self._interp_pos)
        fpn_feat = self.neck(out.hidden_states, self.backbone_grid)
        heatmap  = self.det_head(fpn_feat)
        size     = self.size_head(fpn_feat)
        offset   = self.off_head(fpn_feat)
        sr_out   = self.sr_head(fpn_feat)
        return heatmap, size, offset, sr_out

    def lora_params(self) -> list:
        return self._lora_params

    def head_params(self) -> list:
        return (
            list(self.neck.parameters()) +
            list(self.det_head.parameters()) +
            list(self.size_head.parameters()) +
            list(self.off_head.parameters()) +
            list(self.sr_head.parameters())
        )

    def unfreeze_layers(self, _) -> list:
        return []   # no-op: LoRA replaces progressive unfreezing
