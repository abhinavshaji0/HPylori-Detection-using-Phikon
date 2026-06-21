from pathlib import Path

BASE = Path(__file__).parent

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_POSITIVE_IMG    = BASE / "data/dataset/positive/images"
DATASET_POSITIVE_LABELS = BASE / "data/dataset/positive/labels"
DATASET_NEGATIVE        = BASE / "data/dataset/negative"
DATASET_TEST_IMG        = BASE / "data/dataset-test/images"
DATASET_TEST_LABELS     = BASE / "data/dataset-test/labels"

PATCHES_DIR             = BASE / "data/patches"
TEST_PATCHES_DIR        = BASE / "data/test_patches"
TEST_PATCHES_FULL_DIR   = BASE / "data/test_patches_full"
CHECKPOINT_DIR          = BASE / "checkpoints"

# ── Patch Extraction ──────────────────────────────────────────────────────────
PATCH_SIZE      = 224
OVERLAP         = 0.20
STRIDE          = int(PATCH_SIZE * (1 - OVERLAP))   # 179
TISSUE_THRESH   = 0.30
WHITE_PIXEL_MIN = 230   # per-channel threshold for "white" pixel

# ── Model ─────────────────────────────────────────────────────────────────────
HEATMAP_SIZE  = 56
DOWNSAMPLE    = 4
FPN_CHANNELS  = 256
PLIP_MODEL_ID = "owkin/phikon-v2"

# ── LoRA ──────────────────────────────────────────────────────────────────────
LORA_RANK  = 16    # thick LoRA: Q, K, V, out-proj, fc1, fc2 × 24 layers ≈ 7.1M params
LORA_ALPHA = 32.0

# ── Heatmap Target ────────────────────────────────────────────────────────────
# Dynamic per-box Gaussian radius (CornerNet formula): any point within radius
# has IoU ≥ MIN_GAUSSIAN_OVERLAP with the GT box. Minimum enforced radius = 1.
MIN_GAUSSIAN_OVERLAP = 0.7

# ── Copy-Paste Augmentation ───────────────────────────────────────────────────
COPY_PASTE_PROB = 0.5   # probability of pasting bacteria onto a negative patch

# ── Training ──────────────────────────────────────────────────────────────────
BATCH         = 16
EPOCHS        = 100
LR_HEAD       = 1e-4
LR_BACKBONE   = 2e-6
WEIGHT_DECAY  = 5e-2
GRAD_CLIP     = 1.0
VAL_SPLIT     = 0.10
SEED          = 42

# ── Loss Weights ──────────────────────────────────────────────────────────────
LAMBDA_NWD = 2.0
LAMBDA_OFF = 1.0
LAMBDA_SR  = 0.0   # SR auxiliary disabled — caused backbone to overfit training patch statistics

# ── Focal Loss ────────────────────────────────────────────────────────────────
FOCAL_ALPHA = 2
FOCAL_BETA  = 4     # reverted from 6; β=6 + σ=0.7 over-penalised near-GT activation

# ── NWD ───────────────────────────────────────────────────────────────────────
# Calibrated to average GT box size (avg_w=22.96, avg_h=22.88 px at 224×224)
NWD_C = 23

# ── Progressive Backbone Unfreezing ──────────────────────────────────────────
# Empty: LoRA adapters on all Q/V projections replace progressive unfreezing.
UNFREEZE_SCHEDULE = {}

# ── Normalisation (ImageNet — used by phikon-v2) ──────────────────────────────
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]

# ── Inference ─────────────────────────────────────────────────────────────────
PEAK_THRESH = 0.2
NMS_IOU     = 0.5
NMS_KERNEL  = 2     # 2×2 MaxPool NMS; 3×3 would suppress bacteria <12px apart
