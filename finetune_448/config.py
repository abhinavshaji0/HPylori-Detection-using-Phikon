from pathlib import Path

BASE = Path(__file__).parent.parent   # plipv3/

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_POSITIVE_IMG    = BASE / "data/dataset/positive/images"
DATASET_POSITIVE_LABELS = BASE / "data/dataset/positive/labels"
DATASET_NEGATIVE        = BASE / "data/dataset/negative"
DATASET_TEST_IMG        = BASE / "data/dataset-test/images"
DATASET_TEST_LABELS     = BASE / "data/dataset-test/labels"

PATCHES_DIR           = BASE / "data/patches_448"
TEST_PATCHES_DIR      = BASE / "data/test_patches_448"
CHECKPOINT_DIR        = BASE / "checkpoints_448"
FCOS_CHECKPOINT_DIR   = BASE / "checkpoints_fcos"
GFL_CHECKPOINT_DIR    = BASE / "checkpoints_gfl"
GFL_CHECKPOINT_224_DIR = BASE / "checkpoints_gfl_224"  # Phase 1 output

# ── Patch Extraction ──────────────────────────────────────────────────────────
PATCH_SIZE      = 448
OVERLAP         = 0.20
STRIDE          = int(PATCH_SIZE * (1 - OVERLAP))   # 358
TISSUE_THRESH   = 0.30
WHITE_PIXEL_MIN = 230

# ── Model ─────────────────────────────────────────────────────────────────────
IMAGE_SIZE    = 448    # passed to HpyloriDetector; triggers pos-emb interpolation
HEATMAP_SIZE  = 112    # 448 / DOWNSAMPLE(4); backbone_grid=28, 2 upsamples → 112
DOWNSAMPLE    = 4
FPN_CHANNELS  = 256
PLIP_MODEL_ID = "owkin/phikon-v2"

# ── LoRA (inherited from 0.4648 checkpoint — thick, rank-16) ─────────────────
LORA_RANK  = 16
LORA_ALPHA = 32.0

# ── Heatmap Target ────────────────────────────────────────────────────────────
MIN_GAUSSIAN_OVERLAP = 0.7
COPY_PASTE_PROB      = 0.5

# ── Fine-Tuning Hyperparameters ───────────────────────────────────────────────
BATCH        = 4     # 4× memory per image at 448px vs 224px
GRAD_ACCUM   = 4     # effective batch = 16, same as original training
EPOCHS       = 40    # rapid alignment phase
LR           = 1e-5  # static across heads + LoRA (no cosine annealing)
WEIGHT_DECAY = 5e-2
GRAD_CLIP    = 1.0
VAL_SPLIT    = 0.10
SEED         = 42
EARLY_STOP_PATIENCE = 7

# ── Loss Weights ──────────────────────────────────────────────────────────────
LAMBDA_NWD = 2.0
LAMBDA_OFF = 1.0
LAMBDA_SR  = 0.0
LAMBDA_DFL = 2.0   # DFL size loss weight (matches LAMBDA_NWD scale)

# ── GFL (Generalised Focal Loss) ──────────────────────────────────────────────
GFL_REG_MAX            = 16    # bins 0..15 grid units = 0..60 px at stride 4
GFL_UNCERTAINTY_THRESH = 2.5   # variance threshold; drop high-uncertainty boxes

# ── Focal Loss ────────────────────────────────────────────────────────────────
FOCAL_ALPHA = 2
FOCAL_BETA  = 4

# ── NWD — calibrated to ~46px avg box at 448px (2× the 224px value of 23) ───
NWD_C = 46

# ── Normalisation ─────────────────────────────────────────────────────────────
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]

# ── Inference ─────────────────────────────────────────────────────────────────
PEAK_THRESH = 0.2
NMS_KERNEL  = 2
NWD_C_EVAL  = NWD_C
