"""
================================================================================
LARGE TEXT ENCODER - TRAINING PIPELINE
================================================================================

PURPOSE:
--------
Trains a price prediction model using E5-Large-v2 text encoder with image residual
fusion. This is a "late fusion" architecture that combines:
1. Text features from catalog content (via E5-Large transformer)
2. Visual features from EfficientNet-B4 image embeddings
3. Unit embeddings and value scaling
4. Gated fusion mechanism to balance text vs image contributions

EXPECTED INPUT:
--------------
CSV file: train_florence.csv

Required columns:
- catalog_content: Cleaned product text with format "ItemName: <name>\nValue: <value>\nUnit: <unit>"
  Example: "ItemName: Olive Oil\nValue: 500\nUnit: millilitre"
  
- image_content: JSON string containing 1792-dimensional EfficientNet-B4 embeddings
  Example: "[0.123, -0.456, 0.789, ...]"
  Generated from: step1_generate_image_embeddings.py
  
- value: Numeric product value (e.g., 500 for "500ml")
  Type: float64
  
- unit_id: Integer ID for the unit type (e.g., 0=unknown, 1=gram, 2=kilogram, etc.)
  Type: int64
  Mapping defined in: src/constants/unit2id.json
  
- price: Target price to predict (in currency units)
  Type: float64

INPUT DATA PREPROCESSING:
------------------------
Before this script, the following steps were completed:
1. step1_generate_image_embeddings.py - Downloaded images → EfficientNet-B4 vectors
2. step2_generate_florence_captions.py - Images → Florence-2 detailed captions
3. step3_clean_and_extract_features.py - Raw catalog → structured format with value/unit
4. step4_data_integrity_check.py - Validated data quality (removed 1 row with bad image URL)
5. step5_merge_florence_with_catalog.py - Combined Florence captions with catalog content

Total rows: 74,999 (after removing 1 invalid row from original 75,000)

EXPECTED OUTPUT:
---------------
1. Model checkpoint: artifacts/price_model_e5large_text_main_img_residual_no_log_v1_FULL.pt
   Contains:
   - state_dict: Model weights (all layers)
   - n_units: Number of unit types in training data
   - d_img: Image embedding dimension (1792)
   - sc_val_mean: StandardScaler mean for value normalization
   - sc_val_scale: StandardScaler scale for value normalization
   - max_len: Maximum token length (448)
   - txt_backbone: Transformer model name ("intfloat/e5-large-v2")
   - txt_dim: Text projection dimension (512)
   - img_dim: Image projection dimension (160)
   - unit_dim: Unit embedding dimension (12)

2. Training curve plot: artifacts/curve_smape_full_e5large_text_main_img_residual_no_log_v1.png
   Shows SMAPE (%) vs epoch

MODEL ARCHITECTURE:
------------------
TextMainImageResidual_NoLog_Model (Late Fusion)
├── TextTower (main branch)
│   ├── E5-Large-v2 Encoder (1024-dim) → 512-dim text embeddings
│   ├── Unit Embedding (12-dim) → learned unit representations
│   ├── Value scaling: v* = softplus(scale) * value_std + bias
│   └── MLP Head: [value_std, v*, unit_emb, text_emb] → price_text
│
├── ImageResidualTower (residual branch)
│   ├── Image projection: 1792-dim → 160-dim
│   └── MLP Head: [image_emb, unit_emb, value_std] → delta_price
│
└── GatedLateFusion
    ├── Gate network: sigmoid([text, image, unit, value]) → g ∈ [0,1]
    └── Final: price = price_text + g * delta_price

TRAINING CONFIG:
---------------
- Model: intfloat/e5-large-v2 (DeBERTa-v3 based, 1024-dim)
- Text projection: 1024 → 512 dim
- Image projection: 1792 → 160 dim
- Unit embedding: 12 dim per unit type
- Epochs: 85 (12 per run, resumable)
- Batch size: 32
- Learning rates (LLRD):
  * Base LR (transformer layers): 2e-5 with layer-wise decay (0.9)
  * Head LR (text projections): 2e-4
  * Image LR (image tower + gate): 1e-4
- Optimizer: AdamW (β1=0.9, β2=0.98, weight_decay=0.01)
- Scheduler: Cosine with warmup (500 steps)
- Loss: SMAPE (Symmetric Mean Absolute Percentage Error)
- Precision: Mixed FP16 (encoders) + Float64 (heads/loss for 16-digit accuracy)
- Max sequence length: 448 tokens
- E5 prefix: "passage: " prepended to all text

LOSS FUNCTION:
-------------
SMAPE = mean(|pred - actual| / (|pred| + |actual|) / 2)
- Output: fraction 0.0 to 2.0
- Displayed: percentage 0% to 200%
- Lower is better (0% = perfect predictions)

LAYER-WISE LEARNING RATE DECAY (LLRD):
--------------------------------------
Transformer layers: LR = base_lr * (decay_rate ^ (num_layers - 1 - layer_idx))
- Bottom layers (embeddings): slower learning (more stable)
- Top layers (near output): faster learning (task-specific)

RESUMABLE TRAINING:
------------------
- Automatically loads weights from checkpoint if it exists
- Continue training by re-running this script
- Each run adds 12 more epochs

USAGE:
------
1. Ensure train_florence.csv exists in the current directory
2. Run: python training.py
3. Monitor training progress (SMAPE printed each epoch)
4. Model automatically saves after each epoch

NEXT STEP:
---------
Run inference.py to generate predictions on test_cleaned.csv

NOTES:
------
- E5 models require "passage: " prefix for optimal performance
- No logarithmic transforms applied (direct price prediction)
- Float64 precision crucial for accurate price predictions
- Unit embeddings help model understand measurement context
- Gated fusion allows model to learn when to trust image vs text
================================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from torch.amp import autocast, GradScaler
import matplotlib.pyplot as plt


# ============================================================================
# CONFIGURATION
# ============================================================================

SEED = 42
CSV = "train_florence.csv"  # Input: requires catalog_content, image_content, value, unit_id, price
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model architecture dimensions
TXT_BACKBONE = "intfloat/e5-large-v2"  # E5-Large-v2: 1024-dim DeBERTa-v3 encoder
TXT_DIM = 512   # Text projection target dimension (1024 → 512)
IMG_DIM = 160   # Image projection dimension (1792 → 160, stays compact)
UNIT_DIM = 12   # Unit embedding dimension

MAX_LEN = 448   # Maximum token sequence length (E5 works well at 256-512)

# Training hyperparameters
EPOCHS = 12      # Number of additional epochs per run (resumable)
BATCH_TR = 32    # Training batch size
NUM_WORKERS = 6  # DataLoader workers for parallel data loading

# Layer-wise Learning Rate Decay (LLRD)
LR_BASE = 2e-5       # Base learning rate for lower transformer layers
LR_HEAD = 2e-4       # Learning rate for text head/projections/unit embeddings
LR_IMG = 1e-4        # Learning rate for image residual tower & gate
DECAY = 0.9          # Layer-wise decay factor (each layer multiplies by this)
WEIGHT_DECAY = 0.01  # AdamW weight decay (L2 regularization)
WARMUP = 500         # Warmup steps for learning rate scheduler
GRAD_CLIP_NORM = 1.0 # Gradient clipping norm (prevents exploding gradients)

# Precision & reproducibility
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_float32_matmul_precision("high")  # Enable TF32 on Ampere+ GPUs
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

# Output paths
NEW_CKPT = "artifacts/price_model_e5large_text_main_img_residual_no_log_v1_FULL.pt"
CURVE_PNG = "artifacts/curve_smape_full_e5large_text_main_img_residual_no_log_v1.png"
os.makedirs("artifacts", exist_ok=True)


# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

print(f"[INFO] Loading data from {CSV}...")
df = pd.read_csv(CSV).dropna(
    subset=["catalog_content", "image_content", "value", "unit_id", "price"]
).reset_index(drop=True)
print(f"[INFO] Loaded {len(df)} valid samples")

# Target: PRICE (float64 for 16-digit precision in heads/loss)
y_price = pd.to_numeric(df["price"], errors="coerce").fillna(0.0).astype(np.float64).values
print(f"[INFO] Price range: {y_price.min():.2f} to {y_price.max():.2f}")

# Numeric feature: VALUE (no log transform). Standardize on full training set.
val_raw = pd.to_numeric(df["value"], errors="coerce").fillna(0.0).astype(np.float64).values
X_val = val_raw.reshape(-1, 1)
sc_val = StandardScaler()
X_val = sc_val.fit_transform(X_val).astype(np.float64)  # (N, 1) standardized value
print(f"[INFO] Value standardized: mean={sc_val.mean_[0]:.4f}, scale={sc_val.scale_[0]:.4f}")

# Unit IDs (int64): categorical unit type identifiers
uid = pd.to_numeric(df["unit_id"], errors="coerce").fillna(0).astype("int64").values
n_units = int(uid.max()) + 1
print(f"[INFO] Number of unique units: {n_units}")

# EfficientNet-B4 precomputed image embeddings (JSON) → fixed length vectors
print("[INFO] Processing image embeddings...")


def _to_vec(s):
    """Convert JSON string to numpy array"""
    try:
        return np.asarray(json.loads(s), dtype=np.float32)
    except:
        return None


vecs = df["image_content"].apply(_to_vec)
D_raw = int(vecs.dropna().apply(len).mode().iloc[0])  # Typically 1792 for EfficientNet-B4
print(f"[INFO] Image embedding dimension: {D_raw}")


def _fix(v, D=D_raw):
    """Pad or truncate vectors to fixed dimension D"""
    if v is None:
        return np.zeros(D, dtype=np.float32)
    out = np.zeros(D, dtype=np.float32)
    out[:min(D, len(v))] = v[:min(D, len(v))]
    return out


X_img = np.vstack(vecs.apply(_fix).values).astype(np.float32)

# E5 text encoding tip: prefix all passages with "passage: " for optimal retrieval performance
texts = ("passage: " + df["catalog_content"].astype(str)).tolist()
print(f"[INFO] Prepared {len(texts)} text samples with E5 prefix")


# ============================================================================
# DATASET & DATALOADER
# ============================================================================

tok = AutoTokenizer.from_pretrained(TXT_BACKBONE, use_fast=True)


class TrainDS(Dataset):
    """Training dataset with text, value, image, unit_id, and price"""
    
    def __init__(self, texts, xv64, xi32, uid, y64):
        self.texts = texts   # List of text strings
        self.xv64 = xv64     # Standardized values (N, 1) float64
        self.xi32 = xi32     # Image embeddings (N, D_raw) float32
        self.uid = uid       # Unit IDs (N,) int64
        self.y64 = y64       # Prices (N,) float64

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        # Tokenize text
        enc = tok(
            self.texts[i],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),           # (MAX_LEN,)
            "attention_mask": enc["attention_mask"].squeeze(0), # (MAX_LEN,)
            "xv": torch.tensor(self.xv64[i], dtype=torch.float64),    # (1,) float64
            "xi": torch.tensor(self.xi32[i], dtype=torch.float32),    # (D_raw,) float32
            "uid": torch.tensor(int(self.uid[i]), dtype=torch.long),  # scalar
            "y": torch.tensor(float(self.y64[i]), dtype=torch.float64),  # scalar float64
        }


dl_tr = DataLoader(
    TrainDS(texts, X_val, X_img, uid, y_price),
    batch_size=BATCH_TR,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=(NUM_WORKERS > 0)
)
print(f"[INFO] DataLoader ready: {len(dl_tr)} batches per epoch")


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def mean_pool(last_hidden_state, attention_mask):
    """Mean pooling over sequence dimension, respecting attention mask"""
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # (B, L, 1)
    summed = (last_hidden_state * mask).sum(dim=1)  # (B, hidden_dim)
    counts = mask.sum(dim=1).clamp_min(1e-6)        # (B, 1)
    return summed / counts


class TextTower(nn.Module):
    """
    Text-based price prediction tower (main branch).
    
    Flow:
    1. E5-Large encoder → 1024-dim contextual embeddings
    2. Mean pooling → single 1024-dim vector per sample
    3. Projection → 512-dim text representation
    4. Unit embedding → learnable unit-specific features
    5. Value scaling: v* = softplus(scale) * value_std + bias (unit-dependent transform)
    6. Concatenate [value_std, v*, unit_emb, text_emb] → MLP → price_text
    """
    
    def __init__(self, n_units, txt_backbone=TXT_BACKBONE, emb_dim_unit=UNIT_DIM, txt_dim=TXT_DIM):
        super().__init__()
        # E5-Large-v2 transformer (frozen during FP16, fine-tuned here)
        self.txt = AutoModel.from_pretrained(txt_backbone)
        d_txt = self.txt.config.hidden_size  # 1024 for e5-large-v2
        
        # Text projection: 1024 → 512 with dropout for regularization
        self.txt_proj = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(d_txt, 1024),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(1024, txt_dim),
            nn.GELU()
        )
        
        # Unit-specific parameters
        self.unit_emb = nn.Embedding(n_units, emb_dim_unit)  # Learnable unit representations
        self.to_scale = nn.Linear(emb_dim_unit, 1)  # Unit-dependent scale for value
        self.to_bias = nn.Linear(emb_dim_unit, 1)   # Unit-dependent bias for value
        
        # Text-based price prediction head (float64 for precision)
        in_dim = 1 + 1 + emb_dim_unit + txt_dim  # [value_std, v*, unit_emb, text_emb]
        self.head_txt = nn.Sequential(
            nn.Linear(in_dim, 1024), nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(1024, 512), nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(512, 256), nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(256, 1)
        ).to(torch.float64)

    def forward(self, input_ids, attention_mask, value_std64, uid):
        # Get unit embedding (12-dim) for this batch
        ue32 = self.unit_emb(uid)  # (B, 12) float32
        
        # Unit-dependent value transformation: v* = softplus(scale) * value + bias
        v_star32 = torch.nn.functional.softplus(self.to_scale(ue32)) * value_std64.to(torch.float32) + self.to_bias(ue32)
        v_star64 = v_star32.to(torch.float64)  # (B, 1) float64
        
        # E5 transformer encoding
        h = self.txt(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (B, L, 1024)
        t32 = mean_pool(h, attention_mask)  # (B, 1024)
        t32 = self.txt_proj(t32)            # (B, 512)
        
        # Concatenate all features in float64 for precision
        z64 = torch.cat([value_std64, v_star64, ue32.to(torch.float64), t32.to(torch.float64)], dim=1)
        
        # Text-based price prediction
        price_txt64 = self.head_txt(z64).squeeze(1)  # (B,) float64
        
        return price_txt64, t32, ue32


class ImageResidualTower(nn.Module):
    """
    Image-based residual correction tower.
    
    Flow:
    1. Image projection: 1792-dim → 160-dim (compact representation)
    2. Concatenate [image_emb, unit_emb, value_std]
    3. MLP → delta_price (residual correction to text-based prediction)
    """
    
    def __init__(self, d_img, emb_dim_unit=UNIT_DIM, img_dim=IMG_DIM):
        super().__init__()
        # Image projection with normalization
        self.img_proj = nn.Sequential(
            nn.LayerNorm(d_img),  # Stabilize input distribution
            nn.Linear(d_img, 512),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(512, img_dim),
            nn.GELU()
        )
        
        # Image-based residual head (float64 for precision)
        self.head_img = nn.Sequential(
            nn.Linear(img_dim + emb_dim_unit + 1, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 1)
        ).to(torch.float64)

    def forward(self, xi32, value_std64, ue32):
        img32 = self.img_proj(xi32)  # (B, 160)
        
        # Concatenate image features with unit and value context
        z64 = torch.cat([img32.to(torch.float64), ue32.to(torch.float64), value_std64], dim=1)
        
        # Predict price residual/correction
        delta64 = self.head_img(z64).squeeze(1)  # (B,) float64
        
        return delta64, img32


class GatedLateFusion(nn.Module):
    """
    Gated fusion mechanism to dynamically balance text vs image contributions.
    
    The gate g ∈ [0, 1] controls how much to trust the image residual:
    - g ≈ 0: rely mostly on text prediction
    - g ≈ 1: trust image correction fully
    - Model learns when images are informative vs text is sufficient
    """
    
    def __init__(self, emb_dim_unit=UNIT_DIM, txt_dim=TXT_DIM, img_dim=IMG_DIM):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(txt_dim + img_dim + emb_dim_unit + 1, 128),
            nn.GELU(),
            nn.Linear(128, 1)
        )
        # Initialize gate bias to -1.0: start cautiously (low gate values)
        nn.init.constant_(self.gate[-1].bias, -1.0)

    def forward(self, t32, img32, ue32, value_std64):
        z32 = torch.cat([t32, img32, ue32, value_std64.to(torch.float32)], dim=1)
        g = torch.sigmoid(self.gate(z32))  # (B, 1) ∈ [0, 1]
        return g.to(torch.float64).squeeze(1)  # (B,) float64


class TextMainImageResidual_NoLog_Model(nn.Module):
    """
    Complete late fusion model for price prediction.
    
    Architecture:
    price = price_text + g * delta_price
    
    where:
    - price_text: text-based prediction (main branch)
    - delta_price: image-based residual correction
    - g: learned gate ∈ [0, 1] controlling fusion weight
    """
    
    def __init__(self, n_units, d_img, txt_backbone=TXT_BACKBONE):
        super().__init__()
        self.text_tower = TextTower(n_units, txt_backbone, emb_dim_unit=UNIT_DIM, txt_dim=TXT_DIM)
        self.img_tower = ImageResidualTower(d_img, emb_dim_unit=UNIT_DIM, img_dim=IMG_DIM)
        self.fuser = GatedLateFusion(emb_dim_unit=UNIT_DIM, txt_dim=TXT_DIM, img_dim=IMG_DIM)

    def forward(self, input_ids, attention_mask, value_std64, xi32, uid):
        # Text tower: main price prediction
        price_txt64, t32, ue32 = self.text_tower(input_ids, attention_mask, value_std64, uid)
        
        # Image tower: residual correction
        delta64, img32 = self.img_tower(xi32, value_std64, ue32)
        
        # Gated fusion: dynamically weight the residual
        g64 = self.fuser(t32, img32, ue32, value_std64)
        
        # Final prediction with gated residual
        price64 = price_txt64 + g64 * delta64
        
        # Clamp to non-negative prices
        return torch.clamp(price64, min=0.0)


# ============================================================================
# LOSS FUNCTION
# ============================================================================

def smape_loss_fraction(pred64, target64, eps=1e-12):
    """
    SMAPE (Symmetric Mean Absolute Percentage Error) loss.
    
    Formula: mean(|pred - actual| / ((|pred| + |actual|) / 2))
    
    Range: [0, 2] (fraction)
    Display: multiply by 100 for percentage (0% to 200%)
    
    Lower is better:
    - 0.0 (0%): perfect predictions
    - 0.1 (10%): good predictions
    - 1.0 (100%): average error equals average magnitude
    """
    num = (pred64 - target64).abs()
    den = (pred64.abs() + target64.abs()) * 0.5
    return (num / (den + eps)).mean()


# ============================================================================
# MODEL INITIALIZATION & CHECKPOINT LOADING
# ============================================================================

print(f"[INFO] Initializing model on {DEVICE}...")
model = TextMainImageResidual_NoLog_Model(
    n_units=n_units,
    d_img=D_raw,
    txt_backbone=TXT_BACKBONE
).to(DEVICE)

# Resume from checkpoint if exists (for continued training)
if os.path.exists(NEW_CKPT):
    print(f"[INFO] Resuming weights from → {NEW_CKPT}")
    ckpt_prev = torch.load(NEW_CKPT, map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt_prev["state_dict"], strict=False)
    print(f"[INFO] Loaded checkpoint (missing={len(missing)}, unexpected={len(unexpected)})")
else:
    print("[INFO] Starting fresh training (no checkpoint found)")


# ============================================================================
# OPTIMIZER WITH LAYER-WISE LEARNING RATE DECAY (LLRD)
# ============================================================================

def get_transformer_layers(backbone):
    """Extract transformer layers from various architectures"""
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        return list(backbone.encoder.layer)
    if hasattr(backbone, "transformer") and hasattr(backbone.transformer, "layer"):
        return list(backbone.transformer.layer)
    return []


no_decay = {"bias", "LayerNorm.weight"}
groups = []

# E5 DeBERTa-v3 layers with LLRD
layers = get_transformer_layers(model.text_tower.txt)
L = len(layers)
print(f"[INFO] Applying LLRD to {L} transformer layers")

for i, layer in enumerate(layers):
    # Lower layers get lower learning rates (more stable)
    lr = LR_BASE * (DECAY ** (L - 1 - i))
    for n, p in layer.named_parameters():
        wd = 0.0 if any(nd in n for nd in no_decay) else WEIGHT_DECAY
        groups.append({"params": [p], "lr": lr, "weight_decay": wd})

# Embeddings layer (lowest lr for stability)
if hasattr(model.text_tower.txt, "embeddings"):
    for n, p in model.text_tower.txt.embeddings.named_parameters():
        wd = 0.0 if any(nd in n for nd in no_decay) else WEIGHT_DECAY
        groups.append({"params": [p], "lr": LR_BASE * 0.5, "weight_decay": wd})

# Text fast params (projections, heads, unit embeddings) - higher lr
fast_text = []
fast_text += list(model.text_tower.txt_proj.parameters())
fast_text += list(model.text_tower.head_txt.parameters())
fast_text += list(model.text_tower.unit_emb.parameters())
fast_text += list(model.text_tower.to_scale.parameters())
fast_text += list(model.text_tower.to_bias.parameters())
groups.append({"params": fast_text, "lr": LR_HEAD, "weight_decay": WEIGHT_DECAY})

# Image stack + gate - medium lr
fast_img = []
fast_img += list(model.img_tower.img_proj.parameters())
fast_img += list(model.img_tower.head_img.parameters())
fast_img += list(model.fuser.gate.parameters())
groups.append({"params": fast_img, "lr": LR_IMG, "weight_decay": WEIGHT_DECAY})

optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98))
total_steps = len(dl_tr) * EPOCHS
scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=WARMUP,
    num_training_steps=total_steps
)
scaler = GradScaler()  # For mixed precision training

print(f"[INFO] Optimizer ready: {len(groups)} parameter groups")
print(f"[INFO] Total training steps: {total_steps} ({len(dl_tr)} batches × {EPOCHS} epochs)")


# ============================================================================
# TRAINING LOOP
# ============================================================================

np.set_printoptions(precision=16, suppress=False)
train_curve = []

print(f"\n{'='*80}")
print(f"STARTING TRAINING - {EPOCHS} EPOCHS")
print(f"{'='*80}\n")

for ep in range(1, EPOCHS + 1):
    model.train()
    tot_loss, n_items = 0.0, 0
    
    for batch_idx, b in enumerate(dl_tr):
        optimizer.zero_grad(set_to_none=True)
        
        # Mixed precision forward pass
        with autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            pred64 = model(
                b["input_ids"].to(DEVICE, non_blocking=True),
                b["attention_mask"].to(DEVICE, non_blocking=True),
                b["xv"].to(DEVICE, non_blocking=True),    # (B, 1) float64
                b["xi"].to(DEVICE, non_blocking=True),    # (B, D_raw) float32
                b["uid"].to(DEVICE, non_blocking=True)
            )
            y64 = b["y"].to(DEVICE, non_blocking=True)    # (B,) float64
            loss = smape_loss_fraction(pred64, y64)       # Fraction: 0..2
        
        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        
        # Accumulate loss
        bs = y64.size(0)
        tot_loss += loss.detach().item() * bs
        n_items += bs
    
    # Epoch metrics
    smape_train_frac = (tot_loss / max(1, n_items))
    smape_train_pct = 100.0 * smape_train_frac
    train_curve.append(smape_train_pct)
    
    print(f"Epoch {ep:02d}/{EPOCHS} | SMAPE_train = {smape_train_pct:.16f}%")
    
    # Save checkpoint after each epoch
    torch.save({
        "state_dict": model.state_dict(),
        "n_units": n_units,
        "d_img": D_raw,
        "sc_val_mean": sc_val.mean_.tolist(),
        "sc_val_scale": sc_val.scale_.tolist(),
        "max_len": MAX_LEN,
        "txt_backbone": TXT_BACKBONE,
        "txt_dim": TXT_DIM,
        "img_dim": IMG_DIM,
        "unit_dim": UNIT_DIM,
    }, NEW_CKPT)
    print(f"✓ Saved checkpoint → {NEW_CKPT}\n")

print(f"{'='*80}")
print(f"TRAINING COMPLETE")
print(f"{'='*80}\n")


# ============================================================================
# PLOT TRAINING CURVE
# ============================================================================

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(train_curve) + 1), np.array(train_curve), label="SMAPE train (%)", marker='o')
plt.xlabel("Epoch")
plt.ylabel("SMAPE (%)")
plt.title("Training SMAPE (E5-Large Text-main + Image Residual; NO LOG)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(CURVE_PNG, dpi=160)
print(f"✓ Saved training curve → {CURVE_PNG}")

# Final summary
print(f"\n{'='*80}")
print(f"TRAINING SUMMARY")
print(f"{'='*80}")
print(f"Final SMAPE: {train_curve[-1]:.4f}%")
print(f"Best SMAPE:  {min(train_curve):.4f}% (epoch {np.argmin(train_curve) + 1})")
print(f"Model saved: {NEW_CKPT}")
print(f"Curve saved: {CURVE_PNG}")
print(f"{'='*80}\n")
print("Next step: Run inference.py to generate test predictions")
