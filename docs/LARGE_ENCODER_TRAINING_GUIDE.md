# Large Text Encoder - Training Guide

## Overview

Train a price prediction model using E5-Large-v2 text encoder with EfficientNet-B4 image features in a late fusion architecture.

## Prerequisites

### Required Input File

**`train_florence.csv`** with columns:

- `catalog_content` - Cleaned product text (ItemName/Value/Unit format)
- `image_content` - JSON array of 1792 floats (EfficientNet-B4 embeddings)
- `value` - Numeric product value (float64)
- `unit_id` - Unit type identifier (int64)
- `price` - Target price to predict (float64)

### Data Preparation

Complete these preprocessing steps first:

1. `step1_generate_image_embeddings.py` - Image URLs → EfficientNet-B4 vectors
2. `step2_generate_florence_captions.py` - Images → Florence captions
3. `step3_clean_and_extract_features.py` - Raw catalog → structured format
4. `step4_data_integrity_check.py` - Validate data quality
5. `step5_merge_florence_with_catalog.py` - Merge captions with catalog

## Training Configuration

```python
# Model dimensions
TXT_BACKBONE = "intfloat/e5-large-v2"  # 1024-dim encoder
TXT_DIM = 512   # Text projection
IMG_DIM = 160   # Image projection
UNIT_DIM = 12   # Unit embedding

# Training parameters
EPOCHS = 12      # Per run (resumable)
BATCH_SIZE = 32
MAX_LEN = 448    # Token sequence length

# Learning rates (LLRD - Layer-wise decay)
LR_BASE = 2e-5   # Transformer layers
LR_HEAD = 2e-4   # Text heads
LR_IMG = 1e-4    # Image tower
```

## Run Training

```bash
cd src/LargeTextEncoder
python training.py
```

### Training Process

1. **Loads data** from `train_florence.csv`
2. **Initializes model** with text, image, and fusion towers
3. **Trains for 12 epochs** with:
   - Mixed precision (FP16 encoders + Float64 heads)
   - Layer-wise learning rate decay
   - Gradient clipping
   - Cosine scheduler with warmup
4. **Saves checkpoint** after each epoch
5. **Generates training curve** plot

### Output Files

- `artifacts/price_model_e5large_text_main_img_residual_no_log_v1_FULL.pt`

  - Model weights
  - Scaler statistics (mean/scale for value normalization)
  - Configuration parameters

- `artifacts/curve_smape_full_e5large_text_main_img_residual_no_log_v1.png`
  - Training SMAPE (%) vs epoch plot

### Training Progress Example

```
[INFO] Loading data from train_florence.csv...
[INFO] Loaded 74999 valid samples
[INFO] Initializing model...

Epoch 01/12 | SMAPE_train = 28.4567%
✓ Saved checkpoint → artifacts/...

Epoch 02/12 | SMAPE_train = 26.1234%
✓ Saved checkpoint → artifacts/...

...

Epoch 12/12 | SMAPE_train = 15.2345%
✓ Saved checkpoint → artifacts/...
```

## Resume Training

Simply run `python training.py` again. The script automatically:

- Detects existing checkpoint
- Loads trained weights
- Continues for 12 more epochs

## Model Architecture

```
price = price_text + gate * delta_price

Where:
- price_text: Text-based prediction (main branch)
  - E5-Large encoder → text embeddings
  - Unit embedding + value scaling
  - MLP head → price

- delta_price: Image-based residual correction
  - EfficientNet-B4 embeddings → image features
  - MLP head → residual

- gate: Learned weight ∈ [0,1]
  - Balances text vs image contributions
```

## Loss Function

**SMAPE** (Symmetric Mean Absolute Percentage Error):

```
SMAPE = mean(|pred - actual| / ((|pred| + |actual|) / 2)) × 100%
```

- Range: 0% to 200%
- Lower is better (0% = perfect)

## Key Features

### Layer-Wise Learning Rate Decay (LLRD)

- Lower transformer layers: slower learning (stable features)
- Upper transformer layers: faster learning (task-specific)
- Formula: `lr = base_lr × (decay^(L-1-layer_idx))`

### Mixed Precision Training

- **Encoders**: FP16 (faster, memory efficient)
- **Heads/Loss**: Float64 (16-digit precision)
- Speeds up training while maintaining accuracy

### Unit-Aware Value Scaling

```
v* = softplus(scale(unit_emb)) * value_std + bias(unit_emb)
```

Learns unit-specific transformations (e.g., gram vs kilogram)

## Troubleshooting

### Out of Memory

Reduce batch size in `training.py`:

```python
BATCH_TR = 16  # or 8
```

### Missing Checkpoint

Ensure `artifacts/` folder exists. Script creates it automatically.

### CUDA Not Available

Training will use CPU (slower). Install PyTorch with CUDA:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## Dependencies

```bash
pip install torch transformers
pip install pandas numpy scikit-learn matplotlib
```

## Next Step

After training completes, run inference:

```bash
python inference.py
```

See `LARGE_ENCODER_TESTING_GUIDE.md` for inference instructions.
