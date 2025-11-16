# Large Text Encoder - Testing Guide

## Overview

Generate price predictions on test data using the trained E5-Large-v2 model.

## Prerequisites

### Required Files

1. **Model checkpoint** (from training):

   - `artifacts/price_model_e5large_text_main_img_residual_no_log_v1_FULL.pt`

2. **Test data file**: `test_cleaned.csv` with columns:
   - `catalog_content` - Cleaned product text
   - `image_content` - JSON array of 1792 floats
   - `value` - Numeric product value (float64)
   - `unit_id` - Unit type identifier (int64)
   - `sample_id` or `id` - Unique identifier (optional)

### Test Data Preparation

Complete these preprocessing steps on test data:

1. `step1_generate_image_embeddings.py` - Test images → EfficientNet-B4 vectors
2. `step3_clean_and_extract_features.py` - Clean test catalog content

**Note**: Unknown units in test data are automatically mapped to `unit_id=0` (UNK).

## Run Inference

```bash
cd src/LargeTextEncoder
python inference.py
```

### Inference Process

1. **Loads checkpoint** with model weights and scaler stats
2. **Loads test data** from `test_cleaned.csv`
3. **Preprocesses features**:
   - Standardizes values using training statistics
   - Maps unknown units to unit_id=0
   - Processes image embeddings
   - Adds E5 prefix to text
4. **Generates predictions** in batches (batch_size=64)
5. **Saves results** with 16-digit precision

### Output File

**`test_out_large.csv`**:

```csv
sample_id,price
0,123.4567890123456789
1,456.7890123456789012
2,789.0123456789012345
...
```

### Inference Progress Example

```
[INFO] Loading checkpoint from artifacts/...
[INFO] Loaded 25000 test samples
[INFO] Building model...
[INFO] Loaded checkpoint: missing=0, unexpected=0

RUNNING INFERENCE ON 25000 SAMPLES

  Processed 6400 / 25000 samples...
  Processed 12800 / 25000 samples...
  Processed 19200 / 25000 samples...
  Processed 25000 / 25000 samples...

[INFO] Generated 25000 predictions

INFERENCE COMPLETE
Output file: test_out_large.csv
Price range: 12.3456 to 9876.5432
✓ Successfully wrote predictions → test_out_large.csv
```

## Configuration

Inference uses these settings from the checkpoint:

- Text backbone: E5-Large-v2
- Max sequence length: 448 tokens
- Text dimension: 512
- Image dimension: 160
- Unit dimension: 12

**Batch size**: 64 (larger than training for faster inference)

## How It Works

### Value Standardization

Test values are standardized using **training statistics**:

```python
value_std = (value_raw - train_mean) / train_scale
```

This ensures consistent scale between train and test.

### Unknown Unit Handling

If test `unit_id >= n_units_train`:

- Mapped to `unit_id=0` (UNK embedding)
- Model handles gracefully (trained to recognize unknown units)

### Image Embedding Processing

- Expected: 1792-dim vectors (EfficientNet-B4)
- Missing/corrupted: Replaced with zero vectors
- Dimension mismatch: Padded or truncated to 1792

### Text Encoding

- E5 prefix: `"passage: "` prepended to all text
- Tokenization: Truncated to 448 tokens if longer
- Padding: "max_length" for batch consistency

### Precision

Predictions formatted with 16 decimal digits:

```python
format(price, ".16f")  # "123.4567890123456789"
```

## Model Architecture

Same architecture as training:

```
price = price_text + gate * delta_price

TextTower: E5-Large → text features → price_text
ImageTower: EfficientNet-B4 → image features → delta_price
GatedFusion: Learned gate ∈ [0,1] balances contributions
```

## Troubleshooting

### Missing Checkpoint

```
AssertionError: Checkpoint not found
```

**Solution**: Run `training.py` first to generate the checkpoint.

### Missing Test Columns

```
ValueError: Missing required column: <column_name>
```

**Solution**: Verify `test_cleaned.csv` has all required columns:

- catalog_content
- image_content
- value
- unit_id

### CUDA Not Available

Inference will use CPU (slower). Install PyTorch with CUDA:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory

Reduce batch size in `inference.py`:

```python
BATCH_TS = 32  # or 16
```

### Unknown Units Warning

```
[INFO] Mapped 1234 unknown unit_ids to 0 (UNK)
```

This is **expected behavior**. Test data may have units not seen in training.

## Output Format

### CSV Structure

- **sample_id**: From input file or generated sequentially
- **price**: Predicted price (16-digit precision string)

### Submission Ready

The output CSV is ready for submission:

- Correct format (sample_id, price)
- High precision (16 decimal places)
- No header issues
- Preserves input order

## Verify Results

Check prediction statistics:

```python
import pandas as pd
df = pd.read_csv("test_out_large.csv")
df["price"] = pd.to_numeric(df["price"])

print(f"Min price: {df['price'].min():.2f}")
print(f"Max price: {df['price'].max():.2f}")
print(f"Mean price: {df['price'].mean():.2f}")
print(f"Median price: {df['price'].median():.2f}")
```

## Dependencies

Same as training:

```bash
pip install torch transformers
pip install pandas numpy scikit-learn
```

## Next Steps

1. **Evaluate predictions**: Compare with ground truth (if available)
2. **Ensemble**: Combine with other models for better results
3. **Submit**: Use `test_out_large.csv` for competition submission

See `WHY_LARGE_ENCODER.md` for model design decisions.
