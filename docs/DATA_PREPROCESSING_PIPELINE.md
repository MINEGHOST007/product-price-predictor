# Data Preprocessing Pipeline Documentation

Complete documentation for the product price prediction data preprocessing pipeline.

---

## 📋 Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Pipeline Order](#pipeline-order)
3. [Step-by-Step Guide](#step-by-step-guide)
4. [Configuration Details](#configuration-details)
5. [Data Flow](#data-flow)
6. [Troubleshooting](#troubleshooting)
7. [Testing & Validation](#testing--validation)

---

## Pipeline Overview

The preprocessing pipeline transforms raw product data (images + text) into a clean, structured dataset ready for model training. It consists of **5 sequential steps** that must be executed in order.

### Visual Pipeline Flow:

```
train.csv + images/  →  [Step 1]  →  [Step 2]  →  [Step 3]  →  [Step 4]  →  [Step 5]  →  train_florence.csv
                         ↓             ↓             ↓             ↓             ↓
                      Embeddings    Captions      Clean       Validate      Final Merge
```

### Pipeline Steps Summary:

1. **Generate Image Embeddings** - Convert images to 1792-d vectors using EfficientNet-B4
2. **Generate Florence Captions** - Create detailed text descriptions using Florence-2
3. **Clean and Extract Features** - Parse text, normalize units, extract value/unit
4. **Data Integrity Check** - Validate completeness and recover missing rows
5. **Merge Florence with Catalog** - Final merge: enrich catalog_content with Florence captions

---

## Pipeline Order

### The 5-Step Sequence:

```
Step 1: Generate Image Embeddings (EfficientNet-B4)
        ↓
Step 2: Generate Florence Captions
        ↓
Step 3: Clean and Extract Features (Value, Unit, Unit ID)
        ↓
Step 4: Data Integrity Check + Merge Embeddings
        ↓
Step 5: Merge Florence with Catalog (Final Enrichment)
```

### Why This Order?

1. **Embeddings First**: Image features are independent, can be generated early
2. **Florence Second**: Text captions from images, also independent of other steps
3. **Clean Third**: Extract structured features (value/unit) from text before merging
4. **Validate Fourth**: Check data integrity, merge embeddings, fix issues
5. **Merge Last**: Final enrichment - append Florence caption to catalog for richer training data

### Example Data Transformation

Let's follow 2 sample products through the pipeline:

**Input (train.csv):**

```
sample_id | catalog_content                              | image_link        | price
12345     | Premium Olive Oil Extra Virgin 500ml         | http://...jpg     | 12.99
67890     | Organic Honey Pure Natural 1kg               | http://...jpg     | 8.50
```

**After Step 1 (Image Embeddings):**

```
sample_id | image_content
12345     | [0.123, 0.456, ..., 0.789]  (1792-d vector as JSON)
67890     | [0.234, 0.567, ..., 0.890]  (1792-d vector as JSON)
```

**After Step 2 (Florence Captions):**

```
sample_id | catalog_content                        | florence_more_detailed_caption
12345     | Premium Olive Oil Extra Virgin 500ml   | A bottle of olive oil with green label...
67890     | Organic Honey Pure Natural 1kg         | A jar of golden honey with organic seal...
```

**After Step 3 (Clean & Extract Features):**

```
sample_id | catalog_content              | value | unit | unit_id
12345     | Premium Olive Oil Extra...   | 500   | ml   | 5
67890     | Organic Honey Pure Natural   | 1     | kg   | 8
```

**After Step 4 (Validate & Merge Embeddings):**

```
sample_id | catalog_content    | image_content        | value | unit_id
12345     | Premium Olive...   | [0.123, 0.456, ...]  | 500   | 5
67890     | Organic Honey...   | [0.234, 0.567, ...]  | 1     | 8
```

**After Step 5 (Final Merge - Enrich Catalog):**

```
sample_id | catalog_content (ENRICHED)                                          | image_content        | value | unit_id | price
12345     | Premium Olive Oil Extra Virgin A bottle of olive oil with green...  | [0.123, 0.456, ...]  | 500   | 5       | 12.99
67890     | Organic Honey Pure Natural A jar of golden honey with organic...    | [0.234, 0.567, ...]  | 1     | 8       | 8.50
```

**Key Insight**: The catalog_content is enriched by appending the Florence caption, giving the model richer textual information for training!

---

## Step-by-Step Guide

### Step 1: Generate Image Embeddings

**Script**: `src/datapreprocessing/step1_generate_image_embeddings.py`

**Purpose**: Converts downloaded product images into fixed-length numerical embeddings (vectors) using a pre-trained EfficientNet-B4 model.

**Input**:

- Image folder: `../images_train/` or `../images_test/`
- File naming: `<sample_id>.jpg` (e.g., "12345.jpg")

**Output**: `efnb4_embeddings_{train/test}.csv`

- Columns: `sample_id`, `image_content` (JSON string with 1792-d vector)

**Configuration**:

```python
IMAGE_DIR = "../images_test"
OUT_PATH  = "efnb4_embeddings_test.csv"
DEVICE    = "cuda"  # or "cpu"
BATCH     = 128
```

**Model Details**:

- EfficientNet-B4 (TensorFlow Noisy Student variant)
- Pre-trained on ImageNet
- Output: 1792-dimensional feature vector per image
- Preprocessing: Center crop, resize to 380x380, normalize with ImageNet stats

**Command**:

```bash
cd src/datapreprocessing
python step1_generate_image_embeddings.py
```

---

### Step 2: Generate Florence Captions

**Script**: `src/datapreprocessing/step2_generate_florence_captions.py`

**Purpose**: Uses Microsoft's Florence-2 vision-language model to generate detailed text captions describing product images.

**Input**:

- CSV file: `train.csv` or `test.csv` (requires `sample_id` column)
- Images: Same folder as Step 1

**Output**: `{train/test}_florence.csv`

- Original columns + `florence_more_detailed_caption`

**Configuration**:

```python
XLSX_IN   = "test.csv"
XLSX_OUT  = "test_florence.csv"
IMG_DIRS  = [Path("../images_test")]
MODEL_NAME = "microsoft/Florence-2-base-ft"
BATCH     = 24
```

**Model Details**:

- Model: `microsoft/Florence-2-base-ft`
- Task: `<MORE_DETAILED_CAPTION>`
- Fallback tasks: `<DETAILED_CAPTION>`, `<CAPTION>`
- Progress saving: Every 100 batches (resumable)

**Command**:

```bash
python step2_generate_florence_captions.py
```

---

### Step 3: Clean and Extract Features

**Script**: `src/datapreprocessing/step3_clean_and_extract_features.py`

**Purpose**: Parses and cleans the catalog_content field to extract structured features (Item Name, Value, Unit, Unit ID).

**Input**: `{train/test}_florence.csv`

**Output**: `{train/test}_cleaned.csv`

- New columns: `value`, `unit`, `unit_normalized`, `unit_id`

**Configuration**:

```python
IN_CSV  = "test_florence.csv"
OUT_CSV = "test_cleaned.csv"
MAP_JSON = "../constants/unit2id.json"
```

**Processing**:

1. LINE-BY-LINE parsing of catalog_content
2. Detect "Item Name:", "Value:", "Unit:" lines
3. Extract and remove Value/Unit lines
4. Keep Item Name and Bullet Points in cleaned catalog_content
5. FALLBACK: If no explicit lines, use regex to find inline "500 ml" patterns
6. Normalize units using predefined mapping
7. Map to unit_id using unit2id.json

**Unit Normalization Examples**:

- "gallon" → "ltr"
- "pieces" → "piece"
- "pac" → "pack"
- "jars" → "jar"
- "none" → "<none>"

**Command**:

```bash
python step3_clean_and_extract_features.py
```

---

### Step 4: Data Integrity Check

**Script**: `src/datapreprocessing/step4_data_integrity_check.py`

**Purpose**: Validates data completeness after cleaning and recovers any missing rows. Merges embeddings with Florence captions.

**Input**:

- `{train/test}_florence.csv` (from Step 2)
- `efnb4_embeddings_{train/test}.csv` (from Step 1)
- `{train/test}.csv` (original file)

**Output**: `{train/test}_florence.csv` (validated, with embeddings merged)

**Configuration**:

```python
MERGED_CSV = 'test_florence.csv'
EMBEDDINGS_CSV = 'efnb4_embeddings_test.csv'
ORIGINAL_CSV = 'test.csv'
OUT_CSV = 'test_florence.csv'
```

**Processing**:

1. Merge florence captions + image embeddings
2. Find missing sample_ids (compare with original CSV)
3. Recover missing rows from original dataset
4. Fix missing image_content (copy from similar products)
5. Remove duplicate sample_ids
6. Validate final dataset completeness

**Special Fixes**:

- Test sample 286800 gets image_content from train sample 182396 (similar products)

**Command**:

```bash
python step4_data_integrity_check.py
```

---

### Step 5: Merge Florence with Catalog (Final)

**Script**: `src/datapreprocessing/step5_merge_florence_with_catalog.py`

**Purpose**: Final step that merges all data sources and enriches catalog_content by appending Florence captions.

**Input**:

- `train.csv` or `test.csv` (original)
- `efnb4_embeddings_{train/test}.csv` (Step 1)
- `{train/test}_cleaned.csv` (Step 3)
- `{train/test}_florence.csv` (Step 4)

**Output**: `{train/test}_florence.csv` ✅ **FINAL DATASET**

**Configuration**:

```python
TRAIN_CSV = "train.csv"
EMB_XLSX  = "efnb4_embeddings_train.csv"
FLORENCE_CSV = "train_florence.csv"
CLEANED_CSV = "train_cleaned.csv"
OUT_CSV   = "train_florence.csv"
```

**KEY PROCESSING STEP**:

```python
# This is what makes the final dataset rich:
df['catalog_content'] = df['catalog_content'] + " " + df['florence_more_detailed_caption']
```

**Command**:

```bash
python step5_merge_florence_with_catalog.py
```

---

## Configuration Details

### File Locations

```
src/
├── constants/
│   └── unit2id.json              # Maps unit strings to numeric IDs
├── datapreprocessing/
│   ├── step1_generate_image_embeddings.py
│   ├── step2_generate_florence_captions.py
│   ├── step3_clean_and_extract_features.py
│   ├── step4_data_integrity_check.py
│   └── step5_merge_florence_with_catalog.py
├── images_train/                 # Training product images
│   ├── 12345.jpg
│   └── ...
└── images_test/                  # Test product images
    ├── 98765.jpg
    └── ...
```

### Hardware Requirements

**GPU Requirements**:

- **Step 1**: EfficientNet-B4 requires ~4GB GPU memory (batch 128)
- **Step 2**: Florence-2 requires ~8-12GB GPU memory (batch 24)
- Both can run on CPU but will be significantly slower

**Memory Optimization**:

- Reduce batch sizes if GPU memory is insufficient
- Use CPU if necessary (set `DEVICE = "cpu"`)

### Configuration for Train vs Test

For each script, change these variables:

**Training Data**:

```python
IMAGE_DIR = "../images_train"
OUT_PATH = "efnb4_embeddings_train.csv"
XLSX_IN = "train.csv"
XLSX_OUT = "train_florence.csv"
```

**Test Data**:

```python
IMAGE_DIR = "../images_test"
OUT_PATH = "efnb4_embeddings_test.csv"
XLSX_IN = "test.csv"
XLSX_OUT = "test_florence.csv"
```

---

## Data Flow

### Input Data (Start):

**train.csv** or **test.csv** with columns:

- `sample_id`: Unique product identifier
- `catalog_content`: Product description text
- `image_link`: URL to product image
- `value`, `unit`: Quantity information (may need extraction)
- `price`: Target variable (train only)

**Images folder**: `../images_train/` or `../images_test/`

- Files named: `<sample_id>.jpg`

### Intermediate Files:

1. **After Step 1**: `efnb4_embeddings_{train/test}.csv`

   - Columns: `sample_id`, `image_content`

2. **After Step 2**: `{train/test}_florence.csv`

   - Original columns + `florence_more_detailed_caption`

3. **After Step 3**: `{train/test}_cleaned.csv`

   - Added columns: `value`, `unit`, `unit_normalized`, `unit_id`

4. **After Step 4**: `{train/test}_florence.csv` (validated)

   - Merged with embeddings, missing rows recovered

5. **After Step 5**: `{train/test}_florence.csv` ✅ **FINAL**
   - catalog_content enriched with Florence captions

### Final Output Columns:

```
sample_id                           # Unique ID
catalog_content                     # ENRICHED: original + Florence caption
image_content                       # 1792-d embedding (JSON)
value                              # Extracted numeric (e.g., 500)
unit                               # Standardized (e.g., "ml")
unit_normalized                    # Mapped to known units
unit_id                            # Numeric ID for model
florence_more_detailed_caption     # Original Florence caption
price                              # Target (train only)
... (other original columns)
```

---

## Troubleshooting

### Missing Images

**Problem**: Some sample_ids don't have corresponding images.

**Solution**:

- Check that images are downloaded and named correctly (`<sample_id>.jpg`)
- Missing images will get zero vectors (handled gracefully)
- Pipeline will continue without errors

### Memory Issues

**Problem**: GPU out of memory errors.

**Solutions**:

- Reduce batch sizes in Step 1 (`BATCH = 64` instead of 128)
- Reduce batch sizes in Step 2 (`BATCH = 12` instead of 24)
- Use CPU if GPU memory is insufficient (slower but works)

### Missing Units

**Problem**: Unknown units not in `unit2id.json` mapping.

**Solution**:

- Add new unit mappings to `unmapped_to_json` dict in Step 3
- Unknown units will map to NaN unit_id
- For test data, map unknown units to most similar known units from training

### Merge Failures

**Problem**: Rows dropped during merge operations.

**Solutions**:

- Check sample_id consistency across files (data type, formatting)
- Run Step 4 to recover missing rows from original dataset
- Verify all input files exist before running each step

### Data Quality Issues

**Problem**: Missing or corrupted data in final output.

**Solutions**:

- Validate after each step using the test commands below
- Check for NaN values in critical columns
- Review data integrity check logs from Step 4

---

## Testing & Validation

### Validate Each Step

Run these checks after each step to ensure data integrity:

```python
import pandas as pd

# After Step 1: Check embeddings
df = pd.read_csv("efnb4_embeddings_train.csv")
assert "sample_id" in df.columns
assert "image_content" in df.columns
print(f"✓ Step 1: {len(df)} embeddings generated")

# After Step 2: Check Florence captions
df = pd.read_csv("train_florence.csv")
assert "florence_more_detailed_caption" in df.columns
print(f"✓ Step 2: {df['florence_more_detailed_caption'].notna().sum()} captions generated")

# After Step 3: Check extracted features
df = pd.read_csv("train_cleaned.csv")
assert "unit_id" in df.columns
assert "value" in df.columns
print(f"✓ Step 3: {len(df)} rows with extracted features")
print(f"  - Values: {df['value'].notna().sum()}")
print(f"  - Units: {df['unit'].notna().sum()}")
print(f"  - Unit IDs: {df['unit_id'].notna().sum()}")

# After Step 4: Check data integrity
df = pd.read_csv("train_florence.csv")
assert "image_content" in df.columns
print(f"✓ Step 4: {len(df)} rows after validation")
print(f"  - With embeddings: {df['image_content'].notna().sum()}")

# After Step 5 (Final): Check complete dataset
df = pd.read_csv("train_florence.csv")
assert "unit_id" in df.columns
assert "image_content" in df.columns
assert "catalog_content" in df.columns
print(f"✓ Final: {len(df)} rows ready for training")
print(f"  - Catalog content: {df['catalog_content'].notna().sum()}")
print(f"  - Image content: {df['image_content'].notna().sum()}")
print(f"  - Unit IDs: {df['unit_id'].notna().sum()}")
print(f"  - Values: {df['value'].notna().sum()}")
```

### Complete Pipeline Test

Run the entire pipeline and verify output:

```bash
# 1. Download images (external script - not included here)
# python download_images.py --input train.csv --output ../images_train/

# 2. Run preprocessing pipeline
cd src/datapreprocessing

python step1_generate_image_embeddings.py    # → efnb4_embeddings_train.csv
python step2_generate_florence_captions.py   # → train_florence.csv (with captions)
python step3_clean_and_extract_features.py   # → train_cleaned.csv (with value/unit/unit_id)
python step4_data_integrity_check.py          # → train_florence.csv (validated + merged)
python step5_merge_florence_with_catalog.py   # → train_florence.csv (FINAL) ✅

# 3. Validate final output
python -c "import pandas as pd; df = pd.read_csv('train_florence.csv'); print(f'Final dataset: {df.shape}'); print(df.columns.tolist())"
```

---

## Important Notes

### Data Quality

- **One row was dropped** from original data (74,999 → 74,998) due to broken image URL
- Test data may contain **unknown units** not in training → mapped to similar known units
- All missing image embeddings are handled (zero vectors or copied from similar products)

### Test Data Special Cases

- Sample 286800 (test) uses embedding from sample 182396 (train) due to similar products
- Unknown units in test data are mapped to most similar known units from training data

### Final Output Usage

The final output (`train_florence.csv` or `test_florence.csv`) is ready for:

1. **Model Training**: Load in `src/LargeTextEncoder/notebooks/large.ipynb`
2. **Inference**: Use for predictions in the same notebook
3. **Analysis**: All features are clean, standardized, and ready for ML

### Key Columns for Model

- `catalog_content`: Rich text features (text encoder input)
- `image_content`: Visual features (image tower input)
- `value`: Numeric quantity feature
- `unit_id`: Categorical unit feature
- `price`: Target variable (train only)

---

## Quick Reference

### Files to Run (In Order):

```
1. step1_generate_image_embeddings.py
2. step2_generate_florence_captions.py
3. step3_clean_and_extract_features.py
4. step4_data_integrity_check.py
5. step5_merge_florence_with_catalog.py
```

### Final Output:

- **Training**: `train_florence.csv`
- **Testing**: `test_florence.csv`

### Next Steps:

Load the final dataset in your training notebook:

```python
df = pd.read_csv("train_florence.csv")
# Proceed with model training
```

---

**Last Updated**: October 2025  
**Project**: Product Price Prediction Challenge
