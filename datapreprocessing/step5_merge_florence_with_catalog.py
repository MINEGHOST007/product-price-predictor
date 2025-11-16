"""
================================================================================
STEP 5: Merge Florence Captions with Catalog Content (Final Merge)
================================================================================

PURPOSE:
--------
Final step: Merges all data sources and enriches catalog_content by appending
Florence captions. This creates the final preprocessed dataset ready for training.

EXPECTED INPUT:
--------------
1. TRAIN_CSV: Original train.csv or test.csv
2. EMB_CSV: EfficientNet embeddings from step 1
3. FLORENCE_CSV: Data with Florence captions from step 4
4. CLEANED_CSV: Cleaned data with extracted features from step 3

EXPECTED OUTPUT:
---------------
Final merged CSV with:
- catalog_content: ENRICHED (original + Florence caption)
- image_content: EfficientNet embeddings
- value, unit, unit_id: Extracted features
- All original columns

OUTPUT FILE:
-----------
- train_florence.csv (FINAL for training)
- test_florence.csv (FINAL for inference)

This is the FINAL preprocessed dataset ready for model training!

NEXT STEP:
---------
Load this file in ../LargeTextEncoder/notebooks/large.ipynb for training

================================================================================
"""

# ==== CONFIG ====
TRAIN_CSV = "train.csv"                          # original train file
EMB_XLSX  = "efnb4_embeddings_train.csv"        # from step 1 (can be .csv or .xlsx)
FLORENCE_CSV = "train_florence.csv"              # from step 4 (with florence captions)
CLEANED_CSV = "train_cleaned.csv"                # from step 3 (with extracted features)
OUT_CSV   = "train_florence.csv"                 # final merged output (FINAL)
OUT_XLSX  = "train_florence.xlsx"                # optional Excel

# For test data:
# TRAIN_CSV = "test.csv"
# EMB_XLSX = "efnb4_embeddings_test.csv"
# FLORENCE_CSV = "test_florence.csv"
# CLEANED_CSV = "test_cleaned.csv"
# OUT_CSV = "test_florence.csv"

import os, json, re
import pandas as pd
import numpy as np
from pathlib import Path

def coerce_sample_id(s):
    """
    Make sure sample_id is a clean string (handles accidental ints, '123.jpg', etc.).
    """
    if pd.isna(s):
        return None
    s = str(s).strip()
    s = s.replace(".jpg","").replace(".JPG","")
    s = re.sub(r"\.jpeg$", "", s, flags=re.I)
    return s

print("[INFO] Starting Step 5: Final Merge (Florence + Catalog Content)")

# 1) Load train.csv
assert os.path.exists(TRAIN_CSV), f"Missing {TRAIN_CSV}"
train = pd.read_csv(TRAIN_CSV)
if "sample_id" not in train.columns:
    raise ValueError("train.csv must contain a 'sample_id' column")

train["sample_id"] = train["sample_id"].map(coerce_sample_id)

# 2) Load embeddings excel/csv (handles both .xlsx or .csv)
assert os.path.exists(EMB_XLSX), f"Missing {EMB_XLSX}"
if EMB_XLSX.lower().endswith(".xlsx"):
    emb = pd.read_excel(EMB_XLSX)
else:
    emb = pd.read_csv(EMB_XLSX)

if "sample_id" not in emb.columns:
    raise ValueError("Embeddings file must contain a 'sample_id' column")

emb["sample_id"] = emb["sample_id"].map(coerce_sample_id)

# 3) Normalize to a single column named image_content
if "image_content" in emb.columns:
    # Already JSON-per-row
    ec = emb[["sample_id", "image_content"]].copy()
else:
    # flat mode: collect efnb4_* columns and serialize into JSON per row
    ef_cols = [c for c in emb.columns if c.startswith("efnb4_")]
    if not ef_cols:
        raise ValueError(
            "Embeddings file has neither 'image_content' nor 'efnb4_*' columns."
        )
    ef_cols = sorted(ef_cols, key=lambda x: int(x.split("_")[1]))  # efnb4_0..N
    vecs = emb[ef_cols].astype(np.float32).values
    image_content_json = [json.dumps(v.tolist()) for v in vecs]
    ec = pd.DataFrame({"sample_id": emb["sample_id"], "image_content": image_content_json})

# Deduplicate embeddings on sample_id (if any dupes, keep the first)
ec = ec.drop_duplicates(subset=["sample_id"], keep="first")

# 4) Merge (left join keeps all rows from train)
merged = train.merge(ec, on="sample_id", how="left")

# 5) Save outputs
Path(os.path.dirname(OUT_CSV) or ".").mkdir(parents=True, exist_ok=True)
merged.to_csv(OUT_CSV, index=False)
print(f"[OK] Wrote merged CSV -> {OUT_CSV} (rows={len(merged)})")

# Optional Excel (requires openpyxl or xlsxwriter)
try:
    merged.to_excel(OUT_XLSX, index=False)
    print(f"[OK] Wrote merged Excel -> {OUT_XLSX}")
except Exception as e:
    print(f"[WARN] Could not write Excel ({e}). CSV already written.")

# 6) Quick sanity checks
missing_cnt = merged["image_content"].isna().sum()
print(f"Rows without image_content after merge: {missing_cnt}")
print(merged.head(3))

# ============================================================================
# Additional merging steps: Combine all data sources
# ============================================================================

print("\n[INFO] Merging cleaned features and Florence captions...")

# Load all three data sources
df1 = pd.read_excel(EMB_XLSX) if EMB_XLSX.endswith('.xlsx') else pd.read_csv(EMB_XLSX)
df2 = pd.read_csv(OUT_CSV)  # train_with_image_content
df3 = pd.read_csv(CLEANED_CSV)  # train_cleaned

# Merge embeddings with cleaned data (inner join for data integrity)
df = pd.merge(df1, df3, on=['sample_id','image_content'], how='inner')

print(f"[INFO] Merged embeddings + cleaned: {len(df)} rows")

# Merge catalog content with florence caption
# This is the KEY step: Enriching catalog_content with Florence captions
if 'florence_more_detailed_caption' in df.columns:
    df['catalog_content'] = df['catalog_content'].fillna("") + " " + df['florence_more_detailed_caption'].fillna("")
    print("[INFO] ✓ Enriched catalog_content with Florence captions")
else:
    print("[WARN] No florence_more_detailed_caption column found")

# Save final result
df.to_csv(OUT_CSV, index=False)
print(f"\n[OK] ✓ FINAL output saved -> {OUT_CSV}")

print(f"\n✓ STEP 5 COMPLETE - PREPROCESSING PIPELINE FINISHED!")
print(f"✓ Final dataset: {OUT_CSV}")
print(f"✓ Total rows: {len(df)}")
print(f"✓ Columns: {list(df.columns)}")
print(f"\n{'='*80}")
print(f"READY FOR MODEL TRAINING!")
print(f"{'='*80}")
print(f"\nNext: Load {OUT_CSV} in ../LargeTextEncoder/notebooks/large.ipynb")
