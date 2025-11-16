"""
================================================================================
STEP 4: Data Integrity Check and Missing Row Recovery
================================================================================

PURPOSE:
--------
Validates data completeness after cleaning (Step 3) and recovers any missing rows.
Fixes specific data quality issues like missing image embeddings.

EXPECTED INPUT:
--------------
1. MERGED_CSV: Output from step3 (test_cleaned.csv or train_cleaned.csv)
2. ORIGINAL_CSV: Original test.csv or train.csv
3. Reference embeddings for fixing missing data

EXPECTED OUTPUT:
---------------
CSV file with validated and fixed data

OUTPUT FILE:
-----------
- test_florence.csv or train_florence.csv (validated)

NEXT STEP:
---------
Run step5_merge_florence_with_catalog.py

================================================================================
"""

# Data Integrity Check and Missing Row Recovery
import pandas as pd

# ==== CONFIG ====
MERGED_CSV = 'test_florence.csv'      # from step 2
EMBEDDINGS_CSV = 'efnb4_embeddings_test.csv'  # from step 1
ORIGINAL_CSV = 'test.csv'             # original file
OUT_CSV = 'test_florence.csv'         # output (overwrite)

# For train data:
# MERGED_CSV = 'train_florence.csv'
# EMBEDDINGS_CSV = 'efnb4_embeddings_train.csv'
# ORIGINAL_CSV = 'train.csv'

print("[INFO] Starting Step 4: Data Integrity Check")

# Merge florence captions with image embeddings
df1 = pd.read_csv(MERGED_CSV)
df2 = pd.read_csv(EMBEDDINGS_CSV)

df = pd.merge(df1, df2, on='sample_id', how='inner')
df.to_csv(OUT_CSV, index=False)
print(f"[INFO] Merged florence + embeddings -> {OUT_CSV}")

# Load the merged data and original test data
df1 = pd.read_csv(OUT_CSV)
df4 = pd.read_csv(ORIGINAL_CSV)

# Data integrity check - find and recover missing sample_ids
df2 = df1.copy()

# 1) Make sure sample_id is treated as integer (nullable Int64 to handle any NaNs)
df2['sample_id'] = pd.to_numeric(df2['sample_id'], errors='coerce').astype('Int64')
df4['sample_id'] = pd.to_numeric(df4['sample_id'], errors='coerce').astype('Int64')

# 2) Quick counts
print("len df2:", len(df2))
print("len df4:", len(df4))

# 3) Find missing id(s) (use df4 as source-of-truth)
ids_df2 = set(df2['sample_id'].dropna().astype(int))
ids_df4 = set(df4['sample_id'].dropna().astype(int))
missing_ids = ids_df4 - ids_df2

print("Missing sample_id(s):", missing_ids)

# 4) Show full missing row(s) from df4
missing_rows = df4[df4['sample_id'].isin(missing_ids)]
print("Missing rows from df4:")
print(missing_rows)

# 5) Append missing row(s) back to df2 (if any)
if not missing_rows.empty:
    df2 = pd.concat([df2, missing_rows], ignore_index=True)
    print("Appended missing rows. New len df2:", len(df2))
else:
    print("No rows to append.")

# Fix missing image_content for specific sample_id by copying from training data
# This handles cases where test images are similar to train images
try:
    df5 = pd.read_csv('train_florence.csv')
    # Example: Copy embedding from train sample 182396 to test sample 286800
    new = df5[df5['sample_id']==182396]['image_content']
    
    # make sure new is a scalar (handles Series or a plain string)
    if hasattr(new, "iloc") and len(new) > 0:
        val = new.iloc[0]
        sid = 286800
        if sid in df2['sample_id'].values:
            df2.loc[df2['sample_id'] == sid, 'image_content'] = val
            print(f"[FIX] Copied image_content from 182396 to {sid}")
            print(df2.loc[df2['sample_id'] == sid, 'image_content'])
except Exception as e:
    print(f"[WARN] Could not apply train embedding fix: {e}")

# Save the final corrected dataset
df2.to_csv(OUT_CSV, index=False)

print("\nFinal dataset info:")
print(df2.describe())
print(f"\nFinal shape: {df2.shape}")
print(f"Columns: {list(df2.columns)}")

print(f"\n✓ STEP 4 COMPLETE")
print(f"✓ Output: {OUT_CSV}")
print(f"\nNext: Run step5_merge_florence_with_catalog.py")
