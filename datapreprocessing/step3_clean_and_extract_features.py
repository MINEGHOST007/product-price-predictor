"""
================================================================================
STEP 3: Clean and Extract Features from Catalog Content
================================================================================

PURPOSE:
--------
Parses and cleans the catalog_content field to extract structured features:
- Item Name, Value, Unit from the Florence caption enriched content
- Normalizes units and maps to unit IDs

This step runs BEFORE merging to ensure clean data.

EXPECTED INPUT:
--------------
CSV file from Step 2: train_florence.csv or test_florence.csv

Required columns:
- sample_id
- catalog_content (or florence_more_detailed_caption)
- image_content (from step 1)

EXPECTED OUTPUT:
---------------
CSV file with extracted features:
- catalog_content: CLEANED text
- value: Numeric value
- unit: Standardized unit
- unit_id: Numeric unit ID

OUTPUT FILE:
-----------
- train_cleaned.csv or test_cleaned.csv

NEXT STEP:
---------
Run step4_data_integrity_check.py

================================================================================
"""

# ==== CONFIG ====
IN_CSV   = "test_florence.csv"   # from step 2
OUT_CSV  = "test_cleaned.csv"

import os, re, numpy as np, pandas as pd, json
from pathlib import Path

assert os.path.exists(IN_CSV), f"Missing {IN_CSV}"
df = pd.read_csv(IN_CSV)

# ---------------- helpers ----------------

def norm_unit(u: str):
    if not isinstance(u, str):
        return np.nan
    u = u.strip().lower().replace(".", "")
    u = re.sub(r"\s+", " ", u)
    mapping = {
        "fl oz": "fl_oz", "floz": "fl_oz",
        "ounce": "oz", "ounces": "oz", "oz": "oz",
        "g": "g", "gm": "g", "gram": "g", "grams": "g",
        "kg": "kg", "kilogram": "kg", "kilograms": "kg",
        "l": "l", "liter": "l", "liters": "l",
        "ml": "ml",
        "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
        "pack": "pack", "pcs": "pcs",
        "ct": "count", "count": "count",
    }
    return mapping.get(u, u)

name_line_re  = re.compile(r"(?im)^\s*item\s*name\s*:\s*(.+?)\s*$")
value_line_re = re.compile(r"(?im)^\s*(?:value|qty|quantity)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*$")
unit_line_re  = re.compile(r"(?im)^\s*unit\s*:\s*([a-zA-Z][a-zA-Z\s\.]+?)\s*$")
bullet_re     = re.compile(r"(?im)^\s*bullet\s*point\s*\d+\s*:\s*(.+?)\s*$")

# fallback inline pattern (anywhere)
inline_vu_re  = re.compile(
    r"(?i)\b([0-9]+(?:\.[0-9]+)?)\s*(ml|l|liters?|fl\.?\s*oz|ounces?|oz|g|gm|grams?|kg|kilograms?|lb|lbs|pound|pounds|pack|pcs|ct|count)\b"
)

def parse_and_clean(text: str):
    """
    Extracts:
      - item name
      - value (float) and unit (normalized)
      - keeps bullet points in catalog_content
      - removes only Value:/Unit: lines from catalog_content
    Returns: (catalog_content_clean, value, unit)
    """
    if not isinstance(text, str) or not text.strip():
        return ("", np.nan, np.nan)

    # Work line-by-line to preserve bullets and remove only specific lines
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip() != ""]
    joined_for_fallback = " ".join(lines)

    item_name = None
    bullets   = []
    value = np.nan
    unit  = np.nan

    for ln in lines:
        if name_line_re.match(ln):
            item_name = name_line_re.match(ln).group(1).strip()
            continue
        if value_line_re.match(ln):
            try:
                value = float(value_line_re.match(ln).group(1))
            except Exception:
                value = np.nan
            continue
        if unit_line_re.match(ln):
            unit = norm_unit(unit_line_re.match(ln).group(1))
            continue
        m_b = bullet_re.match(ln)
        if m_b:
            bullets.append(m_b.group(1).strip())
            continue
        # Any other lines that are not value/unit/bullet/name remain ignored here;
        # they may contain extra marketing copy—keep them as part of name if missing.
    
    # Fallbacks
    if item_name is None:
        # If there's no explicit Item Name line, use everything before Value:/Unit: as the "name"
        # or the first line as a reasonable default.
        # Split on the first occurrence of Value/Unit header words:
        tmp = re.split(r"(?i)\b(?:value|qty|quantity|unit)\s*:\s*", joined_for_fallback, maxsplit=1)
        item_name = tmp[0].strip() if tmp else lines[0].strip()

    if (pd.isna(value) or pd.isna(unit)):
        mf = inline_vu_re.search(joined_for_fallback)
        if mf:
            try:
                value = float(mf.group(1))
            except Exception:
                pass
            unit = norm_unit(mf.group(2))

    # Rebuild catalog_content *keeping* item name + bullets
    # (drop any lines that were explicit Value:/Unit:)
    if bullets:
        catalog_clean = item_name + "\n" + "\n".join(bullets)
    else:
        catalog_clean = item_name

    return (catalog_clean, value, unit)

# ---------------- apply ----------------
parsed = df["catalog_content"].apply(parse_and_clean)
df["catalog_content"] = [p[0] for p in parsed]  # item name + bullets (kept)
df["value"] = [p[1] for p in parsed]
df["unit"]  = [p[2] for p in parsed]

# Load unit2id mapping
MAP_JSON = "../constants/unit2id.json"
with open(MAP_JSON, "r") as f:
    mapping_data = json.load(f)
unit2id = mapping_data["unit2id"]

# get set of known units
valid_units = set(unit2id.keys())

# extract unique units from df
df_units = set(df['unit'].dropna().unique())

# find unknown ones
unknown_units = df_units - valid_units
print("Units not in mapping:", unknown_units)

# mapping dictionary for unknown units to known units
unmapped_to_json = {
    "unit": "units",
    "pac": "pack",
    "container": "box",
    "pieces": "piece",
    "gallon": "ltr",
    "jars": "jar",
    "capsules": "capsule",
    "packet": "pack",
    "none": "<none>",
    "millilitro": "mililitro",
    "sugar substitute": "<none>",
    "gallons": "ltr",
    "milliliters": "milliliter",
    "kit": "pack",
    "cou": "count",
    "tin": "can",
    "sachet": "pouch",
    "pcs": "piece",
    "na": "<none>",
    "ea": "each"
}

# normalize units column
df['unit_normalized'] = df['unit'].replace(unmapped_to_json)

# optional: check if any units still unmapped
remaining = set(df['unit_normalized'].dropna().unique()) - set(unit2id.keys())
print("Still not in JSON mapping:", remaining)

# now you can map to ids as well:
df['unit_id'] = df['unit_normalized'].map(unit2id)

df['unit_id'] = df['unit_id'].astype('Int64')

# ---------------- save -----------------
Path(os.path.dirname(OUT_CSV) or ".").mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV, index=False)
print(f"[OK] Wrote -> {OUT_CSV} (rows={len(df)})")

print("\nFinal DataFrame shape:", df.shape)
print("Columns:", list(df.columns))
print("\nSample rows:")
print(df.head(3))

print(f"\n✓ STEP 3 COMPLETE")
print(f"Next: Run step4_data_integrity_check.py")
