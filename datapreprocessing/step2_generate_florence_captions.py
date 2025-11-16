"""
================================================================================
STEP 2: Generate Florence Captions for Product Images
================================================================================

PURPOSE:
--------
Uses Microsoft's Florence-2 vision-language model to generate detailed text captions
describing product images. These captions provide rich textual context that complements
the catalog content.

EXPECTED INPUT:
--------------
1. CSV file with sample_id column (train.csv or test.csv)
   - Columns required: sample_id
   - Contains: Initial product data
   
2. IMAGE_DIRS: Folder(s) containing product images
   - File naming: <sample_id>.jpg, .jpeg, .png, or .webp
   - Location: ../images_train/ or ../images_test/
   - Same images used in Step 1

INPUT DATA DETAILS:
------------------
CSV with columns:
- sample_id: Unique identifier for each product
- (other columns will be preserved)

EXPECTED OUTPUT:
---------------
CSV file with all original columns PLUS:
- florence_more_detailed_caption: Detailed text description of the product image
  (e.g., "A bottle of olive oil with green label showing 500ml capacity")

OUTPUT FILE:
-----------
- For training: train_florence.csv
- For testing: test_florence.csv

ALGORITHM:
---------
1. Model: microsoft/Florence-2-base-ft (fast, accurate)
2. Task: <MORE_DETAILED_CAPTION> (provides rich product descriptions)
3. Fallback tasks if blank: <DETAILED_CAPTION>, <CAPTION>
4. Batch processing with progress saving every 100 batches
5. Handles missing images gracefully (blank captions for missing images)

PROCESSING FLOW:
---------------
1. Load input CSV with sample_ids
2. Find corresponding image files for each sample_id
3. Generate detailed captions using Florence-2 model
4. Add captions as new column to the DataFrame
5. Save progress periodically (every 100 batches)
6. Final output includes all original columns + caption column

NEXT STEP:
---------
Run step3_merge_embeddings_and_captions.py to merge embeddings and captions with train data.

NOTES:
------
- Uses GPU if available for faster processing
- Batch size of 24 (adjustable based on VRAM)
- Automatically handles missing images (assigns blank caption)
- Progress is saved periodically to prevent data loss
- Can resume from checkpoint if interrupted

RESUMABLE:
---------
If the script is interrupted, it will resume from where it left off by checking
which rows already have captions filled in.

================================================================================
"""

# === Append <MORE_DETAILED_CAPTION> (fast) to CSV using Florence-2-base-ft ===
import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from transformers import AutoProcessor, AutoModelForCausalLM

# ---------------- Config ----------------
XLSX_IN   = "test.csv"
XLSX_OUT  = "test_florence.csv"   # overwrite; change if you prefer a new file
IMG_DIRS  = [Path("../images_test")]
EXTS      = (".jpg", ".jpeg", ".png", ".webp")

# Fast, stable default; you can switch to large-ft later if needed
MODEL_NAME = "microsoft/Florence-2-base-ft"

# Throughput knobs (tune to your VRAM)
BATCH         = 24          # try 24–32 on 12GB with base-ft
MAX_NEW_TOK   = 256         # enough for "more detailed" in most cases
NUM_BEAMS     = 1           # greedy = fastest
SAVE_EVERY    = 100         # save progress every N batches

TASK_MAIN     = "<MORE_DETAILED_CAPTION>"
TASK_FALLBKS  = ["<DETAILED_CAPTION>", "<CAPTION>"]   # used only if blank

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"[INFO] Device      : {DEVICE}")
print(f"[INFO] Model       : {MODEL_NAME}")
print(f"[INFO] Batch size  : {BATCH}, max_new_tokens={MAX_NEW_TOK}, beams={NUM_BEAMS}")

# ---------------- Utils ----------------
def find_image_path(sample_id: str) -> Optional[str]:
    for d in IMG_DIRS:
        for ext in EXTS:
            p = d / f"{sample_id}{ext}"
            if p.exists():
                return str(p)
    return None

def load_pil(fp: Optional[str]) -> Image.Image:
    if fp is None:
        return Image.fromarray(np.zeros((384, 384, 3), dtype=np.uint8))
    try:
        return Image.open(fp).convert("RGB")
    except Exception:
        return Image.fromarray(np.zeros((384, 384, 3), dtype=np.uint8))

def _strip_specials(text: str, processor) -> str:
    """Remove padding/special artifacts robustly."""
    if not text:
        return text
    pad_tok = getattr(getattr(processor, "tokenizer", None), "pad_token", None) or "<pad>"
    # common leftovers to scrub
    garbage = [pad_tok, "</s>", "<s>", "<unk>", "[PAD]","<pad>"]
    for g in garbage:
        text = text.replace(g, " ")
    return " ".join(text.split()).strip()

def _safe_get_caption(parsed: dict, task_token: str, processor=None) -> str:
    if not isinstance(parsed, dict):
        return ""
    out = parsed.get(task_token, "")
    if isinstance(out, str):
        return _strip_specials(out, processor)
    if isinstance(out, dict):
        for k in ("caption", "text", "output"):
            v = out.get(k)
            if isinstance(v, str) and v.strip():
                return _strip_specials(v, processor)
    return ""

def load_florence(model_name: str):
    print("[INFO] Loading Florence-2…")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        attn_implementation="eager",   # critical to avoid _supports_sdpa probe
        dtype=DTYPE,
        low_cpu_mem_usage=True,
    ).to(DEVICE).eval()
    # extra safety: disable caches that can break generation on some stacks
    if hasattr(model, "config"):
        try: model.config.use_cache = False
        except Exception: pass
    if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
        try: model.language_model.config.use_cache = False
        except Exception: pass
    print("[INFO] Florence-2 loaded (eager attention).")
    return model, processor

@torch.inference_mode()
def _generate(model, processor, images: List[Image.Image], task_token: str) -> List[str]:
    prompts = [task_token] * len(images)
    inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True).to(DEVICE)
    with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
        out_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=MAX_NEW_TOK,
            early_stopping=False,     # match HF Space default
            do_sample=False,
            num_beams=NUM_BEAMS,
            no_repeat_ngram_size=3,   # typical captioning setting; prevents loops
        )
    texts = processor.batch_decode(out_ids, skip_special_tokens=False)
    outs = []
    for txt, im in zip(texts, images):
        parsed = processor.post_process_generation(
            txt,
            task=task_token,
            image_size=(im.width, im.height)
        )
        outs.append(_safe_get_caption(parsed, task_token, processor))
    return outs

def generate_with_fallback(model, processor, images: List[Image.Image]) -> List[str]:
    caps = _generate(model, processor, images, TASK_MAIN)
    if any(c == "" for c in caps):
        idx = [i for i, c in enumerate(caps) if c == ""]
        for fb in TASK_FALLBKS:
            if not idx:
                break
            sub_imgs = [images[i] for i in idx]
            sub_caps = _generate(model, processor, sub_imgs, fb)
            for k, c in zip(idx, sub_caps):
                if c:
                    caps[k] = c
            idx = [i for i, c in enumerate(caps) if c == ""]
    return caps

def save_progress(df: pd.DataFrame, path: str):
    try:
        df.to_csv(path, index=False)
        print(f"[INFO] ✓ Progress saved → {path}")
    except Exception:
        alt = Path(path).with_suffix(".csv")
        df.to_csv(alt, index=False)
        print(f"[INFO] (Excel engine missing) wrote CSV → {alt}")

# ---------------- Run ----------------
# 1) load df
df = pd.read_csv(XLSX_IN)
if "sample_id" not in df.columns:
    raise ValueError("sample_id column not found.")
sample_ids = df["sample_id"].astype(str).tolist()
print(f"[INFO] Loaded {len(sample_ids)} rows from {XLSX_IN}")

# Prepare/keep existing column (so we can resume)
COL = "florence_more_detailed_caption"
if COL not in df.columns:
    df[COL] = ""

# 2) resolve paths (only for rows missing caption)
need_mask = df[COL].astype(str).str.len().eq(0)
todo_idx = np.flatnonzero(need_mask.values)
print(f"[INFO] Need to caption {len(todo_idx)} / {len(df)} rows.")

img_paths = [None] * len(df)
for i in tqdm(todo_idx, desc="Resolving image paths"):
    img_paths[i] = find_image_path(sample_ids[i])

miss = sum(img_paths[i] is None for i in todo_idx)
if miss:
    print(f"[WARN] Missing images for {miss} rows; those rows will get blank captions.")

# 3) load model
model, processor = load_florence(MODEL_NAME)

# 4) caption in batches
print(f"[INFO] Generating {TASK_MAIN} in batches of {BATCH} …")
batches_done = 0
for start in tqdm(range(0, len(todo_idx), BATCH), desc="Captions"):
    idxs  = todo_idx[start:start+BATCH]
    imgs  = [load_pil(img_paths[i]) for i in idxs]

    try:
        caps = generate_with_fallback(model, processor, imgs)
    except Exception:
        # ultra-robust: per-image fallback if batch fails
        caps = []
        for im in imgs:
            try:
                c = generate_with_fallback(model, processor, [im])[0]
            except Exception:
                c = ""
            caps.append(c)

    # write back + light spot check
    for j, cap in zip(idxs, caps):
        df.at[j, COL] = cap
    print(f"[CAP] {sample_ids[idxs[0]]}: {df.at[idxs[0], COL]}")

    batches_done += 1
    if batches_done % SAVE_EVERY == 0:
        save_progress(df, XLSX_OUT)

# 5) final save
save_progress(df, XLSX_OUT)

# 6) summary
filled = df[COL].astype(str).str.len().gt(0).sum()
print(f"\n✓ STEP 2 COMPLETE")
print(f"✓ Filled {filled}/{len(df)} captions (column: {COL})")
print(f"✓ Output: {XLSX_OUT}")
print(f"\nNext: Run step3_merge_embeddings_and_captions.py")
