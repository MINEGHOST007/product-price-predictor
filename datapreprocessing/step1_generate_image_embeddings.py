"""
================================================================================
STEP 1: Generate Image Embeddings using EfficientNet-B4
================================================================================

PURPOSE:
--------
Converts downloaded product images into fixed-length numerical embeddings (vectors)
using a pre-trained EfficientNet-B4 model. These embeddings capture visual features
that will be used later for price prediction.

EXPECTED INPUT:
--------------
1. IMAGE_DIR: Folder containing product images
   - File naming: <sample_id>.jpg (e.g., "12345.jpg")
   - Format: JPG images of products
   - Location: ../images_train/ or ../images_test/

INPUT DATA DETAILS:
------------------
- Images should be downloaded from the image URLs in the original train.csv/test.csv
- Each image filename should match its sample_id
- Missing/corrupted images will be replaced with zero vectors

EXPECTED OUTPUT:
---------------
CSV file with columns:
- sample_id: Unique identifier matching the image filename (without extension)
- image_content: JSON string containing 1792-dimensional embedding vector from EfficientNet-B4

OUTPUT FILE:
-----------
- For training: efnb4_embeddings_train.csv
- For testing: efnb4_embeddings_test.csv

ALGORITHM:
---------
1. EfficientNet-B4 (TensorFlow Noisy Student variant)
2. Pre-trained on ImageNet
3. Output: 1792-dimensional feature vector per image
4. Preprocessing: Center crop, resize to 380x380, normalize with ImageNet stats

NEXT STEP:
---------
Run step2_generate_florence_captions.py to generate text captions from the same images.

NOTES:
------
- Uses GPU if available (CUDA), otherwise CPU
- Batch processing for efficiency (default: 128 images per batch)
- Progress bar shows processing status
- Output embeddings are in JSON format for easy merging later

================================================================================
"""

# --- CONFIG ---
IMAGE_DIR = "../images_test"                # folder with <sample_id>.jpg
OUT_PATH  = "efnb4_embeddings_test.csv"
DEVICE    = "cuda"                  # "cuda" if you have GPU, else "cpu"
BATCH     = 128
MODE      = "json"                  # "json" (one cell per image) or "flat128"

import os, json, numpy as np, pandas as pd
from pathlib import Path
from tqdm import tqdm
import cv2
import torch
import timm

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def load_and_preprocess(fp: str, size: int = 380) -> np.ndarray:
    img = cv2.imread(fp, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((size, size, 3), dtype=np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = min(h, w); y0 = (h - s)//2; x0 = (w - s)//2
    img = img[y0:y0+s, x0:x0+s]
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img.transpose(2, 0, 1)  # CHW

# 1) list files
img_dir = Path(IMAGE_DIR)
files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() == ".jpg"])
sample_ids = [p.stem for p in files]
paths = [str(p) for p in files]
print(f"Found {len(paths)} images.")

# 2) model
device = DEVICE if torch.cuda.is_available() or DEVICE == "cpu" else "cpu"
model = timm.create_model("tf_efficientnet_b4_ns", pretrained=True, num_classes=0, global_pool="avg")
model.eval().to(device)

# 3) embed
feats = []
for i in tqdm(range(0, len(paths), BATCH), desc="Embedding"):
    chunk = paths[i:i+BATCH]
    arr = np.stack([load_and_preprocess(fp) for fp in chunk])  # [B,3,380,380]
    ten = torch.from_numpy(arr).to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda" if device=="cuda" else "cpu", enabled=(device=="cuda")):
        emb = model(ten)  # [B, 1792]
    feats.append(emb.detach().cpu().numpy())
feats = np.vstack(feats)  # [N, 1792]

# 4) build DataFrame
if MODE == "json":
    image_content = [json.dumps(v.tolist()) for v in feats]
    df = pd.DataFrame({"sample_id": sample_ids, "image_content": image_content})
else:  # flat128
    k = 128
    df = pd.DataFrame({"sample_id": sample_ids})
    for i in range(k):
        df[f"efnb4_{i}"] = feats[:, i].astype(np.float32)

# 5) save
if OUT_PATH.lower().endswith(".xlsx"):
    try:
        df.to_excel(OUT_PATH, index=False)
        print("Wrote Excel ->", OUT_PATH)
    except Exception as e:
        alt = Path(OUT_PATH).with_suffix(".csv")
        df.to_csv(alt, index=False)
        print(f"openpyxl/xlsxwriter missing; wrote CSV -> {alt}")
else:
    df.to_csv(OUT_PATH, index=False)
    print("Wrote CSV ->", OUT_PATH)

print(f"\n✓ STEP 1 COMPLETE")
print(f"✓ Generated embeddings for {len(df)} images")
print(f"✓ Output: {OUT_PATH}")
print(f"\nNext: Run step2_generate_florence_captions.py")
