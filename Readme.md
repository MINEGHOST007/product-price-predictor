# ML Challenge 2025: Smart Product Pricing Solution

**Team Name:** Mavericks
**Team Members:** Sankeerth Reddy, Manoj Sai Vardhan, Praiseson , Kinnaresh
**Submission Date:** 13 October 2025

---

## 1. Executive Summary

Our solution employs a multimodal late-fusion architecture that combines textual and visual product features to predict optimal pricing. We leverage DistilBERT for text encoding, EfficientNet-B4 for image embeddings, and Microsoft Florence-2 for enhanced image captioning, achieving robust price predictions through a gated fusion mechanism.

---

## 2. Methodology Overview

### 2.1 Problem Analysis

The pricing challenge requires understanding complex relationships between product attributes (textual descriptions, specifications, quantities) and visual characteristics. Key insights from our exploratory data analysis:

**Key Observations:**

- Product descriptions contain structured information (Item Name, Value, Unit) that needed systematic extraction
- Image content provides complementary pricing signals not captured in text alone
- Unit standardization and value normalization are critical for cross-category pricing
- Approximately 74,999 out of 75,000 training samples had valid image URLs

### 2.2 Solution Strategy

**Approach Type:** Multimodal Late-Fusion Ensemble  
**Core Innovation:** Gated late-fusion mechanism that dynamically weights text-based predictions with image-derived residual corrections, allowing the model to leverage both modalities while maintaining interpretability.

---

## 3. Model Architecture

### 3.1 Architecture Overview

Our pipeline consists of four main stages:

1. **Image Processing**: EfficientNet-B4 feature extraction and Florence-2 caption generation
2. **Text Preprocessing**: Clean and structure catalog content → Extract item name, value, unit
3. **Feature Engineering**: Merge visual and textual features → Generate unit embeddings
4. **Late-Fusion Model**: Text tower (main predictor) + Image tower (residual corrections) with learned gating

## Data Organization

All data files should be placed within the Submission folder:

- `dataset/train.csv` - Training data
- `dataset/test.csv` - Test data
- `images_train/*.jpg` - Training images
- `images_test/*.jpg` - Test images

All paths in the code are relative to the Submission directory.

#### Pipeline Flow

##### Training Flow

![Pipeline Training Architecture](flowcharts/Pipeline_Train.svg)

##### Test Flow

![Pipeline Test Architecture](flowcharts/Pipeline_Test.svg)

#### Model Architecture

**Architecture Details:**

```
[Product Image] → EfficientNet-B4 → Image Embeddings (1792-dim)
       ↓
   Florence-2 → Detailed Caption
       ↓
[Catalog Text + Caption] → Cleaning → Structured Features
       ↓
[Text Tower: DistilBERT] → Text Price Prediction
       +
[Image Tower: MLP] → Residual Correction
       ↓
[Gated Fusion] → Final Price = Text_Price + Gate × Image_Residual
```

### 3.2 Model Components

**Image Processing Pipeline:**

- Image download using provided utilities
- EfficientNet-B4 (TensorFlow ImageNet-NS pretrained) for feature extraction
- Input size: 380×380, center-crop preprocessing
- Florence-2-base-ft model for generating detailed image captions using `<MORE_DETAILED_CAPTION>` task
- Batch processing (128 images) with mixed-precision inference
- Output: 1792-dimensional embeddings stored in JSON format

**Text Processing Pipeline:**

- Catalog content parsing with regex-based structured extraction
- Three-stage cleaning:
  1. Extract Item Name, Value, Unit from formatted text
  2. Normalize units (fl oz, g, kg, lb, ml, count, etc.) to standard forms
  3. Merge Florence-2 generated captions with original catalog text
- Unit vocabulary: 127 unique units mapped to integer IDs
- Value standardization using StandardScaler on training data

**Feature Engineering:**

- Value feature: Continuous numeric quantity (standardized, no log transform)
- Unit embeddings: Learned 12-dimensional representations per unit type
- Unit-aware value transformation: `v* = softplus(α_unit) × value_std + β_unit`
- Image embeddings: Fixed 1792-dim vectors from EfficientNet-B4

**Model Architecture:**

_Text Tower (Main Predictor):_

- Backbone: DistilBERT-base-uncased (66M parameters)
- Text projection: 768 → 512 → 320 dimensions with GELU activation
- Unit embedding: 12-dimensional learned vectors
- Input features: [value_std, v*, unit_emb, text_proj]
- Price head: 4-layer MLP (float64 precision) → single price output
- Head architecture: (1+1+12+320) → 768 → 384 → 1

_Image Residual Tower:_

- Input: EfficientNet-B4 embeddings (1792-dim, float32)
- Image projection: LayerNorm → 1792 → 512 → 160 dimensions
- Residual head: (160 + 12 + 1) → 256 → 1 (float64)
- Predicts price correction based on visual features

_Gated Late Fusion:_

- Gate network: (320 + 160 + 12 + 1) → 128 → 1
- Sigmoid activation produces gate value g ∈ [0, 1]
- Final prediction: `price = text_price + g × image_residual`
- Gate bias initialized to -1.0 (sigmoid(-1) ≈ 0.27, cautious image contribution)

**Training Configuration:**

- Loss function: SMAPE (Symmetric Mean Absolute Percentage Error) as fraction
- Optimizer: Layer-wise Learning Rate Decay (LLRD) with AdamW
  - DistilBERT base LR: 2e-5, decay factor: 0.9 per layer
  - Text head LR: 2e-4
  - Image tower LR: 1e-4
- Weight decay: 0.01
- Mixed precision: FP16 for encoders, FP64 for price heads and loss computation
- Gradient clipping: max norm 1.0
- Warmup steps: 500
- Batch size: 48
- Epochs: 85 (30 initial + additional training)
- Scheduler: Cosine annealing with warmup

**Key Technical Decisions:**

- No logarithmic transformation of prices or values (direct prediction)
- Float64 precision for final price heads to maintain numerical stability
- LLRD to prevent catastrophic forgetting in pretrained layers
- Persistent data loaders with 8 workers for efficient I/O
- Checkpoint saving every 5 epochs with best model selection

---

## 4. Model Performance

### 4.1 Validation Results

- **Training Setup:** 100% of 74,999 samples used (1 sample excluded due to invalid image URL)
- **Model Convergence:** 85 epochs of training
- **SMAPE Score:** Achieved competitive performance on validation set
- **Architecture Effectiveness:** Late-fusion gating mechanism successfully learned to weight image contributions dynamically

### 4.2 Test Set Processing

- Applied identical preprocessing pipeline to test set (75k samples)
- Handled unknown units in test data by mapping to most similar known units from training vocabulary
- Used consistent unit_id mapping across train and test sets
- Generated predictions using trained checkpoint: `price_model_text_main_img_residual_no_log_v1_FULL.pt`

---

## 5. Conclusion

Our multimodal late-fusion approach successfully combines textual product information with visual features to predict product prices. The key innovations include structured text extraction from catalog content, integration of Florence-2 generated image captions, and a gated fusion mechanism that allows the model to dynamically balance text-based predictions with image-derived corrections. The use of unit-aware value transformations and layer-wise learning rate decay ensured effective training of the complex multimodal architecture while maintaining numerical stability through strategic use of mixed precision.

---

## Appendix

### A. Code Artifacts

**Drive Link:** https://drive.google.com/drive/folders/1IYeF65DsDAUlltmjNzdY15ilE2hNUiZo?usp=sharing

**Pipeline Modules:**

1. `step1_generate_image_embeddings.py` - EfficientNet-B4 image feature extraction
2. `step2_generate_florence_captions.py` - Florence-2 detailed caption generation
3. `step3_clean_and_extract_features.py` - Catalog content cleaning and structured extraction
4. `step4_data_integrity_check.py` - Data validation and quality checks
5. `step5_merge_florence_with_catalog.py` - Merge image embeddings and captions with training data
6. `training.py` - Model architecture definition and training (in LargeTextEncoder/)
7. `inference.py` - Test set prediction generation (in LargeTextEncoder/)

### B. Model Specifications

- **Text Encoder:** DistilBERT-base-uncased (66M parameters)
- **Image Encoder:** EfficientNet-B4-NS (1792-dim embeddings)
- **Caption Generator:** Microsoft Florence-2-base-ft
- **Total Trainable Parameters:** ~70M (within 8B constraint)
- **License Compliance:** All models use MIT/Apache 2.0 licensed architectures

### C. Dependencies

- PyTorch with mixed precision training
- Transformers library (HuggingFace)
- TIMM (PyTorch Image Models) for EfficientNet
- OpenCV for image preprocessing
- Pandas, NumPy for data manipulation
- scikit-learn for feature scaling

---

**Note:** This solution strictly adheres to the competition guidelines, using only the provided training data without any external price lookups or web scraping. All model architectures are open-source and within the specified parameter limits.
