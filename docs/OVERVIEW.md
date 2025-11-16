# Documentation Index

## Getting Started

### For Training

1. **[Data Preprocessing Pipeline](DATA_PREPROCESSING_PIPELINE.md)** - Prepare your data (Steps 1-5)
2. **[Large Encoder Training Guide](LARGE_ENCODER_TRAINING_GUIDE.md)** - Train the price prediction model
3. **[Large Encoder Testing Guide](LARGE_ENCODER_TESTING_GUIDE.md)** - Generate predictions on test data

### Understanding the Model

- **[Why Large Encoder?](WHY_LARGE_ENCODER.md)** - Design decisions and rationale
- **[Complete Pipeline Guide](COMPLETE_PIPELINE_GUIDE.md)** - End-to-end workflow
- **[Visual Guide](PIPELINE_VISUAL_GUIDE.md)** - Diagrams and flowcharts

## Quick Start

### Step 1: Preprocess Data

```bash
cd src/datapreprocessing
python step1_generate_image_embeddings.py
python step2_generate_florence_captions.py
python step3_clean_and_extract_features.py
python step4_data_integrity_check.py
python step5_merge_florence_with_catalog.py
```

### Step 2: Train Model

```bash
cd ../LargeTextEncoder
python training.py
```

### Step 3: Generate Predictions

```bash
python inference.py
```

## File Structure

```
docs/
├── README.md (this file)
├── DATA_PREPROCESSING_PIPELINE.md
├── LARGE_ENCODER_TRAINING_GUIDE.md
├── LARGE_ENCODER_TESTING_GUIDE.md
├── WHY_LARGE_ENCODER.md
├── COMPLETE_PIPELINE_GUIDE.md
└── PIPELINE_VISUAL_GUIDE.md

src/
├── datapreprocessing/
│   ├── step1_generate_image_embeddings.py
│   ├── step2_generate_florence_captions.py
│   ├── step3_clean_and_extract_features.py
│   ├── step4_data_integrity_check.py
│   └── step5_merge_florence_with_catalog.py
│
├── LargeTextEncoder/
│   ├── training.py
│   ├── inference.py
│   └── notebooks/
│       └── large.ipynb
│
└── constants/
    └── unit2id.json
```

## Document Descriptions

### [DATA_PREPROCESSING_PIPELINE.md](DATA_PREPROCESSING_PIPELINE.md)

Complete guide to preprocessing raw data into training-ready format:

- Image embedding generation (EfficientNet-B4)
- Florence caption generation
- Catalog cleaning and feature extraction
- Data validation
- Merging all components

### [LARGE_ENCODER_TRAINING_GUIDE.md](LARGE_ENCODER_TRAINING_GUIDE.md)

Instructions for training the E5-Large price prediction model:

- Configuration parameters
- Training process
- Output files
- Troubleshooting

### [LARGE_ENCODER_TESTING_GUIDE.md](LARGE_ENCODER_TESTING_GUIDE.md)

Guide for generating predictions on test data:

- Input requirements
- Inference process
- Output format
- Handling unknown units

### [WHY_LARGE_ENCODER.md](WHY_LARGE_ENCODER.md)

Explanation of design decisions:

- Why text-dominant architecture
- Why late fusion with gating
- Why E5-Large-v2 encoder
- Why no log transforms
- Architecture trade-offs

### [COMPLETE_PIPELINE_GUIDE.md](COMPLETE_PIPELINE_GUIDE.md)

End-to-end workflow from raw data to predictions

### [PIPELINE_VISUAL_GUIDE.md](PIPELINE_VISUAL_GUIDE.md)

Visual diagrams of the entire pipeline

## Model Architecture

```
price = price_text + gate * delta_price

TextTower (Main):
  E5-Large-v2 → text features → price_text

ImageTower (Residual):
  EfficientNet-B4 → image features → delta_price

GatedFusion:
  Learned gate ∈ [0,1] balances contributions
```

## Key Features

- **Text-dominant**: E5-Large-v2 encoder handles product descriptions
- **Image residual**: EfficientNet-B4 provides visual corrections
- **Gated fusion**: Model learns when to trust each modality
- **Unit-aware**: Learns unit-specific value scaling
- **Direct SMAPE**: Optimizes deployment metric
- **Mixed precision**: FP16 encoders + Float64 heads

## Dependencies

```bash
pip install torch transformers
pip install pandas numpy scikit-learn matplotlib
pip install timm Pillow  # for preprocessing
```

## Support

For detailed information on each component, refer to the individual documentation files listed above.
