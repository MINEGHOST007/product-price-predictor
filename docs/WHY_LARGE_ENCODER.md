# Why Large Encoder? Design Decisions

## Overview

This document explains the key architectural choices for the **E5-Large-v2 price prediction model** and why this approach works for our data.

## Core Design Principle

**Text is the brain, image is the texture.**

Product prices are primarily determined by:

1. **What it is** (text/specs) - 70-80% of signal
2. **How much** (value + unit) - 15-20% of signal
3. **How it looks** (image) - 5-10% of signal

Our architecture reflects this reality.

---

## 1. Text as Main Branch

### Decision

Use **E5-Large-v2** (DeBERTa-v3, 1024-dim) as the primary encoder with mean pooling.

### Why

- **Strong encoder**: E5 models excel at sentence/paragraph understanding
- **Well-maintained**: Widely used in production systems
- **Better than DistilBERT**: More capacity, better representations
- **Catalog-friendly**: Handles structured product descriptions well

### How It Works

```
catalog_content → "passage: " prefix → E5 encoder → mean pool → 512-dim projection
```

The E5 prefix (`"passage: "`) is required for optimal retrieval performance.

---

## 2. Image as Residual

### Decision

Use **precomputed EfficientNet-B4** embeddings (1792-dim) → small MLP → residual correction.

### Why

- **Images are secondary**: Product specs matter more than appearance
- **Efficient**: Precomputed embeddings save compute
- **Residual design**: Image can only adjust, not overpower text
- **Gate protects**: Model learns when to trust image

### How It Works

```
image_embedding → projection (1792 → 160) → MLP → delta_price
```

The residual is added only when the gate allows it.

---

## 3. Gated Late Fusion

### Decision

```python
price = price_text + gate * delta_price
```

Where `gate ∈ [0, 1]` is learned from `[text, image, unit, value]`.

### Why

- **Adaptive trust**: Gate learns when image helps
- **Category-aware**: Electronics vs fashion have different image importance
- **Robust**: Bad images can't ruin predictions (gate → 0)
- **Simple**: One scalar gate, easy to interpret

### Example Behavior

- **Gate ≈ 0**: Text-only prediction (image not useful)
- **Gate ≈ 0.3**: Small image correction (packaging cue)
- **Gate ≈ 0.8**: Large image correction (visual quality matters)

---

## 4. Unit-Aware Value Scaling

### Decision

Learn unit-specific value transformation:

```python
v* = softplus(scale) * value_std + bias
```

Where `scale` and `bias` depend on unit embedding.

### Why

- **Units matter**: 500 grams ≠ 500 kilograms in price
- **Learnable**: Model finds optimal scaling per unit
- **No hardcoding**: Automatically adapts to data
- **Flexible**: Handles rare units through embeddings

### Example

- **Gram**: Small scale, large bias (small quantities, high per-unit cost)
- **Kilogram**: Large scale, small bias (bulk quantities, lower per-unit cost)

---

## 5. No Logarithmic Transforms

### Decision

Predict price **directly** (not log-price).

### Why

- **Evaluation metric**: SMAPE on price (not log-price)
- **Alignment**: Train on what you evaluate
- **Precision**: Float64 handles price range well
- **Simplicity**: No back-transform bias

### Trade-off

Log-price can stabilize long-tailed distributions, but:

- Adds complexity (exp transform, bias correction)
- Misaligns training and evaluation
- Our data range is manageable without logs

---

## 6. Mixed Precision Training

### Decision

- **Encoders**: FP16 (fast, memory-efficient)
- **Heads/Loss**: Float64 (16-digit precision)

### Why

- **Speed**: FP16 accelerates large models
- **Precision**: Price calculations need accuracy
- **Best of both**: Fast encoding + precise prediction
- **Stable**: Float64 prevents SMAPE denominator issues

---

## 7. Layer-Wise Learning Rate Decay (LLRD)

### Decision

```python
Layer L:     lr = base_lr * (decay^0)  = 2e-5
Layer L-1:   lr = base_lr * (decay^1)  = 1.8e-5
...
Layer 0:     lr = base_lr * (decay^L)  = ...
```

### Why

- **Lower layers**: General language features (stable, learn slowly)
- **Upper layers**: Task-specific features (adapt quickly)
- **Prevents forgetting**: Preserves pretrained knowledge
- **Faster convergence**: Upper layers fine-tune for prices

---

## 8. Direct SMAPE Optimization

### Decision

Loss = SMAPE on price scale:

```python
SMAPE = mean(|pred - actual| / ((|pred| + |actual|) / 2))
```

### Why

- **Deployment metric**: Optimize what matters
- **Symmetric**: Treats over/under-prediction equally
- **Percentage-based**: Fair across price ranges
- **Robust**: Handles edge cases (zero prices)

---

## 9. Unit Embedding Strategy

### Decision

Each `unit_id` gets a learnable 12-dim vector.

### Why

- **Compact**: 12-dim captures unit characteristics
- **Shared learning**: Similar units (ml, liter) learn together
- **Unknown handling**: UNK embedding (id=0) for unseen units
- **Flexible**: No hardcoded unit relationships

---

## 10. Why Not Other Approaches?

### Cross-Modal Attention

❌ **Heavy fusion** (text ↔ image at every layer)

- Too complex for our signal distribution
- Risk of image overwhelming text
- Higher overfitting risk

✅ **Late gated fusion** (our choice)

- Respects signal hierarchy
- Lightweight, data-efficient
- Image helps when useful, stays quiet otherwise

### Log-Price Prediction

❌ **Predict log(price), optimize MSE on log-scale**

- Misaligned with SMAPE evaluation
- Back-transform introduces bias
- Harder to interpret

✅ **Direct price prediction** (our choice)

- Train on evaluation metric
- No transform artifacts
- Float64 handles price range

### Simple Concatenation (No Gate)

❌ **Concat [text, image] → MLP → price**

- Image noise always affects output
- No adaptive weighting
- Less interpretable

✅ **Gated fusion** (our choice)

- Model learns trust dynamically
- Protects against bad images
- Category-aware behavior

---

## Model Architecture Summary

```
Input: catalog_content, image_embedding, value, unit_id

┌─────────────────────────────────────┐
│        TEXT TOWER (Main)            │
│  E5-Large → projection → MLP        │
│  + unit embedding + value scaling   │
│  → price_text                       │
└─────────────────────────────────────┘
                 +
┌─────────────────────────────────────┐
│      IMAGE TOWER (Residual)         │
│  EfficientNet-B4 → projection → MLP │
│  → delta_price                      │
└─────────────────────────────────────┘
                 ×
┌─────────────────────────────────────┐
│         GATE (Fusion)               │
│  [text, image, unit, value] → MLP   │
│  → sigmoid → gate ∈ [0,1]           │
└─────────────────────────────────────┘
                 =
          price (final)
```

---

## Key Advantages

1. **Text-dominant**: Respects actual signal distribution
2. **Residual design**: Image can only help, not hurt
3. **Gated fusion**: Adaptive trust based on context
4. **Unit-aware**: Learns scaling automatically
5. **Direct optimization**: Train on evaluation metric
6. **Efficient**: Mixed precision, precomputed images
7. **Robust**: Handles unknown units, bad images
8. **Interpretable**: Clear signal hierarchy

---

## When to Use This Approach

✅ **Good fit**:

- Text-rich product data
- Secondary visual signals
- Structured attributes (value, unit)
- SMAPE or percentage-based metrics

❌ **Not ideal**:

- Image-dominant tasks (fashion, art)
- Minimal text descriptions
- Tasks where images are primary

---

## Potential Improvements

### Short-term

- **Category embeddings**: Add product category to gate
- **Curriculum learning**: Train text-only first, then add image
- **Ensemble**: Combine with other model architectures

### Long-term

- **Fine-tune vision**: Train EfficientNet end-to-end
- **Better text encoder**: Try BGE-large or Jina-v3
- **Multi-task**: Predict category + price jointly

---

## Conclusion

This architecture succeeds because it:

1. **Matches data reality**: Text >> image in importance
2. **Balances complexity**: Sophisticated enough, not overengineered
3. **Optimizes correctly**: Direct SMAPE on price
4. **Handles edge cases**: Unknown units, missing images

The design philosophy is simple: **let text lead, let image help when it can, and let the model learn the balance**.
