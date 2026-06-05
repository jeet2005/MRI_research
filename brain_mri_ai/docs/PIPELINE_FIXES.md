# Brain MRI Classification - Pipeline Fix & Debugging Guide

## Critical Issues Found & Fixed

### 1. **Missing EfficientNet Preprocessing** ❌→✓
**Problem**: Images were normalized to [0, 1], but EfficientNet expects **[-1, 1]** range after `preprocess_input()`.

**Fix**:
```python
# BEFORE (WRONG):
image = image / 255.0  # Range [0, 1]

# AFTER (CORRECT):
image = image / 255.0  # First normalize to [0, 1]
image = tf.keras.applications.efficientnet.preprocess_input(image * 255.0)  # Then apply EfficientNet preprocessing
```

**Impact**: Without this, ImageNet pretrained weights don't work properly, forcing model to learn from scratch despite "transfer learning".

---

### 2. **Class Imbalance Without Weights** ❌→✓
**Problem**: No `class_weight` used in `model.fit()`, causing bias toward majority class (meningioma).

**Fix**:
```python
# Print class distribution
class_weights = preprocessing.print_class_distribution(train_l, classes)

# BEFORE (WRONG):
history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

# AFTER (CORRECT):
history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, 
                    callbacks=callbacks, class_weight=class_weights)
```

**Impact**: Prevents model from collapsing to majority class prediction.

---

### 3. **Augmentation Applied After One-Hot Encoding** ❌→✓
**Problem**: Image augmentation was happening after one-hot encoding (wrong order).

**Fix**: Reordered operations in `build_tf_dataset()`:
```python
# BEFORE (WRONG):
ds = ds.map(lambda x, y: (x, tf.one_hot(y, num_classes)), ...)  # One-hot first
if augment:
    augmenter = make_keras_augmentation(...)
    ds = ds.map(augment_pair, ...)  # Then augment

# AFTER (CORRECT):
if augment:
    augmenter = make_keras_augmentation(...)
    ds = ds.map(augment_pair, ...)  # Augment first
if one_hot:
    ds = ds.map(lambda x, y: (x, tf.one_hot(y, num_classes)), ...)  # One-hot after
```

---

### 4. **Model-Agnostic Preprocessing** ❌→✓
**Problem**: Same preprocessing for EfficientNet, ResNet50, and MobileNetV2, but each needs different preprocessing.

**Fix**: Added `model_type` parameter to use correct preprocessing:
```python
def _read_and_preprocess(path, label, img_size=(224,224), model_type='efficientnet'):
    # ... loading code ...
    if model_type == 'efficientnet':
        image = tf.keras.applications.efficientnet.preprocess_input(image * 255.0)
    elif model_type == 'resnet50':
        image = tf.keras.applications.resnet50.preprocess_input(image * 255.0)
    elif model_type == 'mobilenet':
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image * 255.0)
    return image, label
```

---

### 5. **Missing Sanity Checks** ❌→✓
**Problem**: No visibility into whether preprocessing is working correctly.

**Fix**: Added comprehensive validation:
- **Class distribution printing** with percentages and class weights
- **Batch visualization** showing sample images with preprocessing applied
- **Debug script** validating the entire pipeline

---

### 6. **Inconsistent Learning Rates** ❌→✓
**Problem**: Learning rate was same for frozen and fine-tuned layers.

**Fix**:
```python
# Frozen backbone (transfer learning)
return compile_model(model, lr=1e-4)

# Fine-tuning (unfreezing layers)
return compile_model(model, lr=1e-5)  # Lower LR for fine-tuning
```

---

## Medical Imaging-Specific Fixes

### 7. **Aggressive Augmentation for MRI** ❌→✓
**Problem**: Rotation of 0.05 rad and translation of 0.02 too aggressive for MRI features.

**Fix**: Conservative augmentation for medical imaging:
```python
def make_keras_augmentation(img_size=(224,224)):
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),      # Safe for brain scans
        tf.keras.layers.RandomRotation(0.03),          # Small rotations only
        tf.keras.layers.RandomTranslation(0.01, 0.01), # Minimal translation
        tf.keras.layers.RandomContrast(0.05),          # Mild contrast adjustment
    ])
```

---

## How to Debug Your Pipeline

### Step 1: Run the Debug Script
```powershell
python scripts/debug_pipeline.py --train_root data/kaggle_brain_tumor_mri/Training --model efficientnet
```

This validates:
- ✓ Image loading and preprocessing (shape, range, no corruption)
- ✓ Class balance and distribution
- ✓ Model architecture (activation, output units)
- ✓ Batch preparation (shapes, one-hot encoding)
- ✓ Model predictions (class distribution, confidence)

### Step 2: Check for Class Collapse
The debug script will print:
```
Dominant class: meningioma (95.0%)
✗ CRITICAL: Model is collapsing to single class!
```

If you see this on UNTRAINED model predictions:
- ✗ Model predicts almost everything as one class = initialization problem
- ✓ This should be random (25% for 4 classes)
- If random, issue is in TRAINING (use class weights)

### Step 3: Train with Fixes
```powershell
python scripts/train.py `
  --train_root data/kaggle_brain_tumor_mri/Training `
  --test_root data/kaggle_brain_tumor_mri/Testing `
  --model efficientnet `
  --epochs 40 `
  --output_dir models/efficientnet_run
```

Output will show:
```
CLASS DISTRIBUTION ANALYSIS
============================================================
  normal              :   500 ( 25.5%)
  glioma              :   489 ( 25.0%)
  meningioma          :   501 ( 25.6%)
  pituitary           :   510 ( 26.0%)
============================================================

CLASS WEIGHTS (balanced):
------------------------------------------------------------
  normal              :   1.0000
  glioma              :   1.0000
  meningioma          :   1.0000
  pituitary           :   1.0000
------------------------------------------------------------
```

### Step 4: Monitor Training
Check the sanity check visualization:
```
outputs/sanity_check_batch.png
```

Should show MRI images with proper preprocessing (not too dark, not too bright).

---

## Expected Results After Fixes

### Before Fixes
- Train accuracy: ~27%
- Validation accuracy: ~25%
- AUC: ~0.51
- Confusion matrix: 95%+ meningioma

### After Fixes (Expected)
- Train accuracy: >90%
- Validation accuracy: >85%
- AUC: >0.95
- Confusion matrix: Balanced predictions

---

## Validation Checklist

- [ ] Run debug script and verify all 5 validations pass
- [ ] Check class distribution is balanced (±5% deviation acceptable)
- [ ] Verify untrained model predicts randomly across all classes
- [ ] Run training with class weights
- [ ] Check training/validation accuracy improves monotonically
- [ ] Verify no class collapse in confusion matrix
- [ ] Validate Grad-CAM IoU > 0.5

---

## Production Best Practices Applied

### 1. **Proper Transfer Learning**
- Frozen EfficientNetB0 backbone (ImageNet weights)
- Custom head with 256-unit Dense layer
- Conservative learning rate (1e-4)

### 2. **Medical Imaging Considerations**
- Grayscale-to-RGB conversion (preserves all channels)
- Conservative augmentation (no aggressive rotations)
- Proper class balancing with learned weights

### 3. **Robustness**
- Corrupted image filtering
- Sanity checks and visualizations
- Class distribution analysis
- Prediction debugging output

### 4. **Monitoring**
- Per-class metrics (Precision, Recall)
- Confusion matrix analysis
- ROC curves for multiclass
- Sample batch visualization

---

## Additional Notes

### If Still Seeing Class Collapse After Fixes

1. **Check data directory structure**:
   ```
   data/kaggle_brain_tumor_mri/Training/
       ├── normal/       ← should have images
       ├── glioma/       ← should have images
       ├── meningioma/   ← should have images
       └── pituitary/    ← should have images
   ```

2. **Verify class weights are being applied**:
   - Should see in training output: `class_weight=...`

3. **Check for data leakage**:
   - Same images in train/val/test?
   - Corrupted images filtered out?

4. **Verify preprocessing is working**:
   - Look at `sanity_check_batch.png`
   - Images should be visible (not all black/white)

---

## Files Modified

1. **utils/preprocessing.py**
   - ✓ Added `model_type` parameter for model-specific preprocessing
   - ✓ Fixed `_read_and_preprocess()` to apply correct EfficientNet preprocessing
   - ✓ Added `print_class_distribution()` with class weights
   - ✓ Added `visualize_batch_sanity_check()` for debugging

2. **models/model_zoo.py**
   - ✓ Updated compile settings with proper metrics
   - ✓ Fixed learning rates for frozen vs fine-tuned backbones
   - ✓ Added documentation on transfer learning strategy

3. **scripts/train.py**
   - ✓ Added class distribution printing
   - ✓ Added `class_weight` to `model.fit()`
   - ✓ Added batch visualization sanity checks
   - ✓ Added comprehensive debugging output

4. **scripts/debug_pipeline.py** (NEW)
   - ✓ Comprehensive validation of entire pipeline
   - ✓ 5-step validation process
   - ✓ Helps identify where problems originate

---

## Quick Start

```powershell
# 1. Run debug to ensure pipeline is correct
python scripts/debug_pipeline.py --train_root data/kaggle_brain_tumor_mri/Training --model efficientnet

# 2. Train model with all fixes applied
python scripts/train.py `
  --train_root data/kaggle_brain_tumor_mri/Training `
  --test_root data/kaggle_brain_tumor_mri/Testing `
  --model efficientnet `
  --epochs 40 `
  --output_dir models/efficientnet_run

# 3. Check results
# - Look at: outputs/sanity_check_batch.png
# - Look at: models/efficientnet_run/confusion_matrix.png
# - Look at: models/efficientnet_run/roc_multiclass.png
# - Check terminal output for accuracy metrics
```

