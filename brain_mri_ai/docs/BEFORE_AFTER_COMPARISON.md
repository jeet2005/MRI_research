# Quick Reference: Before & After Code Comparisons

## File 1: utils/preprocessing.py

### Change 1: Model-Specific Preprocessing
**BEFORE (BROKEN):**
```python
def _read_and_preprocess(path: 'tf.Tensor', label: 'tf.Tensor', img_size=(224,224), standardize: bool=False):
    """tf.data map function: reads image, decodes, resizes, normalizes."""
    image_contents = tf.io.read_file(path)
    image = tf.image.decode_image(image_contents, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, img_size, method='bilinear')
    image = tf.cast(image, tf.float32) / 255.0
    if standardize:
        image = tf.image.per_image_standardization(image)
    return image, label
```

**AFTER (FIXED):**
```python
def _read_and_preprocess(path: 'tf.Tensor', label: 'tf.Tensor', img_size=(224,224), model_type='efficientnet'):
    """tf.data map function with MODEL-SPECIFIC preprocessing.
    
    CRITICAL: Applies correct preprocessing for each model.
    """
    image_contents = tf.io.read_file(path)
    image = tf.image.decode_image(image_contents, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, img_size, method='bilinear')
    image = tf.cast(image, tf.float32) / 255.0
    
    # Apply model-specific preprocessing ← KEY FIX
    if model_type == 'efficientnet':
        image = tf.keras.applications.efficientnet.preprocess_input(image * 255.0)
    elif model_type == 'resnet50':
        image = tf.keras.applications.resnet50.preprocess_input(image * 255.0)
    elif model_type == 'mobilenet':
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image * 255.0)
    
    return image, label
```

### Change 2: Conservative Medical Imaging Augmentation
**BEFORE (BROKEN - too aggressive):**
```python
def make_keras_augmentation(img_size=(224,224)) -> 'tf.keras.Sequential':
    return tf.keras.Sequential([
        tf.keras.layers.Resizing(img_size[0], img_size[1]),
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.05),              # ±18° - TOO MUCH
        tf.keras.layers.RandomTranslation(0.02, 0.02),    # ±2% - TOO MUCH
        tf.keras.layers.RandomContrast(0.08),             # ±8% - TOO MUCH
    ], name='keras_augmentation')
```

**AFTER (FIXED - conservative for MRI):**
```python
def make_keras_augmentation(img_size=(224,224)) -> 'tf.keras.Sequential':
    """Medical imaging-safe augmentation (conservative to preserve features)."""
    return tf.keras.Sequential([
        tf.keras.layers.Resizing(img_size[0], img_size[1]),
        tf.keras.layers.RandomFlip('horizontal'),        # Safe for brain scans
        tf.keras.layers.RandomRotation(0.03),            # ±10° - small rotations
        tf.keras.layers.RandomTranslation(0.01, 0.01),   # ±1% - minimal translation
        tf.keras.layers.RandomContrast(0.05),            # ±5% - mild contrast
    ], name='keras_augmentation_medical')
```

### Change 3: Fix Augmentation Order
**BEFORE (BROKEN - augment after one-hot):**
```python
def build_tf_dataset(..., one_hot: bool = False) -> 'tf.data.Dataset':
    # ... loading code ...
    
    if one_hot:
        if num_classes is None:
            raise ValueError('num_classes must be provided when one_hot=True')
        ds = ds.map(lambda x, y: (x, tf.one_hot(y, num_classes)), ...)  # ONE-HOT FIRST ✗
    
    if augment:
        augmenter = make_keras_augmentation(img_size=img_size)
        def augment_pair(x, y):
            x = tf.ensure_shape(x, [img_size[0], img_size[1], 3])
            return augmenter(x, training=True), y
        ds = ds.map(augment_pair, num_parallel_calls=AUTOTUNE)  # THEN AUGMENT ✗
    
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds
```

**AFTER (FIXED - augment before one-hot):**
```python
def build_tf_dataset(..., model_type: str = 'efficientnet') -> 'tf.data.Dataset':
    # ... loading code with model_type parameter ...
    
    # IMPORTANT: Augmentation before one-hot encoding ✓
    if augment:
        augmenter = make_keras_augmentation(img_size=img_size)
        def augment_pair(x, y):
            x = tf.ensure_shape(x, [img_size[0], img_size[1], 3])
            return augmenter(x, training=True), y
        ds = ds.map(augment_pair, num_parallel_calls=tf.data.AUTOTUNE)  # AUGMENT FIRST ✓
    
    if one_hot:
        if num_classes is None:
            raise ValueError('num_classes must be provided when one_hot=True')
        ds = ds.map(lambda x, y: (x, tf.one_hot(y, num_classes)), num_parallel_calls=tf.data.AUTOTUNE)  # THEN ONE-HOT ✓
    
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
```

### Change 4: Add Class Distribution Printing
**BEFORE (NO DIAGNOSTICS):**
```python
# No class distribution function
# No way to diagnose imbalance
```

**AFTER (ADDED):**
```python
def print_class_distribution(labels: List[str], classes: List[str] = None):
    """Print class distribution with percentages and class weights."""
    counter = Counter(labels)
    total = len(labels)
    
    print("\n" + "="*60)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("="*60)
    
    if classes is None:
        classes = sorted(counter.keys())
    
    for cls in classes:
        count = counter.get(cls, 0)
        pct = 100.0 * count / total if total > 0 else 0
        print(f"  {cls:20s}: {count:5d} ({pct:5.1f}%)")
    
    # Compute and print class weights
    y_encoded = np.array([classes.index(l) for l in labels])
    weights = compute_class_weight('balanced', classes=np.arange(len(classes)), y=y_encoded)
    
    print("CLASS WEIGHTS (balanced):")
    print("-"*60)
    for i, cls in enumerate(classes):
        print(f"  {cls:20s}: {weights[i]:8.4f}")
    print("-"*60 + "\n")
    
    return {i: float(w) for i, w in enumerate(weights)}
```

---

## File 2: models/model_zoo.py

### Change 1: Improved Model Compilation
**BEFORE (BASIC):**
```python
def compile_model(model: tf.keras.Model, lr: float = 1e-4):
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model
```

**AFTER (ENHANCED):**
```python
def compile_model(model: tf.keras.Model, lr: float = 1e-4):
    """Compile model with proper loss and metrics for multiclass classification.
    
    CRITICAL:
    - categorical_crossentropy for one-hot encoded labels
    - Conservative learning rate for transfer learning
    - Per-class metrics for debugging
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ]
    )
    return model
```

### Change 2: Proper Learning Rates for Transfer Learning
**BEFORE (WRONG - same LR for all):**
```python
def efficientnet_b0(input_shape=(224,224,3), num_classes=4, pretrained=True, freeze_until=None):
    base = tf.keras.applications.EfficientNetB0(...)
    if freeze_until:
        # Unfreeze some layers
        for layer in base.layers[:freeze_until]:
            layer.trainable = False
        for layer in base.layers[freeze_until:]:
            layer.trainable = True
    else:
        base.trainable = False
    
    model = build_classification_head(base, num_classes)
    return compile_model(model)  # Same LR for both cases ✗
```

**AFTER (CORRECT - different LR for frozen vs fine-tune):**
```python
def efficientnet_b0(input_shape=(224,224,3), num_classes=4, pretrained=True, freeze_until=None):
    """EfficientNetB0 with CORRECT transfer learning strategy."""
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet' if pretrained else None,
        input_shape=input_shape
    )
    
    if freeze_until:
        # Fine-tuning: unfreeze last N layers
        for layer in base.layers[:freeze_until]:
            layer.trainable = False
        for layer in base.layers[freeze_until:]:
            layer.trainable = True
        model = build_classification_head(base, num_classes)
        return compile_model(model, lr=1e-5)  # LOWER LR for fine-tuning ✓
    else:
        # Standard transfer learning: freeze entire backbone
        base.trainable = False
        model = build_classification_head(base, num_classes)
        return compile_model(model, lr=1e-4)  # Moderate LR for frozen backbone ✓
```

---

## File 3: scripts/train.py

### Change 1: Add Class Weights to Training
**BEFORE (BROKEN - no class weights):**
```python
def main():
    # ... setup code ...
    
    model = build_model(args.model, input_shape=..., num_classes=num_classes, ...)
    callbacks = get_callbacks(args.output_dir, monitor='val_auc')
    
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, 
                        callbacks=callbacks)  # NO CLASS WEIGHTS ✗
    
    # ... evaluation code ...
```

**AFTER (FIXED - use class weights):**
```python
def main():
    # ... setup code ...
    
    # Print class distribution ✓
    print(f"\n[3/6] Class distribution (TRAINING SET):")
    class_weights_dict = preprocessing.print_class_distribution(train_l, classes)
    
    # ... dataset building ...
    
    model = build_model(args.model, ...)
    callbacks = get_callbacks(args.output_dir, monitor='val_auc')
    
    print(f"Training with class weights: {class_weights_dict}")
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights_dict  # USE CLASS WEIGHTS ✓
    )
    
    # ... evaluation code ...
```

### Change 2: Add Sanity Checks
**BEFORE (NO VALIDATION):**
```python
def main():
    # ... just load and train ...
```

**AFTER (WITH VALIDATION):**
```python
def main():
    # ... load data ...
    
    # SANITY CHECK: Visualize a batch from training data ✓
    print(f"\n[5/6] Sanity checks - visualizing sample batches...")
    sanity_check_path = os.path.join(args.output_dir, 'sanity_check_batch.png')
    preprocessing.visualize_batch_sanity_check(train_ds, classes, num_samples=9, 
                                               save_path=sanity_check_path)
    print(f"  Sanity check visualization saved to {sanity_check_path}")
    
    # ... train model ...
```

### Change 3: Improved Diagnostics Output
**BEFORE (MINIMAL OUTPUT):**
```python
def main():
    # ... code ...
    print('Training and evaluation complete. Outputs saved to', args.output_dir)
```

**AFTER (COMPREHENSIVE OUTPUT):**
```python
def main():
    print("\n" + "="*80)
    print("BRAIN MRI CLASSIFICATION TRAINING PIPELINE")
    print("="*80)
    
    # Print at each step with clear status
    print(f"\n[1/6] Discovering images...")
    print(f"[2/6] Stratified train/val/test split...")
    print(f"[3/6] Class distribution (TRAINING SET):")
    # ... with full stats ...
    
    print(f"\n[4/6] Building TensorFlow datasets with EfficientNet preprocessing...")
    print(f"[5/6] Sanity checks...")
    print(f"[6/6] Building {args.model} model...")
    
    print(f"\nModel architecture:")
    model.summary()
    
    # ... training ...
    
    print("\n" + "="*80)
    print("EVALUATION ON TEST SET")
    print("="*80)
    
    # Print detailed prediction statistics
    print(f"\nPrediction statistics:")
    for i, cls in enumerate(classes):
        count_true = np.sum(np.array(y_true) == i)
        count_pred = np.sum(np.array(y_pred) == i)
        print(f"  {cls:20s}: true={count_true:5d}, predicted={count_pred:5d}")
```

---

## New Files Created

### 1. scripts/debug_pipeline.py
- Comprehensive 5-step validation
- Validates image loading, class balance, model architecture, batches, predictions
- Helps diagnose where problems originate

### 2. docs/PIPELINE_FIXES.md
- Detailed technical documentation of all fixes
- Best practices for medical imaging
- Troubleshooting guide

### 3. docs/COMPLETE_FIX_SUMMARY.md
- Executive summary of all changes
- Expected improvements
- Quick start guide

### 4. run_debug_and_train.bat
- Quick-start script for Windows users
- Runs debug, then training

---

## Summary of Changes

| Component | Before | After | Impact |
|-----------|--------|-------|--------|
| **Preprocessing** | [0,1] normalization | Model-specific [-1,1] | ⭐ CRITICAL |
| **Class Weights** | Not used | Applied in fit() | ⭐ CRITICAL |
| **Augmentation Order** | After one-hot | Before one-hot | ⭐ CRITICAL |
| **Augmentation Strength** | 0.05 rotation | 0.03 rotation | Important |
| **Learning Rates** | Same (1e-4) | Different (1e-4, 1e-5) | Important |
| **Diagnostics** | None | Comprehensive | Important |

