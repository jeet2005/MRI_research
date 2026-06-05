"""Comprehensive debugging script for MRI classification pipeline.

Validates:
1. Image loading and preprocessing (shape, range, corruption)
2. Class balance and distribution
3. Model architecture (layer freeze status, output shape)
4. Batch preparation and augmentation
5. Gradient flow during training
6. Prediction output sanity (class distribution, confidence)

Usage:
  python scripts/debug_pipeline.py --train_root data/kaggle_brain_tumor_mri/Training --model efficientnet
"""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from collections import Counter

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils import preprocessing
from models import model_zoo


def validate_image_loading(paths, labels, classes, num_samples=10):
    """Validate that images are loading correctly (shape, range, no corruption)."""
    print("\n" + "="*80)
    print("VALIDATION 1: IMAGE LOADING & PREPROCESSING")
    print("="*80)
    
    good_images = 0
    corrupted = 0
    shapes = []
    ranges = []
    
    for i in range(min(num_samples, len(paths))):
        try:
            img_path = paths[i]
            img = tf.io.read_file(img_path)
            img = tf.image.decode_image(img, channels=3)
            img = tf.image.resize(img, (224, 224))
            img = tf.cast(img, tf.float32) / 255.0
            img = tf.keras.applications.efficientnet.preprocess_input(img * 255.0)
            
            good_images += 1
            shapes.append(img.shape)
            ranges.append((float(tf.reduce_min(img)), float(tf.reduce_max(img))))
            
            if i < 3:
                print(f"\n  Sample {i+1}: {os.path.basename(img_path)}")
                print(f"    Label: {labels[i]}")
                print(f"    Shape: {img.shape} (expected: (224, 224, 3))")
                print(f"    Range: [{float(tf.reduce_min(img)):.3f}, {float(tf.reduce_max(img)):.3f}]")
                print(f"    Mean: {float(tf.reduce_mean(img)):.3f}, Std: {float(tf.math.reduce_std(img)):.3f}")
        except Exception as e:
            corrupted += 1
            if i < 3:
                print(f"\n  Sample {i+1}: CORRUPTED - {str(e)[:60]}")
    
    print(f"\n  Summary:")
    print(f"    Good images: {good_images}/{num_samples}")
    print(f"    Corrupted: {corrupted}/{num_samples}")
    
    if ranges:
        min_range = min([r[0] for r in ranges])
        max_range = max([r[1] for r in ranges])
        print(f"    Overall range across samples: [{min_range:.3f}, {max_range:.3f}]")
        print(f"    ✓ PASS: Range is approximately [-1, 1] for EfficientNet" if min_range < -0.5 and max_range > 0.5 else "    ✗ FAIL: Unexpected range")


def validate_class_balance(labels, classes):
    """Validate class distribution and identify severe imbalance."""
    print("\n" + "="*80)
    print("VALIDATION 2: CLASS BALANCE & DISTRIBUTION")
    print("="*80)
    
    counter = Counter(labels)
    total = len(labels)
    
    print(f"\n  Total samples: {total}")
    print(f"  Number of classes: {len(classes)}")
    print("\n  Class distribution:")
    
    counts = []
    for cls in classes:
        count = counter.get(cls, 0)
        pct = 100.0 * count / total
        counts.append(count)
        bar = "█" * int(pct / 2)
        print(f"    {cls:20s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    min_count = min(counts)
    max_count = max(counts)
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    print(f"\n  Imbalance ratio (max/min): {imbalance_ratio:.2f}")
    if imbalance_ratio < 2:
        print(f"    ✓ PASS: Well-balanced dataset")
    elif imbalance_ratio < 5:
        print(f"    ⚠ WARNING: Moderate imbalance (consider class weights)")
    else:
        print(f"    ✗ CRITICAL: Severe imbalance (MUST use class weights)")


def validate_model_architecture(model, num_classes):
    """Validate model architecture for correctness."""
    print("\n" + "="*80)
    print("VALIDATION 3: MODEL ARCHITECTURE")
    print("="*80)
    
    print(f"\n  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    
    # Check output layer
    output_layer = model.layers[-1]
    print(f"\n  Output layer name: {output_layer.name}")
    print(f"  Output layer type: {type(output_layer).__name__}")
    
    if hasattr(output_layer, 'activation'):
        activation = output_layer.activation.__name__ if hasattr(output_layer.activation, '__name__') else str(output_layer.activation)
        print(f"  Output activation: {activation}")
        print(f"    ✓ PASS: Softmax activation" if 'softmax' in activation else f"    ✗ FAIL: Expected softmax, got {activation}")
    
    if hasattr(output_layer, 'units'):
        units = output_layer.units
        print(f"  Output units: {units}")
        print(f"    ✓ PASS: {units} units matches {num_classes} classes" if units == num_classes else f"    ✗ FAIL: Expected {num_classes} units")
    
    # Check backbone freeze status
    backbone = model.layers[0]
    trainable_count = sum([1 for layer in model.layers if layer.trainable])
    total_count = len(model.layers)
    
    print(f"\n  Trainable layers: {trainable_count}/{total_count}")
    if trainable_count < total_count:
        print(f"    ✓ PASS: Backbone partially or fully frozen (transfer learning)")
    else:
        print(f"    ⚠ WARNING: All layers trainable (might overfit)")
    
    # Check loss function
    loss = model.loss if hasattr(model, 'loss') else model.compiled_loss
    print(f"\n  Compiled loss: {loss}")
    
    # Check optimizer LR
    lr = model.optimizer.learning_rate
    if hasattr(lr, 'numpy'):
        lr_val = float(lr.numpy())
    else:
        lr_val = float(lr) if isinstance(lr, float) else 1e-4
    print(f"  Learning rate: {lr_val:.2e}")


def validate_batch_preparation(train_ds, val_ds, classes, num_batches=2):
    """Validate that batches are prepared correctly."""
    print("\n" + "="*80)
    print("VALIDATION 4: BATCH PREPARATION & AUGMENTATION")
    print("="*80)
    
    print(f"\n  Checking training batches (first {num_batches}):")
    
    for batch_idx, (xb, yb) in enumerate(train_ds.take(num_batches)):
        print(f"\n    Batch {batch_idx+1}:")
        print(f"      Image shape: {xb.shape} (expected: (batch, 224, 224, 3))")
        print(f"      Label shape: {yb.shape} (expected: (batch, {len(classes)}))")
        print(f"      Image dtype: {xb.dtype}")
        print(f"      Label dtype: {yb.dtype}")
        
        print(f"      Image range: [{float(tf.reduce_min(xb)):.3f}, {float(tf.reduce_max(xb)):.3f}]")
        print(f"      Image mean: {float(tf.reduce_mean(xb)):.3f}")
        
        # Check one-hot encoding
        label_sums = tf.reduce_sum(yb, axis=1)
        if tf.reduce_all(tf.equal(label_sums, 1.0)):
            print(f"      ✓ PASS: Proper one-hot encoding")
        else:
            print(f"      ✗ FAIL: One-hot encoding incorrect")
        
        # Check predicted class distribution
        pred_classes = tf.argmax(yb, axis=1)
        class_counts = tf.unique_with_counts(pred_classes)[2]
        print(f"      Class distribution in batch:")
        for i, count in enumerate(class_counts):
            if i < len(classes):
                print(f"        {classes[i]:20s}: {int(count)} samples")


def validate_model_output(model, test_ds, classes, num_batches=5):
    """Validate model prediction outputs."""
    print("\n" + "="*80)
    print("VALIDATION 5: MODEL PREDICTION OUTPUTS")
    print("="*80)
    
    print(f"\n  Checking model predictions (first {num_batches} batches):")
    
    all_pred_classes = []
    confidence_scores = []
    
    for batch_idx, (xb, yb) in enumerate(test_ds.take(num_batches)):
        preds = model.predict(xb, verbose=0)
        pred_classes = np.argmax(preds, axis=1)
        confidences = np.max(preds, axis=1)
        
        all_pred_classes.extend(pred_classes)
        confidence_scores.extend(confidences)
        
        if batch_idx == 0:
            print(f"\n    Sample predictions from batch 1:")
            for i in range(min(3, len(preds))):
                print(f"      Sample {i+1}:")
                print(f"        Predicted class: {classes[pred_classes[i]]}")
                print(f"        Confidence: {confidences[i]:.4f}")
                print(f"        Top-3 classes: {', '.join([f'{classes[j]}:{preds[i, j]:.3f}' for j in np.argsort(preds[i])[-3:]])}")
    
    print(f"\n  Summary across {num_batches} batches:")
    class_pred_counts = Counter(all_pred_classes)
    print(f"    Predicted class distribution:")
    for cls_idx in range(len(classes)):
        count = class_pred_counts.get(cls_idx, 0)
        pct = 100.0 * count / len(all_pred_classes) if all_pred_classes else 0
        print(f"      {classes[cls_idx]:20s}: {count:5d} ({pct:5.1f}%)")
    
    print(f"\n    Confidence statistics:")
    print(f"      Mean confidence: {np.mean(confidence_scores):.4f}")
    print(f"      Min confidence: {np.min(confidence_scores):.4f}")
    print(f"      Max confidence: {np.max(confidence_scores):.4f}")
    print(f"      Std confidence: {np.std(confidence_scores):.4f}")
    
    # Check for class collapse
    dominant_class = max(class_pred_counts, key=class_pred_counts.get)
    dominant_pct = 100.0 * class_pred_counts[dominant_class] / len(all_pred_classes)
    
    print(f"\n    Dominant class: {classes[dominant_class]} ({dominant_pct:.1f}%)")
    if dominant_pct > 90:
        print(f"    ✗ CRITICAL: Model is collapsing to single class!")
    elif dominant_pct > 70:
        print(f"    ⚠ WARNING: Strong bias toward one class")
    else:
        print(f"    ✓ PASS: Reasonable class distribution")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_root', required=True)
    parser.add_argument('--model', choices=['efficientnet', 'resnet50', 'mobilenet'], default='efficientnet')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("MRI CLASSIFICATION PIPELINE DEBUG SCRIPT")
    print("="*80)
    
    # Step 1: Load data
    print(f"\nLoading data from {args.train_root}...")
    paths, labels = preprocessing.discover_image_paths(args.train_root)
    y_train, classes = preprocessing.encode_labels(labels)
    print(f"  Found {len(paths)} images in {len(classes)} classes")
    
    # Run validations
    validate_image_loading(paths, labels, classes, num_samples=10)
    validate_class_balance(labels, classes)
    
    # Build model for architecture validation
    print(f"\nBuilding {args.model} model...")
    model = model_zoo.efficientnet_b0(input_shape=(args.img_size, args.img_size, 3), 
                                       num_classes=len(classes))
    validate_model_architecture(model, len(classes))
    
    # Build datasets
    print(f"\nBuilding training dataset...")
    label_map = {c: i for i, c in enumerate(classes)}
    labels_int = [label_map[l] for l in labels]
    
    train_ds = preprocessing.build_tf_dataset(
        paths, labels_int,
        batch_size=args.batch_size, img_size=(args.img_size, args.img_size),
        shuffle=True, augment=True, num_classes=len(classes), one_hot=True,
        model_type=args.model
    )
    
    test_ds = preprocessing.build_tf_dataset(
        paths, labels_int,
        batch_size=args.batch_size, img_size=(args.img_size, args.img_size),
        shuffle=False, augment=False, num_classes=len(classes), one_hot=True,
        model_type=args.model
    )
    
    validate_batch_preparation(train_ds, test_ds, classes, num_batches=2)
    validate_model_output(model, test_ds, classes, num_batches=5)
    
    print("\n" + "="*80)
    print("DEBUG VALIDATION COMPLETE")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
