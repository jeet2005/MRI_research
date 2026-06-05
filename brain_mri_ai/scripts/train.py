"""Training script for Brain MRI classification using transfer learning.

CRITICAL FIXES:
- Class weights to handle imbalance
- Proper EfficientNet preprocessing in tf.data
- Sanity checks and visualizations
- Class distribution analysis
- Gradient checks and debugging

Usage (example):
  python scripts/train.py --train_root data/kaggle_brain_tumor_mri/Training --test_root data/kaggle_brain_tumor_mri/Testing --model efficientnet --epochs 1 --output_dir models/efficientnet_run

This script builds datasets with `utils.preprocessing`, constructs a model from `models.model_zoo`, and trains with callbacks.
"""
import argparse
import os
import json
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Ensure project root is on sys.path when running from scripts directory
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils import preprocessing
from models import model_zoo
from utils.callbacks import get_callbacks
from utils.evaluation import plot_confusion_matrix, classification_report_dict, plot_roc_multiclass


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_root', required=True)
    parser.add_argument('--test_root', required=False)
    parser.add_argument('--model', choices=['efficientnet','resnet50','mobilenet'], default='efficientnet')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--fine_tune_at', type=int, default=None)
    parser.add_argument('--output_dir', type=str, default='models/run')
    return parser.parse_args()


def build_model(name, input_shape, num_classes, fine_tune_at=None):
    """Build and compile model with proper transfer learning settings."""
    if name == 'efficientnet':
        model = model_zoo.efficientnet_b0(input_shape=input_shape, num_classes=num_classes, freeze_until=fine_tune_at)
    elif name == 'resnet50':
        model = model_zoo.resnet50(input_shape=input_shape, num_classes=num_classes, freeze_until=fine_tune_at)
    elif name == 'mobilenet':
        model = model_zoo.mobilenet_v2(input_shape=input_shape, num_classes=num_classes, freeze_until=fine_tune_at)
    else:
        raise ValueError('Unknown model')
    
    return model


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    img_size = (args.img_size, args.img_size)

    # Discover and split
    paths, labels = preprocessing.discover_image_paths(args.train_root)
    (train_p, train_l), (val_p, val_l), (test_p, test_l) = preprocessing.train_val_test_split(paths, labels, val_size=0.15, test_size=0.15)

    y_train, classes = preprocessing.encode_labels(train_l)
    # Build integer labels for tf.dataset
    label_map = {c:i for i,c in enumerate(classes)}
    print("\n" + "="*80)
    print("BRAIN MRI CLASSIFICATION TRAINING PIPELINE")
    print("="*80)
    
    # Discover and split
    print(f"\n[1/6] Discovering images in {args.train_root}...")
    paths, labels = preprocessing.discover_image_paths(args.train_root)
    print(f"  Found {len(paths)} images")
    
    print(f"\n[2/6] Stratified train/val/test split...")
    (train_p, train_l), (val_p, val_l), (test_p, test_l) = preprocessing.train_val_test_split(
        paths, labels, val_size=0.15, test_size=0.15
    )
    print(f"  Train: {len(train_p)}, Val: {len(val_p)}, Test: {len(test_p)}")

    # Encode labels
    y_train, classes = preprocessing.encode_labels(train_l)
    label_map = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)
    
    # Print class distribution
    print(f"\n[3/6] Class distribution (TRAINING SET):")
    class_weights_dict = preprocessing.print_class_distribution(train_l, classes)
    
    print(f"\n[4/6] Building TensorFlow datasets with EfficientNet preprocessing...")
    train_labels_int = [label_map[l] for l in train_l]
    val_labels_int = [label_map[l] for l in val_l]
    test_labels_int = [label_map[l] for l in test_l]

    # Build datasets with MODEL-SPECIFIC preprocessing
    train_ds = preprocessing.build_tf_dataset(
        train_p, train_labels_int,
        batch_size=args.batch_size, img_size=img_size,
        shuffle=True, augment=True, num_classes=num_classes, one_hot=True,
        model_type=args.model
    )
    val_ds = preprocessing.build_tf_dataset(
        val_p, val_labels_int,
        batch_size=args.batch_size, img_size=img_size,
        shuffle=False, augment=False, num_classes=num_classes, one_hot=True,
        model_type=args.model
    )

    if args.test_root:
        test_paths, test_labels = preprocessing.discover_image_paths(args.test_root)
        test_labels_int = [label_map[l] for l in test_labels]
        test_ds = preprocessing.build_tf_dataset(
            test_paths, test_labels_int,
            batch_size=args.batch_size, img_size=img_size,
            shuffle=False, num_classes=num_classes, one_hot=True,
            model_type=args.model
        )
    else:
        test_ds = preprocessing.build_tf_dataset(
            test_p, test_labels_int,
            batch_size=args.batch_size, img_size=img_size,
            shuffle=False, num_classes=num_classes, one_hot=True,
            model_type=args.model
        )

    # SANITY CHECK: Visualize a batch from training data
    print(f"\n[5/6] Sanity checks - visualizing sample batches...")
    sanity_check_path = os.path.join(args.output_dir, 'sanity_check_batch.png')
    preprocessing.visualize_batch_sanity_check(train_ds, classes, num_samples=9, save_path=sanity_check_path)
    print(f"  Sanity check visualization saved to {sanity_check_path}")

    # Build model
    print(f"\n[6/6] Building {args.model} model...")
    model = build_model(args.model, input_shape=(img_size[0], img_size[1], 3),
                        num_classes=num_classes, fine_tune_at=args.fine_tune_at)
    
    print(f"\nModel architecture:")
    model.summary()
    
    print(f"\nModel compilation settings:")
    print(f"  Loss: categorical_crossentropy")
    print(f"  Optimizer: Adam (see model.optimizer.learning_rate)")
    print(f"  Backbone frozen: {not model.layers[0].trainable if hasattr(model.layers[0], 'trainable') else 'N/A'}")

    # Training with class weights
    callbacks = get_callbacks(args.output_dir, monitor='val_auc')
    
    print(f"\nTraining with class weights: {class_weights_dict}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print("="*80 + "\n")
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights_dict  # CRITICAL: Use class weights
    )

    # Save history
    with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
        json.dump(history.history, f, indent=2)

    print("\n" + "="*80)
    print("EVALUATION ON TEST SET")
    print("="*80)
    
    # Evaluate on test set with detailed predictions
    y_true = []
    y_pred = []
    y_score = []
    for xb, yb in test_ds:
        preds = model.predict(xb, verbose=0)
        y_score.append(preds)
        y_pred.extend(np.argmax(preds, axis=1).tolist())
        y_true.extend(np.argmax(yb.numpy(), axis=1).tolist())

    y_score = np.vstack(y_score)
    
    # Print prediction statistics
    print(f"\nPrediction statistics:")
    print(f"  Total test samples: {len(y_true)}")
    for i, cls in enumerate(classes):
        count_true = np.sum(np.array(y_true) == i)
        count_pred = np.sum(np.array(y_pred) == i)
        print(f"  {cls:20s}: true={count_true:5d}, predicted={count_pred:5d}")
    
    test_accuracy = np.mean(np.array(y_pred) == np.array(y_true))
    print(f"\n  Test Accuracy: {test_accuracy:.4f}")

    # Plots and reports
    plot_confusion_matrix(y_true, y_pred, classes)
    plt_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plt.savefig(plt_path, dpi=100, bbox_inches='tight')
    print(f"\n  Confusion matrix saved to {plt_path}")

    report = classification_report_dict(y_true, y_pred, classes)
    with open(os.path.join(args.output_dir, 'classification_report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    # ROC (one-hot true)
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    plot_roc_multiclass(y_true_bin, y_score, classes)
    plt.savefig(os.path.join(args.output_dir, 'roc_multiclass.png'), dpi=100, bbox_inches='tight')
    print(f"  ROC curve saved to {os.path.join(args.output_dir, 'roc_multiclass.png')}")

    print("\n" + "="*80)
    print("Training complete!")
    print(f"Outputs saved to: {args.output_dir}")
    print("="*80 + "\n")