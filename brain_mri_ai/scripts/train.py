"""Training script for Brain MRI classification using transfer learning.

Usage (example):
  python scripts/train.py --train_root data/kaggle_brain_tumor_mri/Training --test_root data/kaggle_brain_tumor_mri/Testing --model efficientnet --output_dir models/efficientnet_run

This script builds datasets with `utils.preprocessing`, constructs a model from `models.model_zoo`, and trains with callbacks.
"""
import argparse
import os
import json
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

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
    if name == 'efficientnet':
        model = model_zoo.efficientnet_b0(input_shape=input_shape, num_classes=num_classes)
    elif name == 'resnet50':
        model = model_zoo.resnet50(input_shape=input_shape, num_classes=num_classes)
    elif name == 'mobilenet':
        model = model_zoo.mobilenet_v2(input_shape=input_shape, num_classes=num_classes)
    else:
        raise ValueError('Unknown model')

    # Optionally fine-tune by unfreezing last layers
    if fine_tune_at is not None:
        for layer in model.layers[:fine_tune_at]:
            layer.trainable = False
        for layer in model.layers[fine_tune_at:]:
            layer.trainable = True
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='categorical_crossentropy', metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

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
    train_labels_int = [label_map[l] for l in train_l]
    val_labels_int = [label_map[l] for l in val_l]
    test_labels_int = [label_map[l] for l in test_l]

    num_classes = len(classes)
    train_ds = preprocessing.build_tf_dataset(train_p, train_labels_int, batch_size=args.batch_size, img_size=img_size, shuffle=True, augment=True, num_classes=num_classes, one_hot=True)
    val_ds = preprocessing.build_tf_dataset(val_p, val_labels_int, batch_size=args.batch_size, img_size=img_size, shuffle=False, augment=False, num_classes=num_classes, one_hot=True)

    if args.test_root:
        # override test with provided test_root
        test_paths, test_labels = preprocessing.discover_image_paths(args.test_root)
        test_labels_int = [label_map[l] for l in test_labels]
        test_ds = preprocessing.build_tf_dataset(test_paths, test_labels_int, batch_size=args.batch_size, img_size=img_size, shuffle=False, num_classes=num_classes, one_hot=True)
    else:
        test_ds = preprocessing.build_tf_dataset(test_p, test_labels_int, batch_size=args.batch_size, img_size=img_size, shuffle=False, num_classes=num_classes, one_hot=True)

    num_classes = len(classes)
    model = build_model(args.model, input_shape=(img_size[0], img_size[1], 3), num_classes=num_classes, fine_tune_at=args.fine_tune_at)

    callbacks = get_callbacks(args.output_dir, monitor='val_auc')

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Save history
    with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
        json.dump(history.history, f)

    # Evaluate on test set
    y_true = []
    y_pred = []
    y_score = []
    for xb, yb in test_ds:
        preds = model.predict(xb)
        y_score.append(preds)
        y_pred.extend(np.argmax(preds, axis=1).tolist())
        y_true.extend(np.argmax(yb.numpy(), axis=1).tolist())

    y_score = np.vstack(y_score)

    # Plots and reports
    plot_confusion_matrix(y_true, y_pred, classes)
    plt_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    import matplotlib.pyplot as plt
    plt.savefig(plt_path)

    report = classification_report_dict(y_true, y_pred, classes)
    with open(os.path.join(args.output_dir, 'classification_report.json'), 'w') as f:
        json.dump(report, f)

    # ROC (one-hot true)
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    plot_roc_multiclass(y_true_bin, y_score, classes)
    plt.savefig(os.path.join(args.output_dir, 'roc_multiclass.png'))

    print('Training and evaluation complete. Outputs saved to', args.output_dir)


if __name__ == '__main__':
    main()
