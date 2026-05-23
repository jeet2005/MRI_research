"""Preprocessing utilities for Brain MRI project.

Features:
- Path discovery and label encoding for folder-structured datasets
- Robust tf.data pipeline with corrupted-file handling
- Resizing, normalization, optional standardization
- Keras preprocessing augmentation pipeline (GPU-friendly)
- Class weights computation for imbalanced datasets
- Visualization helpers for EDA

Designed for scalability and integration with training scripts.
"""
from typing import List, Tuple, Optional, Dict
import os
import random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns


def discover_image_paths(root_dir: str, extensions: Tuple[str]=('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')) -> Tuple[List[str], List[str]]:
    """Walk a root directory with class subfolders and return image paths and labels.

    Expects structure: root_dir/<class_name>/*.jpg
    Returns: (paths, labels)
    """
    paths = []
    labels = []
    classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    class_map = {c: i for i, c in enumerate(classes)}
    for cls in classes:
        cls_dir = os.path.join(root_dir, cls)
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(extensions):
                paths.append(os.path.join(cls_dir, fname))
                labels.append(cls)
    return paths, labels


def train_val_test_split(paths: List[str], labels: List[str], val_size=0.15, test_size=0.15, random_state=42):
    """Stratified split into train/val/test maintaining class proportions."""
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=(val_size + test_size), stratify=labels, random_state=random_state)

    rel_test = test_size / (val_size + test_size)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=rel_test, stratify=temp_labels, random_state=random_state)

    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


def encode_labels(labels: List[str]) -> Tuple[np.ndarray, List[str]]:
    classes = sorted(list(set(labels)))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([class_to_idx[l] for l in labels], dtype=np.int32)
    return y, classes


def class_weights_from_labels(y: np.ndarray, classes: List[str]) -> Dict[int, float]:
    weights = compute_class_weight(class_weight='balanced', classes=np.arange(len(classes)), y=y)
    return {i: float(w) for i, w in enumerate(weights)}


def _read_and_preprocess(path: 'tf.Tensor', label: 'tf.Tensor', img_size=(224,224), standardize: bool=False):
    """tf.data map function: reads image, decodes, resizes, normalizes.

    Returns: image (float32), label
    """
    image_contents = tf.io.read_file(path)
    # Try decode as jpeg then png fallback
    image = tf.image.decode_image(image_contents, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, img_size, method='bilinear')
    image = tf.cast(image, tf.float32) / 255.0
    if standardize:
        image = tf.image.per_image_standardization(image)
    return image, label


def make_keras_augmentation(img_size=(224,224)) -> 'tf.keras.Sequential':
    return tf.keras.Sequential([
        tf.keras.layers.Resizing(img_size[0], img_size[1]),
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomTranslation(0.02, 0.02),
        tf.keras.layers.RandomContrast(0.08),
    ], name='keras_augmentation')


def build_tf_dataset(paths: List[str], labels: List[int], batch_size=32, img_size=(224,224), shuffle=True, augment=False, standardize=False, repeat=False, num_classes: int = None, one_hot: bool = False) -> 'tf.data.Dataset':
    """Builds a performant tf.data.Dataset from raw paths and integer labels.

    Handles corrupted images by filtering out examples where decoding fails.
    """
    paths_ds = tf.data.Dataset.from_tensor_slices(paths)
    labels_ds = tf.data.Dataset.from_tensor_slices(labels)
    ds = tf.data.Dataset.zip((paths_ds, labels_ds))

    if shuffle:
        ds = ds.shuffle(buffer_size=min(10000, len(paths)))

    def safe_read(path, label):
        try:
            img, lbl = _read_and_preprocess(path, label, img_size=img_size, standardize=standardize)
            return img, lbl
        except Exception:
            # Return a zero image with negative label to filter later
            dummy = tf.zeros([img_size[0], img_size[1], 3], dtype=tf.float32)
            return dummy, tf.constant(-1, dtype=label.dtype)

    def read_and_set_shape(path, label):
        image, lbl = tf.py_function(func=safe_read, inp=[path, label], Tout=(tf.float32, tf.int32))
        image.set_shape([img_size[0], img_size[1], 3])
        lbl.set_shape([])
        return image, lbl

    ds = ds.map(read_and_set_shape, num_parallel_calls=tf.data.AUTOTUNE)

    # filter out failed reads (label == -1)
    ds = ds.filter(lambda image, label: tf.not_equal(label, -1))

    if one_hot:
        if num_classes is None:
            raise ValueError('num_classes must be provided when one_hot=True')
        ds = ds.map(lambda x, y: (x, tf.one_hot(y, num_classes)), num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        augmenter = make_keras_augmentation(img_size=img_size)
        def augment_pair(x, y):
            x = tf.ensure_shape(x, [img_size[0], img_size[1], 3])
            return augmenter(x, training=True), y
        ds = ds.map(augment_pair, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    if repeat:
        ds = ds.repeat()
    return ds


def visualize_sample_grid(paths: List[str], labels: List[str], classes: List[str], n=9, figsize=(10,10)):
    idxs = list(range(len(paths)))
    random.shuffle(idxs)
    idxs = idxs[:n]
    rows = int(np.sqrt(n))
    cols = int(np.ceil(n / rows))
    fig, axs = plt.subplots(rows, cols, figsize=figsize)
    axs = axs.flatten()
    for ax, i in zip(axs, idxs):
        img = plt.imread(paths[i])
        ax.imshow(img, cmap='gray')
        ax.set_title(labels[i])
        ax.axis('off')
    plt.tight_layout()
    return fig


def plot_class_distribution(labels: List[str], title: str = 'Class distribution'):
    df = { 'label': labels }
    plt.figure(figsize=(8,4))
    sns.countplot(x=labels)
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
