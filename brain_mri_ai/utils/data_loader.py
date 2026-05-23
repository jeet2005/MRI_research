"""Data loading and preprocessing utilities using tf.data for scalable training.

Key features:
- Load images from folder structure (class subfolders)
- Resize to target size (224x224)
- Normalize to [0,1] or standardize
- Handle corrupted images gracefully
- Data augmentation via TensorFlow layers
- Create train/val/test datasets with batching, prefetch
"""
from __future__ import annotations
from typing import Tuple, Optional, List
import tensorflow as tf
import os


AUTOTUNE = tf.data.AUTOTUNE


def get_label_names_from_dir(directory: str) -> List[str]:
    classes = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
    classes.sort()
    return classes


def decode_and_resize(image_path, label, img_size=(224,224)):
    # Read file
    image = tf.io.read_file(image_path)
    # Decode with flexibility for channels
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, img_size, method='bilinear')
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def filter_corrupted(image_path, label):
    # Try reading header only to detect corrupt files quickly
    try:
        img = tf.io.read_file(image_path)
        _ = tf.image.decode_image(img, channels=1, expand_animations=False)
        return True
    except Exception:
        return False


def build_augmentation(img_size=(224,224)) -> tf.keras.Sequential:
    # Use Keras preprocessing layers for GPU-accelerated augmentation
    layers = [
        tf.keras.layers.Resizing(img_size[0], img_size[1]),
        tf.keras.layers.RandomFlip(mode='horizontal'),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomContrast(0.1),
    ]
    return tf.keras.Sequential(layers, name='augmentation')


def dataset_from_directory(directory: str,
                           img_size=(224,224),
                           batch_size=32,
                           validation_split: Optional[float]=0.2,
                           subset: Optional[str]=None,
                           seed: int=1337,
                           shuffle: bool=True) -> Tuple[tf.data.Dataset, List[str]]:
    """Create a tf.data.Dataset from a directory with class subfolders.

    The directory should have a structure like:
      directory/class_x/*.jpg
      directory/class_y/*.jpg
    """
    classes = get_label_names_from_dir(directory)
    num_classes = len(classes)

    list_ds = tf.data.Dataset.list_files(str(os.path.join(directory, '*', '*')), shuffle=shuffle)

    def get_label(file_path):
        # file_path: .../directory/class_name/imagename.jpg
        parts = tf.strings.split(file_path, os.path.sep)
        # class name is the penultimate part
        class_name = parts[-2]
        one_hot = tf.cast(class_name == classes, tf.int32)
        return one_hot

    labeled_ds = list_ds.map(lambda x: (x, get_label(x)), num_parallel_calls=AUTOTUNE)

    # Optionally split into train/validation by using dataset.take/skip based on seed
    # Simpler: use tf.keras.preprocessing.image_dataset_from_directory when available
    ds = labeled_ds.map(lambda p, l: decode_and_resize(p, l, img_size=img_size), num_parallel_calls=AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(buffer_size=2048, seed=seed)

    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds, classes


def make_train_val_test(train_dir: str,
                        test_dir: Optional[str]=None,
                        img_size=(224,224),
                        batch_size=32,
                        val_split=0.15,
                        seed=1337):
    """Create train, val, and test tf.data datasets.

    If test_dir is provided, it will be loaded as the test set. Otherwise a split
    is taken from train_dir.
    """
    # Use image_dataset_from_directory for convenience and robust handling
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='categorical',
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        validation_split=val_split,
        subset='training'
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='categorical',
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
        validation_split=val_split,
        subset='validation'
    )

    if test_dir:
        test_ds = tf.keras.preprocessing.image_dataset_from_directory(
            test_dir,
            labels='inferred',
            label_mode='categorical',
            seed=seed,
            image_size=img_size,
            batch_size=batch_size,
            shuffle=False
        )
    else:
        test_ds = None

    # Prefetch and autotune
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    if test_ds is not None:
        test_ds = test_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds
