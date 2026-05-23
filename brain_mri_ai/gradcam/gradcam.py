"""Grad-CAM utilities for Keras models.

Features:
- Automatically find a final convolutional layer
- Compute Grad-CAM heatmap for a given image and class index
- Produce overlay on original image
"""
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
import tensorflow as tf
import cv2


def find_target_layer(model: tf.keras.Model) -> Optional[tf.keras.layers.Layer]:
    # Search for the last Conv2D layer in the model
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    return None


def make_gradcam_heatmap(img_array: np.ndarray, model: tf.keras.Model, class_index: int, eps=1e-8) -> np.ndarray:
    """Compute Grad-CAM heatmap for a single preprocessed image.

    img_array: shape (1, H, W, C)
    Returns: heatmap resized to (H, W)
    """
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(find_target_layer(model).name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, class_index]

    # Compute gradients of the top predicted class for the conv layer outputs
    grads = tape.gradient(loss, conv_outputs)

    # Mean intensity of the gradients across the channel dimension
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads

    # Weight the channels by corresponding gradients using elementwise multiplication.
    conv_outputs = conv_outputs * pooled_grads[np.newaxis, np.newaxis, :]

    heatmap = tf.reduce_sum(conv_outputs, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + eps)
    heatmap = tf.image.resize(heatmap[..., tf.newaxis], (img_array.shape[1], img_array.shape[2]), method='bilinear')
    heatmap = tf.squeeze(heatmap)
    return heatmap.numpy()


def overlay_heatmap(img: np.ndarray, heatmap: np.ndarray, alpha=0.4, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    """Overlay heatmap onto the original image.

    img: HxWx3 uint8 or float [0,1]
    heatmap: HxW float [0,1]
    """
    if img.dtype != np.uint8:
        img_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    else:
        img_uint8 = img

    heatmap_uint8 = np.uint8(255 * heatmap)
    colored = cv2.applyColorMap(heatmap_uint8, colormap)
    overlayed = cv2.addWeighted(colored, alpha, img_uint8, 1 - alpha, 0)
    return overlayed
