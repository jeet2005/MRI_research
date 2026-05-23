"""Callback utilities for training: checkpoints, TensorBoard, early stopping, LR scheduling.
"""
import os
import tensorflow as tf


def get_callbacks(output_dir: str, monitor: str = 'val_auc'):
    os.makedirs(output_dir, exist_ok=True)
    callbacks = []

    ckpt_path = os.path.join(output_dir, 'best_model.h5')
    callbacks.append(tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor=monitor, save_best_only=True, save_weights_only=False))

    tb_logdir = os.path.join(output_dir, 'tensorboard')
    callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=tb_logdir, histogram_freq=1))

    callbacks.append(tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=10, restore_best_weights=True))

    callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=4, min_lr=1e-7))

    return callbacks
