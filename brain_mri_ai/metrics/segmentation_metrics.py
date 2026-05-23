"""Segmentation metrics: IoU and Dice score (binary masks).

Masks are expected as binary numpy arrays with values {0,1}.
"""
import numpy as np


def iou_score(y_true: np.ndarray, y_pred: np.ndarray, eps=1e-7) -> float:
    y_true_f = y_true.flatten()
    y_pred_f = y_pred.flatten()
    intersection = np.sum(y_true_f * y_pred_f)
    union = np.sum(y_true_f) + np.sum(y_pred_f) - intersection
    return float((intersection + eps) / (union + eps))


def dice_score(y_true: np.ndarray, y_pred: np.ndarray, eps=1e-7) -> float:
    y_true_f = y_true.flatten()
    y_pred_f = y_pred.flatten()
    intersection = np.sum(y_true_f * y_pred_f)
    return float((2.0 * intersection + eps) / (np.sum(y_true_f) + np.sum(y_pred_f) + eps))
