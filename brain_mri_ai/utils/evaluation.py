"""Evaluation utilities for classification: confusion matrix, classification report, ROC/AUC plots.
"""
from typing import List
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import seaborn as sns


def plot_confusion_matrix(y_true: List[int], y_pred: List[int], classes: List[str], normalize: bool = True, figsize=(8,6)):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', xticklabels=classes, yticklabels=classes, cmap='Blues')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()


def classification_report_dict(y_true: List[int], y_pred: List[int], classes: List[str]):
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    return report


def plot_roc_multiclass(y_true_bin: np.ndarray, y_score: np.ndarray, classes: List[str], figsize=(8,6)):
    # y_true_bin: shape (n_samples, n_classes), y_score same shape
    plt.figure(figsize=figsize)
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{cls} (AUC = {roc_auc:.3f})')
    plt.plot([0,1], [0,1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend(loc='lower right')
    plt.tight_layout()
