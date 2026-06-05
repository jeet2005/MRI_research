"""Evaluation metrics for the NeuroVision-AI backbone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import Config
from dataset.augment import build_eval_transform
from dataset.mri_dataset import ImageClassificationDataset, split_indices_stratified
from module2_backbone.fusion_model import NeuroVisionBackbone


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor]:
    return batch[0], batch[1]


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save a labeled confusion matrix figure."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
) -> dict[str, object]:
    """Compute accuracy, macro-F1, per-class AUC, and a classification report."""
    metrics: dict[str, object] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        ),
    }
    aucs: dict[str, float | None] = {}
    y_one_hot = np.eye(len(class_names))[y_true]
    for idx, name in enumerate(class_names):
        if len(np.unique(y_one_hot[:, idx])) < 2:
            aucs[name] = None
        else:
            aucs[name] = float(roc_auc_score(y_one_hot[:, idx], y_prob[:, idx]))
    valid_aucs = [value for value in aucs.values() if value is not None]
    metrics["per_class_auc"] = aucs
    metrics["macro_auc"] = float(np.mean(valid_aucs)) if valid_aucs else None
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist()
    return metrics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str | torch.device | None = None,
    class_names: list[str] | None = None,
    output_dir: str | Path | None = None,
    prefix: str = "test",
) -> dict[str, object]:
    """Evaluate a model and optionally save confusion matrix and metrics JSON."""
    config = Config()
    names = class_names or config.class_names
    resolved_device = torch.device(device or config.device)
    model.to(resolved_device)
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[list[float]] = []
    for batch in tqdm(dataloader, desc=f"Evaluating {prefix}"):
        images, labels = _unpack_batch(batch)
        images = images.to(resolved_device, non_blocking=True)
        logits, _, _ = model(images)
        probs = logits.softmax(dim=-1).detach().cpu()
        y_prob.extend(probs.tolist())
        y_pred.extend(probs.argmax(dim=-1).tolist())
        y_true.extend(labels.cpu().tolist())

    metrics = compute_metrics(np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob), names)
    print(classification_report(y_true, y_pred, labels=list(range(len(names))), target_names=names, zero_division=0))

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        cm = np.asarray(metrics["confusion_matrix"])
        plot_confusion_matrix(cm, names, out / f"{prefix}_confusion_matrix.png")
        with (out / f"{prefix}_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/backbone_best.pth")
    parser.add_argument("--data", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    config = Config()
    data_path = Path(args.data or config.kaggle_tumor_dir)
    dataset = ImageClassificationDataset(
        data_path,
        classes=config.class_names,
        transform=build_eval_transform(config.image_size),
        return_age=True,
        seed=config.seed,
    )
    _, _, test_idx = split_indices_stratified(dataset.labels, seed=config.seed)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=config.num_workers)

    model = NeuroVisionBackbone(num_classes=config.num_classes, pretrained=False)
    checkpoint = torch.load(Path(args.model), map_location=config.device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    evaluate(model, test_loader, device=config.device, class_names=config.class_names, output_dir=config.results_dir)


if __name__ == "__main__":
    main()
