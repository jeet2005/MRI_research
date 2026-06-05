"""Centralized training for the multi-modal NeuroVision backbone."""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import Config, seed_everything
from dataset.augment import build_eval_transform, build_train_transform
from dataset.mri_dataset import ImageClassificationDataset, seed_worker, split_indices_stratified
from module2_backbone.evaluate import evaluate
from module2_backbone.fusion_model import NeuroVisionBackbone


def _batch_to_device(batch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = batch[0].to(device, non_blocking=True)
    labels = batch[1].to(device, non_blocking=True).long()
    ages = batch[2].to(device, non_blocking=True).float()
    return images, labels, ages


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.cuda.amp.autocast()
    return nullcontext()


def build_dataloaders(config: Config) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test loaders with synthetic images only in training."""
    train_base = ImageClassificationDataset(
        config.kaggle_tumor_dir,
        classes=config.class_names,
        transform=build_train_transform(config.image_size),
        return_age=True,
        seed=config.seed,
    )
    eval_base = ImageClassificationDataset(
        config.kaggle_tumor_dir,
        classes=config.class_names,
        transform=build_eval_transform(config.image_size),
        return_age=True,
        seed=config.seed,
    )
    train_idx, val_idx, test_idx = split_indices_stratified(train_base.labels, seed=config.seed)
    train_dataset = Subset(train_base, train_idx)

    synthetic_root = Path(config.synthetic_output_dir)
    if synthetic_root.exists() and any(synthetic_root.rglob("*.png")):
        synthetic_dataset = ImageClassificationDataset(
            synthetic_root,
            classes=config.class_names,
            transform=build_train_transform(config.image_size),
            return_age=True,
            seed=config.seed,
        )
        train_dataset = ConcatDataset([train_dataset, synthetic_dataset])

    generator = torch.Generator().manual_seed(config.seed)
    loader_kwargs = {
        "num_workers": config.num_workers,
        "pin_memory": config.device == "cuda",
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    train_loader = DataLoader(train_dataset, batch_size=config.backbone_batch, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(Subset(eval_base, val_idx), batch_size=config.backbone_batch, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(Subset(eval_base, test_idx), batch_size=config.backbone_batch, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def run_epoch(
    model: NeuroVisionBackbone,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    age_loss_lambda: float,
) -> tuple[float, float]:
    """Run one training or validation epoch."""
    is_train = optimizer is not None
    model.train(is_train)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    total_loss = 0.0
    correct = 0
    total = 0
    scaler = torch.cuda.amp.GradScaler(enabled=is_train and device.type == "cuda")

    desc = "Training" if is_train else "Validating"
    for batch in tqdm(dataloader, desc=desc):
        images, labels, ages = _batch_to_device(batch, device)
        with torch.set_grad_enabled(is_train):
            with _autocast(device):
                cls_out, age_out, _ = model(images)
                loss = ce_loss(cls_out, labels) + age_loss_lambda * mse_loss(age_out.squeeze(1), ages)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        correct += int((cls_out.argmax(dim=-1) == labels).sum().item())
        total += batch_size
    return total_loss / max(total, 1), correct / max(total, 1)


def train(config: Config) -> Path:
    """Train centralized baseline and save the best checkpoint."""
    seed_everything(config.seed)
    device = torch.device(config.device)
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = build_dataloaders(config)
    model = NeuroVisionBackbone(num_classes=config.num_classes, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.backbone_lr, weight_decay=config.backbone_weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.backbone_epochs)

    metrics_path = Path(config.results_dir) / "metrics.csv"
    best_path = Path(config.backbone_checkpoint)
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr"])
        writer.writeheader()

        for epoch in range(1, config.backbone_epochs + 1):
            print(f"Epoch {epoch}/{config.backbone_epochs}")
            train_loss, train_acc = run_epoch(model, train_loader, optimizer, device, config.age_loss_lambda)
            val_loss, val_acc = run_epoch(model, val_loader, None, device, config.age_loss_lambda)
            scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "lr": scheduler.get_last_lr()[0],
            }
            writer.writerow(row)
            handle.flush()
            print(row)

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "config": config.__dict__,
            }
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                torch.save(checkpoint, best_path)
                print(f"Saved best backbone checkpoint to {best_path}")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= config.early_stopping_patience:
                    print("Early stopping triggered")
                    break

    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device=device, class_names=config.class_names, output_dir=config.results_dir, prefix="test")

    summary = {
        "centralized": {
            "best_checkpoint": str(best_path),
            "best_val_loss": best_val_loss,
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_macro_auc": test_metrics["macro_auc"],
        }
    }
    with (Path(config.results_dir) / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--data", default=None)
    args = parser.parse_args()
    config = Config()
    if args.epochs is not None:
        config.backbone_epochs = args.epochs
    if args.batch_size is not None:
        config.backbone_batch = args.batch_size
    if args.data is not None:
        config.kaggle_tumor_dir = args.data
    train(config)


if __name__ == "__main__":
    main()
