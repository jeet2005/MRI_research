"""Federated training loop for NeuroVision-AI."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import Config, seed_everything
from dataset.augment import build_eval_transform, build_train_transform
from dataset.mri_dataset import ImageClassificationDataset, seed_worker, split_indices_stratified
from module2_backbone.fusion_model import NeuroVisionBackbone
from module3_federated.fed_avg import add_dp_noise, fed_avg
from module3_federated.federated_split import split_dataset_into_nodes


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.cuda.amp.autocast()
    return nullcontext()


def _batch_to_device(batch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        batch[0].to(device, non_blocking=True),
        batch[1].to(device, non_blocking=True).long(),
        batch[2].to(device, non_blocking=True).float(),
    )


def local_train(
    model: NeuroVisionBackbone,
    dataset,
    epochs: int,
    lr: float,
    config: Config,
    device: torch.device,
) -> NeuroVisionBackbone:
    """Train one hospital node locally."""
    loader = DataLoader(
        dataset,
        batch_size=config.backbone_batch,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.backbone_weight_decay)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    model.to(device)
    model.train()

    for epoch in range(epochs):
        progress = tqdm(loader, desc=f"Local epoch {epoch + 1}/{epochs}", leave=False)
        for batch in progress:
            images, labels, ages = _batch_to_device(batch, device)
            with _autocast(device):
                logits, age_out, _ = model(images)
                loss = ce_loss(logits, labels) + config.age_loss_lambda * mse_loss(age_out.squeeze(1), ages)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            progress.set_postfix(loss=f"{loss.item():.4f}")
    return model


@torch.no_grad()
def evaluate_global(
    model: NeuroVisionBackbone,
    dataloader: DataLoader,
    config: Config,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate federated global model on held-out validation data."""
    model.to(device)
    model.eval()
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in tqdm(dataloader, desc="Global validation"):
        images, labels, ages = _batch_to_device(batch, device)
        logits, age_out, _ = model(images)
        loss = ce_loss(logits, labels) + config.age_loss_lambda * mse_loss(age_out.squeeze(1), ages)
        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total += batch_size
    return correct / max(total, 1), total_loss / max(total, 1)


def _plot_federated_comparison(results: list[dict[str, float]], config: Config) -> Path:
    out_path = Path(config.results_dir) / "federated_vs_centralized.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rounds = [row["round"] for row in results]
    fed_acc = [row["val_acc"] for row in results]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rounds, fed_acc, marker="o", label="Federated")
    metrics_csv = Path(config.results_dir) / "metrics.csv"
    if metrics_csv.exists():
        centralized = pd.read_csv(metrics_csv)
        if "val_accuracy" in centralized and len(centralized) > 0:
            ax.axhline(float(centralized["val_accuracy"].max()), linestyle="--", label="Centralized best val")
    ax.set_xlabel("Global round")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Federated vs centralized accuracy")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def train_federated(config: Config) -> Path:
    """Run FedAvg across simulated hospital nodes."""
    seed_everything(config.seed)
    device = torch.device(config.device)
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)
    Path(config.federated_dir).mkdir(parents=True, exist_ok=True)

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
    train_idx, val_idx, _ = split_indices_stratified(train_base.labels, seed=config.seed)
    train_subset = Subset(train_base, train_idx)
    val_loader = DataLoader(
        Subset(eval_base, val_idx),
        batch_size=config.backbone_batch,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )

    node_datasets = split_dataset_into_nodes(
        config.kaggle_tumor_dir,
        n_nodes=config.n_nodes,
        strategy=config.fed_strategy,
        dataset=train_subset,
        output_dir=config.federated_dir,
        seed=config.seed,
    )
    global_model = NeuroVisionBackbone(num_classes=config.num_classes, pretrained=True).to(device)

    results: list[dict[str, float]] = []
    for round_num in range(1, config.global_rounds + 1):
        print(f"Federated round {round_num}/{config.global_rounds}")
        local_states = []
        node_sizes = []
        for node_id, node_data in enumerate(node_datasets, start=1):
            print(f"Training node {node_id} with {len(node_data)} samples")
            local_model = copy.deepcopy(global_model)
            local_model = local_train(local_model, node_data, config.local_epochs, config.local_lr, config, device)
            local_states.append(add_dp_noise(local_model.state_dict(), noise_multiplier=config.dp_noise))
            node_sizes.append(len(node_data))

        avg_weights = fed_avg(global_model.state_dict(), local_states, node_sizes)
        global_model.load_state_dict(avg_weights)
        val_acc, val_loss = evaluate_global(global_model, val_loader, config, device)
        result = {"round": float(round_num), "val_acc": float(val_acc), "val_loss": float(val_loss)}
        results.append(result)
        print(f"Round {round_num}/{config.global_rounds} - Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f}")

    results_path = Path(config.results_dir) / "federated_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["round", "val_acc", "val_loss"])
        writer.writeheader()
        writer.writerows(results)
    plot_path = _plot_federated_comparison(results, config)

    checkpoint_path = Path(config.checkpoint_dir) / "federated_backbone_final.pth"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": global_model.state_dict(), "results": results, "config": config.__dict__}, checkpoint_path)

    summary_path = Path(config.results_dir) / "training_summary.json"
    summary = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    summary["federated"] = {
        "checkpoint": str(checkpoint_path),
        "results_csv": str(results_path),
        "comparison_plot": str(plot_path),
        "best_val_accuracy": max((row["val_acc"] for row in results), default=0.0),
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--data", default=None)
    args = parser.parse_args()
    config = Config()
    if args.rounds is not None:
        config.global_rounds = args.rounds
    if args.local_epochs is not None:
        config.local_epochs = args.local_epochs
    if args.data is not None:
        config.kaggle_tumor_dir = args.data
    train_federated(config)


if __name__ == "__main__":
    main()
