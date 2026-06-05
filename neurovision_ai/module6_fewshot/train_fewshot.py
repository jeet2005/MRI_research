"""Train and evaluate the prototypical few-shot head."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from tqdm import tqdm

from config import Config, seed_everything
from dataset.augment import build_eval_transform
from dataset.mri_dataset import ImageClassificationDataset, split_indices_stratified
from module2_backbone.fusion_model import NeuroVisionBackbone
from module6_fewshot.episode_sampler import EpisodeSampler
from module6_fewshot.prototypical_net import PrototypicalHead


@torch.no_grad()
def _extract_features(backbone: NeuroVisionBackbone, images: torch.Tensor) -> torch.Tensor:
    _, _, features = backbone(images)
    return features


def evaluate_episodes(
    backbone: NeuroVisionBackbone,
    proto_head: PrototypicalHead,
    sampler: EpisodeSampler,
    n_episodes: int = 200,
    device: str | torch.device = "cpu",
) -> tuple[float, float]:
    """Return mean accuracy and 95% CI over sampled episodes."""
    resolved_device = torch.device(device)
    backbone.eval()
    proto_head.eval()
    accuracies: list[float] = []
    with torch.no_grad():
        for _ in tqdm(range(n_episodes), desc="Few-shot evaluation"):
            support_imgs, support_labels, query_imgs, query_labels = sampler.sample_episode()
            support_imgs = support_imgs.to(resolved_device)
            query_imgs = query_imgs.to(resolved_device)
            support_labels = support_labels.to(resolved_device)
            query_labels = query_labels.to(resolved_device)

            support_feats = _extract_features(backbone, support_imgs)
            query_feats = _extract_features(backbone, query_imgs)
            log_probs = proto_head(support_feats, support_labels, query_feats, sampler.n_way)
            acc = (log_probs.argmax(dim=-1) == query_labels).float().mean().item()
            accuracies.append(acc)
    mean_acc = float(np.mean(accuracies)) if accuracies else 0.0
    ci95 = float(1.96 * np.std(accuracies, ddof=1) / math.sqrt(len(accuracies))) if len(accuracies) > 1 else 0.0
    return mean_acc, ci95


def train_fewshot(backbone_path: str | Path, dataset_path: str | Path, config: Config) -> Path:
    """Train the PrototypicalHead on frozen NeuroVision embeddings."""
    seed_everything(config.seed)
    device = torch.device(config.device)
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)

    dataset = ImageClassificationDataset(
        dataset_path,
        classes=config.class_names,
        transform=build_eval_transform(config.image_size),
        return_age=False,
        seed=config.seed,
    )
    train_idx, val_idx, test_idx = split_indices_stratified(dataset.labels, seed=config.seed)
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    test_dataset = Subset(dataset, test_idx)

    backbone = NeuroVisionBackbone(num_classes=config.num_classes, pretrained=False).to(device)
    checkpoint = torch.load(Path(backbone_path), map_location=device)
    backbone.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad_(False)

    proto_head = PrototypicalHead(feat_dim=backbone.feat_dim, proj_dim=512).to(device)
    optimizer = torch.optim.Adam(proto_head.parameters(), lr=config.fewshot_lr)
    train_sampler = EpisodeSampler(train_dataset, n_way=config.n_way, k_shot=config.k_shot, n_query=config.n_query, seed=config.seed)
    val_sampler = EpisodeSampler(val_dataset, n_way=config.n_way, k_shot=config.k_shot, n_query=config.n_query, seed=config.seed + 1)

    best_val_acc = 0.0
    best_path = Path(config.checkpoint_dir) / "fewshot_proto_head_best.pth"
    for episode in tqdm(range(1, config.n_episodes_train + 1), desc="Few-shot training"):
        proto_head.train()
        support_imgs, support_labels, query_imgs, query_labels = train_sampler.sample_episode()
        support_imgs = support_imgs.to(device)
        query_imgs = query_imgs.to(device)
        support_labels = support_labels.to(device)
        query_labels = query_labels.to(device)

        with torch.no_grad():
            support_feats = _extract_features(backbone, support_imgs)
            query_feats = _extract_features(backbone, query_imgs)

        log_probs = proto_head(support_feats, support_labels, query_feats, n_way=config.n_way)
        loss = F.nll_loss(log_probs, query_labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if episode == 1 or episode % 100 == 0:
            val_acc, val_ci = evaluate_episodes(backbone, proto_head, val_sampler, n_episodes=config.n_episodes_val, device=device)
            print(f"Episode {episode} - Val Acc: {val_acc:.4f} +/- {val_ci:.4f}")
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "proto_head_state_dict": proto_head.state_dict(),
                        "episode": episode,
                        "val_accuracy": val_acc,
                        "config": config.__dict__,
                    },
                    best_path,
                )

    best_checkpoint = torch.load(best_path, map_location=device)
    proto_head.load_state_dict(best_checkpoint["proto_head_state_dict"])
    comparisons = {}
    for k in (5, 10):
        sampler = EpisodeSampler(test_dataset, n_way=config.n_way, k_shot=k, n_query=config.n_query, seed=config.seed + k)
        mean_acc, ci95 = evaluate_episodes(backbone, proto_head, sampler, n_episodes=config.n_episodes_test, device=device)
        comparisons[f"{k}_shot"] = {"accuracy": mean_acc, "ci95": ci95, "chance": 1.0 / config.n_way}

    results = {"best_val_accuracy": best_val_acc, "test": comparisons, "checkpoint": str(best_path)}
    with (Path(config.results_dir) / "fewshot_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="checkpoints/backbone_best.pth")
    parser.add_argument("--data", default=None)
    parser.add_argument("--k-shot", type=int, default=None)
    args = parser.parse_args()
    config = Config()
    if args.k_shot is not None:
        config.k_shot = args.k_shot
    train_fewshot(args.backbone, args.data or config.kaggle_tumor_dir, config)


if __name__ == "__main__":
    main()
