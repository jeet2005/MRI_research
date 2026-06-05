"""Dataset partitioning for simulated federated hospital nodes."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset, Subset

from config import Config
from dataset.augment import build_train_transform
from dataset.mri_dataset import ImageClassificationDataset


def get_dataset_labels(dataset: Dataset) -> list[int]:
    """Read labels from supported datasets and subsets."""
    if isinstance(dataset, Subset):
        parent_labels = get_dataset_labels(dataset.dataset)
        return [parent_labels[i] for i in dataset.indices]
    if hasattr(dataset, "labels"):
        return list(dataset.labels)
    labels: list[int] = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        labels.append(int(item[1]))
    return labels


def _iid_partition(indices: list[int], n_nodes: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    shuffled = list(indices)
    rng.shuffle(shuffled)
    return [chunk.tolist() for chunk in np.array_split(np.asarray(shuffled), n_nodes)]


def _non_iid_partition(labels: list[int], n_nodes: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    class_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        class_to_indices[int(label)].append(idx)
    for values in class_to_indices.values():
        rng.shuffle(values)

    node_indices: list[list[int]] = [[] for _ in range(n_nodes)]
    if n_nodes == 3 and len(class_to_indices) >= 4:
        class_weights = {
            0: [0.60, 0.20, 0.20],
            1: [0.20, 0.60, 0.20],
            2: [0.20, 0.20, 0.60],
            3: [0.20, 0.20, 0.60],
        }
    else:
        class_weights = {
            cls: np.random.default_rng(seed + cls).dirichlet(np.full(n_nodes, 0.7)).tolist()
            for cls in class_to_indices
        }

    for cls, indices in class_to_indices.items():
        weights = np.asarray(class_weights.get(cls, np.ones(n_nodes) / n_nodes), dtype=float)
        weights = weights / weights.sum()
        counts = np.floor(weights * len(indices)).astype(int)
        while counts.sum() < len(indices):
            counts[int(np.argmax(weights - counts / max(len(indices), 1)))] += 1
        cursor = 0
        for node_id, count in enumerate(counts):
            node_indices[node_id].extend(indices[cursor : cursor + int(count)])
            cursor += int(count)

    for values in node_indices:
        rng.shuffle(values)
    return node_indices


def partition_indices_by_strategy(
    labels: list[int],
    n_nodes: int = 3,
    strategy: str = "non_iid",
    seed: int = 42,
) -> list[list[int]]:
    """Partition relative dataset indices by IID or non-IID strategy."""
    if n_nodes <= 0:
        raise ValueError("n_nodes must be positive")
    indices = list(range(len(labels)))
    if strategy == "iid":
        return _iid_partition(indices, n_nodes, seed)
    if strategy == "non_iid":
        return _non_iid_partition(labels, n_nodes, seed)
    raise ValueError("strategy must be 'iid' or 'non_iid'")


def _save_partition_stats(
    node_subsets: list[Subset],
    labels: list[int],
    output_dir: str | Path,
    class_names: list[str],
) -> Path:
    stats = {}
    for node_id, subset in enumerate(node_subsets, start=1):
        counts = Counter(labels[i] for i in subset.indices)
        stats[f"node_{node_id}"] = {
            "size": len(subset),
            "class_counts": {class_names[label]: int(counts.get(label, 0)) for label in range(len(class_names))},
        }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "node_stats.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    return path


def split_dataset_into_nodes(
    dataset_path: str | Path,
    n_nodes: int = 3,
    strategy: str = "non_iid",
    dataset: Dataset | None = None,
    output_dir: str | Path = "federated",
    seed: int = 42,
) -> list[Subset]:
    """Split a dataset into simulated hospital node partitions."""
    config = Config()
    base_dataset = dataset or ImageClassificationDataset(
        dataset_path,
        classes=config.class_names,
        transform=build_train_transform(config.image_size),
        return_age=True,
        seed=seed,
    )
    labels = get_dataset_labels(base_dataset)
    node_indices = partition_indices_by_strategy(labels, n_nodes=n_nodes, strategy=strategy, seed=seed)
    node_subsets = [Subset(base_dataset, indices) for indices in node_indices]
    _save_partition_stats(node_subsets, labels, output_dir, config.class_names)
    return node_subsets
