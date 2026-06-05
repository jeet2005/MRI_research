"""N-way K-shot episode generation."""

from __future__ import annotations

import random
from collections import defaultdict

import torch
from torch.utils.data import Dataset, Subset


def _dataset_labels(dataset: Dataset) -> list[int]:
    if isinstance(dataset, Subset):
        parent_labels = _dataset_labels(dataset.dataset)
        return [parent_labels[i] for i in dataset.indices]
    if hasattr(dataset, "labels"):
        return list(dataset.labels)
    labels: list[int] = []
    for idx in range(len(dataset)):
        labels.append(int(dataset[idx][1]))
    return labels


class EpisodeSampler:
    """Generate support/query episodes for prototypical learning."""

    def __init__(
        self,
        dataset: Dataset,
        n_way: int = 4,
        k_shot: int = 5,
        n_query: int = 15,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.rng = random.Random(seed)
        self.class_indices = self._build_class_index()
        if len(self.class_indices) < self.n_way:
            raise ValueError(f"Dataset has {len(self.class_indices)} classes, but n_way={self.n_way}")

    def _build_class_index(self) -> dict[int, list[int]]:
        labels = _dataset_labels(self.dataset)
        class_indices: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            class_indices[int(label)].append(idx)
        return dict(class_indices)

    def _choose_indices(self, candidates: list[int], count: int) -> list[int]:
        if len(candidates) >= count:
            return self.rng.sample(candidates, count)
        return [self.rng.choice(candidates) for _ in range(count)]

    def sample_episode(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return support and query tensors with labels remapped to 0..N-1."""
        selected_classes = self.rng.sample(list(self.class_indices.keys()), self.n_way)
        support_images: list[torch.Tensor] = []
        support_labels: list[int] = []
        query_images: list[torch.Tensor] = []
        query_labels: list[int] = []

        for remapped_label, class_id in enumerate(selected_classes):
            required = self.k_shot + self.n_query
            chosen = self._choose_indices(self.class_indices[class_id], required)
            support_idx = chosen[: self.k_shot]
            query_idx = chosen[self.k_shot :]
            for idx in support_idx:
                support_images.append(self.dataset[idx][0])
                support_labels.append(remapped_label)
            for idx in query_idx:
                query_images.append(self.dataset[idx][0])
                query_labels.append(remapped_label)

        return (
            torch.stack(support_images),
            torch.tensor(support_labels, dtype=torch.long),
            torch.stack(query_images),
            torch.tensor(query_labels, dtype=torch.long),
        )
