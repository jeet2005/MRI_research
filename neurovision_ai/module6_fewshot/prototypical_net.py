"""Prototypical Network head for frozen MRI embeddings."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class PrototypicalHead(nn.Module):
    """Projection head and prototype classifier."""

    def __init__(self, feat_dim: int = 1792, proj_dim: int = 512) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )

    def compute_prototypes(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor,
        n_way: int,
    ) -> torch.Tensor:
        """Compute one prototype per episode class."""
        prototypes = []
        for class_id in range(n_way):
            class_features = support_features[support_labels == class_id]
            if class_features.numel() == 0:
                raise ValueError(f"No support features for class {class_id}")
            prototypes.append(class_features.mean(dim=0))
        return torch.stack(prototypes, dim=0)

    def forward(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor,
        query_features: torch.Tensor,
        n_way: int,
    ) -> torch.Tensor:
        """Return log probabilities for each query image."""
        support_z = self.proj(support_features)
        query_z = self.proj(query_features)
        prototypes = self.compute_prototypes(support_z, support_labels, n_way)
        distances = torch.cdist(query_z, prototypes, p=2).pow(2)
        return F.log_softmax(-distances, dim=-1)
