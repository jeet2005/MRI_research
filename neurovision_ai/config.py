"""Central configuration for the NeuroVision-AI pipeline."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@dataclass
class Config:
    # Paths
    data_root: str = "data/"
    kaggle_brats_dir: str = "data/brats2021/"
    kaggle_tumor_dir: str = "data/tumor_classified/"
    kaggle_binary_tumor_dir: str = "data/tumor_binary/"
    kaggle_alzheimer_dir: str = "data/alzheimers/"
    synthetic_output_dir: str = "data/synthetic/"
    checkpoint_dir: str = "checkpoints/"
    results_dir: str = "results/"
    xai_output_dir: str = "results/explanations/"
    federated_dir: str = "federated/"

    # DDPM
    ddpm_image_size: int = 128
    ddpm_T: int = 1000
    ddpm_epochs: int = 100
    ddpm_batch_size: int = 16
    ddpm_lr: float = 2e-4
    ddpm_weight_decay: float = 1e-4
    ddpm_checkpoint: str = "checkpoints/ddpm_best.pth"
    n_synthetic_per_class: int = 200

    # Backbone
    image_size: int = 224
    num_classes: int = 4
    backbone_epochs: int = 50
    backbone_batch: int = 32
    backbone_lr: float = 3e-4
    backbone_weight_decay: float = 1e-2
    age_loss_lambda: float = 0.1
    backbone_checkpoint: str = "checkpoints/backbone_best.pth"
    early_stopping_patience: int = 10

    # Federated
    n_nodes: int = 3
    global_rounds: int = 20
    local_epochs: int = 5
    local_lr: float = 1e-4
    dp_noise: float = 0.005
    fed_strategy: str = "non_iid"

    # Few-shot
    n_way: int = 4
    k_shot: int = 5
    n_query: int = 15
    n_episodes_train: int = 1000
    n_episodes_val: int = 200
    n_episodes_test: int = 600
    fewshot_lr: float = 1e-3

    # Hardware
    device: str = "cuda"
    num_workers: int = 4
    seed: int = 42

    CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

    def __post_init__(self) -> None:
        seed_everything(self.seed)
        for path in (
            self.data_root,
            self.synthetic_output_dir,
            self.checkpoint_dir,
            self.results_dir,
            self.xai_output_dir,
            self.federated_dir,
        ):
            Path(path).mkdir(parents=True, exist_ok=True)
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"

    @property
    def class_names(self) -> list[str]:
        return list(self.CLASS_NAMES)

    def as_paths(self) -> dict[str, Path]:
        """Return common paths as Path objects for scripts that need them."""
        return {
            "data_root": Path(self.data_root),
            "kaggle_brats_dir": Path(self.kaggle_brats_dir),
            "kaggle_tumor_dir": Path(self.kaggle_tumor_dir),
            "kaggle_binary_tumor_dir": Path(self.kaggle_binary_tumor_dir),
            "kaggle_alzheimer_dir": Path(self.kaggle_alzheimer_dir),
            "synthetic_output_dir": Path(self.synthetic_output_dir),
            "checkpoint_dir": Path(self.checkpoint_dir),
            "results_dir": Path(self.results_dir),
            "xai_output_dir": Path(self.xai_output_dir),
            "federated_dir": Path(self.federated_dir),
        }
