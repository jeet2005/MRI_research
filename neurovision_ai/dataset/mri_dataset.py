"""PyTorch datasets for MRI classification and pseudo-age experiments."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Callable, Iterable

import torch
from PIL import Image
from torch.utils.data import Dataset

from .augment import build_eval_transform


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_ALIASES = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "pituitary": "pituitary",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "no tumor": "notumor",
    "normal": "notumor",
}
PSEUDO_AGE_RANGES = {
    "notumor": (35.0, 50.0),
    "glioma": (45.0, 70.0),
    "meningioma": (40.0, 65.0),
    "pituitary": (20.0, 50.0),
}


def normalize_class_name(name: str) -> str:
    """Normalize dataset folder names to the project class vocabulary."""
    clean = name.strip().lower().replace("-", "_")
    return CLASS_ALIASES.get(clean, clean)


def infer_class_from_path(path: Path, class_names: Iterable[str]) -> str | None:
    """Infer the class label from any folder component in a path."""
    allowed = {normalize_class_name(c) for c in class_names}
    for part in reversed(path.parts[:-1]):
        normalized = normalize_class_name(part)
        if normalized in allowed:
            return normalized
    return None


def deterministic_uniform(key: str, low: float, high: float, seed: int = 42) -> float:
    """Sample a reproducible uniform value for a stable string key."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    value = int(digest[:12], 16) / float(0xFFFFFFFFFFFF)
    return low + (high - low) * value


def pseudo_age_for_class(class_name: str, sample_key: str, seed: int = 42) -> float:
    """Assign a reproducible pseudo-age for datasets that do not include ages."""
    low, high = PSEUDO_AGE_RANGES[normalize_class_name(class_name)]
    return deterministic_uniform(sample_key, low, high, seed=seed)


class ImageClassificationDataset(Dataset):
    """
    Classification dataset for Kaggle tumor MRI folders.

    The loader scans recursively and labels files by matching any parent folder
    name against the class list. This supports the common Training/Testing
    nesting used by Kaggle MRI image datasets.
    """

    def __init__(
        self,
        root: str | Path,
        classes: list[str] | None = None,
        transform: Callable | None = None,
        channels: int = 3,
        return_age: bool = True,
        return_path: bool = False,
        synthetic_root: str | Path | None = None,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        self.classes = [normalize_class_name(c) for c in (classes or DEFAULT_CLASSES)]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.transform = transform or build_eval_transform()
        self.channels = channels
        self.return_age = return_age
        self.return_path = return_path
        self.seed = seed
        self.samples: list[tuple[Path, int, str]] = []

        scan_roots = [self.root]
        if synthetic_root is not None:
            scan_roots.append(Path(synthetic_root))
        for scan_root in scan_roots:
            self.samples.extend(self._collect_samples(scan_root))

        self.samples.sort(key=lambda item: str(item[0]).lower())
        if not self.samples:
            roots = ", ".join(str(r) for r in scan_roots)
            raise FileNotFoundError(f"No MRI images with known class folders found under: {roots}")

    def _collect_samples(self, root: Path) -> list[tuple[Path, int, str]]:
        if not root.exists():
            return []
        found: list[tuple[Path, int, str]] = []
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMG_EXTENSIONS:
                continue
            class_name = infer_class_from_path(path, self.classes)
            if class_name is None:
                continue
            found.append((path, self.class_to_idx[class_name], class_name))
        return found

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def labels(self) -> list[int]:
        return [label for _, label, _ in self.samples]

    def __getitem__(self, idx: int):
        path, label, class_name = self.samples[idx]
        mode = "L" if self.channels == 1 else "RGB"
        image = Image.open(path).convert(mode)
        tensor = self.transform(image)

        output: list[object] = [tensor, torch.tensor(label, dtype=torch.long)]
        if self.return_age:
            age = pseudo_age_for_class(class_name, str(path), seed=self.seed)
            output.append(torch.tensor(age, dtype=torch.float32))
        if self.return_path:
            output.append(str(path))
        return tuple(output)


def split_indices_stratified(
    labels: list[int],
    train_size: float = 0.7,
    val_size: float = 0.15,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Create train/val/test indices while preserving class balance when possible."""
    from sklearn.model_selection import train_test_split

    indices = list(range(len(labels)))
    stratify = labels if len(set(labels)) > 1 else None
    train_idx, tmp_idx, train_y, tmp_y = train_test_split(
        indices,
        labels,
        train_size=train_size,
        random_state=seed,
        stratify=stratify,
    )
    relative_val = val_size / (1.0 - train_size)
    tmp_stratify = tmp_y if len(set(tmp_y)) > 1 else None
    val_idx, test_idx = train_test_split(
        tmp_idx,
        train_size=relative_val,
        random_state=seed,
        stratify=tmp_stratify,
    )
    return train_idx, val_idx, test_idx


def seed_worker(worker_id: int) -> None:
    """Seed DataLoader workers deterministically."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed + worker_id)
