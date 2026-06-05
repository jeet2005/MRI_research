"""Alzheimer MRI dataset with reproducible pseudo-age labels."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from dataset.augment import build_eval_transform
from dataset.mri_dataset import IMG_EXTENSIONS, seed_worker


ALZHEIMER_CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
AGE_RANGES = {
    "NonDemented": (60.0, 75.0),
    "VeryMildDemented": (65.0, 80.0),
    "MildDemented": (70.0, 85.0),
    "ModerateDemented": (75.0, 90.0),
}


def _norm(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")


def _deterministic_age(path: Path, class_name: str, seed: int = 42) -> float:
    low, high = AGE_RANGES[class_name]
    digest = hashlib.sha256(f"{seed}:{path}".encode("utf-8")).hexdigest()
    value = int(digest[:12], 16) / float(0xFFFFFFFFFFFF)
    return low + (high - low) * value


class AlzheimerAgeDataset(Dataset):
    """Dataset wrapper for tourist55/alzheimers-dataset-4-class-of-images."""

    def __init__(
        self,
        root: str | Path,
        image_size: int = 224,
        transform=None,
        seed: int = 42,
        batch_size: int = 32,
        num_workers: int = 4,
    ) -> None:
        self.root = Path(root)
        self.transform = transform or build_eval_transform(image_size)
        self.seed = seed
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.classes = list(ALZHEIMER_CLASSES)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples: list[tuple[Path, int, str]] = []
        self._collect_samples()
        if not self.samples:
            raise FileNotFoundError(f"No Alzheimer MRI images found under {self.root}")

    def _collect_samples(self) -> None:
        normalized_to_class = {_norm(name): name for name in self.classes}
        for path in self.root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMG_EXTENSIONS:
                continue
            matched = None
            for part in reversed(path.parts[:-1]):
                matched = normalized_to_class.get(_norm(part))
                if matched is not None:
                    break
            if matched is not None:
                self.samples.append((path, self.class_to_idx[matched], matched))
        self.samples.sort(key=lambda item: str(item[0]).lower())

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def labels(self) -> list[int]:
        return [label for _, label, _ in self.samples]

    def __getitem__(self, idx: int):
        path, label, class_name = self.samples[idx]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        age = _deterministic_age(path, class_name, seed=self.seed)
        return tensor, torch.tensor(age, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

    def build_class_loaders(self, batch_size: int | None = None, num_workers: int | None = None) -> dict[str, DataLoader]:
        indices_by_class: dict[int, list[int]] = defaultdict(list)
        for idx, (_, label, _) in enumerate(self.samples):
            indices_by_class[label].append(idx)
        loaders: dict[str, DataLoader] = {}
        for class_name, class_id in self.class_to_idx.items():
            subset = Subset(self, indices_by_class.get(class_id, []))
            loaders[class_name] = DataLoader(
                subset,
                batch_size=batch_size or self.batch_size,
                shuffle=False,
                num_workers=self.num_workers if num_workers is None else num_workers,
                worker_init_fn=seed_worker,
            )
        return loaders

    @property
    def class_loaders(self) -> dict[str, DataLoader]:
        return self.build_class_loaders()
