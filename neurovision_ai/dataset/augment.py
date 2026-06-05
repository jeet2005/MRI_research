"""Image augmentation and normalization pipelines."""

from __future__ import annotations

from torchvision import transforms


def build_ddpm_transform(image_size: int = 128) -> transforms.Compose:
    """Transform single-channel MRI-like images into tensors in [-1, 1]."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )


def build_train_transform(image_size: int = 224) -> transforms.Compose:
    """Training augmentations for tumor classification."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic preprocessing for validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
