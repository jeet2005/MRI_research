"""Train the DDPM module on grayscale tumor MRI slices."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from config import Config, seed_everything
from dataset.augment import build_ddpm_transform
from dataset.mri_dataset import ImageClassificationDataset, seed_worker
from module1_ddpm.ddpm import DDPM
from module1_ddpm.unet import UNet


def _resolve_training_args(
    config_or_dataset_path: Config | str | Path,
    save_dir: str | Path | None,
    epochs: int | None,
    batch_size: int | None,
) -> tuple[Config, Path, Path, int, int]:
    if isinstance(config_or_dataset_path, Config):
        config = config_or_dataset_path
        dataset_path = Path(config.kaggle_tumor_dir)
        output_dir = Path(save_dir or config.checkpoint_dir)
        resolved_epochs = epochs or config.ddpm_epochs
        resolved_batch = batch_size or config.ddpm_batch_size
    else:
        config = Config()
        dataset_path = Path(config_or_dataset_path)
        output_dir = Path(save_dir or config.checkpoint_dir)
        resolved_epochs = epochs or config.ddpm_epochs
        resolved_batch = batch_size or config.ddpm_batch_size
    output_dir.mkdir(parents=True, exist_ok=True)
    return config, dataset_path, output_dir, resolved_epochs, resolved_batch


def save_image_grid(samples: torch.Tensor, output_path: str | Path) -> Path:
    """Save DDPM samples after remapping [-1, 1] to [0, 1]."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image((samples.detach().cpu() + 1.0) / 2.0, path, nrow=max(1, int(samples.shape[0] ** 0.5)))
    return path


def train_ddpm(
    config_or_dataset_path: Config | str | Path,
    save_dir: str | Path | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
) -> Path:
    """Train a DDPM UNet and return the best checkpoint path."""
    config, dataset_path, output_dir, epochs, batch_size = _resolve_training_args(
        config_or_dataset_path, save_dir, epochs, batch_size
    )
    seed_everything(config.seed)
    device = torch.device(config.device)

    dataset = ImageClassificationDataset(
        dataset_path,
        classes=config.class_names,
        transform=build_ddpm_transform(config.ddpm_image_size),
        channels=1,
        return_age=False,
        seed=config.seed,
    )
    generator = torch.Generator().manual_seed(config.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
    )

    model = UNet(in_channels=1, out_channels=1).to(device)
    ddpm = DDPM(T=config.ddpm_T)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.ddpm_lr, weight_decay=config.ddpm_weight_decay)

    metrics_path = output_dir / "ddpm_metrics.csv"
    best_loss = float("inf")
    best_path = Path(config.ddpm_checkpoint)
    best_path.parent.mkdir(parents=True, exist_ok=True)

    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "loss"])
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            model.train()
            losses: list[float] = []
            loop = tqdm(dataloader, desc=f"DDPM epoch {epoch}/{epochs}")
            for batch in loop:
                x0 = batch[0].to(device, non_blocking=True)
                t = torch.randint(0, ddpm.T, (x0.shape[0],), device=device).long()
                loss = ddpm.p_losses(model, x0, t)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                losses.append(float(loss.item()))
                loop.set_postfix(loss=f"{losses[-1]:.4f}")

            epoch_loss = sum(losses) / max(len(losses), 1)
            writer.writerow({"epoch": epoch, "loss": epoch_loss})
            handle.flush()

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "loss": epoch_loss,
                "config": config.__dict__,
            }
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                torch.save(checkpoint, best_path)
            if epoch == 1 or epoch % 10 == 0:
                torch.save(checkpoint, output_dir / f"ddpm_epoch_{epoch:03d}.pth")
                samples = ddpm.p_sample_loop(model, shape=(4, 1, config.ddpm_image_size, config.ddpm_image_size), device=device)
                save_image_grid(samples, output_dir / f"sample_epoch_{epoch:03d}.png")

    print(f"Best DDPM checkpoint saved to {best_path}")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    config = Config()
    train_ddpm(args.dataset_path or config, save_dir=args.save_dir, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
