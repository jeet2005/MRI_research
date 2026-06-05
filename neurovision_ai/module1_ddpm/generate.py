"""Generate synthetic MRI images from a trained DDPM checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from config import Config, seed_everything
from module1_ddpm.ddpm import DDPM
from module1_ddpm.unet import UNet


def _tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = ((tensor.squeeze().detach().cpu().clamp(-1, 1) + 1.0) * 127.5).numpy().astype("uint8")
    return Image.fromarray(array, mode="L")


def generate_synthetic_dataset(
    model_path: str | Path,
    output_dir: str | Path,
    n_per_class: int = 200,
    classes: list[str] | None = None,
    image_size: int = 128,
    T: int = 1000,
    batch_size: int = 16,
    device: str | torch.device | None = None,
) -> dict[str, int]:
    """
    Generate an unconditional synthetic dataset organized by class folders.

    The DDPM itself is unconditional as specified by the UNet interface; class
    folders make the generated set compatible with downstream balancing code.
    """
    config = Config()
    seed_everything(config.seed)
    class_names = classes or config.class_names
    device = torch.device(device or config.device)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    model = UNet(in_channels=1, out_channels=1).to(device)
    checkpoint = torch.load(Path(model_path), map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    ddpm = DDPM(T=T)

    summary: dict[str, int] = {}
    for class_name in class_names:
        class_dir = output_root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        progress = tqdm(total=n_per_class, desc=f"Generating {class_name}")
        while written < n_per_class:
            current_batch = min(batch_size, n_per_class - written)
            samples = ddpm.p_sample_loop(model, (current_batch, 1, image_size, image_size), device=device)
            for sample in samples:
                image = _tensor_to_image(sample)
                image.save(class_dir / f"synth_{written:05d}.png")
                written += 1
                progress.update(1)
        progress.close()
        summary[class_name] = written
    print(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/ddpm_best.pth")
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--n-per-class", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    generate_synthetic_dataset(args.model, args.output_dir, args.n_per_class, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
