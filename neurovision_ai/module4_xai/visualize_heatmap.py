"""Visualization helpers for Grad-CAM outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from module4_xai.gradcam import GradCAM


def _image_to_rgb_array(original_image) -> np.ndarray:
    if isinstance(original_image, (str, Path)):
        return np.asarray(Image.open(original_image).convert("RGB"), dtype=np.uint8)
    if isinstance(original_image, Image.Image):
        return np.asarray(original_image.convert("RGB"), dtype=np.uint8)
    if torch.is_tensor(original_image):
        tensor = original_image.detach().cpu()
        if tensor.ndim == 4:
            tensor = tensor[0]
        if tensor.ndim == 3 and tensor.shape[0] in (1, 3):
            tensor = tensor.permute(1, 2, 0)
        arr = tensor.numpy()
    else:
        arr = np.asarray(original_image)

    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    arr = arr.astype(np.float32)
    if arr.min() < 0:
        arr = (arr + 1.0) / 2.0
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def overlay_heatmap_on_mri(
    original_image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: str = "jet",
) -> np.ndarray:
    """Overlay a Grad-CAM heatmap onto an MRI image."""
    original_rgb = _image_to_rgb_array(original_image)
    heat = np.asarray(heatmap, dtype=np.float32)
    if heat.shape[:2] != original_rgb.shape[:2]:
        heat_img = Image.fromarray((np.clip(heat, 0, 1) * 255).astype(np.uint8), mode="L")
        heat_img = heat_img.resize((original_rgb.shape[1], original_rgb.shape[0]), Image.BILINEAR)
        heat = np.asarray(heat_img, dtype=np.float32) / 255.0
    cmap = plt.get_cmap(colormap)
    colored = (cmap(np.clip(heat, 0, 1))[:, :, :3] * 255.0).astype(np.float32)
    blended = alpha * colored + (1.0 - alpha) * original_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def batch_explain(
    model: torch.nn.Module,
    dataloader,
    output_dir: str | Path,
    n_samples: int = 20,
    class_names: list[str] | None = None,
) -> list[Path]:
    """Save side-by-side original, heatmap, and overlay figures."""
    out_dir = Path(output_dir) / "explanations"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    model.eval()
    names = class_names or ["glioma", "meningioma", "notumor", "pituitary"]
    target_layer = model.gradcam_target_layer() if hasattr(model, "gradcam_target_layer") else model.encoder.conv_head
    gcam = GradCAM(model, target_layer=target_layer)
    saved: list[Path] = []
    count = 0

    try:
        for batch in tqdm(dataloader, desc="Grad-CAM explanations"):
            images = batch[0].to(device)
            labels = batch[1]
            with torch.no_grad():
                logits, _, _ = model(images)
                probs = logits.softmax(dim=-1)
                preds = probs.argmax(dim=-1)
                confs = probs.max(dim=-1).values

            for idx in range(images.shape[0]):
                if count >= n_samples:
                    return saved
                image = images[idx : idx + 1]
                pred = int(preds[idx].item())
                heatmap = gcam.generate(image, target_class=pred)
                original = images[idx].detach().cpu()
                overlay = overlay_heatmap_on_mri(original, heatmap)

                fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
                axes[0].imshow(_image_to_rgb_array(original))
                axes[0].set_title("Original")
                axes[1].imshow(heatmap, cmap="jet")
                axes[1].set_title("Heatmap")
                axes[2].imshow(overlay)
                axes[2].set_title("Overlay")
                for ax in axes:
                    ax.axis("off")
                true_label = names[int(labels[idx].item())] if labels is not None else "unknown"
                fig.suptitle(f"Predicted: {names[pred]} ({float(confs[idx]):.1%}) | True: {true_label}")
                fig.tight_layout()
                path = out_dir / f"sample_{count:03d}.png"
                fig.savefig(path, dpi=160)
                plt.close(fig)
                saved.append(path)
                count += 1
        return saved
    finally:
        gcam.remove_hooks()
