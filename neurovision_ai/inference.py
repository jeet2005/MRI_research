"""Single-image NeuroVision-AI inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from config import Config
from dataset.augment import build_eval_transform
from module2_backbone.fusion_model import NeuroVisionBackbone
from module4_xai.gradcam import GradCAM
from module4_xai.visualize_heatmap import overlay_heatmap_on_mri


def load_and_preprocess(image_path: str | Path, image_size: int = 224) -> torch.Tensor:
    """Load one MRI JPG/PNG and return a normalized tensor batch."""
    image = Image.open(image_path).convert("RGB")
    transform = build_eval_transform(image_size)
    return transform(image).unsqueeze(0)


def run_inference(image_path: str | Path, model_path: str | Path, device: str = "cuda") -> dict[str, object]:
    """Run tumor classification, brain-age prediction, and Grad-CAM."""
    config = Config()
    resolved_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    model = NeuroVisionBackbone(num_classes=config.num_classes, pretrained=False).to(resolved_device)
    checkpoint = torch.load(Path(model_path), map_location=resolved_device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()

    image_tensor = load_and_preprocess(image_path, image_size=config.image_size).to(resolved_device)
    with torch.enable_grad():
        cls_out, age_out, _ = model(image_tensor)
        predicted_idx = int(cls_out.argmax(dim=-1).item())
        predicted_class = config.class_names[predicted_idx]
        confidence = float(cls_out.softmax(dim=-1).max().item())
        predicted_age = float(age_out.item())

        gcam = GradCAM(model, target_layer=model.gradcam_target_layer())
        heatmap = gcam.generate(image_tensor, target_class=predicted_idx)
        gcam.remove_hooks()

    overlay = overlay_heatmap_on_mri(image_path, heatmap)
    image_path = Path(image_path)
    save_path = image_path.with_name(f"{image_path.stem}_explained.png")
    Image.fromarray(overlay).save(save_path)

    print(f"Tumor type  : {predicted_class}")
    print(f"Confidence  : {confidence:.1%}")
    print(f"Brain age   : {predicted_age:.1f} years")
    print(f"Heatmap saved: {save_path}")

    return {
        "class": predicted_class,
        "confidence": confidence,
        "brain_age": predicted_age,
        "heatmap_path": str(save_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="checkpoints/backbone_best.pth")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_inference(args.image, args.model, device=args.device)


if __name__ == "__main__":
    main()
