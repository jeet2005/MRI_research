"""Master entrypoint for the NeuroVision-AI pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from config import Config
from dataset.augment import build_eval_transform
from dataset.mri_dataset import ImageClassificationDataset, split_indices_stratified
from module2_backbone.fusion_model import NeuroVisionBackbone


def load_best_model(config: Config) -> NeuroVisionBackbone:
    """Load the best centralized backbone checkpoint."""
    checkpoint_path = Path(config.backbone_checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Backbone checkpoint not found: {checkpoint_path}")
    model = NeuroVisionBackbone(num_classes=config.num_classes, pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.to(config.device)
    model.eval()
    return model


def build_test_loader(config: Config) -> DataLoader:
    """Build the held-out tumor classification test loader."""
    dataset = ImageClassificationDataset(
        config.kaggle_tumor_dir,
        classes=config.class_names,
        transform=build_eval_transform(config.image_size),
        return_age=True,
        return_path=True,
        seed=config.seed,
    )
    _, _, test_idx = split_indices_stratified(dataset.labels, seed=config.seed)
    return DataLoader(
        Subset(dataset, test_idx),
        batch_size=config.backbone_batch,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.device == "cuda",
    )


def first_test_image(config: Config) -> Path:
    """Return one held-out image path for demo inference."""
    dataset = ImageClassificationDataset(
        config.kaggle_tumor_dir,
        classes=config.class_names,
        transform=build_eval_transform(config.image_size),
        return_age=True,
        return_path=True,
        seed=config.seed,
    )
    _, _, test_idx = split_indices_stratified(dataset.labels, seed=config.seed)
    item = dataset[test_idx[0]]
    return Path(item[-1])


def run_pipeline(stage: str, config: Config) -> None:
    """Run one stage or the full end-to-end workflow."""
    if stage in ("all", "ddpm"):
        print("=== Module 1: Training DDPM ===")
        from module1_ddpm.generate import generate_synthetic_dataset
        from module1_ddpm.train_ddpm import train_ddpm

        train_ddpm(config)
        generate_synthetic_dataset(
            config.ddpm_checkpoint,
            config.synthetic_output_dir,
            n_per_class=config.n_synthetic_per_class,
            classes=config.class_names,
            image_size=config.ddpm_image_size,
            T=config.ddpm_T,
            device=config.device,
        )

    if stage in ("all", "backbone"):
        print("=== Module 2: Training Backbone ===")
        from module2_backbone.train_backbone import train

        train(config)

    if stage in ("all", "federated"):
        print("=== Module 3: Federated Training ===")
        from module3_federated.train_federated import train_federated

        train_federated(config)

    if stage in ("all", "xai"):
        print("=== Module 4: Generating Explanations ===")
        from module4_xai.visualize_heatmap import batch_explain

        model = load_best_model(config)
        test_loader = build_test_loader(config)
        batch_explain(model, test_loader, config.xai_output_dir, n_samples=20, class_names=config.class_names)

    if stage in ("all", "age"):
        print("=== Module 5: Brain Age Gap Analysis ===")
        from module5_brain_age.evaluate_age_gap import compute_age_gap_analysis

        model = load_best_model(config)
        compute_age_gap_analysis(model, config.kaggle_alzheimer_dir, output_dir=config.results_dir, device=config.device)

    if stage in ("all", "fewshot"):
        print("=== Module 6: Few-Shot Training ===")
        from module6_fewshot.train_fewshot import train_fewshot

        train_fewshot(config.backbone_checkpoint, config.kaggle_tumor_dir, config)

    if stage == "inference":
        print("=== Single Image Inference ===")
        from inference import run_inference

        image_path = first_test_image(config)
        run_inference(image_path, config.backbone_checkpoint, device=config.device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "ddpm", "backbone", "federated", "xai", "age", "fewshot", "inference"],
    )
    args = parser.parse_args()
    run_pipeline(args.stage, Config())


if __name__ == "__main__":
    main()
