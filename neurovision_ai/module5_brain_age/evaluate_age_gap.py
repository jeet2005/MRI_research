"""Brain-age gap analysis on Alzheimer MRI classes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from config import Config
from module2_backbone.fusion_model import NeuroVisionBackbone
from module5_brain_age.age_dataset import ALZHEIMER_CLASSES, AlzheimerAgeDataset


def run_anova(results: dict[str, list[float]]) -> tuple[float | None, float | None]:
    """Run one-way ANOVA across available gap groups."""
    groups = [np.asarray(values, dtype=float) for values in results.values() if len(values) >= 2]
    if len(groups) < 2:
        return None, None
    from scipy.stats import f_oneway

    stat, p_value = f_oneway(*groups)
    return float(stat), float(p_value)


def plot_age_gap_boxplot(results: dict[str, list[float]], output_path: str | Path) -> Path:
    """Save a class-wise brain-age gap boxplot."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [name for name in ALZHEIMER_CLASSES if name in results]
    data = [results[name] for name in labels]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(data, labels=labels, showmeans=True)
    ax.set_ylabel("Predicted age - chronological age (years)")
    ax.set_title("Brain age gap by dementia severity")
    ax.grid(axis="y", alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


@torch.no_grad()
def compute_age_gap_analysis(
    model: torch.nn.Module,
    alzheimer_dataset: AlzheimerAgeDataset | str | Path,
    output_dir: str | Path = "results",
    device: str | torch.device | None = None,
) -> dict[str, object]:
    """
    Compute predicted brain-age gaps grouped by Alzheimer severity class.

    The chronological ages are deterministic pseudo-ages because the Kaggle
    image dataset does not include patient-level metadata.
    """
    config = Config()
    resolved_device = torch.device(device or config.device)
    dataset = (
        alzheimer_dataset
        if isinstance(alzheimer_dataset, AlzheimerAgeDataset)
        else AlzheimerAgeDataset(alzheimer_dataset, image_size=config.image_size, seed=config.seed, num_workers=config.num_workers)
    )
    model.to(resolved_device)
    model.eval()

    gaps_by_class: dict[str, list[float]] = {}
    for class_name, class_loader in dataset.class_loaders.items():
        gaps: list[float] = []
        for images, chron_ages, _ in tqdm(class_loader, desc=f"Age gap {class_name}"):
            images = images.to(resolved_device, non_blocking=True)
            chron_ages = chron_ages.to(resolved_device, non_blocking=True)
            _, pred_ages, _ = model(images)
            gap = (pred_ages.squeeze(1) - chron_ages).detach().cpu().numpy()
            gaps.extend(gap.tolist())
        gaps_by_class[class_name] = gaps

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_age_gap_boxplot(gaps_by_class, out_dir / "brain_age_gap.png")
    f_stat, p_value = run_anova(gaps_by_class)
    means = {name: float(np.mean(values)) if values else None for name, values in gaps_by_class.items()}
    summary = {
        "mean_gap_by_class": means,
        "anova_f_statistic": f_stat,
        "anova_p_value": p_value,
        "plot": str(plot_path),
        "n_by_class": {name: len(values) for name, values in gaps_by_class.items()},
    }
    with (out_dir / "brain_age_gap_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return {"gaps": gaps_by_class, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/backbone_best.pth")
    parser.add_argument("--data", default=None)
    args = parser.parse_args()
    config = Config()
    model = NeuroVisionBackbone(num_classes=config.num_classes, pretrained=False)
    checkpoint = torch.load(Path(args.model), map_location=config.device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    compute_age_gap_analysis(model, args.data or config.kaggle_alzheimer_dir, output_dir=config.results_dir, device=config.device)


if __name__ == "__main__":
    main()
