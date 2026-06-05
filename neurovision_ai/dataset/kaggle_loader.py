"""Download Kaggle datasets used by NeuroVision-AI."""

from __future__ import annotations

import subprocess
from pathlib import Path


DATASETS = {
    "brats2021": "awsaf49/brain-tumor-segmentation-brats2021",
    "tumor_classified": "masoudnickparvar/brain-tumor-mri-dataset",
    "tumor_binary": "navoneel/brain-mri-images-for-brain-tumor-detection",
    "alzheimers": "tourist55/alzheimers-dataset-4-class-of-images",
}


def download_dataset(dataset_id: str, output_dir: Path) -> None:
    """Download and unzip one Kaggle dataset into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            dataset_id,
            "-p",
            str(output_dir),
            "--unzip",
        ],
        check=True,
    )


def download_all(data_root: str | Path = "data/") -> dict[str, str]:
    """
    Download all Kaggle datasets.

    Requires Kaggle credentials at ~/.kaggle/kaggle.json or equivalent
    environment variables supported by the Kaggle CLI.
    """
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, str] = {}
    for name, dataset_id in DATASETS.items():
        out_dir = root / name
        if out_dir.exists() and any(out_dir.iterdir()):
            print(f"[skip] {name} already exists at {out_dir}")
            summary[name] = "skipped"
            continue
        print(f"[download] {dataset_id} -> {out_dir}")
        download_dataset(dataset_id, out_dir)
        summary[name] = "downloaded"
    return summary


if __name__ == "__main__":
    download_all()
