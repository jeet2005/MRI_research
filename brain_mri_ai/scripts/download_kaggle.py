"""Download Kaggle Brain Tumor MRI Dataset using the Kaggle API.

Prerequisites:
- Install the `kaggle` package and create `~/.kaggle/kaggle.json` with your API token.

Run:
  python scripts/download_kaggle.py --dataset masoudnickparvar/brain-tumor-mri-dataset --out_dir data/kaggle_brain_tumor_mri
"""
import argparse
import os
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi


def download_and_extract(dataset: str, out_dir: str):
    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {dataset} to {out_dir} ...")
    os.makedirs(out_dir, exist_ok=True)
    api.dataset_download_files(dataset, path=out_dir, unzip=True, quiet=False)
    # Kaggle API may create a zip file if unzip failed; ensure extraction
    for fname in os.listdir(out_dir):
        if fname.endswith('.zip'):
            zip_path = os.path.join(out_dir, fname)
            print('Extracting', zip_path)
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(out_dir)
            os.remove(zip_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='data/kaggle_brain_tumor_mri')
    args = parser.parse_args()
    download_and_extract(args.dataset, args.out_dir)


if __name__ == '__main__':
    main()
