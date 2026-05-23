"""Convert Figshare Brain Tumor .mat files into image/mask pairs for validation.

This script reads HDF5-based MATLAB v7.3 `.mat` files and exports
normalized PNG images and binary tumor masks with consistent basenames.
"""
import argparse
import os
from pathlib import Path
import csv

import h5py
import numpy as np
import cv2

LABEL_MAP = {
    1: 'glioma',
    2: 'meningioma',
    3: 'pituitary'
}


def normalize_image(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    min_val = float(np.min(image))
    max_val = float(np.max(image))
    if max_val > min_val:
        image = (image - min_val) / (max_val - min_val)
    else:
        image = np.zeros_like(image, dtype=np.float32)
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return image


def process_mat_file(mat_path: Path, out_root: Path, overwrite: bool = False):
    with h5py.File(mat_path, 'r') as f:
        data = f['cjdata']
        image = data['image'][()]
        mask = data['tumorMask'][()]
        label_raw = int(data['label'][()].flatten()[0])

    label_name = LABEL_MAP.get(label_raw, f'label_{label_raw}')
    image_out_dir = out_root / 'images' / label_name
    mask_out_dir = out_root / 'masks'
    image_out_dir.mkdir(parents=True, exist_ok=True)
    mask_out_dir.mkdir(parents=True, exist_ok=True)

    basename = mat_path.stem
    image_path = image_out_dir / f'{basename}.png'
    mask_path = mask_out_dir / f'{basename}.png'

    if overwrite or not image_path.exists():
        img_uint8 = normalize_image(image)
        cv2.imwrite(str(image_path), img_uint8)

    if overwrite or not mask_path.exists():
        mask_uint8 = (mask > 0).astype(np.uint8) * 255
        cv2.imwrite(str(mask_path), mask_uint8)

    return basename, label_raw, label_name, str(image_path), str(mask_path)


def main():
    parser = argparse.ArgumentParser(description='Prepare Figshare images and masks from .mat files.')
    parser.add_argument('--figshare_root', type=str, default='data/figshare', help='Figshare .mat folder.')
    parser.add_argument('--out_root', type=str, default='data/figshare_prepared', help='Output root for images and masks.')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing outputs.')
    args = parser.parse_args()

    figshare_root = Path(args.figshare_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    mat_files = sorted(figshare_root.glob('*.mat'))
    if not mat_files:
        raise RuntimeError(f'No .mat files found in {figshare_root}')

    metadata_path = out_root / 'metadata.csv'
    with open(metadata_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['basename', 'label_raw', 'label_name', 'image_path', 'mask_path'])
        writer.writeheader()
        for mat_path in mat_files:
            basename, label_raw, label_name, image_path, mask_path = process_mat_file(mat_path, out_root, overwrite=args.overwrite)
            writer.writerow({
                'basename': basename,
                'label_raw': label_raw,
                'label_name': label_name,
                'image_path': image_path,
                'mask_path': mask_path,
            })

    print(f'Prepared {len(mat_files)} Figshare examples in {out_root}')


if __name__ == '__main__':
    main()
