"""Validate Grad-CAM heatmaps against ground truth segmentation masks (IoU, Dice).

Usage:
  python scripts/validate_explainability.py --heat_dir outputs/gradcam_run --mask_dir data/figshare_prepared/masks --out_dir outputs/validation --threshold_pct 0.3

This script assumes heatmaps saved as .npy files and masks as image files with matching or inferable basenames.
"""
import argparse
import os
import re
import sys
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm

proj_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj_root))

from metrics.segmentation_metrics import iou_score, dice_score


def load_heatmap(path):
    return np.load(path)


def load_mask(path, target_shape=None):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError('Failed to read mask', path)
    if target_shape is not None:
        m = cv2.resize(m, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    # Convert to binary {0,1}
    m = (m > 127).astype(np.uint8)
    return m


def threshold_heatmap(heatmap: np.ndarray, pct: float=0.3):
    # Keep top `pct` fraction of heatmap values
    if pct <= 0 or pct >= 1.0:
        # treat pct as absolute threshold
        return (heatmap >= pct).astype(np.uint8)
    thresh = np.quantile(heatmap.flatten(), 1.0 - pct)
    return (heatmap >= thresh).astype(np.uint8)


def find_mask_file_for_heatmap(base: str, mask_dir: str):
    extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    for ext in extensions:
        candidate = os.path.join(mask_dir, base + ext)
        if os.path.exists(candidate):
            return candidate

    # If exact base mismatch occurs, attempt to normalize by common prefixes/suffixes.
    numeric = None
    if base.startswith('Te-'):
        trimmed = base[3:]
        for ext in extensions:
            candidate = os.path.join(mask_dir, trimmed + ext)
            if os.path.exists(candidate):
                return candidate

    numeric_match = re.search(r'([0-9]+)$', base)
    if numeric_match:
        numeric = numeric_match.group(1)
        for ext in extensions:
            candidate = os.path.join(mask_dir, numeric + ext)
            if os.path.exists(candidate):
                return candidate

    # fallback: search mask_dir for any filename containing the same numeric ID
    if numeric is not None:
        for entry in os.listdir(mask_dir):
            if numeric in entry:
                path = os.path.join(mask_dir, entry)
                if os.path.isfile(path):
                    return path
    return None


def run(heat_dir, mask_dir, out_dir, threshold_pct=0.3):
    os.makedirs(out_dir, exist_ok=True)
    # find all .npy heatmaps
    heat_files = [f for f in os.listdir(heat_dir) if f.endswith('_heat.npy')]
    records = []
    missing_masks = []
    for hf in tqdm(heat_files, desc='Validating'):
        base = hf.replace('_heat.npy','')
        heat = load_heatmap(os.path.join(heat_dir, hf))
        mask_path = find_mask_file_for_heatmap(base, mask_dir)
        if mask_path is None:
            missing_masks.append(base)
            continue

        # load mask and resize to heatmap shape
        mask = load_mask(mask_path, target_shape=heat.shape)
        pred_bin = threshold_heatmap(heat, pct=threshold_pct)

        iou = iou_score(mask, pred_bin)
        dice = dice_score(mask, pred_bin)

        records.append({'base': base, 'mask': mask_path, 'heatmap': os.path.join(heat_dir, hf), 'iou': float(iou), 'dice': float(dice)})

        # save overlay comparison for quick inspection
        # color mask red, heatmap overlay green
        combined = np.zeros((heat.shape[0], heat.shape[1], 3), dtype=np.uint8)
        combined[...,0] = (mask * 255).astype(np.uint8)  # red channel
        combined[...,1] = (pred_bin * 255).astype(np.uint8)  # green channel
        out_cmp = os.path.join(out_dir, base + '_cmp.png')
        cv2.imwrite(out_cmp, combined)

    # Save CSV
    import csv
    csv_path = os.path.join(out_dir, 'explainability_validation.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['base','mask','heatmap','iou','dice'])
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    # Summary stats
    ious = [r['iou'] for r in records]
    dices = [r['dice'] for r in records]
    summary = {'n': len(records), 'iou_mean': float(np.mean(ious)) if ious else None, 'dice_mean': float(np.mean(dices)) if dices else None}
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        import json
        json.dump(summary, f, indent=2)

    if missing_masks:
        missing_ratio = len(missing_masks) / len(heat_files) if heat_files else 0.0
        print('Warning: no ground truth mask found for', len(missing_masks), 'heatmap files.')
        print('Missing samples (first 20):', missing_masks[:20])
        if missing_ratio > 0.5:
            print('Likely mismatch detected: most heatmaps are from a different dataset than the provided masks.')
            print('For example, do not validate Kaggle Testing heatmaps against Figshare masks.')
        else:
            print('Use a prepared mask folder with matching basenames such as data/figshare_prepared/masks.')

    print('Validation completed. Processed', len(records), 'pairs. Summary saved to', out_dir)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--heat_dir', required=True)
    p.add_argument('--mask_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--threshold_pct', type=float, default=0.3)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run(args.heat_dir, args.mask_dir, args.out_dir, threshold_pct=args.threshold_pct)
