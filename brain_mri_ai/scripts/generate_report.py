"""Generate a project dashboard report from training, Grad-CAM, and validation outputs.

Usage:
  python scripts/generate_report.py --history models/efficientnet_run/history.json \
      --gradcam outputs/gradcam_run --validation outputs/validation --out_dir outputs/report
"""
import argparse
import json
import os
import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def load_history(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def plot_history(history, out_dir):
    fig, axes = plt.subplots(2, 1, figsize=(10, 12), constrained_layout=True)
    metrics = history

    # Accuracy / AUC
    x = np.arange(1, len(metrics.get('accuracy', [])) + 1)
    axes[0].plot(x, metrics.get('accuracy', []), marker='o', label='train_accuracy')
    if 'val_accuracy' in metrics:
        axes[0].plot(x, metrics.get('val_accuracy', []), marker='o', label='val_accuracy')
    if 'auc' in metrics:
        axes[0].plot(x, metrics.get('auc', []), marker='x', linestyle='--', label='train_auc')
    if 'val_auc' in metrics:
        axes[0].plot(x, metrics.get('val_auc', []), marker='x', linestyle='--', label='val_auc')
    axes[0].set_title('Training Accuracy / AUC')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Score')
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(x, metrics.get('loss', []), marker='o', label='train_loss')
    if 'val_loss' in metrics:
        axes[1].plot(x, metrics.get('val_loss', []), marker='o', label='val_loss')
    axes[1].set_title('Training Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    out_path = out_dir / 'training_report.png'
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def load_validation_summary(path):
    if not path or not path.exists():
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def copy_overlay_samples(gradcam_dir, out_dir, limit=6):
    overlay_files = sorted([p for p in Path(gradcam_dir).glob('*_overlay.png')])
    selected = overlay_files[:limit]
    copied = []
    for src in selected:
        target = out_dir / src.name
        shutil.copy2(src, target)
        copied.append(target.name)
    return copied


def build_html_report(out_dir, history_path, training_image, overlay_images, validation_summary):
    html_path = out_dir / 'report.html'
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write('<!DOCTYPE html>\n<html lang="en">\n<head>\n')
        f.write('<meta charset="utf-8">\n<title>Brain MRI AI Report</title>\n')
        f.write('<style>body{font-family:Arial,sans-serif;margin:20px;} h1,h2{color:#2c3e50;} .metrics{margin:18px 0;padding:16px;background:#f4f7fb;border:1px solid #dfe6ee;border-radius:8px;} img{max-width:100%;height:auto;border:1px solid #ddd;margin:8px 0;} .overlay-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;}</style>\n')
        f.write('</head>\n<body>\n')
        f.write('<h1>Brain MRI AI Dashboard</h1>\n')
        f.write(f'<p>Generated report using <strong>{history_path.name}</strong>.</p>\n')
        f.write('<h2>Training Summary</h2>\n')
        f.write(f'<img src="{training_image.name}" alt="Training curves" />\n')
        if validation_summary:
            def fmt(value):
                return f'{value:.4f}' if isinstance(value, (int, float)) else 'n/a'

            f.write('<div class="metrics">\n<h3>Explainability Validation Summary</h3>\n')
            f.write(f'<p>Processed <strong>{validation_summary.get("n", 0)}</strong> heatmap/mask pairs.</p>\n')
            f.write(f'<p>Mean IoU: <strong>{fmt(validation_summary.get("iou_mean"))}</strong></p>\n')
            f.write(f'<p>Mean Dice: <strong>{fmt(validation_summary.get("dice_mean"))}</strong></p>\n')
            f.write('</div>\n')
        if overlay_images:
            f.write('<h2>Grad-CAM Overlay Samples</h2>\n')
            f.write('<div class="overlay-grid">\n')
            for img_name in overlay_images:
                f.write(f'<div><img src="{img_name}" alt="{img_name}" /><p>{img_name}</p></div>\n')
            f.write('</div>\n')
        f.write('</body>\n</html>\n')
    return html_path


def parse_args():
    parser = argparse.ArgumentParser(description='Generate a report dashboard from training and explainability outputs.')
    parser.add_argument('--history', required=True, help='Path to history.json produced by training.')
    parser.add_argument('--gradcam', required=True, help='Path to Grad-CAM output directory containing overlays.')
    parser.add_argument('--validation', required=False, help='Path to explainability validation summary directory.')
    parser.add_argument('--out_dir', required=True, help='Output directory for the report files.')
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    history = load_history(Path(args.history))
    history_plot = plot_history(history, out_dir)
    validation_summary = load_validation_summary(Path(args.validation) / 'summary.json') if args.validation else None

    overlay_names = copy_overlay_samples(args.gradcam, out_dir)
    report_path = build_html_report(out_dir, Path(args.history), history_plot, overlay_names, validation_summary)

    print('Report generated:', report_path)
    print('Open this file in a browser to view the dashboard.')


if __name__ == '__main__':
    main()
