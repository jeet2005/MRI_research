"""Run Grad-CAM on a dataset and save heatmaps + overlays.

Usage:
  python scripts/run_gradcam.py --model_path models/run/best_model.h5 --input_dir data/figshare_prepared/images --output_dir outputs/gradcam_run --mask_dir data/figshare_prepared/masks --require_masks

When validating against Figshare masks, make sure the input images and mask folder share the same sample basenames.
"""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import cv2

proj_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj_root))

from gradcam.gradcam import make_gradcam_heatmap, overlay_heatmap, find_target_layer


def has_matching_mask(base: str, mask_dir: str):
    extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    for ext in extensions:
        if os.path.exists(os.path.join(mask_dir, base + ext)):
            return True
    return False


def load_image(path, img_size=(224,224)):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32) / 255.0
    return img.numpy()


def run(model_path, input_dir, output_dir, img_size=(224,224), limit=None, mask_dir=None, require_masks=False):
    os.makedirs(output_dir, exist_ok=True)
    model = tf.keras.models.load_model(model_path)
    target_layer = find_target_layer(model)
    if target_layer is None:
        raise RuntimeError('No Conv2D layer found in model for Grad-CAM')

    # Walk images in input_dir (recursively)
    img_paths = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.lower().endswith(('.jpg','.jpeg','.png','.tif','.tiff')):
                img_paths.append(os.path.join(root, f))
    img_paths.sort()
    if limit:
        img_paths = img_paths[:limit]

    if mask_dir is not None:
        missing_images = []
        filtered = []
        for p in img_paths:
            base = os.path.splitext(os.path.basename(p))[0]
            if has_matching_mask(base, mask_dir):
                filtered.append(p)
            else:
                missing_images.append(p)
        if missing_images:
            print(f'Warning: {len(missing_images)} / {len(img_paths)} images did not have a corresponding mask in {mask_dir}')
            if missing_images[:10]:
                print('Example missing images:', [os.path.basename(p) for p in missing_images[:10]])
        img_paths = filtered
        if require_masks and not img_paths:
            raise RuntimeError('No input images match masks in mask_dir. This likely means the input_dir dataset does not share the same samples as the mask_dir dataset.')

    results = []
    for p in img_paths:
        try:
            img = load_image(p, img_size=img_size)
            inp = np.expand_dims(img, axis=0)
            preds = model.predict(inp)
            class_idx = int(np.argmax(preds, axis=1)[0])
            confidence = float(np.max(preds))

            heatmap = make_gradcam_heatmap(inp, model, class_idx)
            overlay = overlay_heatmap((img * 255).astype('uint8'), heatmap, alpha=0.45)

            base = os.path.splitext(os.path.basename(p))[0]
            out_heat = os.path.join(output_dir, base + '_heat.npy')
            out_overlay = os.path.join(output_dir, base + '_overlay.png')
            out_heat_png = os.path.join(output_dir, base + '_heat.png')

            np.save(out_heat, heatmap)
            cv2.imwrite(out_heat_png, (heatmap * 255).astype('uint8'))
            cv2.imwrite(out_overlay, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

            results.append({'path': p, 'base': base, 'pred_idx': class_idx, 'confidence': confidence, 'heatmap': out_heat, 'overlay': out_overlay})
        except Exception as e:
            print('Failed', p, e)
            continue

    # Save simple csv of results
    import csv
    csv_path = os.path.join(output_dir, 'gradcam_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['path','base','pred_idx','confidence','heatmap','overlay'])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print('Grad-CAM completed for', len(results), 'images. Outputs saved to', output_dir)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--input_dir', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--img_size', type=int, default=224)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--mask_dir', type=str, default=None,
                   help='Optional mask directory to validate that inputs and masks share the same sample basenames.')
    p.add_argument('--require_masks', action='store_true',
                   help='Only generate Grad-CAM for images that have a matching mask in mask_dir.')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run(args.model_path, args.input_dir, args.output_dir,
        img_size=(args.img_size, args.img_size),
        limit=args.limit,
        mask_dir=args.mask_dir,
        require_masks=args.require_masks)
