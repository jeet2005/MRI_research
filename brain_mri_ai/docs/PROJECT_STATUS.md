# Project Status

## Completed

- Project scaffold and environment setup
- Data loading and preprocessing modules
- Model training script with transfer learning
- Evaluation utilities for confusion matrix, ROC, and classification report
- Grad-CAM explainability module
- Explainability validation via IoU/Dice against Figshare masks
- Report generation dashboard script

## Pending

- BraTS dataset download and integration: blocked by current network issue
- Full publication-quality figure generation beyond the dashboard output
- Research poster text and extended research write-up

## Current recommended workflow

1. Prepare Kaggle and Figshare datasets
2. Train a model using `scripts/train.py`
3. Generate Grad-CAM overlays with `scripts/run_gradcam.py`
4. Validate explainability with `scripts/validate_explainability.py`
5. Build a dashboard report with `scripts/generate_report.py`

## Notes

- BraTS support is architected as future work, but the current code uses Kaggle + Figshare data only.
- Because BraTS download is unavailable, this repository should be evaluated on the available local datasets.
