# Brain MRI AI — Classification + Explainability Validation

This repository implements a production-style pipeline for brain MRI tumor classification with explainability and quantitative validation (IoU / Dice) of Grad-CAM heatmaps against real segmentation masks.

Structure, scripts, and modular code are provided to work with the available Kaggle Brain Tumor MRI and Figshare Ce-MRI datasets. BraTS support is planned, but BraTS data is currently not available due to network access limits.

Note: if you encounter `AttributeError: module 'tensorflow' has no attribute 'keras'`, the TensorFlow installation is incomplete. Reinstall TensorFlow with `pip install --upgrade --force-reinstall tensorflow tensorflow-intel` before rerunning training.

## Getting started

1. Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Download Kaggle primary dataset:

```powershell
python scripts/download_kaggle.py --dataset masoudnickparvar/brain-tumor-mri-dataset --out_dir data/kaggle_brain_tumor_mri
```

3. Prepare Figshare validation dataset:

```powershell
python scripts/prepare_figshare.py --figshare_root data/figshare --out_root data/figshare_prepared
```

4. Verify dataset layout:

```powershell
python scripts/inspect_datasets.py
```

5. Train a model:

```powershell
python scripts/train.py --train_root data/Training --test_root data/Testing --model efficientnet --epochs 1 --output_dir models/efficientnet_run
```

6. Generate explainability heatmaps and validate:

```powershell
python scripts/run_gradcam.py --model_path models/efficientnet_run/best_model.h5 --input_dir data/Testing --output_dir outputs/gradcam_run --limit 200
python scripts/validate_explainability.py --heat_dir outputs/gradcam_run --mask_dir data/figshare_prepared/masks --out_dir outputs/validation
```

7. Generate a dashboard and publication-ready report:

```powershell
python scripts/generate_report.py --history models/efficientnet_run/history.json \
    --gradcam outputs/gradcam_run --validation outputs/validation --out_dir outputs/report
```

8. View results:

- `models/efficientnet_run/best_model.h5`
- `models/efficientnet_run/history.json`
- `models/efficientnet_run/confusion_matrix.png`
- `models/efficientnet_run/roc_multiclass.png`
- `outputs/gradcam_run/`
- `outputs/validation/explainability_validation.csv`
- `outputs/report/report.html`

The repository is ready for training, Grad-CAM generation, explainability validation, and report/dashboard generation. See `requirements.txt` for dependencies and `scripts/` for dataset download helpers.
