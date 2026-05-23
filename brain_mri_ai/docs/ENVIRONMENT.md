# Environment setup — GPU-ready Python environment

This document shows reproducible steps to create a GPU-capable Python environment on Windows, install project dependencies, and verify TensorFlow GPU access.

Prerequisites
- NVIDIA GPU with recent drivers
- Administrative privileges to install CUDA/cuDNN if not using prebuilt container

1) Create a Python virtual environment (recommended)

PowerShell (Windows):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Or with conda (preferred for GPU drivers + CUDA convenience):
```powershell
conda create -n brain_mri python=3.10 -y
conda activate brain_mri
pip install --upgrade pip
pip install -r requirements.txt
```

Notes about `requirements.txt`
- The file pins `tensorflow==2.14.0` and other common libs. Adjust the TensorFlow version if you need a different CUDA compatibility.

2) GPU / CUDA compatibility (high-level guidance)
- TensorFlow binary requires a matching CUDA Toolkit and cuDNN version. Check the TensorFlow release notes for the exact CUDA/cuDNN versions that match the `tensorflow` wheel you installed.
- If you use `conda`, consider installing `cudatoolkit` via conda-forge to avoid manual system installations.

Example (conda-managed CUDA install):
```powershell
conda install -c conda-forge cudatoolkit=12.1 cudnn=8.9 -y
```

3) NVIDIA drivers
- Ensure your NVIDIA driver supports the installed CUDA toolkit. Update drivers from NVIDIA if necessary.

4) Verify TensorFlow GPU access
- We included `scripts/verify_tensorflow_gpu.py`. Run:
```powershell
python scripts/verify_tensorflow_gpu.py
```
This prints TensorFlow version and detected GPUs. If no GPUs are found, check CUDA/cuDNN installation and PATH environment variables.

5) Kaggle API setup (for primary dataset)
- Install the Kaggle CLI (we included `kaggle` in `requirements.txt`).
- Obtain your `kaggle.json` from your Kaggle account (API credentials) and place it in `%USERPROFILE%\.kaggle\kaggle.json` or set `KAGGLE_CONFIG_DIR` to the folder containing it.

Example usage to download the dataset (after authentication):
```powershell
python scripts/download_kaggle.py --dataset masoudnickparvar/brain-tumor-mri-dataset --out_dir data/kaggle_brain_tumor_mri
```

**Important:** If you see `module 'tensorflow' has no attribute 'keras'` or `No module named 'tensorflow.compat'`, your TensorFlow install is broken. Run:
```powershell
pip install --upgrade --force-reinstall tensorflow tensorflow-intel
```

6) Figshare dataset (secondary validation)
- Figshare may require manual download or use of direct file URLs. Use `scripts/download_figshare.py` with a direct link or a manifest file containing URLs.

Example:
```powershell
python scripts/download_figshare.py --manifest figshare_urls.txt --out_dir data/figshare
```

After the raw `.mat` files are downloaded, convert them into PNG image/mask pairs:
```powershell
python scripts/prepare_figshare.py --figshare_root data/figshare --out_root data/figshare_prepared
```

7) Docker alternative (recommended for reproducibility)
- Use an NVIDIA Docker image with matching CUDA and cuDNN to avoid host configuration issues. Example workflow:
  - Choose a TensorFlow Docker image from the official TF releases matching your TF version + CUDA.
  - Mount the project directory and data volumes into the container.

8) Troubleshooting tips
- If TensorFlow reports ABI or CUDA allocation errors, ensure the CUDA and cuDNN versions exactly match the TensorFlow wheel.
- Use `nvidia-smi` to confirm driver/GPU visibility.
- Use `conda` for easier CUDA/cudnn dependency management when possible.

9) Quick commands summary
```powershell
# Create venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Verify TF GPU
python scripts/verify_tensorflow_gpu.py

# Download Kaggle dataset (after placing kaggle.json)
python scripts/download_kaggle.py --dataset masoudnickparvar/brain-tumor-mri-dataset --out_dir data/kaggle_brain_tumor_mri
```

10) Next steps
- After environment is ready, run dataset downloads and then run EDA and preprocessing scripts (coming next in `utils/` and `notebooks/`).
