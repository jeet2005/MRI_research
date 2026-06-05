"""MRI preprocessing helpers for volumes and 2D slices."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


def load_nifti_volume(path: str | Path) -> np.ndarray:
    """Load a NIfTI volume as float32; nibabel is imported lazily."""
    import nibabel as nib

    volume = nib.load(str(Path(path))).get_fdata(dtype=np.float32)
    return np.asarray(volume, dtype=np.float32)


def zscore_normalize(volume: np.ndarray, mask: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
    """Z-score normalize a volume using either a mask or all non-zero voxels."""
    data = np.asarray(volume, dtype=np.float32)
    if mask is None:
        mask = data != 0
    values = data[mask]
    if values.size == 0:
        return np.zeros_like(data, dtype=np.float32)
    return ((data - values.mean()) / (values.std() + eps)).astype(np.float32)


def minmax_normalize(image: np.ndarray, out_min: float = 0.0, out_max: float = 1.0) -> np.ndarray:
    """Scale an array into a target numeric range."""
    arr = np.asarray(image, dtype=np.float32)
    low = float(np.min(arr))
    high = float(np.max(arr))
    if high <= low:
        return np.full_like(arr, out_min, dtype=np.float32)
    scaled = (arr - low) / (high - low)
    return (scaled * (out_max - out_min) + out_min).astype(np.float32)


def skull_strip_simple(volume: np.ndarray, percentile: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply a lightweight threshold-based skull stripping approximation.

    This is intentionally dependency-light for Kaggle notebooks. It keeps the
    largest connected foreground component when SciPy is available, otherwise it
    falls back to a robust percentile mask.
    """
    data = np.asarray(volume, dtype=np.float32)
    non_zero = data[data > 0]
    if non_zero.size == 0:
        mask = np.zeros_like(data, dtype=bool)
        return data * mask, mask
    threshold = np.percentile(non_zero, percentile)
    mask = data > threshold
    try:
        from scipy import ndimage

        labeled, n_labels = ndimage.label(mask)
        if n_labels > 0:
            sizes = ndimage.sum(mask, labeled, range(1, n_labels + 1))
            largest = int(np.argmax(sizes)) + 1
            mask = labeled == largest
            mask = ndimage.binary_fill_holes(mask)
    except Exception:
        mask = mask.astype(bool)
    return data * mask, mask.astype(bool)


def slice_volume(
    volume: np.ndarray,
    axis: int = 2,
    n_slices: int = 16,
    center: bool = True,
) -> list[np.ndarray]:
    """Extract 2D slices from a 3D volume."""
    data = np.asarray(volume)
    axis = int(axis)
    if data.ndim != 3 or axis not in (0, 1, 2):
        raise ValueError("slice_volume expects a 3D array and axis in {0, 1, 2}")
    depth = data.shape[axis]
    if n_slices >= depth:
        indices = list(range(depth))
    elif center:
        start = max(0, depth // 2 - n_slices // 2)
        indices = list(range(start, start + n_slices))
    else:
        indices = np.linspace(0, depth - 1, n_slices).round().astype(int).tolist()
    return [np.take(data, idx, axis=axis) for idx in indices]


def save_slice_png(slice_2d: np.ndarray, output_path: str | Path, image_size: int = 224) -> Path:
    """Normalize a slice and save it as an 8-bit PNG."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = (minmax_normalize(slice_2d, 0.0, 255.0)).astype(np.uint8)
    image = Image.fromarray(arr, mode="L").resize((image_size, image_size))
    image.save(out_path)
    return out_path


def preprocess_brats_patient(
    patient_dir: str | Path,
    output_dir: str | Path,
    modalities: Sequence[str] = ("t1", "t2", "flair"),
    n_slices: int = 16,
    image_size: int = 224,
) -> list[Path]:
    """
    Convert one BraTS patient folder into aligned modality slice PNGs.

    Output files are named slice_###_<modality>.png under patient-specific
    folders. The function returns every written path for downstream indexing.
    """
    patient = Path(patient_dir)
    output = Path(output_dir) / patient.name
    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for modality in modalities:
        candidates = sorted(patient.glob(f"*{modality}.nii*"))
        if not candidates:
            continue
        volume = load_nifti_volume(candidates[0])
        stripped, mask = skull_strip_simple(volume)
        normalized = zscore_normalize(stripped, mask=mask)
        for idx, slice_2d in enumerate(slice_volume(normalized, n_slices=n_slices)):
            written.append(save_slice_png(slice_2d, output / f"slice_{idx:03d}_{modality}.png", image_size))
    return written
