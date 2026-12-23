"""Minimal volume I/O and PNG helpers used by vessel_cpr.py.

Standalone replacement for the viewer helpers of the institutional web viewer (not distributed).
Volumes are read with SimpleITK; no on-disk volume cache is written.
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import SimpleITK as sitk
except ImportError:  # pragma: no cover
    sitk = None

# Abdominal soft-tissue display window (HU).
DEFAULT_WL = 50.0
DEFAULT_WW = 350.0


@lru_cache(maxsize=48)
def _load_volume(path_str: str) -> dict[str, Any]:
    """Read a NIfTI volume; returns array (z, y, x) plus spacing/origin/direction (x, y, z)."""
    if sitk is None:
        raise RuntimeError("SimpleITK is required to load volumes (pip install SimpleITK).")
    image = sitk.ReadImage(str(path_str))
    arr = np.asarray(sitk.GetArrayFromImage(image))
    if np.issubdtype(arr.dtype, np.integer) and arr.dtype.itemsize > 2 and arr.size:
        if int(arr.min()) >= -32768 and int(arr.max()) <= 32767:
            arr = arr.astype(np.int16)
    return {
        "image": image,
        "array": arr,
        "size": tuple(int(x) for x in image.GetSize()),
        "spacing": tuple(float(x) for x in image.GetSpacing()),
        "origin": tuple(float(x) for x in image.GetOrigin()),
        "direction": tuple(float(x) for x in image.GetDirection()),
        "default_wl": float(DEFAULT_WL),
        "default_ww": float(DEFAULT_WW),
        "min": float(arr.min()) if arr.size else 0.0,
        "max": float(arr.max()) if arr.size else 0.0,
        "shape_zyx": tuple(int(x) for x in arr.shape),
    }


def _normalize_slice(slice_arr: np.ndarray, wl: float, ww: float) -> np.ndarray:
    low = wl - ww / 2.0
    high = wl + ww / 2.0
    clipped = np.clip(slice_arr.astype(np.float32), low, high)
    norm = (clipped - low) / max(high - low, 1e-6)
    return (norm * 255.0).astype(np.uint8)


def _png_bytes_from_gray(gray: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(gray.astype(np.uint8), mode="L").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _png_bytes_from_rgba(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba.astype(np.uint8), mode="RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _volume_cache_root(path: Path) -> Path:
    """Cache root next to the case: <base>/cache/volume for <base>/{Image,Mask}/<case>/..."""
    path = Path(path)
    try:
        if len(path.parents) >= 3 and path.parent.parent.name in {"Image", "Mask"}:
            return path.parent.parent.parent / "cache" / "volume"
    except Exception:
        pass
    return path.parent / ".viewer_cache" / "volume"
