"""Backend selection and safe CPU/GPU conversion helpers."""
from __future__ import annotations

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


def get_backend(use_gpu: bool = False):
    """Return numpy or cupy. GPU requests fail clearly instead of silently falling back."""
    if not use_gpu:
        return np
    if cp is None:
        raise RuntimeError(
            "use_gpu=True, but CuPy is not installed. Install the CuPy build "
            "matching your CUDA version, or set use_gpu=False."
        )
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        raise RuntimeError("CuPy is installed, but no usable CUDA device was found.") from exc
    return cp


def to_cpu(array):
    """Convert a NumPy/CuPy array to a NumPy array for plotting or serialization."""
    if cp is not None and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


def to_scalar(value):
    """Synchronize and convert a backend scalar to a Python float."""
    if hasattr(value, "item"):
        return value.item()
    return float(value)


def is_gpu_array(value) -> bool:
    return cp is not None and isinstance(value, cp.ndarray)
