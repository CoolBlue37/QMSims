"""Backend selection and safe CPU/GPU conversion helpers (NumPy/CuPy)."""
from __future__ import annotations
import numpy as np
try:
    import cupy as cp
except ImportError:
    cp = None

def get_backend(use_gpu: bool = False):
    if not use_gpu:
        return np
    if cp is None:
        raise RuntimeError("use_gpu=True, but CuPy is not installed. Install a CUDA-compatible CuPy build or set use_gpu=False.")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        raise RuntimeError("CuPy is installed, but no usable CUDA device was found.") from exc
    return cp

def to_cpu(array):
    if cp is not None and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)

def to_scalar(value):
    return value.item() if hasattr(value, "item") else float(value)

def is_gpu_array(value):
    return cp is not None and isinstance(value, cp.ndarray)
