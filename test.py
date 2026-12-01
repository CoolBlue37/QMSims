import cupy as cp

print("CuPy version:", cp.__version__)
print("CUDA runtime:", cp.cuda.runtime.runtimeGetVersion())
print("GPU:", cp.cuda.runtime.getDeviceProperties(0)["name"])

x = cp.arange(10)
print("GPU calculation:", cp.sum(x).item())