import os
import site

p = site.getsitepackages()[1]

dll_paths = [
    os.path.join(p, "nvidia", "cuda_runtime", "bin"),
    os.path.join(p, "nvidia", "cufft", "bin"),
    os.path.join(p, "nvidia", "nvjitlink", "bin"),
    os.path.join(p, "cufinufft.libs"),
    os.path.join(p, "cufinufft"),
]

_dll_handles = [
    os.add_dll_directory(path)
    for path in dll_paths
    if os.path.isdir(path)
]

import cufinufft