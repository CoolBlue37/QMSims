# 3D quantum simulator

The scalar 3D simulator mirrors the modular `2D/` layout and API:

- `core/backend.py`: NumPy/CuPy selection and CPU conversion.
- `solver/simulator.py`: `QMSim3D`, grid, fields, propagation hooks, metrics and XY-slice snapshots.
- `solver/integrators/`: split-step Fourier and finite-difference RK4.
- `solver/operators.py`: 3D finite-difference Laplacian.
- `solver/findEigen.py`: imaginary-time `EigenSim3D` with orthogonalization and NPZ persistence.
- `utils/`: 3D-compatible potentials, Gaussian packet and absorber.
- `tests/`: CPU smoke tests.

Run from this directory so the same short imports as `2D/` work:

```bash
pip install numpy pytest
python main.py
pytest -q
```

For CuPy, install the build matching the local CUDA runtime and set `use_gpu=True`.
The existing `Pauli/` spinor solver and its GUI are retained as a separate specialized implementation; this scalar `QMSim3D` is not a replacement for its electromagnetic/Pauli physics. The legacy `Regular/` volumetric demo is also retained unchanged. GUI code is deliberately not ported from 2D.
