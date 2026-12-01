# QMSim2D

A modular 2D time-dependent Schrödinger simulator with a shared NumPy/CuPy
backend, split-step Fourier and RK4 integrators, callable potentials,
Gaussian initial states, an optional complex absorbing potential, and a
Matplotlib animation GUI.

## Project layout

```text
QMSim2D/
├── core/
│   └── backend.py
├── solver/
│   ├── simulator.py
│   ├── operators.py
│   └── integrators/
│       ├── FST.py
│       └── RK4.py
├── utils/
│   ├── absorbers.py
│   ├── potentials/
│   └── wavepackets/
├── gui/
│   └── app.py
├── main.py
└── requirements.txt
```

## Install and run

```bash
python -m pip install -r requirements.txt
python main.py
```

To use a GPU, install the CuPy wheel matching your installed CUDA runtime, then
set `use_gpu=True` in `gui/app.py` (or in your own `QMSim2D` constructor).

## Minimal use

```python
from solver.simulator import QMSim2D
from solver.integrators.FST import SplitStepFourier
from utils.potentials.harmonic_oscillator import HarmonicOscillator
from utils.wavepackets.gaussian import GaussianWavepacket

sim = QMSim2D(
    size=8.0,
    res=256,
    mass=1.0,
    potential=HarmonicOscillator(omega=1.0, mass=1.0),
    initial_wavepacket=GaussianWavepacket(
        position=(-1.0, 0.0),
        momentum=(1.0, 0.0),
        spread=(0.5, 0.5),
    ),
    integrator=SplitStepFourier(),
    use_gpu=False,
)
sim.advance(dt=0.001, steps=100)
print(sim.norm(), sim.get_energy_expectation())
```

## Backend rules

- The backend is selected once in `QMSim2D.__init__`.
- Simulation arrays stay on that backend throughout propagation.
- The GUI receives NumPy arrays from `snapshot()`, so Matplotlib never touches
  CuPy arrays.
- Supplied potential, absorber, and wavepacket objects use the `xp` backend
  passed into their call methods.
- CuPy is optional; CPU-only installs do not need it.

## Numerical notes

- The Fourier solver uses angular wave numbers `k = 2*pi*fftfreq(...)`.
- Split-step propagation is Strang-split and second-order in `dt`.
- The FFT solver implies a periodic computational domain. The optional
  negative-imaginary absorber damps outgoing amplitude near the edges, but
  does not make the FFT boundary mathematically non-periodic.
- RK4 uses a periodic five-point finite-difference Laplacian by default.
- The reported energy is computed with the spectral kinetic operator, matching
  the Fourier kinetic representation. It excludes the absorber because the
  absorber is a numerical boundary treatment, not a physical potential.
- A nonzero absorber makes norm decrease intentionally. Without absorption,
  split-step norm should remain close to one, up to floating-point error.
- The Gaussian state is normalized on the discrete grid at initialization.
