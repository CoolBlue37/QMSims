import numpy as np
import matplotlib.pyplot as plt
import cupy as cp

from solver.findEigenLOBPCG import LOBPCGEigenSim2D
from solver.integrators.SSFM import SplitStepFourier
from utils.potentials.quartic import Quartic
from utils.potentials.harmonic_oscillator import HarmonicOscillator
from utils.wavepackets.gaussian import GaussianWavepacket

# Reference ground-state energy for V(x,y) = (x²+y²)²
E_REF = 17.775

RESOLUTIONS = [16, 24, 32, 48, 64, 96, 128, 192, 256]

energies = []
errors = []

for res in RESOLUTIONS:
    print(f"\nRunning resolution {res}x{res}...")

    sim = LOBPCGEigenSim2D(
        size=(0.75, 0.75),
        res=(res, res),
        mass=1.0,
        potential=HarmonicOscillator(50),
        initial_wavepacket=GaussianWavepacket(
            position=(0, 0),
            momentum=(0, 0),
            spread=(0.1, 0.1),
        ),
        integrator=SplitStepFourier(relativistic=True, c=1),
        absorber=None,
        use_gpu=True,
        tol=1e-8,
    )

    E, states = sim.find_states(1)

    energy = float(cp.asnumpy(E[0]))
    error = abs(energy - E_REF)

    energies.append(energy)
    errors.append(error)

    print(f"Energy: {energy:.12f} Ha")
    print(f"Absolute error: {error:.6e} Ha")

# Plot absolute energy error
plt.figure(figsize=(9, 6))
plt.loglog(RESOLUTIONS, errors, "o-", label="SSFM")
plt.xlabel("Resolution (N × N)")
plt.ylabel("Absolute energy error (Ha)")
plt.title("2D Quartic Oscillator: Ground-State Convergence")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()