import time
import numpy as np
import cupy as cp
import matplotlib.pyplot as plt

from solver.simulator import QMSim3D
from solver.findEigenLOBPCG import EigenSim3DLOBPCG
from solver.integrators.PauliSSFMCharacteristic import SSFMCharacteristic
from utils.EFields.harmonic_oscillator import HarmonicOscillator
from utils.vectorPotentials.uniform import A_uniform_symmetric
from utils.BFields.uniform import B_uniform
from utils.wavepackets.gaussian import GaussianWavepacket
from utils.EFields.couloumb_center_corrected import Coulomb
from utils.EFields.quantum_ring import V_quantum_ring
from gui.app import run
from core.backend import to_cpu

import json
from pathlib import Path
import numpy as np

out = Path("results/h_zeeman")
out.mkdir(parents=True, exist_ok=True)

def main():
    potential = Coulomb(charge=1.0)
    # potential = V_quantum_ring()


    x = np.linspace(0, 0.05, 21).tolist()

    y = []

    A = A_uniform_symmetric(B0=(0, 0, 0))
    B = B_uniform(B0=(0, 0, 0))

    sim=EigenSim3DLOBPCG(
        size=(12,12,12),
        res=(64, 64, 64),
        mass=1.0,
        q=-1.0,
        g=2,
        potential=potential,
        initial_wavepacket=GaussianWavepacket(position=(0,0,0.0),momentum=(0,0,0),spread=(1,1,1), initSpin=[1j, 1]),
        A=A,
        B=B,
        integrator=SSFMCharacteristic(),
        absorber=None,
        use_gpu=True,
        lobpcg_tol=1e-4,
        extra_vectors=2,
        )

    for b in x:
        A = A_uniform_symmetric(B0=(0, 0, b))
        B = B_uniform(B0=(0, 0, b))

        sim.Afn = A
        sim.A = cp.asarray(sim._evaluate_field(A,"A Field"),dtype=cp.float64)
        sim.B = cp.asarray(sim._evaluate_field(B,"B Field"),dtype=cp.float64)

        print(f"Initialized, B={b}")

        N=16
        # sim.normalize=True
        start = time.perf_counter()
        E, states = sim.find_states(N)
        end = time.perf_counter()
        print(f"Elapsed time: {end - start:.6f} seconds")

        y.append(E.get().tolist())

        # run(sim, 0.01, steps=1, frames=2000, scrollLower=True)



    fig, ax = plt.subplots(figsize=(8, 5))

    # zip(*y_data) groups the 1st items together, 2nd items together, etc.
    for i, y_line in enumerate(zip(*y)):
        ax.plot(x, y_line, label=f"Energy {i + 1}")

    ax.set_title("Energy Lines")
    ax.set_xlabel("Field Strength (2.35e+5 T)")
    ax.set_ylabel("Energies (27.2 eV)")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    fig.savefig(out / "plot.png", dpi=200)
    plt.show()
    
    # run(sim, 0.01, steps=1, frames=2000, scrollLower=True)
    
if __name__=='__main__': 
    main()
