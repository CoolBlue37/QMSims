"""Run the example 2D double-slit simulation."""
from gui.app import run
import cupy as cp
from core.backend import to_cpu
import os

def main():
    from solver.simulator import QMSim2D
    from solver.findEigen import EigenSim2D
    from solver.integrators.FST import SplitStepFourier
    from utils.potentials.harmonic_oscillator import HarmonicOscillator
    from utils.potentials.ring import RingPotential
    from utils.potentials.soft_coulomb import SoftCoulomb
    from utils.wavepackets.gaussian import GaussianWavepacket
    from utils.absorbers import PolynomialAbsorber

    sim = EigenSim2D(
        size=2.0,
        res=256,
        mass=1.0,
        potential=SoftCoulomb(10, 0.1, -1000),
        initial_wavepacket=GaussianWavepacket(
            position=(-0.4, 0.0),
            momentum=(0.0, 1.0),
            spread=(0.1, 0.1),
        ),
        integrator=SplitStepFourier(),
        absorber=PolynomialAbsorber(strength=50.0, width_fraction=0.15),
        use_gpu=True,  # Change to True to use CuPy/CUDA.
        tol=1e-8,
    )

    N=6
    path = "qho_hatom_res256.npz"
    tag = "HAtom"

    try:
        E, states = sim.load_states(path, tag=tag)
    except:
        print("No previously computed states found")

    # run(sim, dt=-0.001j, lenPot=(0.0, 70.0), lenPsi=(-0.5, 0.5), units="Hartree")


    E, states = sim.find_states(n_states=N, dt=-0.01j)
    print("States Found")
    sim.save_states(path, tag=tag)

    # sim.normalize=False

    for i in range(len(E)):
        print("Energy:", E[i], "Ha")
        sim.load_state(i)
        run(sim, dt=0.0001, lenPot=(0.0, 70.0), lenPsi=(-0.5, 0.5), units="Hartree")

    # sim.load_superposition([0, 0, 0, 1, -1.5, 0])
    # run(sim, dt=0.00, lenPot=(0.0, 70.0), lenPsi=(-0.5, 0.5), units="Hartree")

if __name__ == "__main__":
    main()
