import cupy as cp
"""Minimal CPU/GPU 3D scalar Schrödinger example; GUI remains separate."""
def main():
    from solver.simulator import QMSim3D
    from solver.findEigenITE import EigenSim3DITE
    from solver.findEigenLOBPCG import EigenSim3DLOBPCG
    from solver.integrators.SSFM import SplitStepFourier
    from utils.potentials.harmonic_oscillator import HarmonicOscillator
    from utils.potentials.anisotropic_harmonic_oscillator import AnisotrpoicHarmonicOscillator
    from utils.potentials.ring_oscillator import RingOscillator
    from utils.wavepackets.gaussian import GaussianWavepacket
    from utils.absorbers import PolynomialAbsorber
    from gui.app import run
    from core.backend import to_cpu
    import time
    import numpy as np

    K = cp.array([
            [ 56.0,  10.0, -26.0],
            [ 10.0,  29.0,  10.0],
            [-26.0,  10.0,  56.0]
        ], dtype=cp.float64) / 9.0

    # potential = RingOscillator(omega=2, r_0=2.5)
    potential = HarmonicOscillator(omega=2)
    # potential = AnisotrpoicHarmonicOscillator(K=K)

    sim=EigenSim3DLOBPCG(
        size=(3,3,3),
        res=(66, 66, 66),
        mass=1.0,
        # potential=HarmonicOscillator(omega=2),
        potential=potential,
        initial_wavepacket=GaussianWavepacket(position=(-1,0,0),momentum=(1,0,0),spread=(1,1,1)),
        integrator=SplitStepFourier(),
        absorber=None,
        use_gpu=True,
        lobpcg_tol=1e-5,
        extra_vectors=3,
        )

    print("Initialized")

    N=5
    sim.normalize=True
    start = time.perf_counter()
    E, states = sim.find_states(N)
    # E, states = sim.load_states("qho.npz")
    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.6f} seconds")

    # sim.save_states("qho.npz")

    # input()

    run(sim, 0.01, (0, 30), (0, 2.5), frames=2000, scrollLower=True)
    print(potential.exact_energies(2))

    sim.diagnose()
    
    
if __name__=='__main__': 
    main()
