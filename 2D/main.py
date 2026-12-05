from gui.app import run
import cupy as cp
from core.backend import to_cpu
import os

def main():
    from solver.simulator import QMSim2D
    from solver.findEigenLOBPCG import LOBPCGEigenSim2D
    from solver.findEigenLOBPCGCPU import LOBPCGEigenSim2D as LOBPCGEigenSim2DCPU
    from solver.findEigenLOBPCGRK4 import RK4LOBPCGEigenSim2D
    from solver.findEigenImaginary import EigenSim2D
    from solver.integrators.SSFM import SplitStepFourier
    from solver.integrators.RK4 import RK4
    from utils.potentials.harmonic_oscillator import HarmonicOscillator
    from utils.potentials.ring import RingPotential
    from utils.potentials.linear import LinearPotential
    from utils.potentials.ring_oscillator import RingOscillator
    from utils.potentials.soft_coulomb import SoftCoulomb
    from utils.potentials.quartic import Quartic
    from utils.potentials.gaussian_ring import GaussianRing
    from utils.potentials.circular_well import SmoothCircularWell
    from utils.potentials.poschl_teller import PoschlTeller
    from utils.potentials.asymmetric_double_gaussian import AsymmetricDoubleGaussian
    from utils.potentials.couloumb_center_node_edited import Coulomb
    from utils.wavepackets.gaussian import GaussianWavepacket
    from utils.absorbers import PolynomialAbsorber
    import time

    res=256
    size=10
    sim = LOBPCGEigenSim2D(
        size=(size, size),
        res=(res, res),
        mass=1.0,
        potential=RingOscillator(omega=1, r_0=5),
        initial_wavepacket=GaussianWavepacket(
            position=(0, 0.0),
            momentum=(0.0, 0.0),
            spread=(0.1, 0.1),
        ),
        integrator=SplitStepFourier(relativistic=False),
        absorber=None, 
        use_gpu=True,  # Change to True to use CuPy/CUDA.
        lobpcg_tol=1e-7,
        lobpcg_maxiter=2000,
        seed=0,
        extra_vectors=6
    )

    print("Initialized")

    print(sim.dX)

    N=20
    path = "qho_hatom2_res256.npz"
    tag = "HAtom"

    for seed in range(1):
        sim.seed=seed
        start = time.perf_counter()
        sim.find_states(N)
        end = time.perf_counter()
        print(f"Elapsed time: {end - start:.6f} seconds")

    sim.normalize=False

    run(sim, dt=0.1, lenPot=(-10, 10.0), lenPsi=(-0.5, 0.5), units="Hartree", scrollLower=True)

if __name__ == "__main__":
    main()
