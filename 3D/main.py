"""Minimal CPU/GPU 3D scalar Schrödinger example; GUI remains separate."""
def main():
    from solver.simulator import QMSim3D
    from solver.findEigen import EigenSim3D
    from solver.integrators.SSFM import SplitStepFourier
    from utils.potentials.harmonic_oscillator import HarmonicOscillator
    from utils.potentials.ring_oscillator import RingOscillator
    from utils.wavepackets.gaussian import GaussianWavepacket
    from utils.absorbers import PolynomialAbsorber
    from gui.app import run
    from core.backend import to_cpu
    import time
    import numpy as np
    sim=EigenSim3D(
        size=(2.5,2.5,2.5),
        res=(128,128,128),
        mass=1.0,
        potential=HarmonicOscillator(omega=2.0),
        initial_wavepacket=GaussianWavepacket(position=(-1,0,0),momentum=(1,0,0),spread=(1,1,1)),
        integrator=SplitStepFourier(),
        absorber=None,
        use_gpu=True,
        tol=1e-9
        )

    N=3
    # for i in range(10): sim.advance(0.1, 2)
    # sim.normalize=True
    start = time.perf_counter()
    E, states = sim.find_states(N, dt=-0.03j)
    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.6f} seconds")

    # for i in range(N):
    #     sim.load_state(i)
    #     run(sim, 0.01, (0, 30), (0, 2.5))

    dx = np.asarray(to_cpu(sim.dx))  # Replace if your simulator stores spacing differently
    dV = dx**3

    for i in range(N):
        sim.load_state(i)
        residual = to_cpu(sim.HPsi() - E[i]*states[i])
        residual = np.sqrt(np.sum(np.abs(residual)**2)*dV)
        residual /= np.sqrt(to_cpu(sim.norm()))
        print(f"Residiual - State {i+1}:", residual)

    states = np.asarray(to_cpu(states))


    # Flatten spatial dimensions
    states = states.reshape(N, -1)

    # Overlap matrix
    S = states.conj() @ states.T * dV

    # print("Overlap matrix:")
    # print(np.round(S, 6))

    # Maximum deviation from the identity
    I = np.eye(N)
    print("Maximum orthogonality error:",
        np.max(np.abs(S - I)))
    
    
if __name__=='__main__': 
    main()
