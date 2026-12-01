import numpy as np
from solver.simulator import QMSim2D
from solver.integrators.FST import SplitStepFourier
from solver.integrators.RK4 import RK4
from utils.potentials.harmonic_oscillator import HarmonicOscillator
from utils.wavepackets.gaussian import GaussianWavepacket


def make_sim(integrator):
    return QMSim2D(
        size=6.0,
        res=96,
        mass=1.0,
        potential=HarmonicOscillator(omega=0.5),
        initial_wavepacket=GaussianWavepacket(
            position=(-1.0, 0.0), momentum=(0.5, 0.0), spread=(0.5, 0.5)
        ),
        integrator=integrator,
        use_gpu=False,
    )


def test_split_step_norm_and_snapshot():
    sim = make_sim(SplitStepFourier())
    n0 = sim.norm()
    sim.advance(0.0005, 20)
    assert abs(sim.norm() - n0) < 1e-10
    snap = sim.snapshot()
    assert snap["prob"].shape == (96, 96)
    assert np.isfinite(snap["E"])


def test_rk4_runs():
    sim = make_sim(RK4())
    sim.advance(1e-5, 2)
    assert np.isfinite(sim.norm())
    assert np.isfinite(sim.get_energy_expectation())


if __name__ == "__main__":
    test_split_step_norm_and_snapshot()
    test_rk4_runs()
    print("Smoke tests passed.")
