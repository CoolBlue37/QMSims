import numpy as np
from solver.simulator import QMSim3D
from solver.integrators.SSFM import SplitStepFourier
from solver.integrators.RK4 import RK4
from utils.wavepackets.gaussian import GaussianWavepacket
from utils.potentials.harmonic_oscillator import HarmonicOscillator
from utils.absorbers import PolynomialAbsorber

def build(integrator):
    return QMSim3D(size=(3,3,3),res=(20,18,16),mass=1,potential=HarmonicOscillator(omega=0.5),
        initial_wavepacket=GaussianWavepacket(spread=(.5,.6,.7)),integrator=integrator,normalize_initial=True)

def test_grid_and_normalization():
    sim=build(SplitStepFourier()); assert sim.psi.shape==(20,18,16); assert abs(sim.norm()-1)<1e-6
    s=sim.snapshot(); assert s['prob'].shape==(20,18); assert np.isfinite(s['E'])

def test_ssfm_norm_conservation():
    sim=build(SplitStepFourier()); n0=sim.norm(); sim.advance(0.001,steps=10); assert abs(sim.norm()-n0)<2e-6

def test_rk4_runs():
    sim=build(RK4()); sim.advance(1e-5,steps=2); assert np.isfinite(sim.norm())

def test_absorber_shape_and_sign():
    sim=QMSim3D(size=(2,2,2),res=(8,8,8),mass=1,potential=0,initial_wavepacket=GaussianWavepacket(),integrator=SplitStepFourier(),absorber=PolynomialAbsorber())
    assert sim.absorber.shape==sim.res; assert np.max(sim.abs(sim.absorber).get() if hasattr(sim.absorber,'get') else np.abs(sim.absorber))>0
