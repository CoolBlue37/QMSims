from utils.wavepackets import gaussian
from utils.potentials import linear
from solver import simulator, findEigen
from solver.integrators import FST, RK4
from gui import app
import numpy as np

psi = gaussian.initGaussian(3, 0, 0.5)
pot = linear.VLinear(k=np.sqrt(2), offset=8, potential=100)
integ = FST.FST()
sim = findEigen.EigenSim(10, 1024, 1, psi, pot, integ, tol=1e-11)

N=10

sim.begin_search(N)

E, states = sim.find_states(n_states=N, dt=-0.01j)
print(E)

# sim.stepPsi = RK4.RK4().step

for i in range(N):
    sim.load_state(i)

    app.run(sim, lenPot=[0, 30], lenPsi=[-25, 50], dt=0.0003)

