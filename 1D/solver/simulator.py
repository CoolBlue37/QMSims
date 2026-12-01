import numpy as np
from scipy.ndimage import laplace

class QMSim:
    def __init__(self, size, res, mass, initPsi, initPot, integrator):
        self.size, self.res, self.mass = size, res, mass
        self.initPsi = initPsi.initPsi
        self.initPot = initPot.initPot
        self.stepPsi = integrator.step

        self.X = np.linspace(-size, size, res)
        self.dx = self.X[1] - self.X[0]
        self.V = self.initPot(self.X)
        self.psi = self.initPsi(self.X).astype(np.complex128)

        self.time = 0.0            # real elapsed evolution time, even in imaginary time
        self.lower = []            # converged eigenstates
        self.energies = []
        self.searching = False
        self.n_target = 0
        self._E_prev = np.inf

        self.normalize = False

    # ---------- evolution ----------
    def step(self, dt):
        self.psi = self.stepPsi(self.psi, self.V, self.mass, self.dx, dt)
        self._post_step()          # hook; the base class does nothing here
        if self.normalize: self.renorm()

    def _post_step(self):
        pass

    def _post_advance(self):
        pass

    def advance(self, dt, n_steps=15):
        for _ in range(n_steps):
            self.step(dt)
        self.time += abs(dt) * n_steps
        self._post_advance()       # hook; the subclass checks convergence here

    # ---------- observables ----------
    def renorm(self):
        self.psi = self.psi / np.sqrt(self.norm())

    def norm(self):
        return np.trapezoid(np.abs(self.psi)**2, dx=self.dx)

    def expected_x(self):
        return np.trapezoid(self.X * np.abs(self.psi)**2, dx=self.dx)

    def snapshot(self):
        return {
            "prob": np.abs(self.psi)**2,
            "real": self.psi.real,
            "norm": self.norm(),
            "x": self.expected_x(),
            "E": self.get_energy_expectation(),
            "time": self.time,
            "searching": self.searching,
            "n_found": len(self.lower),
        }

    def get_energy_expectation(self):
        # 1. Compute H*psi just like in the step function
        L = laplace(self.psi, mode='constant', cval=0.0) / (self.dx ** 2)
        kinetic_part = -L / (2 * self.mass)
        potential_part = self.V * self.psi
        H_psi = kinetic_part + potential_part
        
        # 2. Integrate psi_conjugate * H_psi over the grid: <E> = \int psi* H psi dx
        # We take the real part because energy expectation values are always purely real numbers
        energy_density = np.real(np.conj(self.psi) * H_psi)
        expected_energy = np.trapezoid(energy_density, dx=self.dx)
        
        return expected_energy