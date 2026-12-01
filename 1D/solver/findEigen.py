import numpy as np
from .simulator import QMSim

class EigenSim(QMSim):
    def __init__(self, *args, tol=1e-10, **kwargs):
        super().__init__(*args, **kwargs)
        self.tol = tol
        self.lower, self.energies = [], []
        self.searching = False
        self.n_target = 0
        self._E_prev = np.inf
        self.normalize = True

    # ---- hooks ----
    def _post_step(self):
        if self.searching:
            self._project_out()

    def _post_advance(self):
        if self.searching:
            self._check_converged()

    # ---- search ----
    def begin_search(self, n_states):
        self.lower, self.energies = [], []
        self.n_target, self.searching = n_states, True
        self._new_guess()

    def find_states(self, n_states, dt=-0.1j, steps=15, max_frames=200000):
        self.begin_search(n_states)
        frames = 0
        while self.searching and frames < max_frames:
            self.advance(dt, steps)
            frames += 1
        return np.array(self.energies), np.array(self.lower)

    def _new_guess(self):
        rng = np.random.default_rng(len(self.lower))
        self.psi = rng.standard_normal(self.res).astype(np.complex128)
        self._project_out()
        self.renorm()
        self.time, self._E_prev = 0.0, np.inf

    def _project_out(self):
        for phi in self.lower:
            c = np.trapezoid(np.conj(phi) * self.psi, dx=self.dx)   # <phi|psi>
            self.psi = self.psi - c * phi

    def _check_converged(self):
        E = self.get_energy_expectation()
        if abs(E - self._E_prev) < self.tol:
            self.lower.append(self.psi.copy())
            self.energies.append(E)
            if len(self.lower) >= self.n_target:
                self.searching = False
            else:
                self._new_guess()
        else:
            self._E_prev = E

    # ---- using the results ----
    def load_state(self, k):
        self.psi = self.lower[k].copy()
        self.time, self.searching = 0.0, False

    def load_superposition(self, coeffs):
        self.psi = sum(c * s for c, s in zip(coeffs, self.lower)).astype(np.complex128)
        self.renorm()
        self.time, self.searching = 0.0, False

    def snapshot(self):
        s = super().snapshot()
        s.update(searching=self.searching, n_found=len(self.lower))
        return s