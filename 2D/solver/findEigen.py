import numpy as np
from core.backend import to_cpu
from .simulator import QMSim2D

class EigenSim2D(QMSim2D):
    def __init__(self, *args, tol=1e-10, **kwargs):
        super().__init__(*args, **kwargs)
        xp=self.xp
        self.tol = tol
        self.lower, self.energies = [], []
        self.searching = False
        self.n_target = 0
        self._E_prev = xp.inf
        self.normalize = True

        self.eigenId=0

    # ---- hooks ----
    def _post_step(self):
        if self.searching:
            self._project_out()

    def _post_advance(self):
        if self.searching:
            self._check_converged()

    # ---- search ----
    def begin_search(self, n_states):
        # n_states = TOTAL wanted; keeps whatever is already in self.lower
        self.n_target = n_states
        self.searching = len(self.lower) < n_states
        if self.searching:
            self._new_guess()

    def find_states(self, n_states, dt=-0.1j, steps=15, max_frames=200000):
        xp = self.xp
        self.begin_search(n_states)
        frames = 0
        while self.searching and frames < max_frames:
            self.advance(dt, steps)
            frames += 1
        return xp.array(self.energies), xp.array(self.lower)

    def _new_guess(self):
        xp=self.xp
        rng = xp.random.default_rng(len(self.lower))
        self.psi = rng.standard_normal(self.res).astype(xp.complex64)
        self._project_out()
        self.renorm()
        self.time, self._E_prev = 0.0, xp.inf

    def _project_out(self):
        xp = self.xp
        for _ in range(2):  # two passes to clean up round-off
            for phi in self.lower:
                c = xp.sum(xp.conj(phi) * self.psi) * self.dx**2
                self.psi = self.psi - c * phi

    def _check_converged(self):
        E = self.get_energy_expectation()
        if abs(E - self._E_prev) < self.tol:
            self.lower.append(self.psi.copy())
            self.energies.append(E)
            print("State", len(self.lower), "found")
            print("E:", self.energies[-1], "Ha")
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
        xp=self.xp
        self.psi = sum(c * s for c, s in zip(coeffs, self.lower)).astype(xp.complex64)
        self.renorm()
        self.time, self.searching = 0.0, False

    def snapshot(self):
        s = super().snapshot()
        s.update(searching=self.searching, n_found=len(self.lower))
        return s

    def save_states(self, path, tag=""):
        """Save found eigenstates + energies to a compressed .npz file.

        tag: free-text label (e.g. "QHO w=10") to catch loading into the wrong potential.
        """
        if not self.lower:
            raise ValueError("no eigenstates to save; run find_states first")
        np.savez_compressed(
            path,
            states=np.stack([to_cpu(s) for s in self.lower]),
            energies=np.array([float(np.real(e)) for e in self.energies]),
            size=self.size,
            res=self.res,
            mass=self.mass,
            tag=str(tag),
        )

    def load_states(self, path, tag="", append=False):
        """Load eigenstates saved by save_states. Grid and mass must match."""
        xp = self.xp
        with np.load(path, allow_pickle=False) as data:
            res, size, mass = int(data["res"]), float(data["size"]), float(data["mass"])
            saved_tag = str(data["tag"])
            if res != self.res:
                raise ValueError(f"res mismatch: file {res}, sim {self.res}")
            if not np.isclose(size, self.size) or not np.isclose(mass, self.mass):
                raise ValueError(f"size/mass mismatch: file ({size}, {mass}), sim ({self.size}, {self.mass})")
            if tag and saved_tag and tag != saved_tag:
                raise ValueError(f"tag mismatch: file '{saved_tag}', requested '{tag}'")
            states = [xp.asarray(s, dtype=xp.complex64) for s in data["states"]]
            energies = [float(e) for e in data["energies"]]

        if append:
            self.lower += states
            self.energies += energies
        else:
            self.lower, self.energies = states, energies
        self.searching = False
        return xp.array(self.energies), xp.array(self.lower)