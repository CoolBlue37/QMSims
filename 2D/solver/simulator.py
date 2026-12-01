"""Backend-independent 2D time-dependent Schrödinger simulator."""
from __future__ import annotations

from core.backend import get_backend, to_cpu, to_scalar


class QMSim2D:
    def __init__(
        self,
        size,
        res,
        mass,
        potential,
        initial_wavepacket,
        integrator,
        absorber=None,
        use_gpu=False,
        normalize_initial=True,
    ):
        if size <= 0:
            raise ValueError("size must be positive")
        if int(res) < 3:
            raise ValueError("res must be at least 3")
        if mass <= 0:
            raise ValueError("mass must be positive")

        self.xp = get_backend(use_gpu)
        xp = self.xp
        self.use_gpu = bool(use_gpu)
        self.size = float(size)
        self.res = int(res)
        self.mass = float(mass)
        self.integrator = integrator
        self.time = 0.0

        axis = xp.linspace(-self.size, self.size, self.res)
        self.x, self.y = axis, axis
        self.X, self.Y = xp.meshgrid(axis, axis, indexing="xy")
        self.dx = 2.0 * self.size / (self.res - 1)

        self.V = self._evaluate_field(potential, "potential")
        self.absorber = (
            xp.zeros_like(self.V, dtype=xp.complex128)
            if absorber is None else self._evaluate_field(absorber, "absorber")
        )
        self.V = xp.asarray(self.V, dtype=xp.float64)
        self.absorber = xp.asarray(self.absorber, dtype=xp.complex128)
        self.V_eff = self.V.astype(xp.complex128) + self.absorber

        self.psi = xp.asarray(
            initial_wavepacket(self.X, self.Y, self.dx, xp),
            dtype=xp.complex128,
        )
        if self.psi.shape != (self.res, self.res):
            raise ValueError(f"initial wavepacket returned {self.psi.shape}; expected {(self.res, self.res)}")
        if normalize_initial:
            norm = xp.sum(xp.abs(self.psi)**2) * self.dx**2
            if to_scalar(norm) <= 0:
                raise ValueError("initial wavepacket has zero norm")
            self.psi /= xp.sqrt(norm)

        self.lower = []
        self.energies = []
        self.searching = False
        self.n_target = 0
        self._E_prev = xp.inf
        self.normalize = False

    def _evaluate_field(self, field, label):
        xp = self.xp
        if callable(field):
            try:
                value = field(self.X, self.Y, self.size, xp)
            except TypeError as exc:
                raise TypeError(
                    f"{label} callable must accept (X, Y, size, xp). "
                    "Use one of the supplied utility classes or adapt your callable."
                ) from exc
        else:
            value = field
        value = xp.asarray(value)
        if value.ndim == 0:
            value = xp.full((self.res, self.res), value)
        if value.shape != (self.res, self.res):
            raise ValueError(f"{label} must have shape {(self.res, self.res)}, got {value.shape}")
        return value

    def step(self, dt):
        xp = self.xp
        self.psi = self.integrator.step(
            self.psi, self.V_eff, complex(dt), self.dx, self.mass, self.xp
        )
        self._post_step()
        if self.normalize: self.renorm()
        self.time += complex(dt)
        return self.psi

    def _post_step(self):
        pass

    def _post_advance(self):
        pass

    def renorm(self):
        xp = self.xp
        self.psi /= xp.sqrt(self.norm())

    def advance(self, dt, steps=1):
        if int(steps) < 1:
            raise ValueError("steps must be >= 1")
        for _ in range(int(steps)):
            self.step(dt)
        self._post_advance()
        return self.psi

    def norm(self):
        xp = self.xp
        return to_scalar(xp.sum(xp.abs(self.psi)**2) * self.dx**2)

    def expectation_position(self):
        xp = self.xp
        density = xp.abs(self.psi)**2
        norm = xp.sum(density) * self.dx**2
        if to_scalar(norm) == 0:
            return (float("nan"), float("nan"))
        ex = xp.sum(self.X*density) * self.dx**2 / norm
        ey = xp.sum(self.Y*density) * self.dx**2 / norm
        return to_scalar(ex), to_scalar(ey)

    def get_energy_expectation(self):
        """Physical energy <T+V>; absorber is intentionally excluded."""
        xp = self.xp
        psi_k = xp.fft.fft2(self.psi)
        k = 2.0 * xp.pi * xp.fft.fftfreq(self.res, d=self.dx)
        kx, ky = xp.meshgrid(k, k, indexing="xy")
        kinetic = xp.sum((kx*kx + ky*ky) * xp.abs(psi_k)**2)
        kinetic *= self.dx**2 / (2.0 * self.mass * self.res**2)
        potential = xp.sum(xp.real(self.V) * xp.abs(self.psi)**2) * self.dx**2
        return to_scalar(kinetic + potential)

    def snapshot(self):
        """Return CPU arrays and Python scalars, ready for Matplotlib."""
        xp = self.xp
        density = xp.abs(self.psi)**2
        x_mean, y_mean = self.expectation_position()
        return {
            "prob": to_cpu(density),
            "real": to_cpu(self.psi.real),
            "imag": to_cpu(self.psi.imag),
            "potential": to_cpu(self.V),
            "norm": self.norm(),
            "E": self.get_energy_expectation(),
            "time": complex(self.time),
            "x": x_mean,
            "y": y_mean,
            "searching": self.searching,
            "n_found": len(self.lower)
        }


# Backwards-friendly class alias.
QM_Sim = QMSim2D
