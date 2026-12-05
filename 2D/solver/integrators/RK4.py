"""Classical fourth-order Runge-Kutta propagator."""
from solver.operators import laplacian_2d

class RK4:
    name = "RK4 (finite difference)"

    def __init__(self, boundary="periodic"):
        self.boundary = boundary


    def _rhs(self, psi, potential_eff, dX, mass, xp):
        lap = laplacian_2d(psi, dX, xp, boundary=self.boundary)
        h_psi = -(lap / (2.0 * mass)) + potential_eff * psi
        return -1j * h_psi

    def step(self, psi, potential_eff, dt, dX, mass, xp):
        f = lambda state: self._rhs(state, potential_eff, dX, mass, xp)
        k1 = f(psi)
        k2 = f(psi + 0.5 * dt * k1)
        k3 = f(psi + 0.5 * dt * k2)
        k4 = f(psi + dt * k3)
        if self.boundary == "dirichlet":
            psi[0, :] = psi[-1, :] = 0
            psi[:, 0] = psi[:, -1] = 0
        return psi + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
