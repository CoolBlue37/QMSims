import numpy as np
from scipy.ndimage import laplace

class RK4:
    def step(self, psi, V, mass, dx, dt):
        self.V=V
        self.mass=mass
        # RK4 (Runge-Kutta 4th order) integration loop for numerical stability
        k1 = self.compute_derivative(psi, dx)
        k2 = self.compute_derivative(psi + dt * k1 / 2, dx)
        k3 = self.compute_derivative(psi + dt * k2 / 2, dx)
        k4 = self.compute_derivative(psi + dt * k3, dx)

        return psi + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def compute_derivative(self, psi, dx):
            # 1. Physical Laplacian: divide by dx^2
            L = laplace(psi, mode='constant', cval=0.0) / (dx ** 2)

            # 2. Hamiltonian: H*psi = (-1/(2m) * d^2/dx^2 + V) * psi
            kinetic = -L / (2 * self.mass)
            potential = self.V * psi
            H_psi = kinetic + potential

            # 3. dpsi/dt = -i * H * psi
            return -1j * H_psi