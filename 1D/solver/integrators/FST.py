import numpy as np

class FST:
    def step(self, psi, V, mass, dx, dt):
        self.V=V
        self.mass=mass
        self.dx=dx
        self.dt=dt
        return self.stepPotential(
            self.stepMomentum(
                self.stepPotential(psi)
            )
        )

    def stepPotential(self, psi):
        return psi * np.exp(-1j*self.V*self.dt/2)

    def stepMomentum(self, psi):
        psiK = np.fft.fft(psi)
        k = np.fft.fftfreq(psiK.size, d=self.dx) * 2 * np.pi

        psiK *= np.exp(-1j*k**2*self.dt/(2*self.mass))

        return np.fft.ifft(psiK)
