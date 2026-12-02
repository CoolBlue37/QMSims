"""Second-order Strang split-step Fourier propagator."""
class SplitStepFourier:
    name = "Split-step Fourier"

    def __init__(self):
        self._kinetic_cache = {}

    def _kinetic_phase(self, shape, dX, mass, dt, xp):
        dx, dy = float(dX[0]), float(dX[1])
        key = (tuple(shape), dx, dy, float(mass), complex(dt), xp.__name__)
        phase = self._kinetic_cache.get(key)
        if phase is None:
            # fftfreq returns cycles / length; multiply by 2*pi for angular k.
            nx = 2.0 * xp.pi * xp.fft.fftfreq(shape[0], d=dX[0])
            ny = 2.0 * xp.pi * xp.fft.fftfreq(shape[1], d=dX[1])
            kx, ky = xp.meshgrid(nx, ny, indexing="ij")
            k2 = kx * kx + ky * ky
            phase = xp.exp(-1j * dt * k2 / (2.0 * mass))
            self._kinetic_cache[key] = phase
        return phase

    def step(self, psi, potential_eff, dt, dX, mass, xp):
        """Advance psi by dt under H = -laplacian/(2m) + potential_eff."""
        half_v = xp.exp(-0.5j * potential_eff * dt)
        psi = half_v * psi
        psi_k = xp.fft.fft2(psi)
        psi_k *= self._kinetic_phase(psi.shape, dX, mass, dt, xp)
        psi = xp.fft.ifft2(psi_k)
        return half_v * psi

    def clear_cache(self):
        self._kinetic_cache.clear()
