class LissajousOscillator:
    """Anisotropic harmonic oscillator, V = (wx² x² + wy² y²) / 2   (ħ = 1).

    Exact levels: E = wx (nx + 1/2) + wy (ny + 1/2).
    A rational ratio wx:wy gives accidental degeneracies, and any superposition
    of states then repeats exactly, so the density traces closed Lissajous curves.
    """
    def __init__(self, omega_x=2.0, omega_y=3.0, mass=1.0):
        self.wx = float(omega_x)
        self.wy = float(omega_y)
        self.mass = float(mass)

    def __call__(self, X, Y, size, xp):
        m = self.mass
        return 0.5 * m * (self.wx**2 * X * X + self.wy**2 * Y * Y)

    def exact_energies(self, nmax=8):
        out = [(self.wx * (nx + 0.5) + self.wy * (ny + 0.5), nx, ny)
               for nx in range(nmax) for ny in range(nmax)]
        return sorted(out)