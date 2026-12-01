class HarmonicOscillator:
    def __init__(self, omega=1.0, mass=1.0):
        self.omega = float(omega)
        self.mass = float(mass)

    def __call__(self, X, Y, size, xp):
        return 0.5 * self.mass * self.omega**2 * (X*X + Y*Y)
