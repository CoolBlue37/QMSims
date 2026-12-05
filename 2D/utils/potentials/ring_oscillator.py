class RingOscillator:
    def __init__(self, omega=1.0, mass=1.0, r_0=0.5):

        self.omega = float(omega)
        self.mass = float(mass)
        self.r_0 = r_0

    def __call__(self, X, Y, size, xp):
        return 0.5 * self.mass * self.omega**2 * (xp.sqrt(X**2 + Y**2+9e-4)-self.r_0)**2
