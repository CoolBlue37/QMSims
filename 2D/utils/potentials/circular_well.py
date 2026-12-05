class SmoothCircularWell:
    def __init__(self, V0=10.0, R=2.0, w=0.2):
        self.V0 = float(V0)
        self.R = float(R)
        self.w = float(w)

    def __call__(self, X, Y, size, xp):
        r = xp.sqrt(X**2 + Y**2)
        return -0.5 * self.V0 * (
            1 - xp.tanh((r - self.R) / self.w)
        )