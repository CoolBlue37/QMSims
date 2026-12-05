class GaussianRing:
    def __init__(self, V0=10.0, R=1.5, sigma=0.4):
        self.V0 = float(V0)
        self.R = float(R)
        self.sigma = float(sigma)

    def __call__(self, X, Y, size, xp):
        r = xp.sqrt(X**2 + Y**2)
        return -self.V0 * xp.exp(
            -(r - self.R)**2 / (2 * self.sigma**2)
        )