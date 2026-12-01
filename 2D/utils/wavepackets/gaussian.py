class GaussianWavepacket:
    """Separable 2D Gaussian packet with central momentum (px, py)."""
    def __init__(self, position=(0.0, 0.0), momentum=(0.0, 0.0),
                 spread=(0.2, 0.2), normalize=True):
        if len(position) != 2 or len(momentum) != 2 or len(spread) != 2:
            raise ValueError("position, momentum and spread must be 2-tuples")
        if spread[0] <= 0 or spread[1] <= 0:
            raise ValueError("Gaussian spreads must be positive")
        self.position = tuple(map(float, position))
        self.momentum = tuple(map(float, momentum))
        self.spread = tuple(map(float, spread))
        self.normalize = bool(normalize)

    def __call__(self, X, Y, dX, xp):
        x0, y0 = self.position
        px, py = self.momentum
        sx, sy = self.spread
        x, y = X-x0, Y-y0
        envelope = xp.exp(-(x*x/(4*sx*sx) + y*y/(4*sy*sy)))
        phase = xp.exp(1j*(px*x + py*y))
        psi = envelope * phase
        if self.normalize:
            norm = xp.sum(xp.abs(psi)**2) * dX[0]*dX[1]
            psi = psi / xp.sqrt(norm)
        return psi
