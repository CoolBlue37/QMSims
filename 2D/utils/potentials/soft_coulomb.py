class SoftCoulomb:
    def __init__(self, charge=15.0, softening=0.35, floor=-3000.0,
                 ring_inner=None, ring_outer=None):
        if softening <= 0:
            raise ValueError("softening must be positive")
        self.charge = float(charge)
        self.softening = float(softening)
        self.floor = float(floor)
        self.ring_inner = ring_inner
        self.ring_outer = ring_outer

    def __call__(self, X, Y, size, xp):
        r = xp.sqrt(X*X + Y*Y + self.softening**2)
        well = -self.charge / r
        if self.ring_inner is None or self.ring_outer is None:
            return well
        r2 = X*X + Y*Y
        region = (r2 >= (self.ring_inner*size)**2) & (r2 <= (self.ring_outer*size)**2)
        return xp.where(region, well, self.floor)
