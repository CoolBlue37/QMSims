class V_quantum_ring:
    """Ring potential for q = -1: returns -U, since the solver uses q*V."""
    def __init__(self, R0=3.0, w=3.0, bump=0.0, bump_width=0.7):
        self.R0 = R0
        self.w = w
        self.bump = bump              # defect height in energy units, 0 = clean ring
        self.bump_width = bump_width

    def __call__(self, X, Y, Z, t, size, xp):
        rho = xp.sqrt(X*X + Y*Y)
        U = 0.5 * self.w**2 * ((rho - self.R0)**2 + Z*Z)
        U += self.bump * xp.exp(-((X - self.R0)**2 + Y*Y) / self.bump_width**2)
        return -U