class B_uniform:
    def __init__(self, B0=(0.0, 0.0, 10.0)):
        self.B0 = B0

    def __call__(self, X, Y, Z, t, size, xp):
        B0 = self.B0
        bx = xp.full(xp.broadcast_shapes(X.shape, Y.shape, Z.shape), B0[0], dtype=xp.float64)
        by = xp.full_like(bx, B0[1], dtype=xp.float64)
        bz = xp.full_like(bx, B0[2], dtype=xp.float64)
        return xp.stack((bx, by, bz))