class A_uniform_symmetric:
    def __init__(self, B0=(0.0, 0.0, 10.0)):
        self.B0 = B0

    def __call__(self, X, Y, Z, t, size, xp):
        B0 = self.B0
        Ax = (Z * B0[1] - Y * B0[2]) / 2.0
        Ay = (X * B0[2] - Z * B0[0]) / 2.0
        Az = (Y * B0[0] - X * B0[1]) / 2.0

        return xp.stack((Ax, Ay, Az))