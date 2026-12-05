class Quartic:
    def __init__(self, g=1.0):
        self.g = float(g)

    def __call__(self, X, Y, size, xp):
        return self.g * (X*X + Y*Y)**2
