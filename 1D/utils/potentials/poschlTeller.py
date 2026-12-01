import numpy as np

class VPoschlTeller:
    def __init__(self, lam=4):
        self.lam = lam
    def initPot(self, X):
        return -0.5 * self.lam * (self.lam + 1) / np.cosh(X)**2

class VMorse:
    def __init__(self, D=8, a=1.0, x0=0.0, cap=200):
        self.D, self.a, self.x0, self.cap = D, a, x0, cap
    def initPot(self, X):
        V = self.D * (1 - np.exp(-self.a * (X - self.x0)))**2
        return np.minimum(V, self.cap)   # left wall is ~e^{20} at the box edge, so clip it

class VQuarticDouble:
    def __init__(self, lam=0.25, a=2.0):
        self.lam, self.a = lam, a
    def initPot(self, X):
        return self.lam * (X**2 - self.a**2)**2