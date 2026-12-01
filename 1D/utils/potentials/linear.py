import numpy as np

class VLinear:
    def __init__(self, k, offset, potential):
        self.k = k
        self.offset = offset
        self.potential = potential
    def initPot(self, X):
        return np.where(X < -self.offset, self.potential, self.k*(X+self.offset))