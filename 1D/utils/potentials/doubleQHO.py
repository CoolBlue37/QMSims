import numpy as np

class VDoubleQHO:
    def __init__(self, k, offset):
        self.k = k
        self.offset = offset
    def initPot(self, X):
        return (1/2) * self.k * (np.abs(X) - self.offset)**2