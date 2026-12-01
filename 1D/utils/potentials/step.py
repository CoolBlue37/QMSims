import numpy as np

class VStep:
    def __init__(self, width, potential):
        self.width = width
        self.potential = potential
    def initPot(self, X):
        return np.where(np.abs(X) < self.width, self.potential, 0.0)