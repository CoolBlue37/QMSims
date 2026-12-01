import numpy as np

class VsqWell:
    def __init__(self, width, potential):
        self.width = width
        self.potential = potential
    def initPot(self, X):
        return np.where(X < -self.width/2, self.potential, 20*(X+self.width))