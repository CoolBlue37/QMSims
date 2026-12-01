import numpy as np

class VRippledCrownQHO:
    def __init__(self, k=0.25, A=2.2, q=3.2, B=3.5, w=0.6):
        self.k = k  # Global harmonic trap stiffness
        self.A = A  # Cosine lattice ripple amplitude
        self.q = q  # Lattice spatial frequency
        self.B = B  # Central Gaussian barrier height
        self.w = w  # Central Gaussian barrier width

    def initPot(self, X):
        harmonic = 0.5 * self.k * X**2
        ripple = self.A * np.cos(self.q * X)
        barrier = self.B * np.exp(-X**2 / (2 * self.w**2))
        return harmonic + ripple + barrier
