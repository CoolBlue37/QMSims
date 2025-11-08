import numpy as np

class initialWaveFunc:
    def __init__(self, k, l, x_0, y_0):
        self.k = k
        self.l = l
        self.x_0 = x_0
        self.y_0 = y_0


    def psi(self, X, Y):
        x = X - self.x_0
        y = Y - self.y_0
        psi = (self.k*self.l/np.pi) * np.exp(-((self.k*x)**2 + (self.l*y)**2))

        return psi