import numpy as np

class initialWaveFunc:
    def __init__(self, k, l, x_0, y_0, px, py):
        self.k = k
        self.l = l
        self.x_0 = x_0
        self.y_0 = y_0
        self.px = px
        self.py = py


    def psi(self, X, Y):
        x = X - self.x_0
        y = Y - self.y_0

        momentumPart = (np.cos(self.px*x) + np.sin(self.px*x)*1j) * (np.cos(self.py*y) + np.sin(self.py*y)*1j)
        psi = (self.k*self.l/np.pi) * np.exp(-((self.k*x)**2 + (self.l*y)**2)) * momentumPart

        return psi