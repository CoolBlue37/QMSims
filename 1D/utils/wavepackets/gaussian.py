import numpy as np

class initGaussian():
    def __init__(self, x0, px0, sigmax0):
        self.x0=x0
        self.px0=px0
        self.sigmax0=sigmax0

    def initPsi(self, X):
        x = X - self.x0
        norm = (1/(2*np.pi*self.sigmax0**2))**0.25
        gauss = np.exp(-((x/self.sigmax0)**2)/4)
        momentum = np.exp(self.px0*x*1j)

        return norm * gauss * momentum