import numpy as np

def psi(x, y, k, l):
    psi = (k*l/np.pi) * np.exp(-((k*x)**2 + (l*x)**2))

    return psi