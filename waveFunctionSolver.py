import numpy as np
from scipy.ndimage import laplace

class waveFunctionSolver:
    def __init__(self, starting_grid, potential_matrix):
        self.grid = starting_grid
        self.potential_matrix = potential_matrix
        self.width = len(starting_grid)
        self.height = len(starting_grid[0])
    def solve(self, dt):
        new_grid = np.zeros(self.width, self.height)
        L = laplace(self.grid, mode='constant', cval=0.0)
        #L[0, :] = 0
        #L[-1, :] = 0
        #L[:, 0] = 0
        #L[:, -1] = 0

        potential = self.potential_matrix * self.grid

        TimeDerivative = (L - potential)*1j

        step = self.deltaT * TimeDerivative

        new_grid += step

        return new_grid