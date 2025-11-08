import numpy as np

class waveFunctionSolver:
    def __init__(self, starting_grid):
        self.grid = starting_grid
        self.width = len(starting_grid)
        self.height = len(starting_grid[0])
    def solve(self, dt):
        new_grid = np.zeros(self.width, self.height)
        return new_grid