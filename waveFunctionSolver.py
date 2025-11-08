class waveFunctionSolver:
    def __init__(self, starting_grid):
        self.starting_grid = starting_grid
        self.width = len(starting_grid)
        self.height = len(starting_grid[0])
    def solve(self, dt):
        return self.tarting_grid