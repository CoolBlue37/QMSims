import math

def patch_origin_cell(V, X, Y, xp, charge=1.0):
    """Set V at the grid point on the origin to the exact cell average of
    -charge/r over the dx-by-dy cell centered there.

    Assumes X, Y come from meshgrid(..., indexing="ij") on uniform grids.
    Does nothing if no grid point sits on the origin (e.g. a half-cell offset).
    """
    x = X[:, 0]
    y = Y[0, :]
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    i = int(xp.argmin(xp.abs(x)))
    j = int(xp.argmin(xp.abs(y)))
    if abs(float(x[i])) > 1e-6 * dx or abs(float(y[j])) > 1e-6 * dy:
        return V  # origin isn't on the grid, nothing to patch

    # mean of 1/r over [-dx/2, dx/2] x [-dy/2, dy/2]
    mean_inv_r = 2.0 * (math.asinh(dy / dx) / dy + math.asinh(dx / dy) / dx)

    V[i, j] = -charge * mean_inv_r
    return V

class Coulomb:
    def __init__(self, charge=1.0):
        self.charge = float(charge)

    def __call__(self, X, Y, size, xp):
        r = xp.sqrt(X*X + Y*Y)
        V = -self.charge/r
        return patch_origin_cell(V, X, Y, xp, self.charge)