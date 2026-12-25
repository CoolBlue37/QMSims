import math

def mean_inv_r_3d(dx: float, dy: float, dz: float) -> float:
    a, b, c = dx / 2.0, dy / 2.0, dz / 2.0
    r = math.hypot(a, b, c)  # sqrt(a^2 + b^2 + c^2)
    
    term_x = b * c * math.asinh(a / math.hypot(b, c))
    term_y = a * c * math.asinh(b / math.hypot(a, c))
    term_z = a * b * math.asinh(c / math.hypot(a, b))
    
    angle_x = 0.5 * a * a * math.atan((b * c) / (a * r))
    angle_y = 0.5 * b * b * math.atan((a * c) / (b * r))
    angle_z = 0.5 * c * c * math.atan((a * b) / (c * r))
    
    integral = 8.0 * (term_x + term_y + term_z - angle_x - angle_y - angle_z)
    return integral / (dx * dy * dz)

def patch_origin_cell(V, X, Y, Z, xp, charge=1.0, scale=1.0):
    """Set V at the grid point on the origin to the exact cell average of
    charge/r over the dx-by-dy cell centered there.

    Assumes X, Y come from meshgrid(..., indexing="ij") on uniform grids.
    Does nothing if no grid point sits on the origin (e.g. a half-cell offset).
    """
    x = X[:, 0, 0]
    y = Y[0, :, 0]
    z = Z[0, 0, :]

    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    dz = float(z[1] - z[0])

    i = int(xp.argmin(xp.abs(x)))
    j = int(xp.argmin(xp.abs(y)))
    k = int(xp.argmin(xp.abs(z)))
    if abs(float(x[i])) > 1e-6 * dx or abs(float(y[j])) > 1e-6 * dy or abs(float(z[k])) > 1e-6 * dz:
        return V  # origin isn't on the grid, nothing to patch

    # mean of 1/r over [-dx/2, dx/2] x [-dy/2, dy/2]

    V[i, j, k] = charge * mean_inv_r_3d(dx, dy, dz) * scale
    return V

class Coulomb:
    def __init__(self, charge=1.0):
        self.charge = float(charge)

    def __call__(self,X,Y,Z,time,size,xp):
        r = xp.sqrt(X*X + Y*Y + Z*Z)
        V = self.charge/r
        return patch_origin_cell(V, X, Y, Z, xp, self.charge, 1.14023)