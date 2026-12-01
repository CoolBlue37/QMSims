"""Finite-difference operators used by the RK4 integrator."""
def laplacian_2d(psi, dx, xp, boundary="periodic"):
    """Five-point 2D Laplacian.

    boundary='periodic' matches the periodic domain used by the FFT solver.
    boundary='dirichlet' sets the wavefunction to zero outside the grid.
    """
    if boundary == "periodic":
        return (
            xp.roll(psi, 1, axis=0) + xp.roll(psi, -1, axis=0)
            + xp.roll(psi, 1, axis=1) + xp.roll(psi, -1, axis=1)
            - 4.0 * psi
        ) / (dx * dx)
    if boundary == "dirichlet":
        out = xp.zeros_like(psi)
        out[1:-1, 1:-1] = (
            psi[2:, 1:-1] + psi[:-2, 1:-1]
            + psi[1:-1, 2:] + psi[1:-1, :-2]
            - 4.0 * psi[1:-1, 1:-1]
        ) / (dx * dx)
        return out
    raise ValueError("boundary must be 'periodic' or 'dirichlet'")
