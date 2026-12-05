import cupy as cp
import cupyx.scipy.fft as sfft
from cupyx.scipy.sparse.linalg import LinearOperator

from .operators import laplacian_2d
from .findEigenLOBPCG import LOBPCGEigenSim2D  # adjust to wherever the parent lives


class RK4LOBPCGEigenSim2D(LOBPCGEigenSim2D):
    """LOBPCG eigensolver using the finite-difference Hamiltonian.

        H = -(1/2m) * Laplacian_FD + V

    This is the same discrete operator the RK4 integrator evolves, so the
    eigenstates are eigenstates of the RK4 time-stepper's Hamiltonian rather
    than of the spectral (FFT) one.
    """

    def __init__(self, *args, fd_boundary="periodic", **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self.integrator, "relativistic", False):
            raise NotImplementedError(
                "FD/RK4 LOBPCG is non-relativistic only"
            )
        if fd_boundary not in ("periodic", "dirichlet"):
            raise ValueError("fd_boundary must be 'periodic' or 'dirichlet'")
        self.fd_boundary = fd_boundary

    def _kinetic_fd_symbol(self):
        """Fourier symbol of the 5-point stencil (exact for periodic BCs).

        -d2/dx2 -> 2(1 - cos(kx dx)) / dx^2, used for the preconditioner.
        """
        Nx, Ny = self.res
        dx, dy = float(self.dX[0]), float(self.dX[1])

        kx = 2.0 * cp.pi * cp.fft.fftfreq(Nx, d=dx)
        ky = 2.0 * cp.pi * cp.fft.fftfreq(Ny, d=dy)
        KX, KY = cp.meshgrid(kx, ky, indexing="ij")

        lap = (2.0 * (1.0 - cp.cos(KX * dx)) / dx**2
               + 2.0 * (1.0 - cp.cos(KY * dy)) / dy**2)

        return (lap / (2.0 * float(self.mass))).astype(cp.float64)

    def _operators(self):
        Nx, Ny = self.res
        N = Nx * Ny
        dX = (float(self.dX[0]), float(self.dX[1]))
        mass = float(self.mass)
        boundary = self.fd_boundary

        T = self._kinetic_fd_symbol()
        V = cp.asarray(self.V).real.astype(cp.float64)
        V3 = V[:, :, None]

        c = cp.maximum(1.0, cp.median(V) - cp.min(V))
        P3 = (1.0 / (T + c))[:, :, None]

        # X is (N, k) with row index i*Ny + j, so reshape(Nx, Ny, k) is
        # consistent with the C-order flattening. The batch axis goes last,
        # so laplacian_2d's axes 0/1 are the spatial ones.
        def to_grid(X):
            return X.reshape(Nx, Ny, -1)

        def H_mat(X):
            B = to_grid(X)
            lap = laplacian_2d(B, dX, cp, boundary=boundary)
            out = -lap / (2.0 * mass) + V3 * B
            return out.reshape(N, -1)

        def M_mat(X):
            B = to_grid(X)
            out = sfft.ifft2(
                P3 * sfft.fft2(B, axes=(0, 1)),
                axes=(0, 1),
            ).real
            return out.reshape(N, -1)

        def lin(mat):
            return LinearOperator(
                (N, N),
                matvec=lambda v: mat(v.reshape(N, 1)).ravel(),
                matmat=mat,
                dtype=cp.float64,
            )

        return lin(H_mat), lin(M_mat)