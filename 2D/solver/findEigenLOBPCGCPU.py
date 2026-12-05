import numpy as np
import scipy.fft as sfft
from scipy.sparse.linalg import LinearOperator, lobpcg
from core.backend import to_cpu

from .findEigenImaginary import EigenSim2D


class LOBPCGEigenSim2D(EigenSim2D):
    """EigenSim2D whose find_states diagonalizes the discrete H = k^2/(2m) + V directly.

    No imaginary-time step, so there is no split-step bias; the residual is the true one.
    The solve runs on CPU in float64 (V must be real); results are cast to the sim's dtype.
    """

    def __init__(self, *args, lobpcg_tol=1e-9, lobpcg_maxiter=300, extra_vectors=4, seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lobpcg_tol = lobpcg_tol
        self.lobpcg_maxiter = lobpcg_maxiter
        self.extra_vectors = extra_vectors
        self.residuals = []
        self.seed=seed

    # ---- helpers (CPU, float64) ----
    def _kinetic_cpu(self):
        relativistic=False
        try:
            relativistic = self.integrator.relativistic
        except:
            pass
        if not relativistic:
            kx = 2.0 * np.pi * np.fft.fftfreq(self.res[0], d=float(self.dx))
            ky = 2.0 * np.pi * np.fft.fftfreq(self.res[1], d=float(self.dy))
            KX, KY = np.meshgrid(kx, ky, indexing="ij")          # same (Nx, Ny) layout as the integrator
            out = (KX * KX + KY * KY) / (2.0 * self.mass)
        else:
            out=to_cpu(self.integrator.kinetic(self.res, self.dX, self.mass, self.xp))
        return out

    def _operators(self):
        Nx, Ny = self.res
        N = Nx * Ny
        T = self._kinetic_cpu()
        V = np.asarray(to_cpu(self.V)).real.astype(np.float64)
        c = max(1.0, float(np.median(V) - V.min()))           # shift keeps the preconditioner positive
        P = 1.0 / (T + c)

        def to_grid(X):
            return np.ascontiguousarray(X.T).reshape(X.shape[1], Nx, Ny)

        def H_mat(X):
            B = to_grid(X)
            TB = sfft.ifft2(T * sfft.fft2(B, axes=(1, 2), workers=-1),
                            axes=(1, 2), workers=-1).real
            return (TB + V * B).reshape(B.shape[0], N).T

        def M_mat(X):
            B = to_grid(X)
            out = sfft.ifft2(P * sfft.fft2(B, axes=(1, 2), workers=-1),
                             axes=(1, 2), workers=-1).real
            return out.reshape(B.shape[0], N).T

        def lin(mat):
            return LinearOperator((N, N), matvec=lambda v: mat(v.reshape(N, 1)).ravel(),
                                  matmat=mat, dtype=np.float64)
        return lin(H_mat), lin(M_mat)

    # ---- replaces the imaginary-time search ----
    def find_states(self, n_states, **_ignored):
        xp = self.xp
        Nx, Ny = self.res
        N = Nx * Ny
        A, M = self._operators()

        k = n_states + self.extra_vectors     # a larger block converges the last states faster
        X0 = np.random.default_rng(self.seed).standard_normal((N, k))
        E, X, hist = lobpcg(A, X0, M=M, largest=False,
                            tol=self.lobpcg_tol, maxiter=self.lobpcg_maxiter,
                            retResidualNormsHistory=True)
        order = np.argsort(E)[:n_states]
        E, X = E[order], X[:, order]
        self.residuals = list(np.asarray(hist[-1])[order]) if len(hist) else []

        scale = 1.0 / np.sqrt(float(self.dA))  # unit Euclidean norm -> sum|psi|^2 dA = 1
        self.lower, self.energies = [], []
        for i in range(n_states):
            psi = (X[:, i] * scale).reshape(Nx, Ny)
            self.lower.append(xp.asarray(psi, dtype=self.psi.dtype))
            self.energies.append(float(E[i]))
            r = f"  (residual {self.residuals[i]:.1e})" if self.residuals else ""
            print("State", i + 1, "found")
            print("E:", self.energies[-1], "Ha" + r)

        self.searching = False
        return xp.array(self.energies), xp.array(self.lower)