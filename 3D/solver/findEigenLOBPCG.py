
import cupy as cp
import cupyx.scipy.fft as sfft
from cupyx.scipy.sparse.linalg import LinearOperator, lobpcg
from .operators import laplacian_2d

from .findEigenITE import EigenSim3DITE


class EigenSim3DLOBPCG(EigenSim3DITE):
    """GPU-based LOBPCG eigensolver.

    Directly diagonalizes the discrete Hamiltonian:
        H = T + V

    Uses CuPy float64 internally and returns eigenstates
    in the simulator's configured dtype.
    """

    def __init__(
        self,
        *args,
        lobpcg_tol=1e-9,
        lobpcg_maxiter=300,
        extra_vectors=4,
        seed=0,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.lobpcg_tol = lobpcg_tol
        self.lobpcg_maxiter = lobpcg_maxiter
        self.extra_vectors = extra_vectors
        self.residuals = []
        self.seed=seed

    # ---- GPU kinetic energy ----
    def _kinetic_gpu(self):
        relativistic = getattr(self.integrator, "relativistic", False)

        if not relativistic:
            kx = 2.0 * cp.pi * cp.fft.fftfreq(
                self.res[0], d=float(self.dx)
            )
            ky = 2.0 * cp.pi * cp.fft.fftfreq(
                self.res[1], d=float(self.dy)
            )
            kz = 2.0 * cp.pi * cp.fft.fftfreq(
                    self.res[2], d=float(self.dz)
                )

            KX, KY, KZ = cp.meshgrid(kx, ky, kz, indexing="ij")

            T = (KX**2 + KY**2 + KZ**2) / (2.0 * self.mass)

        else:
            T = self.integrator.kinetic(
                self.res,
                self.dX,
                self.mass,
                self.xp
            )

        return cp.asarray(T, dtype=cp.float64)

    # ---- GPU operators ----
    def _operators(self):
        Nx, Ny = self.res
        N = Nx * Ny

        T = self._kinetic_gpu()

        V = cp.asarray(self.V).real.astype(cp.float64)

        c = cp.maximum(
            1.0,
            cp.median(V) - cp.min(V)
        )

        P = 1.0 / (T + c)

        def to_grid(X):
            return X.T.reshape(X.shape[1], Nx, Ny)

        def H_mat(X):
            B = to_grid(X)

            TB = sfft.ifft2(
                T * sfft.fft2(B, axes=(1, 2)),
                axes=(1, 2)
            ).real

            return (TB + V * B).reshape(B.shape[0], N).T

        def H_matRK4(X):
            B = to_grid(X)

            TB = laplacian_2d(B, self.dX)

        def M_mat(X):
            B = to_grid(X)

            out = sfft.ifft2(
                P * sfft.fft2(B, axes=(1, 2)),
                axes=(1, 2)
            ).real

            return out.reshape(B.shape[0], N).T

        def lin(mat):
            return LinearOperator(
                (N, N),
                matvec=lambda v: mat(v.reshape(N, 1)).ravel(),
                matmat=mat,
                dtype=cp.float64
            )

        return lin(H_mat), lin(M_mat)

    # ---- GPU eigensolve ----
    def find_states(self, n_states, **_ignored):
        xp = self.xp

        Nx, Ny = self.res
        N = Nx * Ny

        A, M = self._operators()

        k = n_states + self.extra_vectors

        X0 = cp.random.default_rng(self.seed).standard_normal(
            (N, k),
            dtype=cp.float64
        )

        E, X, hist = lobpcg(
            A,
            X0,
            M=M,
            largest=False,
            tol=self.lobpcg_tol,
            maxiter=self.lobpcg_maxiter,
            retResidualNormsHistory=True
        )

        # for i, r in enumerate(hist):
        #     print(
        #         f"Iteration {i}: "
        #         f"max residual = {float(cp.max(r).item()):.6e}"
        #     )

        order = cp.argsort(E)[:n_states]

        E = E[order]
        X = X[:, order]

        self.residuals = (
            cp.asnumpy(hist[-1][order]).tolist()
            if len(hist) else []
        )

        scale = 1.0 / cp.sqrt(float(self.dA))

        self.lower = []
        self.energies = []

        for i in range(n_states):
            psi = (X[:, i] * scale).reshape(Nx, Ny)

            self.lower.append(
                xp.asarray(psi, dtype=self.psi.dtype)
            )

            energy = float(E[i].item())
            self.energies.append(energy)

            r = (
                f"  (residual {self.residuals[i]:.1e})"
                if self.residuals else ""
            )

            print("State", i + 1, "found")
            print("E:", energy, "Ha" + r)

        self.searching = False

        if cp.any(~cp.isfinite(E)):
            raise RuntimeError("LOBPCG produced non-finite eigenvalues")

        if cp.any(cp.asarray(self.residuals) > self.lobpcg_tol * 100):
            raise RuntimeError("LOBPCG failed to converge")

        return xp.array(self.energies), xp.array(self.lower)
