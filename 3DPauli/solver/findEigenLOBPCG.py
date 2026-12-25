import numpy as np
import cupy as cp
import cupyx.scipy.fft as sfft
from cupyx.scipy.sparse.linalg import LinearOperator, lobpcg
import time

from .findEigenITE import EigenSim3DITE

'''
Remove once Cupy fixed complex number LOBPCG
'''

from cupyx.scipy.sparse.linalg import _lobpcg as _lob

def _b_orthonormalize(B, V, BV=None, retInvR=False):
    norm = V.max(axis=0) + cp.finfo(V.dtype).eps
    V = V / norm
    if BV is None:
        BV = B(V) if B is not None else V
    else:
        BV = BV / norm
    try:
        L = _lob._cholesky(V.conj().T @ BV)
        invR = cp.linalg.inv(L.conj().T)   # was inv(L.T)
        V = V @ invR
        BV = BV @ invR if B is not None else None
    except np.linalg.LinAlgError:
        V = BV = invR = None
    return (V, BV, invR, norm) if retInvR else (V, BV)

def _eigh(A, B=None):
    if B is None:
        return cp.linalg.eigh(A)
    L = _lob._cholesky(B)
    Li = cp.linalg.inv(L)
    LiH = Li.conj().T                      # was inv(L.T)
    vals, vecs = cp.linalg.eigh(Li @ A @ LiH)
    return vals, LiH @ vecs

_lob._b_orthonormalize = _b_orthonormalize
_lob._eigh = _eigh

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

        return cp.asarray(T, dtype=cp.complex128)

    # ---- GPU operators ----
    def _operators(self):
        Nx, Ny, Nz = self.res
        N = 2 * Nx * Ny * Nz

        T = self._kinetic_gpu()

        Vscalar = self.q * cp.asarray(self.V).real.astype(cp.float64)

        V = Vscalar.astype(cp.complex128) + self.q**2 * cp.sum(self.A**2, axis=0) / (2.0 * self.mass)

        Bx, By, Bz = self.B
        transform = cp.stack([Bz, Bx-1j*By, Bx+1j*By, -Bz], axis=-1).reshape(*V.shape, 2, 2)
        transform *= -self.q * self.g / (4.0 * self.mass)

        V = V[..., None, None] * cp.eye(2) + transform

        ks=[2*cp.pi*sfft.fftfreq(n,d=d) for n,d in zip(self.res,self.dX)]
        kx,ky,kz=cp.meshgrid(*ks,indexing='ij')

        # c = cp.maximum(
        #     1.0,
        #     cp.median(Vscalar) - cp.min(Vscalar)
        # )
        c = 0.5

        P = 1.0 / (T + c)

        Ax, Ay, Az = self.A[0, None, ..., None], self.A[1, None, ..., None], self.A[2, None, ..., None]

        def to_grid(X):
            return X.T.reshape(X.shape[1], Nx, Ny, Nz, 2)

        def H_mat(X):
            psi = to_grid(X)  # (k, Nx, Ny, Nz, 2)
            pk = sfft.fftn(psi, axes=(1, 2, 3))

            # Kinetic + A.p in fewer temporaries
            TPsi = sfft.ifftn(T[..., None] * pk, axes=(1, 2, 3))
            px_psi = sfft.ifftn(kx[..., None] * pk, axes=(1, 2, 3))
            py_psi = sfft.ifftn(ky[..., None] * pk, axes=(1, 2, 3))
            pz_psi = sfft.ifftn(kz[..., None] * pk, axes=(1, 2, 3))

            AdotpPsi = (-self.q / self.mass) * (Ax * px_psi + Ay * py_psi + Az * pz_psi)

            # Fast 2x2 spinor multiply without @ broadcasting overhead
            v00, v01 = V[..., 0, 0], V[..., 0, 1]
            v10, v11 = V[..., 1, 0], V[..., 1, 1]
            u, d = psi[..., 0], psi[..., 1]
            VPsi = cp.stack([v00 * u + v01 * d, v10 * u + v11 * d], axis=-1)

            return (TPsi + AdotpPsi + VPsi).reshape(psi.shape[0], N).T
        
        def M_mat(X):
            B = to_grid(X)

            out = sfft.ifftn(
                P[..., None] * sfft.fftn(B, axes=(1, 2, 3)),
                axes=(1, 2, 3)
            )

            return out.reshape(B.shape[0], N).T

        def lin(mat):
            return LinearOperator(
                (N, N),
                matvec=lambda v: mat(v.reshape(N, 1)).ravel(),
                matmat=mat,
                dtype=cp.complex128
            )

        return lin(H_mat), lin(M_mat)

    # ---- GPU eigensolve ----
    def find_states(self, n_states, **_ignored):
        xp = self.xp

        Nx, Ny, Nz = self.res
        N = 2 * Nx * Ny * Nz

        A, M = self._operators()

        k = n_states + self.extra_vectors

        rng = cp.random.default_rng(self.seed)

        noise = rng.standard_normal((N, k, 2), dtype=cp.float64).view(cp.complex128).squeeze(-1)
        X_prev = getattr(self, "_X_prev", None)
        if X_prev is None or X_prev.shape != (N, k):
            X0 = noise
        else:
            X0 = X_prev + 1e-3 * noise

        t0 = time.perf_counter()

        E, X, hist = lobpcg(
            A,
            X0,
            M=M,
            largest=False,
            tol=self.lobpcg_tol,
            maxiter=self.lobpcg_maxiter,
            retResidualNormsHistory=True
        )

        print(len(hist), "iterations,", time.perf_counter() - t0, "s")

        self._X_prev = X.copy()

        order = cp.argsort(E)[:n_states]

        E = E[order]
        X = X[:, order]

        self.residuals = (
            cp.asnumpy(hist[-1][order]).tolist()
            if len(hist) else []
        )

        scale = 1.0 / cp.sqrt(float(self.dV))

        self.lower = []
        self.energies = []

        for i in range(n_states):
            psi = (X[:, i] * scale).reshape(Nx, Ny, Nz, 2)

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
