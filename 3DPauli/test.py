import cupy as cp
from cupyx.scipy.sparse.linalg import lobpcg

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

cp.random.seed(0)
n, k = 200, 4
Q = cp.random.randn(n, n) + 1j * cp.random.randn(n, n)
Q = cp.linalg.qr(Q)[0]
A = (Q * cp.arange(1, n + 1)) @ Q.conj().T   # eigenvalues 1..n
A = (A + A.conj().T) / 2
X = cp.random.randn(n, k) + 1j * cp.random.randn(n, k)

E, _ = lobpcg(A, X, largest=False, tol=1e-8, maxiter=500)
print(E)  # expected: 1, 2, 3, 4