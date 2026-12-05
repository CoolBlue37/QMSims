"""
Standalone tests for the FFT -> NUFFT (type 2) interpolation used in
stepVectorMomentumCharacteristic. No simulator class needed.

Grid convention: x_n = -size + n*dx, dx = 2*size/N, periodic on [-size, size).
Scaled coordinate s = (pi/size)*x lies in [-pi, pi). The FFT treats index 0 as
the grid origin, so evaluating needs s + pi (that is the "+pi shift").

Run:  python test_nufft_pipeline.py
"""
import cupy as cp
from importCuFINUFFT import cufinufft

# ---------------- settings ----------------
RES = (48, 40, 32)          # resX, resY, resZ (try odd sizes too, e.g. 49)
SIZE = (5.0, 4.0, 3.0)      # sizeX, sizeY, sizeZ (half-widths)
DTYPE_R = cp.float64        # cp.float32 for single precision
DTYPE_C = cp.complex128     # cp.complex64 for single precision
EPS = 1e-12 if DTYPE_R == cp.float64 else 1e-6
TOL = 1e-9 if DTYPE_R == cp.float64 else 5e-5
# ------------------------------------------

N = RES[0] * RES[1] * RES[2]


def make_grid():
    axes = []
    for n, L in zip(RES, SIZE):
        dx = 2 * L / n
        axes.append(cp.asarray(-L + dx * cp.arange(n), dtype=DTYPE_R))
    X, Y, Z = cp.meshgrid(*axes, indexing="ij")
    return X, Y, Z


def to_scaled(X, Y, Z, shift=cp.pi):
    """Physical coords -> NUFFT coords in [0, 2pi) (shift=pi) or raw."""
    f = lambda A, L: (cp.pi / L * A + shift).ravel().astype(DTYPE_R)
    return f(X, SIZE[0]), f(Y, SIZE[1]), f(Z, SIZE[2])


def interp(psi, pts, isign=+1):
    """Evaluate the Fourier interpolant of psi at pts (x, y, z)."""
    x, y, z = pts
    pk = cp.fft.fftshift(cp.fft.fftn(psi)) / N
    pk = cp.ascontiguousarray(pk.astype(DTYPE_C))
    out = cufinufft.nufft3d2(x, y, z, pk, isign=isign, eps=EPS)
    return out.reshape(psi.shape)


def plane_wave(X, Y, Z, k):
    kx, ky, kz = k
    return cp.exp(1j * (kx * cp.pi / SIZE[0] * X
                        + ky * cp.pi / SIZE[1] * Y
                        + kz * cp.pi / SIZE[2] * Z)).astype(DTYPE_C)


def report(name, err):
    err = float(err)
    status = "PASS" if err < TOL else "FAIL"
    print(f"  [{status}] {name}: max err = {err:.3e}")
    return err < TOL


def test_identity(X, Y, Z):
    print("Test 1: A = 0, identity map (odd mode-sum on purpose)")
    k = (3, -2, 4)
    psi = plane_wave(X, Y, Z, k)
    ok = True
    for isign in (+1, -1):
        for shift_name, shift in (("+pi", cp.pi), ("0", 0.0)):
            pts = to_scaled(X, Y, Z, shift)
            err = cp.max(cp.abs(interp(psi, pts, isign) - psi))
            tag = f"isign={isign:+d}, shift={shift_name}"
            if isign == +1 and shift_name == "+pi":
                ok &= report(tag + "  <- expected correct", err)
            else:
                print(f"         {tag}: max err = {float(err):.3e}  (should be large)")
    return ok


def test_random_field_identity(X, Y, Z):
    print("Test 2: A = 0, random band-limited spinor (catches axis permutation)")
    cp.random.seed(0)
    mx, my, mz = 4, 3, 5  # max |k| per axis, all < N/2
    psi = cp.zeros(RES + (2,), dtype=DTYPE_C)
    for s in range(2):
        for kx in range(-mx, mx + 1):
            for ky in range(-my, my + 1):
                for kz in range(-mz, mz + 1):
                    c = complex(float(cp.random.randn()), float(cp.random.randn()))
                    psi[..., s] += c * plane_wave(X, Y, Z, (kx, ky, kz))
    psi /= cp.abs(psi).max()
    pts = to_scaled(X, Y, Z)
    out = cp.stack([interp(psi[..., s], pts) for s in range(2)], axis=-1)
    return report("spinor identity", cp.max(cp.abs(out - psi))), psi


def test_integer_shift(X, Y, Z, psi):
    print("Test 3: constant shift by whole cells vs cp.roll (periodic, exact)")
    cells = (2, -3, 1)
    dxs = [2 * L / n for L, n in zip(SIZE, RES)]
    d = [c * h for c, h in zip(cells, dxs)]
    pts = to_scaled(X + d[0], Y + d[1], Z + d[2])
    out = cp.stack([interp(psi[..., s], pts) for s in range(2)], axis=-1)
    ref = cp.roll(psi, shift=(-cells[0], -cells[1], -cells[2]), axis=(0, 1, 2))
    return report("psi(x + d) == roll(psi, -cells)", cp.max(cp.abs(out - ref)))


def test_fractional_shift(X, Y, Z):
    print("Test 4: constant shift by non-integer amount vs analytic plane wave")
    k = (3, -2, 4)
    psi = plane_wave(X, Y, Z, k)
    d = (0.123, -0.456, 0.789)
    pts = to_scaled(X + d[0], Y + d[1], Z + d[2])
    ref = plane_wave(X + d[0], Y + d[1], Z + d[2], k)
    return report("psi(x + d) analytic", cp.max(cp.abs(interp(psi, pts) - ref)))


def test_norm_roundtrip(X, Y, Z, psi):
    print("Test 5: norm after 50 identity steps (should not drift)")
    pts = to_scaled(X, Y, Z)
    p = psi.copy()
    n0 = float(cp.sum(cp.abs(p) ** 2))
    for _ in range(50):
        p = cp.stack([interp(p[..., s], pts) for s in range(2)], axis=-1)
    n1 = float(cp.sum(cp.abs(p) ** 2))
    return report("relative norm drift", abs(n1 / n0 - 1))


if __name__ == "__main__":
    print(f"cufinufft: {getattr(cufinufft, '__version__', '?')}, "
          f"dtype={DTYPE_R.__name__}, grid={RES}\n")
    X, Y, Z = make_grid()
    results = [test_identity(X, Y, Z)]
    ok2, psi = test_random_field_identity(X, Y, Z)
    results.append(ok2)
    results.append(test_integer_shift(X, Y, Z, psi))
    results.append(test_fractional_shift(X, Y, Z))
    results.append(test_norm_roundtrip(X, Y, Z, psi))
    print("\nALL PASSED" if all(results) else "\nSOME TESTS FAILED")