import cupy as cp
import numpy as np
from cupyx.scipy.fft import get_fft_plan
import math
from HAtom import (
    func1S, func2S, func2Py, func3S, func3Py, func3Dy2 
)

from importCuFINUFFT import cufinufft

F32 = cp.float64
C64 = cp.complex128

# --- CUDA Elementwise Kernels ---
fused_vp_math = cp.ElementwiseKernel(
    'T dP_dx, T dP_dy, T dP_dz, U Ax, U Ay, U Az, float64 factor',
    'T out',
    'out = factor * (Ax * dP_dx + Ay * dP_dy + Az * dP_dz);',
    'fused_vp_math'
)

fused_finite_diff_vp = cp.ElementwiseKernel(
    'raw C psi, raw float64 Ax, raw float64 Ay, raw float64 Az, '
    'float64 dx, float64 dy, float64 dz, float64 factor, int32 resX, int32 resY, int32 resZ',
    'C out',
    '''
    int idx = i / 2;
    int spin = i % 2;
    
    int z = idx % resZ;
    int y = (idx / resZ) % resY;
    int x = idx / (resZ * resY);
    
    #define PSI_AT(X, Y, Z) psi[(((X + resX) % resX) * resY * resZ + ((Y + resY) % resY) * resZ + ((Z + resZ) % resZ)) * 2 + spin]
    
    C dP_dx = (-PSI_AT(x+2, y, z) + 8.0*PSI_AT(x+1, y, z) - 8.0*PSI_AT(x-1, y, z) + PSI_AT(x-2, y, z)) / (12.0 * dx);
    C dP_dy = (-PSI_AT(x, y+2, z) + 8.0*PSI_AT(x, y+1, z) - 8.0*PSI_AT(x, y-1, z) + PSI_AT(x, y-2, z)) / (12.0 * dy);
    C dP_dz = (-PSI_AT(x, y, z+2) + 8.0*PSI_AT(x, y, z+1) - 8.0*PSI_AT(x, y, z-1) + PSI_AT(x, y, z-2)) / (12.0 * dz);
    
    int field_idx = x * resY * resZ + y * resZ + z;
    out = factor * (Ax[field_idx] * dP_dx + Ay[field_idx] * dP_dy + Az[field_idx] * dP_dz);
    ''',
    'fused_finite_diff_vp'
)

# --- Field Definitions & Tapering ---
def taper_field_fn(field_fn, sizeX, sizeY, sizeZ, width_frac=0.15):
    def wrapped(X, Y, Z, t):
        edgeX, edgeY, edgeZ = sizeX*(1-width_frac), sizeY*(1-width_frac), sizeZ*(1-width_frac)
        def axis_ramp(coord, edge, size):
            L = size - edge
            s = cp.clip((cp.abs(coord) - edge) / L, 0.0, 1.0)
            return 1.0 - s*s*(3.0 - 2.0*s)
        window = axis_ramp(X, edgeX, sizeX) * axis_ramp(Y, edgeY, sizeY) * axis_ramp(Z, edgeZ, sizeZ)
        fx, fy, fz = field_fn(X, Y, Z, t)
        return fx*window, fy*window, fz*window
    return wrapped

def uniform_field(B0=(0.0, 0.0, 10.0)):
    def fn(X, Y, Z, t):
        bx = cp.full(cp.broadcast_shapes(X.shape, Y.shape, Z.shape), F32(B0[0]), dtype=F32)
        by = cp.full_like(bx, F32(B0[1]))
        bz = cp.full_like(bx, F32(B0[2]))
        return bx, by, bz
    return fn

# Gauge Options for Uniform Field
def uniform_a_symmetric(B0=(0.0, 0.0, 10.0)):
    def fn(X, Y, Z, t):
        Ax = (Z * F32(B0[1]) - Y * F32(B0[2])) / 2.0
        Ay = (X * F32(B0[2]) - Z * F32(B0[0])) / 2.0
        Az = (Y * F32(B0[0]) - X * F32(B0[1])) / 2.0
        return Ax, Ay, Az
    return fn

def uniform_a_landau_x(B0=(0.0, 0.0, 10.0)):
    def fn(X, Y, Z, t):
        Ax = - F32(B0[2]) * Y
        Ay = cp.zeros_like(Ax)
        Az = cp.zeros_like(Ax)
        return Ax, Ay, Az
    return fn

def uniform_a_landau_y(B0=(0.0, 0.0, 10.0)):
    def fn(X, Y, Z, t):
        Ax = cp.zeros_like(X, dtype=F32)
        Ay = F32(B0[2]) * X
        Az = cp.zeros_like(X, dtype=F32)
        return Ax, Ay, Az
    return fn

def LightWaveA(Amp=0.02, omega=0.344):
    def fn(X, Y, Z, t):
        Ay =  F32(Amp/omega) * cp.cos(omega*(X/137-t))
        #Ay = cp.zeros_like(X)
        Ax = cp.zeros_like(Ay)
        Az = cp.zeros_like(Ax)

        # Ax = - F32(Amp) * Y * cp.sin(omega*(X-t))
        # Ay = cp.zeros_like(Ax)
        # Az = cp.zeros_like(Ax)

        return Ax, Ay, Az
    return fn

def LightWaveB(Amp=0.02, omega=0.05965):
    def fn(X, Y, Z, t):
        Bz = F32(Amp/137)*cp.sin(omega*(X/137-t))
        Bx = cp.zeros_like(Bz)
        By = cp.zeros_like(Bz)
        return Bx, By, Bz
    return fn

def HAtomE(e=1.0, Amp=0.005, omega=0.1):
    def fn(X, Y, Z, t):
        # normal = 0
        # spacing = 5
        # dim = 9
        # for i in range(dim):
        #     for j in range(dim):
        #         for k in range(dim):
        #             normal += F32(e)/cp.sqrt((X-spacing*(dim-1)/2+spacing*i)**2 + (Y-spacing*(dim-1)/2+spacing*j)**2 + (Z-spacing*(dim-1)/2+spacing*k)**2 + 1e-6)

        normal = F32(e)/cp.sqrt(X**2 + Y**2 + Z**2 + 1e-2)
        phi = normal# - F32(Amp) * Y * math.sin(omega*t)
        return phi
    return fn

def emptyE():
    def fn(X, Y, Z, t):
        return cp.zeros_like(X)
    return fn

# Stern-Gerlach Configurations
def stern_gerlach_field(B0=0.0, gradient=10.0, theta=0.0):
    def fn(x, y, z, t):
        s, c = cp.sin(theta), cp.cos(theta)
        X, Y, Z = c * x + s * y, -s * x + c * y, z
        BY = - F32(gradient) * Y
        BZ = F32(B0) + F32(gradient) * Z
        BX = cp.zeros_like(BY)
        return c * BX - s * BY, s * BX + c * BY, BZ
    return fn

def stern_gerlach_a_field(B0=0.0, gradient=10.0, theta=0.0):
    def fn(x, y, z, t):
        s, c = cp.sin(theta), cp.cos(theta)
        X, Y, Z = c * x + s * y, -s * x + c * y, z
        AX = - F32(B0) * Y - F32(gradient) * Y * Z
        AY, AZ = cp.zeros_like(AX), cp.zeros_like(AX)
        return c * AX - s * AY, s * AX + c * AY, AZ
    return fn

def stern_gerlach_a_field_2(B0=0.0, gradient=10.0, theta=0.0):
    def fn(x, y, z, t):
        s, c = cp.sin(theta), cp.cos(theta)
        X, Y, Z = c * x + s * y, -s * x + c * y, z
        AZ = F32(gradient) * X * Y
        AY = F32(gradient) * X * Z
        AX = cp.zeros_like(AZ)
        return c * AX - s * AY, s * AX + c * AY, AZ
    return fn


# --- Simulation Class ---
class QM_Sim_3D:
    def __init__(self, size=(5.0, 5.0, 5.0), res=(32, 96, 128), potential=0, initialPos=(0.0, 0.0, 0.0),
                 initialP=(0.0, 0.0, 0.0), initialSpread=(0.3, 0.3, 0.3), mass=0.1, absorber_strength=1.0,
                 absorber_width_frac=0.1, dt=0.00005, vp_subcycles=4, b_field_fn=None, a_field_fn=None, phi_fn=None,
                 initSpin=None, e=1.0, mu=10.0, time_dependent=False, normalize=False):
        self.sizeX, self.sizeY, self.sizeZ = size
        self.resX, self.resY, self.resZ = res
        self.potential = potential
        self.x_0, self.y_0, self.z_0 = initialPos
        self.px, self.py, self.pz = initialP
        self.kx, self.ky, self.kz = initialSpread
        self.mass = F32(mass)
        self.time = 0.0
        self.e = F32(e)
        self.mu = F32(mu)
        self.dt = dt
        self.vp_subcycles = vp_subcycles
        self.time_dependent = time_dependent

        self.initSpin = initSpin if initSpin is not None else cp.array([1/math.sqrt(2), (1+1j)/2], dtype=C64)

        axisX = cp.linspace(-self.sizeX, self.sizeX, self.resX, dtype=F32, endpoint=False)
        axisY = cp.linspace(-self.sizeY, self.sizeY, self.resY, dtype=F32, endpoint=False)
        axisZ = cp.linspace(-self.sizeZ, self.sizeZ, self.resZ, dtype=F32, endpoint=False)
        self.dx = 2 * self.sizeX / (self.resX - 1)
        self.dy = 2 * self.sizeY / (self.resY - 1)
        self.dz = 2 * self.sizeZ / (self.resZ - 1)
        x1 = axisX.reshape(self.resX, 1, 1)
        y1 = axisY.reshape(1, self.resY, 1)
        z1 = axisZ.reshape(1, 1, self.resZ)

        self.x1, self.y1, self.z1 = x1, y1, z1

        if b_field_fn is None: b_field_fn = uniform_field()
        if a_field_fn is None: a_field_fn = uniform_a_symmetric()
        if phi_fn is None: phi_fn = emptyE()

        Bx, By, Bz = b_field_fn(x1, y1, z1, self.time)
        self.B = cp.stack(cp.broadcast_arrays(Bx, By, Bz), axis=-1).astype(F32)
        self.B2 = cp.sum(self.B**2, axis=-1)
        self.b_field_fn = b_field_fn

        Ax, Ay, Az = a_field_fn(x1, y1, z1, self.time)
        self.A = cp.stack(cp.broadcast_arrays(Ax, Ay, Az), axis=-1).astype(F32)
        self.A2 = cp.sum(self.A**2, axis=-1)
        self.a_field_fn = a_field_fn

        self.phi = phi_fn(x1, y1, z1, self.time)
        self.phi_fn = phi_fn

        self.ampMask = self._build_amplitude_mask(x1, y1, z1, 0.05, 1)
        self.absorber = (-1j * self.absorberMask(x1, y1, z1, absorber_strength, absorber_width_frac)).astype(C64)
        self.psi = self.initPsi(x1, y1, z1).astype(C64)
        self.renorm()

        freqX = (2 * cp.pi * cp.fft.fftfreq(self.resX, d=self.dx)).astype(F32)
        freqY = (2 * cp.pi * cp.fft.fftfreq(self.resY, d=self.dy)).astype(F32)
        freqZ = (2 * cp.pi * cp.fft.fftfreq(self.resZ, d=self.dz)).astype(F32)
        kx1, ky1, kz1 = freqX.reshape(self.resX, 1, 1), freqY.reshape(1, self.resY, 1), freqZ.reshape(1, 1, self.resZ)
        self.K2 = kx1**2 + ky1**2 + kz1**2

        self.KX_g = kx1[..., cp.newaxis]
        self.KY_g = ky1[..., cp.newaxis]
        self.KZ_g = kz1[..., cp.newaxis]

        self.dealias_filter = self._build_dealias_filter(cutoff=0.9)

        self.momentum_phase = cp.exp(-1j * self.K2.astype(C64) * C64(dt) / (2 * self.mass))[..., cp.newaxis]
        
        # Absorbed A^2 term directly into scalar potential phase step
        if not self.time_dependent:
            effective_phi = -self.e*self.phi + (self.e**2 / (2 * self.mass)) * self.A2 + self.absorber
            self.phi_phase = cp.exp(-1j * effective_phi * F32(dt/2))[..., cp.newaxis]
            self.mag_transform, self.mag_theta = self._precompute_magnetic_transform(dt)

        self.plan_forward = get_fft_plan(
            self.psi,
            axes=(0, 1, 2),
            value_type="C2C"
        )

        self.plan_characteristic = get_fft_plan(
            self.psi,
            axes=(0, 1, 2),
            value_type="C2C"
        )

        self.normalize = normalize

    def _build_amplitude_mask(self, X, Y, Z, width_frac=0.15, power=8.0):
        edgeX, edgeY, edgeZ = self.sizeX * (1 - width_frac), self.sizeY * (1 - width_frac), self.sizeZ * (1 - width_frac)
        def axis_mask(coord, edge, size):
            s = cp.clip((cp.abs(coord) - edge) / (size - edge), 0.0, 1.0)
            return cp.where(s > 0, cp.cos(0.5 * cp.pi * s) ** power, 1.0)
        return axis_mask(X, edgeX, self.sizeX) * axis_mask(Y, edgeY, self.sizeY) * axis_mask(Z, edgeZ, self.sizeZ)

    def absorberMask(self, X, Y, Z, strength=100, width_frac=0.15):
        edgeX, edgeY, edgeZ = self.sizeX * (1 - width_frac), self.sizeY * (1 - width_frac), self.sizeZ * (1 - width_frac)
        def axis_ramp(coord, edge, size):
            s = cp.clip((cp.abs(coord) - edge) / (size - edge), 0.0, 1.0)
            return s * s * (3.0 - 2.0 * s)
        combined = axis_ramp(X, edgeX, self.sizeX)**2 + axis_ramp(Y, edgeY, self.sizeY)**2 + axis_ramp(Z, edgeZ, self.sizeZ)**2
        return F32(strength) * combined / self.dt

    def _build_dealias_filter(self, p=8, cutoff=0.9):
        kx_n, ky_n, kz_n = self.KX_g / cp.max(cp.abs(self.KX_g)), self.KY_g / cp.max(cp.abs(self.KY_g)), self.KZ_g / cp.max(cp.abs(self.KZ_g))
        k_n = cp.sqrt(kx_n**2 + ky_n**2 + kz_n**2)
        return cp.exp(-36.0 * cp.clip((k_n - cutoff)/(1-cutoff), 0, 1)**p).astype(F32)

    def _peierls_phase(self, X, Y, Z, n_quad=8):
        x0, y0, z0 = self.x_0, self.y_0, self.z_0
        dx, dy, dz = X - x0, Y - y0, Z - z0
        nodes, weights = np.polynomial.legendre.leggauss(n_quad)
        s_vals, w_vals = 0.5 * (nodes + 1.0), 0.5 * weights
        phase = cp.zeros(cp.broadcast_shapes(dx.shape, dy.shape, dz.shape), dtype=F32)
        for s, w in zip(s_vals, w_vals):
            Ax, Ay, Az = self.a_field_fn(x0 + s*dx, y0 + s*dy, z0 + s*dz, self.time)
            phase += F32(w) * (Ax * dx + Ay * dy + Az * dz)
        return self.e * phase

    def initPsi(self, X, Y, Z):
        x, y, z = X - self.x_0, Y - self.y_0, Z - self.z_0
        momentum_phase = cp.exp(1j * ((self.px * x + self.py * y + self.pz * z) - self._peierls_phase(X, Y, Z)))
        norm = (1 / ((2 * cp.pi)**1.5 * self.kx * self.ky * self.kz)) ** 0.5
        envelope = cp.exp(-(x**2 / (4*self.kx**2) + y**2 / (4*self.ky**2) + z**2 / (4*self.kz**2)))
        return (norm * envelope * momentum_phase)[..., cp.newaxis] * self.initSpin

        # return func1S(self.mass, 1, self.x1, self.y1, self.z1)[..., cp.newaxis] * self.initSpin

    def _precompute_magnetic_transform(self, dt):
        Bmag = cp.sqrt(self.B2)
        safe_Bmag = cp.where(Bmag > 0, Bmag, F32(1.0))
        n = cp.where(Bmag[..., cp.newaxis] > 0, self.B / safe_Bmag[..., cp.newaxis], F32(0.0))
        theta = (-self.mu * Bmag / (2 * self.mass)) * C64(dt/2)
        cos, sin = cp.cos(theta), cp.sin(theta)
        nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
        t00, t01 = cos - 1j * nz * sin, (-1j * nx - ny) * sin
        t10, t11 = (-1j * nx + ny) * sin, cos + 1j * nz * sin
        return cp.stack([cp.stack([t00, t01], axis=-1), cp.stack([t10, t11], axis=-1)], axis=-2).astype(C64), theta

    def stepPhi(self, dt):
        self.psi *= self.phi_phase

    def stepMagnetic(self, dt):
        if self.mu == 0: return
        if self.time_dependent:
            self.mag_transform, self.mag_theta = self._precompute_magnetic_transform(dt)
        T = self.mag_transform
        p0, p1 = self.psi[..., 0], self.psi[..., 1]
        out0 = T[..., 0, 0] * p0 + T[..., 0, 1] * p1
        out1 = T[..., 1, 0] * p0 + T[..., 1, 1] * p1
        self.psi = cp.stack([out0, out1], axis=-1)

    def _vp_deriv(self, psi_state, factor):
        out = cp.empty_like(psi_state)
        fused_finite_diff_vp(psi_state, self.A[..., 0], self.A[..., 1], self.A[..., 2],
                             self.dx, self.dy, self.dz, factor, self.resX, self.resY, self.resZ, out)
        return out

    def stepVectorMomentum(self):
        factor = (-self.e / self.mass)
        sub_dt = (self.dt/2) / self.vp_subcycles
        for _ in range(self.vp_subcycles):
            k1 = self._vp_deriv(self.psi, factor)
            k2 = self._vp_deriv(self.psi + 0.5 * sub_dt * k1, factor)
            self.psi += sub_dt * k2

    def stepMomentum(self, dt):
        psiK = cp.fft.fftn(self.psi, axes=(0, 1, 2))
        psiK *= self.momentum_phase #* self.dealias_filter
        self.psi = cp.fft.ifftn(psiK, axes=(0, 1, 2))

    def stepVectorMomentumCharacteristic(self):
        # base grid, built once and cached
        if getattr(self, "_Z0", None) is None:
            self._Z0 = cp.stack(
                cp.meshgrid(self.x1[:, 0, 0], self.y1[0, :, 0], self.z1[0, 0, :], indexing="ij"),
                axis=0
            )

        # match precision to psi
        if self.psi.dtype == cp.complex64:
            rdt, cdt, eps = cp.float32, cp.complex64, 1e-6
        else:
            rdt, cdt, eps = cp.float64, cp.complex128, 1e-12

        # trace each grid point back along the flow
        # Z = self.characteristicEvolve(self._Z0.copy(), self.dt/2)
        Z = self._Z0.copy()

        grid_shape = Z.shape[1:]
        N = self.resX * self.resY * self.resZ

        # +pi: FFT treats index 0 as the origin, but the grid starts at -size
        x = (cp.pi/self.sizeX * Z[0] + cp.pi).ravel().astype(rdt)
        y = (cp.pi/self.sizeY * Z[1] + cp.pi).ravel().astype(rdt)
        z = (cp.pi/self.sizeZ * Z[2] + cp.pi).ravel().astype(rdt)

        # centered, normalized Fourier coefficients
        pk = cp.fft.fftshift(cp.fft.fftn(self.psi, axes=(0, 1, 2)), axes=(0, 1, 2)) / N
        pk = pk.astype(cdt)

        self.psi = cp.stack(
            [cufinufft.nufft3d2(x, y, z, cp.ascontiguousarray(pk[..., s]), isign=1, eps=eps)
            for s in range(2)],
            axis=-1
        ).reshape(*grid_shape, 2)

        # print(cp.max(cp.abs(self.psi-psi)))

    def characteristicEvolve(self, Z, dt):
        sub_dt = -dt/self.vp_subcycles
        for i in range(self.vp_subcycles):
            Z = self.characteristicRK4(Z, self.time+sub_dt*i+dt, sub_dt)

        return Z

    def ACharacteristic(self, Z, t):
        Ax, Ay, Az = self.a_field_fn(Z[0], Z[1], Z[2], t)
        return cp.stack(
            cp.broadcast_arrays(Ax, Ay, Az),
            axis=0
        ).astype(F32)

    def characteristicRK4(self, Z, t, dt):
        factor = (self.e / self.mass)
        k1 = dt*factor*self.ACharacteristic(Z, t)
        k2 = dt*factor*self.ACharacteristic(Z+k1/2, t+dt/2)
        k3 = dt*factor*self.ACharacteristic(Z+k2/2, t+dt/2)
        k4 = dt*factor*self.ACharacteristic(Z+k3, t+dt)

        return Z+(k1+2*k2+2*k3+k4)/6

    def stepMask(self):
        self.psi *= self.ampMask[..., cp.newaxis]

    def updateFields(self):
        Bx, By, Bz = self.b_field_fn(self.x1, self.y1, self.z1, self.time)
        self.B = cp.stack(cp.broadcast_arrays(Bx, By, Bz), axis=-1).astype(F32)
        self.B2 = cp.sum(self.B**2, axis=-1)

        Ax, Ay, Az = self.a_field_fn(self.x1, self.y1, self.z1, self.time)
        self.A = cp.stack(cp.broadcast_arrays(Ax, Ay, Az), axis=-1).astype(F32)
        self.A2 = cp.sum(self.A**2, axis=-1)

        self.phi = self.phi_fn(self.x1, self.y1, self.z1, self.time)
        effective_phi = -self.e*self.phi + (self.e**2 / (2 * self.mass)) * self.A2# + self.absorber
        self.phi_phase = cp.exp(-1j * effective_phi * C64(self.dt/2))[..., cp.newaxis]

    def renorm(self):
        dV=self.dx*self.dy*self.dz
        self.psi /= cp.sqrt(cp.vdot(self.psi, self.psi) * dV)

    def step(self, dt):
        with self.plan_forward:
            if self.time_dependent: self.updateFields()

            self.stepPhi(dt)

            # self.stepMask()

            self.stepMagnetic(dt)

            # self.stepVectorMomentumCharacteristic()

            self.stepMomentum(dt)

            self.stepMagnetic(dt)

            # self.stepMask()

            self.stepPhi(dt)
            if self.normalize: self.renorm()
            self.time += dt

    def getEnergy(self):
        psiK = cp.fft.fftn(self.psi, axes=(0, 1, 2))
        N = self.resX*self.resY*self.resZ
        kineticEnergy = (self.dx*self.dy*self.dz / N) * cp.sum(self.K2[..., cp.newaxis] * cp.abs(psiK)**2) / (2 * self.mass)

        p0, p1 = self.psi[..., 0], self.psi[..., 1]
        Bx, By, Bz = self.B[..., 0], self.B[..., 1], self.B[..., 2]
        mag_factor = (-self.mu / (2 * self.mass))
        H_psi0 = mag_factor * (Bz * p0 + (Bx - 1j * By) * p1)
        H_psi1 = mag_factor * ((Bx + 1j * By) * p0 - Bz * p1)
        magneticEnergy = cp.sum(cp.conj(p0) * H_psi0 + cp.conj(p1) * H_psi1) * self.dx*self.dy*self.dz
        potentialEnergy = cp.sum(cp.conj(self.psi) * -self.e*self.phi[..., cp.newaxis] * self.psi) * self.dx*self.dy*self.dz

        pX = cp.sum(cp.conj(psiK) * psiK * self.KX_g) * self.dx*self.dy*self.dz / N
        pY = cp.sum(cp.conj(psiK) * psiK * self.KY_g) * self.dx*self.dy*self.dz / N
        pZ = cp.sum(cp.conj(psiK) * psiK * self.KZ_g) * self.dx*self.dy*self.dz / N
        canonicalMomentum = cp.stack([pX, pY, pZ])
        kinematicMomentum = canonicalMomentum

        paramagneticEnergy = cp.zeros((), dtype=C64)
        vectorPotentialEnergy = cp.zeros((), dtype=C64)

        if self.e != 0:
            dK = cp.stack([self.KX_g * psiK, self.KY_g * psiK, self.KZ_g * psiK], axis=-1)
            gradPsi = cp.fft.ifftn(dK, axes=(0, 1, 2))
            paramagneticTerm = cp.sum(self.A[..., cp.newaxis, :] * gradPsi, axis=-1)
            paramagneticEnergy = (self.e / self.mass) * cp.sum(cp.conj(self.psi) * paramagneticTerm) * self.dx*self.dy*self.dz
            vectorPotentialEnergy = (self.e**2 / (2 * self.mass)) * cp.sum(cp.abs(self.psi)**2 * self.A2[..., cp.newaxis]) * self.dx*self.dy*self.dz

            piX = pX + self.e * cp.sum(cp.abs(self.psi)**2 * self.A[..., 0, cp.newaxis]) * self.dx*self.dy*self.dz
            piY = pY + self.e * cp.sum(cp.abs(self.psi)**2 * self.A[..., 1, cp.newaxis]) * self.dx*self.dy*self.dz
            piZ = pZ + self.e * cp.sum(cp.abs(self.psi)**2 * self.A[..., 2, cp.newaxis]) * self.dx*self.dy*self.dz
            kinematicMomentum = cp.stack([piX, piY, piZ])

        state1S = func1S(self.mass, self.e, self.x1, self.y1, self.z1)
        state2S = func2S(self.mass, self.e, self.x1, self.y1, self.z1)
        state2Py = func2Py(self.mass, self.e, self.x1, self.y1, self.z1)
        state3S = func3S(self.mass, self.e, self.x1, self.y1, self.z1)
        state3Py = func3Py(self.mass, self.e, self.x1, self.y1, self.z1)
        state3Dy2 = func3Dy2(self.mass, self.e, self.x1, self.y1, self.z1)

        state1S = state1S[..., cp.newaxis]
        state2S = state2S[..., cp.newaxis]
        state2Py = state2Py[..., cp.newaxis]
        state3S = state3S[..., cp.newaxis]
        state3Py = state3Py[..., cp.newaxis]
        state3Dy2 = state3Dy2[..., cp.newaxis]

        dV=self.dx*self.dy*self.dz
        
        align1S = cp.sum(cp.abs(cp.sum(cp.conj(state1S) * self.psi, axis=(0, 1, 2)) * dV)**2)
        align2S = cp.sum(cp.abs(cp.sum(cp.conj(state2S) * self.psi, axis=(0, 1, 2)) * dV)**2)
        align2Py = cp.sum(cp.abs(cp.sum(cp.conj(state2Py) * self.psi, axis=(0, 1, 2)) * dV)**2)
        align3S = cp.sum(cp.abs(cp.sum(cp.conj(state3S) * self.psi, axis=(0, 1, 2)) * dV)**2)
        align3Py = cp.sum(cp.abs(cp.sum(cp.conj(state3Py) * self.psi, axis=(0, 1, 2)) * dV)**2)
        align3Dy2 = cp.sum(cp.abs(cp.sum(cp.conj(state3Dy2) * self.psi, axis=(0, 1, 2)) * dV)**2)

        aligns = [align1S, align2S, align2Py, align3S, align3Py, align3Dy2]

        return (kineticEnergy.real, paramagneticEnergy.real, vectorPotentialEnergy.real,
                magneticEnergy.real, potentialEnergy.real, canonicalMomentum, kinematicMomentum, aligns)