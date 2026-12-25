from core.importCuFINUFFT import cufinufft
import sys

class SSFMCharacteristic:
    name = "SSFM Characteristic"
    def __init__(self, nyquist_filter=False, subcycles=2, time_dep_field=True):
        self._kinetic_cache = {}
        self._half_cache = None
        self._filter_cache = {}
        self.nyquist_filter = nyquist_filter
        self.subcycles = subcycles
        self.time_dep_field = time_dep_field
        self.time=0

    def _filter(self, shape, dX, xp, p=8, cutoff=0.9):
        spacings=tuple(float(v) for v in dX)
        key=(tuple(shape), spacings, float(p), float(cutoff), xp.__name__)
            
        filter=self._filter_cache.get(key)

        if filter is None:
            ks=[2*xp.pi*xp.fft.fftfreq(n,d=d) for n,d in zip(shape,dX)]
            kx,ky,kz = xp.meshgrid(*ks,indexing='ij')
            kx, ky, kz = kx/xp.max(xp.abs(kx)), ky/xp.max(xp.abs(ky)), kz/xp.max(xp.abs(kz))
            k_n = xp.sqrt(kx**2 + ky**2 + kz**2)
            filter = xp.exp(-36.0 * xp.clip((k_n - cutoff)/(1-cutoff), 0, 1)**p)
            self._filter_cache[key] = filter

        return filter

    def HPsi(self, psi, V, A, B, dX, shape, mass, q, g, xp):
        pk = xp.fft.fftn(psi, axes=(0, 1, 2))
        ks=[2*xp.pi*xp.fft.fftfreq(n,d=d) for n,d in zip(shape,dX)]
        kx,ky,kz=xp.meshgrid(*ks,indexing='ij')

        H = xp.fft.ifftn(pk*(kx*kx+ky*ky+kz*kz)[..., xp.newaxis] / (2.0 * mass), axes=(0, 1, 2))

        A2 = xp.sum(A**2, axis=0)
        V_eff = V + q * A2 / (2 * mass)
        H += q*V_eff[..., xp.newaxis]*psi

        p0, p1 = psi[..., 0], psi[..., 1]

        Bx, By, Bz = B[0], B[1], B[2]
        mag_factor = (-q*g / (4 * mass))
        H += xp.stack((mag_factor * (Bz * p0 + (Bx - 1j * By) * p1),
        mag_factor * ((Bx + 1j * By) * p0 - Bz * p1)), axis=-1)

        dK = 1j * xp.stack([kx[..., xp.newaxis] * pk, ky[..., xp.newaxis] * pk, kz[..., xp.newaxis] * pk], axis=-1)
        gradPsi = xp.fft.ifftn(dK, axes=(0, 1, 2))
        H += (1j * q / mass) * xp.einsum('cxyz,xyzsc->xyzs', A, gradPsi)

        return H
    

    def _kinetic_phase(self,shape,dX,mass,dt,xp):
            spacings=tuple(float(v) for v in dX)
            key=(tuple(shape),spacings,float(mass),complex(dt),xp.__name__)
    
            phase=self._kinetic_cache.get(key)
    
            if phase is None:
                ks=[2*xp.pi*xp.fft.fftfreq(n,d=d) for n,d in zip(shape,dX)]
                kx,ky,kz=xp.meshgrid(*ks,indexing='ij')
                phase=xp.exp(-1j*dt*(kx*kx+ky*ky+kz*kz)/(2*mass)); self._kinetic_cache[key]=phase
    
            return phase

    def _half_phase(self, V, B, dt, xp):
        hit = self._half_cache
        if hit is not None and hit[0] is V and hit[1] is B and hit[2] == complex(dt):
            return hit[3]

        q=self.q; g=self.g; mass=self.mass
        phase = xp.exp(-0.5j * q * V * complex(dt))

        N = xp.linalg.norm(B, axis=0, keepdims=True)
        Bn = N[0]
        n = xp.where(N > 0, B / N, 0.0)
        theta = q * g * Bn * complex(dt) / (8 * mass)
        nx, ny, nz = n
        c = xp.cos(theta)
        s = xp.sin(theta)
        transform = xp.stack([c + 1j*s*nz, s*(1j*nx+ny), s*(1j*nx-ny), c - 1j*s*nz], axis=-1).reshape(*V.shape, 2, 2)

        phase = phase[..., None, None] * transform

        self._half_cache = (V, B, complex(dt), phase)
        return phase

    def stepP(self, psi, dt, dX, xp):
        pk = xp.fft.fftn(psi, axes=(0, 1, 2))
        pk *= self._kinetic_phase(psi.shape, dX, self.mass, dt, xp)[..., xp.newaxis]
        if self.nyquist_filter: pk *= self._filter(psi.shape, dX, xp)[..., xp.newaxis]
        return xp.fft.ifftn(pk, axes=(0, 1, 2))

    def stepV(self, psi, potential_eff, B, xp):
        return (self._half_phase(potential_eff, B, self.dt, xp) @ psi[..., None]).squeeze(-1)

    def stepCross(self, psi, size, shape, xp):
        if getattr(self, "_Z0", None) is None:
            x, y, z = (xp.linspace(-L, L, n, endpoint=False) for L,n in zip(size,shape))
            self._Z0 = xp.stack(xp.meshgrid(
                x, y, z,
                indexing="ij"
                ))

        if psi.dtype == xp.complex64:
            rdt, cdt, eps = xp.float32, xp.complex64, 1e-6
        else:
            rdt, cdt, eps = xp.float64, xp.complex128, 1e-12

        Z = self.characteristicEvolve(self._Z0, self.dt)

        grid_shape = Z.shape[1:]
        N = shape[0] * shape[1] * shape[2]

        # +pi: FFT treats index 0 as the origin, but the grid starts at -size
        x = (xp.pi/size[0] * Z[0] + xp.pi).ravel()
        y = (xp.pi/size[1] * Z[1] + xp.pi).ravel()
        z = (xp.pi/size[2] * Z[2] + xp.pi).ravel()

        # centered, normalized Fourier coefficients
        pk = xp.fft.fftshift(xp.fft.fftn(psi, axes=(0, 1, 2)), axes=(0, 1, 2)) / N
        pk = pk.astype(cdt)

        return xp.stack(
            [cufinufft.nufft3d2(x, y, z, xp.ascontiguousarray(pk[..., s]), isign=1, eps=eps)
            for s in range(2)],
            axis=-1
        ).reshape(*grid_shape, 2)

    def characteristicEvolve(self, Z, dt):
        sub_dt = -dt/self.subcycles
        for i in range(self.subcycles):
            Z = self.characteristicRK4(Z, self.time+sub_dt*i+dt, sub_dt)

        return Z.real

    def characteristicRK4(self, Z, t, dt):
        factor = (-self.q / self.mass)
        k1 = dt*factor*self.ACharacteristic(Z, t)
        k2 = dt*factor*self.ACharacteristic(Z+k1/2, t+dt/2)
        k3 = dt*factor*self.ACharacteristic(Z+k2/2, t+dt/2)
        k4 = dt*factor*self.ACharacteristic(Z+k3, t+dt)

        return Z+(k1+2*k2+2*k3+k4)/6

    def ACharacteristic(self, Z, t):
        return self.Afn(Z[0], Z[1], Z[2], t, self.size, self.xp).real

    def step(self, psi, V, B, A, Afn, dt, dX, size, mass, q, g, xp):
        self.Afn = Afn
        self.q=q
        self.g=g
        self.mass=mass
        self.xp=xp
        self.dt=dt
        self.size=size
        A2 = xp.sum(A**2, axis=0)
        V_eff = V + q * A2 / (2 * mass)
        psi = self.stepV(psi, V_eff, B, xp)
        psi = self.stepP(psi, dt, dX, xp)
        psi = self.stepCross(psi, size, psi.shape, xp)
        psi = self.stepV(psi, V_eff, B, xp)
        return psi

    def clear_cache(self):
        self._kinetic_cache.clear()
        self._half_cache = None