class SplitStepFourier:
    name = "Split-step Fourier"
    def __init__(self):
        self._kinetic_cache = {}
        self._half_cache = None

    def HPsi(self, psi, potential_eff, dX, shape, mass, xp):
        pk = xp.fft.fftn(psi)
        ks=[2*xp.pi*xp.fft.fftfreq(n,d=d) for n,d in zip(shape,dX)]
        kx,ky,kz=xp.meshgrid(*ks,indexing='ij')
        pk *= (kx*kx+ky*ky+kz*kz) / (2.0 * mass)
        H = xp.fft.ifftn(pk)
        H += potential_eff*psi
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

    def _half_phase(self, V, dt, xp):
        hit = self._half_cache
        if hit is not None and hit[0] is V and hit[1] == complex(dt):
            return hit[2]
        phase = xp.exp(-0.5j * V.astype(xp.complex128) * complex(dt))
        self._half_cache = (V, complex(dt), phase)
        return phase

    def step(self, psi, potential_eff, dt, dX, mass, xp):
        dtype = psi.dtype
        half = self._half_phase(potential_eff, dt, xp)
        psi = (half * psi).astype(dtype, copy=False)
        pk = xp.fft.fftn(psi)
        pk *= self._kinetic_phase(psi.shape, dX, mass, dt, xp)
        return (half * xp.fft.ifftn(pk)).astype(dtype, copy=False)

    def clear_cache(self):
        self._kinetic_cache.clear()
        self._half_cache = None