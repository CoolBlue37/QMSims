"""Second-order Strang split-step Fourier propagator in 3D."""
class SplitStepFourier:
    name="Split-step Fourier"
    def __init__(self): self._kinetic_cache={}
    def _kinetic_phase(self,shape,dX,mass,dt,xp):
        spacings=tuple(float(v) for v in dX); key=(tuple(shape),spacings,float(mass),complex(dt),xp.__name__)
        phase=self._kinetic_cache.get(key)
        if phase is None:
            ks=[2*xp.pi*xp.fft.fftfreq(n,d=d) for n,d in zip(shape,dX)]
            kx,ky,kz=xp.meshgrid(*ks,indexing='ij')
            phase=xp.exp(-1j*dt*(kx*kx+ky*ky+kz*kz)/(2*mass)); self._kinetic_cache[key]=phase
        return phase
    def step(self,psi,potential_eff,dt,dX,mass,xp):
        half=xp.exp(-0.5j*potential_eff*dt); psi=half*psi
        pk=xp.fft.fftn(psi); pk*=self._kinetic_phase(psi.shape,dX,mass,dt,xp)
        return half*xp.fft.ifftn(pk)
    def clear_cache(self): self._kinetic_cache.clear()
