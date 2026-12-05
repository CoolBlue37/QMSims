"""Backend-independent 3D time-dependent scalar Schrödinger simulator."""
from __future__ import annotations
from core.backend import get_backend, to_cpu, to_scalar

class QMSim3D:
    def __init__(self, size, res, mass, potential, initial_wavepacket, integrator,
                 absorber=None, use_gpu=False, normalize_initial=True):
        
        if len(size) != 3 or len(res) != 3:
            raise ValueError("size and res must be 3-tuples")
        if any(float(v) <= 0 for v in size): 
            raise ValueError("all size values must be positive")
        if any(int(v) < 3 for v in res): raise 
        ValueError("all resolution values must be >= 3")
        if float(mass) <= 0: raise 
        ValueError("mass must be positive")

        self.xp = get_backend(use_gpu); xp = self.xp
        self.use_gpu = bool(use_gpu)

        self.size = tuple(map(float, size)); self.res = tuple(map(int, res))
        self.mass = float(mass); self.integrator = integrator; self.time = 0.0

        self.x, self.y, self.z = (xp.linspace(-L, L, n, endpoint=False) for L,n in zip(self.size,self.res))
        self.dx, self.dy, self.dz = self.x[1]-self.x[0], self.y[1]-self.y[0], self.z[1]-self.z[0]
        self.dX = (self.dx,self.dy,self.dz); 
        self.dV = self.dx*self.dy*self.dz
        self.X,self.Y,self.Z = xp.meshgrid(self.x,self.y,self.z,indexing="ij")

        self.V = xp.asarray(self._evaluate_field(potential,"potential"),dtype=xp.float64)
        self.absorber = xp.asarray(xp.zeros(self.res,dtype=xp.complex64) if absorber is None else self._evaluate_field(absorber,"absorber"),dtype=xp.complex64)
        self.V_eff = self.V.astype(xp.complex64)+self.absorber

        self.psi = xp.asarray(initial_wavepacket(self.X,self.Y,self.Z,self.dX,xp),dtype=xp.complex64)
        if self.psi.shape != self.res: 
            raise ValueError(f"initial wavepacket returned {self.psi.shape}; expected {self.res}")
        if normalize_initial:
            norm = xp.sum(xp.abs(self.psi)**2)*self.dV
            if to_scalar(norm) <= 0: raise ValueError("initial wavepacket has zero norm")
            self.psi /= xp.sqrt(norm)
        
        self.lower=[]; self.energies=[]; self.searching=False; self.n_target=0; self._E_prev=xp.inf; self.normalize=False

    def _evaluate_field(self, field, label):
        xp=self.xp
        if callable(field):
            try: value=field(self.X,self.Y,self.Z,self.size,xp)
            except TypeError as exc: raise TypeError(f"{label} callable must accept (X, Y, Z, size, xp)") from exc
        else: value=field
        value=xp.asarray(value)
        if value.ndim==0: value=xp.full(self.res,value)
        if value.shape != self.res: raise ValueError(f"{label} must have shape {self.res}, got {value.shape}")
        return value

    def step(self,dt):
        self.psi=self.integrator.step(self.psi,self.V_eff,complex(dt),self.dX,self.mass,self.xp)
        self._post_step()
        if self.normalize: self.renorm()

        self.time += complex(dt)
        return self.psi
    
    def _post_step(self): pass

    def _post_advance(self): pass

    def renorm(self): self.psi /= self.xp.sqrt(self.norm())

    def advance(self,dt,steps=1):
        if int(steps)<1: raise ValueError("steps must be >= 1")
        for _ in range(int(steps)): 
            self.step(dt)
        self._post_advance() 
        return self.psi
    
    def norm(self): 
        return to_scalar(self.xp.sum(self.xp.abs(self.psi)**2)*self.dV)
    
    def expectation_position(self):
        xp=self.xp; rho=xp.abs(self.psi)**2; n=xp.sum(rho)*self.dV
        if to_scalar(n)==0: 
            return (float('nan'),)*3
        return tuple(to_scalar(xp.sum(q*rho)*self.dV/n) for q in (self.X,self.Y,self.Z))
    
    def get_energy_expectation(self):
        xp=self.xp
        pk=xp.fft.fftn(self.psi)
        ks=[2*xp.pi*xp.fft.fftfreq(n,d=d) for n,d in zip(self.res,self.dX)]
        kx,ky,kz=xp.meshgrid(*ks,indexing='ij'); k2=kx*kx+ky*ky+kz*kz
        kinetic=xp.sum(k2*xp.abs(pk)**2)*self.dV/(2*self.mass*int(__import__('math').prod(self.res)))
        potential=xp.sum(xp.real(self.V)*xp.abs(self.psi)**2)*self.dV
        return to_scalar(kinetic+potential)

    def HPsi(self):
        xp=self.xp
        pk=xp.fft.fftn(self.psi)
        ks=[2*xp.pi*xp.fft.fftfreq(n,d=d) for n,d in zip(self.res,self.dX)]
        kx,ky,kz=xp.meshgrid(*ks,indexing='ij'); k2=kx*kx+ky*ky+kz*kz
        H=xp.fft.ifftn(k2*pk/(2.0*self.mass))
        H+=xp.real(self.V)*self.psi
        return H
    
    def snapshot(self, axis=2, index=None):
        """Return CPU XY slice plus metrics; axis is the sliced dimension."""
        xp=self.xp; axis=int(axis)
        if axis not in (0,1,2): raise ValueError("axis must be 0, 1 or 2")
        if index is None: index=self.res[axis]//2
        index=int(index)
        if not 0 <= index < self.res[axis]: raise IndexError("slice index out of range")
        rho=xp.abs(self.psi)**2; real=self.psi.real; imag=self.psi.imag
        sl=[slice(None)]*3; sl[axis]=index; sl=tuple(sl)
        pos=self.expectation_position()
        return {"prob":to_cpu(rho[sl]),"real":to_cpu(real[sl]),"imag":to_cpu(imag[sl]),"potential":to_cpu(self.V[sl]),
                "norm":self.norm(),"E":self.get_energy_expectation(),"time":complex(self.time),"x":pos[0],"y":pos[1],"z":pos[2],
                "axis":axis,"index":index,"searching":self.searching,"n_found":len(self.lower)}

QM_Sim = QMSim3D
