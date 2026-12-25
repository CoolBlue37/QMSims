"""Classical fourth-order Runge-Kutta propagator (3D finite differences)."""
from solver.operators import laplacian_3d
class RK4:
    name="RK4 (finite difference)"
    def __init__(self,boundary="periodic"): self.boundary=boundary

    def TPsi(self, psi, potential_eff, dX, shape, mass, xp):
        return -laplacian_3d(psi,dX,xp,self.boundary)/(2*mass)

    def VPsi(self, psi, potential_eff, dX, shape, mass, xp):
        return potential_eff*psi

    def HPsi(self, psi, potential_eff, dX, shape, mass, xp):
        return self.TPsi(psi, potential_eff, dX, mass, xp) + self.VPsi(psi, potential_eff, dX, mass, xp)

    def _rhs(self,psi,potential_eff,dX,mass,xp):
        hpsi=self.HPsi(psi, potential_eff, dX, mass, xp)
        return -1j*hpsi
    
    def step(self,psi,potential_eff,dt,dX,mass,xp):
        f=lambda q:self._rhs(q,potential_eff,dX,mass,xp)
        k1=f(psi); k2=f(psi+0.5*dt*k1); k3=f(psi+0.5*dt*k2); k4=f(psi+dt*k3)
        return psi+(dt/6)*(k1+2*k2+2*k3+k4)
