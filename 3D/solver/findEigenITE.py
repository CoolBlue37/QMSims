"""Imaginary-time eigenstate finder for QMSim3D."""
import numpy as np
from core.backend import to_cpu
from .simulator import QMSim3D

class EigenSim3DITE(QMSim3D):
    def __init__(self,*args,tol=1e-10,**kwargs):
        super().__init__(*args,**kwargs); self.tol=float(tol);
        self.normalize=True
        self.eigenId=0

    def _post_step(self):
        if self.searching: self._project_out()

    def _post_advance(self):
        if self.searching: self._check_converged()

    def begin_search(self, n_states):
        if int(n_states)<1: raise ValueError("n_states must be >= 1")
        self.n_target=int(n_states)
        self.searching=len(self.lower)<self.n_target
        if self.searching: self._new_guess()

    def find_states(self, n_states, dt=-0.1j, steps=15, max_frames=200000):
        self.begin_search(n_states); frames=0
        while self.searching and frames<max_frames: self.advance(dt,steps); frames+=1
        return self.xp.asarray(self.energies),self.xp.asarray(self.lower)
    
    def _new_guess(self):
        xp=self.xp; rng=xp.random.default_rng(len(self.lower))
        self.psi=(rng.standard_normal(self.res)+1j*rng.standard_normal(self.res)).astype(xp.complex128)
        self._project_out(); self.renorm(); self.time=0.0; self._E_prev=xp.inf
    
    def _project_out(self):
        xp=self.xp
        for _ in range(2):
            for phi in self.lower:
                c=xp.sum(xp.conj(phi)*self.psi)*self.dV; self.psi-=c*phi
        n=xp.sum(xp.abs(self.psi)**2)*self.dV
        if float(n.item())>0: self.psi/=xp.sqrt(n)
    
    def _check_converged(self):
        E=self.get_energy_expectation()
        if abs(E-self._E_prev)<self.tol:
            self.lower.append(self.psi.copy()); self.energies.append(E)
            print("State",len(self.lower),"found; E:",E)
            if len(self.lower)>=self.n_target: self.searching=False
            else: self._new_guess()
        else: self._E_prev=E
    
    def load_state(self,k): 
        self.psi=self.lower[k].copy()
        self.time=0.0
        self.searching=False

    def load_superposition(self,coeffs):
        if len(coeffs)!=len(self.lower):
            if len(coeffs)>len(self.lower): raise ValueError("coefficient list is longer than the stored eigenstate list")
        self.psi=sum(c*s for c,s in zip(coeffs,self.lower)).astype(self.xp.complex128)
        self.renorm()
        self.time=0.0; self.searching=False

    def save_states(self,path,tag=""):
        if not self.lower: raise ValueError("no eigenstates to save")
        np.savez_compressed(path,states=np.stack([to_cpu(s) for s in self.lower]),energies=np.asarray(self.energies,dtype=float),size=np.asarray(self.size),res=np.asarray(self.res),mass=self.mass,tag=str(tag))

    def load_states(self,path,tag="",append=False):
        with np.load(path,allow_pickle=False) as data:
            if tuple(data['res'])!=self.res: 
                raise ValueError(f"res mismatch: file {tuple(data['res'])}, sim {self.res}")
            
            if not np.allclose(data['size'],self.size) or not np.isclose(float(data['mass']),self.mass): 
                raise ValueError("size/mass mismatch")
            
            saved=str(data['tag'])

            if tag and saved and tag!=saved: raise ValueError(f"tag mismatch: file '{saved}', requested '{tag}'")
            states=[self.xp.asarray(s,dtype=self.xp.complex128) for s in data['states']]
            energies=[float(e) for e in data['energies']]

        if append: 
            self.lower.extend(states)
            self.energies.extend(energies)
        else: 
            self.lower,self.energies=states,energies

        self.searching=False
        return self.xp.asarray(self.energies),self.xp.asarray(self.lower)

    def diagnose(self, verbose=True):
        xp=self.xp
        N=len(self.lower)
        residuals = []
        for i in range(N):
            residual = self.HPsi(self.lower[i]) - self.energies[i]*self.lower[i]
            residual = xp.sqrt(xp.sum(xp.abs(residual)**2)*self.dV)
            residual /= xp.sqrt(self.norm())
            residuals.append(residual)
            if verbose: print(f"Residiual - State {i+1}:", residual)

        states = xp.asarray(self.lower).reshape(N, -1)
        S = states.conj() @ states.T * self.dV
        # Maximum deviation from the identity
        I = xp.eye(N)
        MaxErr=xp.max(xp.abs(S - I))
        if verbose: print("Maximum orthogonality error:", MaxErr)

        return residuals, MaxErr, S

