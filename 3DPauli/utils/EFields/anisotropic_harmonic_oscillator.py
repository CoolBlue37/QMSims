import cupy as cp

class AnisotrpoicHarmonicOscillator:
    def __init__(
            self,
            K=cp.eye(3),
            mass=1.0
            ):
        
        self.K=cp.asarray(K)
        self.mass=mass

    def __call__(self,X,Y,Z,size,xp):
        r = cp.stack((X, Y, Z), axis=0)
        return 0.5*self.mass*cp.einsum("ixyz, ij, jxyz -> xyz", r, self.K, r)
    
    def exact_energies(self,nmax=5):
        w_vals = cp.sqrt(cp.linalg.eigvalsh(self.K)).tolist()
        return sorted((w_vals[0]*(i+.5)+w_vals[1]*(j+.5)+w_vals[2]*(k+.5),i,j,k) for i in range(nmax) for j in range(nmax) for k in range(nmax))