class HarmonicOscillator:
    def __init__(self,omega=1.0,mass=1.0,omega_y=None,omega_z=None):
        self.omega=(float(omega),float(omega if omega_y is None else omega_y),float(omega if omega_z is None else omega_z)); self.mass=float(mass)
    def __call__(self,X,Y,Z,size,xp):
        return 0.5*self.mass*(self.omega[0]**2*X**2+self.omega[1]**2*Y**2+self.omega[2]**2*Z**2)
    def exact_energies(self,nmax=5):
        wx,wy,wz=self.omega
        return sorted((wx*(i+.5)+wy*(j+.5)+wz*(k+.5),i,j,k) for i in range(nmax) for j in range(nmax) for k in range(nmax))
