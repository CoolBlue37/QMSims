class HarmonicOscillator:
    def __init__(self,omega=1.0,mass=1.0,sign=1):
        self.omega=float(omega)
        self.mass=float(mass)
        self.sign=float(sign)

    def __call__(self,X,Y,Z,time,size,xp):
        return self.sign * 0.5*self.mass*self.omega**2*(X**2+Y**2+Z**2)
    
    def exact_energies(self,nmax=5):
        w=self.omega
        return sorted((w*(i+.5)+w*(j+.5)+w*(k+.5),i,j,k) for i in range(nmax) for j in range(nmax) for k in range(nmax))
