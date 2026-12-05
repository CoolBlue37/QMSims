class RingOscillator:
    """Spherically symmetric radial shell oscillator."""
    def __init__(self,omega=1.0,mass=1.0,r_0=0.5): self.omega=float(omega); self.mass=float(mass); self.r_0=float(r_0)
    def __call__(self,X,Y,Z,size,xp): return 0.5*self.mass*self.omega**2*(xp.sqrt(X*X+Y*Y+Z*Z)-self.r_0)**2
