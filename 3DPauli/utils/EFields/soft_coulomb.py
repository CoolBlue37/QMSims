class SoftCoulomb:
    def __init__(self,charge=1.0,softening=0.35,floor=None):
        if softening<=0: raise ValueError('softening must be positive')
        self.charge=float(charge); self.softening=float(softening); self.floor=floor
    def __call__(self,X,Y,Z,size,xp):
        r=xp.sqrt(X*X+Y*Y+Z*Z+self.softening**2); v=-self.charge/r
        return v if self.floor is None else xp.maximum(v,float(self.floor))
