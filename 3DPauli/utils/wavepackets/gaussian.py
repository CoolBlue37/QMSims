"""Separable 3D Gaussian wavepacket with a central momentum."""

class GaussianWavepacket:
    def __init__(self,position=(0,0,0),momentum=(0,0,0),spread=(0.2,0.2,0.2),initSpin=[1, 0],normalize=True):
        if not all(len(v)==3 for v in (position,momentum,spread)): raise ValueError("position, momentum and spread must be 3-tuples")
        if any(float(v)<=0 for v in spread): raise ValueError("Gaussian spreads must be positive")
        self.position=tuple(map(float,position))
        self.momentum=tuple(map(float,momentum))
        self.spread=tuple(map(float,spread))
        self.initSpin=initSpin
        self.normalize=bool(normalize)

    def __call__(self,X,Y,Z,dX,xp):
        coords=(X-self.position[0],Y-self.position[1],Z-self.position[2])
        envelope=sum(q*q/(4*s*s) for q,s in zip(coords,self.spread))
        phase=sum(p*q for p,q in zip(self.momentum,coords))
        psi=xp.exp(-envelope+1j*phase)
        if self.normalize:
            dV=dX[0]*dX[1]*dX[2]; norm=xp.sum(xp.abs(psi)**2)*dV
            psi=psi/xp.sqrt(norm)
        return psi[..., xp.newaxis]*xp.array(self.initSpin)
