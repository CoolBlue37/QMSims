class PolynomialAbsorber:
    """Negative-imaginary polynomial edge potential, compatible with NumPy/CuPy."""
    def __init__(self,strength=50.0,width_fraction=0.15,power=2):
        if strength<0: raise ValueError("strength must be nonnegative")
        if not 0<width_fraction<1: raise ValueError("width_fraction must be between 0 and 1")
        if power<1: raise ValueError("power must be >= 1")
        self.strength=float(strength); self.width_fraction=float(width_fraction); self.power=int(power)
    def __call__(self,X,Y,Z,size,xp):
        ramps=[]
        for coord,L in zip((X,Y,Z),size):
            edge=L*(1-self.width_fraction)
            ramps.append(xp.clip(xp.maximum(xp.abs(coord)-edge,0)/(L-edge),0,1))
        mask=xp.maximum(xp.maximum(ramps[0],ramps[1]),ramps[2])
        return -1j*self.strength*mask**self.power
