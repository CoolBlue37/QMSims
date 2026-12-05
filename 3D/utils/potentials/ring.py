class RingPotential:
    """Spherical shell potential."""
    def __init__(self,height=100.0,inner_radius=0.3,outer_radius=0.5,inside_value=0.0,outside_value=None):
        if inner_radius<0 or outer_radius<=inner_radius: raise ValueError('Require 0 <= inner_radius < outer_radius')
        self.height=float(height); self.inner_radius=float(inner_radius); self.outer_radius=float(outer_radius); self.inside_value=float(inside_value); self.outside_value=float(height if outside_value is None else outside_value)
    def __call__(self,X,Y,Z,size,xp):
        r=xp.sqrt(X*X+Y*Y+Z*Z); scale=min(size)
        shell=(r>=self.inner_radius*scale)&(r<=self.outer_radius*scale)
        return xp.where(shell,self.inside_value,self.outside_value)
