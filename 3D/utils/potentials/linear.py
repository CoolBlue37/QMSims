class LinearPotential:
    def __init__(self,slope=1.0,axis='x',offset_to_positive=False):
        if axis not in ('x','y','z'): raise ValueError("axis must be 'x', 'y' or 'z'")
        self.slope=float(slope); self.axis=axis; self.offset_to_positive=bool(offset_to_positive)
    def __call__(self,X,Y,Z,size,xp):
        i=('x','y','z').index(self.axis); coord=(X,Y,Z)[i]
        return self.slope*(coord+(size[i] if self.offset_to_positive else 0))
