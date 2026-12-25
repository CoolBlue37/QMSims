class StepPotential:
    def __init__(self,height=10.0,axis='x',position=0.0):
        if axis not in ('x','y','z'): raise ValueError("axis must be 'x', 'y' or 'z'")
        self.height=float(height); self.axis=axis; self.position=float(position)
    def __call__(self,X,Y,Z,size,xp): return xp.where((X,Y,Z)[('x','y','z').index(self.axis)]>=self.position,self.height,0.0)
