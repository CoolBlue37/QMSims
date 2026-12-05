class DoubleSlit:
    """Barrier in the x=0 plane with two openings along y, extruded along z."""
    def __init__(self,height=3000.0,wall_thickness_frac=0.03,slit_width_frac=0.075,slit_separation_frac=0.20):
        self.height=float(height); self.wall_thickness_frac=float(wall_thickness_frac); self.slit_width_frac=float(slit_width_frac); self.slit_separation_frac=float(slit_separation_frac)
    def __call__(self,X,Y,Z,size,xp):
        wall=xp.abs(X)<=self.wall_thickness_frac*size[0]; sep=self.slit_separation_frac*size[1]; width=self.slit_width_frac*size[1]
        openings=(xp.abs(Y-sep)<=width)|(xp.abs(Y+sep)<=width)
        return xp.where(wall & ~openings,self.height,0.0)
