class StepPotential:
    def __init__(self, height=10.0, axis="x", position=0.0):
        if axis not in ("x", "y"):
            raise ValueError("axis must be 'x' or 'y'")
        self.height = float(height)
        self.axis = axis
        self.position = float(position)

    def __call__(self, X, Y, size, xp):
        coord = X if self.axis == "x" else Y
        return xp.where(coord >= self.position, self.height, 0.0)
