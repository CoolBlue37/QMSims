class LinearPotential:
    def __init__(self, slope=1.0, axis="x", offset_to_positive=False):
        if axis not in ("x", "y"):
            raise ValueError("axis must be 'x' or 'y'")
        self.slope = float(slope)
        self.axis = axis
        self.offset_to_positive = bool(offset_to_positive)

    def __call__(self, X, Y, size, xp):
        coord = X if self.axis == "x" else Y
        if self.offset_to_positive:
            coord = coord + size
        return self.slope * coord
