class PolynomialAbsorber:
    """Negative-imaginary edge potential; strength has energy units.

    `size` may be a scalar (square box) or a tuple (size_x, size_y).
    width_fraction is applied per axis, so the absorbing layer is
    width_fraction * size_x thick in x and width_fraction * size_y in y.
    """
    def __init__(self, strength=50.0, width_fraction=0.15, power=2):
        if strength < 0:
            raise ValueError("strength must be nonnegative")
        if not 0 < width_fraction < 1:
            raise ValueError("width_fraction must be between 0 and 1")
        if power < 1:
            raise ValueError("power must be >= 1")
        self.strength = float(strength)
        self.width_fraction = float(width_fraction)
        self.power = int(power)

    def __call__(self, X, Y, size, xp):
        if isinstance(size, (tuple, list)):
            size_x, size_y = float(size[0]), float(size[1])
        else:
            size_x = size_y = float(size)

        edge_x = size_x * (1.0 - self.width_fraction)
        edge_y = size_y * (1.0 - self.width_fraction)
        denom_x = size_x - edge_x
        denom_y = size_y - edge_y

        dx = xp.maximum(xp.abs(X) - edge_x, 0.0) / denom_x
        dy = xp.maximum(xp.abs(Y) - edge_y, 0.0) / denom_y
        mask = xp.clip(xp.maximum(dx, dy), 0.0, 1.0)
        return -1j * self.strength * mask**self.power