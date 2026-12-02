class PoschlTeller:
    """Separable Pöschl–Teller: V = -λx(λx+1)/2 sech²(a x) - λy(λy+1)/2 sech²(a y)  (ħ = m = 1)

    Integer λ -> reflectionless, exact bound states:
        E = -a² [ (λx - nx)² + (λy - ny)² ] / 2,   nx < λx, ny < λy
    """
    def __init__(self, lambda_x=3, lambda_y=2, a=1.0, mass=1.0):
        self.lx = float(lambda_x)
        self.ly = float(lambda_y)
        self.a = float(a)
        self.mass = float(mass)

    def __call__(self, X, Y, size, xp):
        a, m = self.a, self.mass
        # xp.cosh keeps this working for numpy or cupy; 1/cosh^2 stays finite at large |x|
        vx = -self.lx * (self.lx + 1) * a**2 / (2 * m) / xp.cosh(a * X) ** 2
        vy = -self.ly * (self.ly + 1) * a**2 / (2 * m) / xp.cosh(a * Y) ** 2
        return vx + vy

    def exact_energies(self):
        """Bound-state energies, sorted lowest first, as (E, nx, ny)."""
        a, m = self.a, self.mass
        out = []
        for nx in range(int(self.lx)):
            for ny in range(int(self.ly)):
                E = -(a**2 / (2 * m)) * ((self.lx - nx) ** 2 + (self.ly - ny) ** 2)
                out.append((E, nx, ny))
        return sorted(out)