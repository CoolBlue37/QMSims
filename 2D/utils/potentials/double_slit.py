class DoubleSlit:
    def __init__(self, height=3000.0, noise_threshold=0.0, seed=1,
                 wall_thickness_frac=0.03, slit_width_frac=0.075,
                 slit_separation_frac=0.20):
        self.height = float(height)
        self.noise_threshold = float(noise_threshold)
        self.seed = seed
        self.wall_thickness_frac = wall_thickness_frac
        self.slit_width_frac = slit_width_frac
        self.slit_separation_frac = slit_separation_frac

    def __call__(self, X, Y, size, xp):
        wall = xp.abs(X) <= self.wall_thickness_frac * size
        sep = self.slit_separation_frac * size
        slit_w = self.slit_width_frac * size
        openings = (xp.abs(Y-sep) <= slit_w) | (xp.abs(Y+sep) <= slit_w)
        if self.noise_threshold:
            # Deterministic seeded noise is generated on CPU, then transferred once.
            import numpy as np
            rng = np.random.default_rng(self.seed)
            noise = xp.asarray(rng.uniform(0.0, self.noise_threshold, size=X.shape))
        else:
            noise = xp.zeros_like(X, dtype=float)
        return xp.where(wall & ~openings, self.height, noise)
