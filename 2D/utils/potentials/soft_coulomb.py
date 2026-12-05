import math
import numpy as np

try:
    import cupy as cp
    from cupyx.scipy.special import erf as cupy_erf
except ImportError:
    cp = None
    cupy_erf = None

from scipy.special import erf as scipy_erf


class SoftCoulomb:
    def __init__(self, charge=15.0, sigma=0.35, floor=-3000.0,
                 ring_inner=None, ring_outer=None):
        self.charge = float(charge)
        self.sigma = float(sigma)
        self.floor = float(floor) if floor is not None else None
        self.ring_inner = ring_inner
        self.ring_outer = ring_outer
        
        # Precompute constants
        self._inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * self.sigma)
        self._v0 = -self.charge * math.sqrt(2.0 / math.pi) / self.sigma

    def __call__(self, X, Y, size, xp):
        erf_fn = cupy_erf if (cp is not None and xp is cp) else scipy_erf
        
        r = xp.sqrt(X*X + Y*Y)
        
        # Avoid 0/0 division by clamping denominator, then overwrite small r with V(0)
        safe_r = xp.maximum(r, 1e-12)
        well = -self.charge / safe_r * erf_fn(r * self._inv_sqrt2_sigma)
        well = xp.where(r < 1e-6, self._v0, well)
        
        # Apply optional potential floor
        if self.floor is not None:
            well = xp.maximum(well, self.floor)
            
        # Apply optional ring mask (zeros potential outside [ring_inner, ring_outer])
        if self.ring_inner is not None or self.ring_outer is not None:
            mask = xp.ones_like(well, dtype=bool)
            if self.ring_inner is not None:
                mask &= (r >= self.ring_inner)
            if self.ring_outer is not None:
                mask &= (r <= self.ring_outer)
            well = xp.where(mask, well, 0.0)
            
        return well
