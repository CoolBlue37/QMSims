"""Finite-difference operators for 3D propagation."""
def laplacian_3d(psi,dX,xp,boundary="periodic"):
    dx,dy,dz=dX
    if boundary=="periodic":
        return ((xp.roll(psi,1,0)-2*psi+xp.roll(psi,-1,0))/dx**2 +
                (xp.roll(psi,1,1)-2*psi+xp.roll(psi,-1,1))/dy**2 +
                (xp.roll(psi,1,2)-2*psi+xp.roll(psi,-1,2))/dz**2)
    if boundary=="dirichlet":
        out=xp.zeros_like(psi)
        out[1:-1,1:-1,1:-1]=((psi[2:,1:-1,1:-1]-2*psi[1:-1,1:-1,1:-1]+psi[:-2,1:-1,1:-1])/dx**2+
            (psi[1:-1,2:,1:-1]-2*psi[1:-1,1:-1,1:-1]+psi[1:-1,:-2,1:-1])/dy**2+
            (psi[1:-1,1:-1,2:]-2*psi[1:-1,1:-1,1:-1]+psi[1:-1,1:-1,:-2])/dz**2)
        return out
    raise ValueError("boundary must be 'periodic' or 'dirichlet'")
