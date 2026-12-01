"""
3D extension of the 2D split-step Fourier quantum simulator, rendered
volumetrically with PyVista using single-precision types (float32 / complex64).

Install deps:
    pip install pyvista cupy numpy scipy
"""

import cupy as np
import numpy as npO
import pyvista as pv
import vtk
vtk.vtkObject.GlobalWarningDisplayOff()


class QM_Sim_3D:
    def __init__(self, size, res, slit_params, potential, initialPos,
                 initialP, initialSpread, mass, absorber_strength=1000.0,
                 absorber_width_frac=0.15):
        self.size = size
        self.res = res
        self.slit_thickness, self.slit_width, self.slit_sep = slit_params
        self.potential = float(potential)
        self.x_0, self.y_0, self.z_0 = initialPos
        self.px, self.py, self.pz = initialP
        self.kx, self.ky, self.kz = initialSpread
        self.mass = float(mass)
        self.time = 0.0

        # FORCE axis and meshgrid to float32
        axis = np.linspace(-size, size, res, dtype=np.float32)
        self.X, self.Y, self.Z = np.meshgrid(axis, axis, axis, indexing='ij')
        self.dx = float(axis[1] - axis[0])

        # Complex potential forced to complex64 
        # (Real wall potential is float32, absorbing mask is float32)
        self.V = (self.doubleSlit(self.X, self.Y, self.Z) 
                  - 1j * self.absorberMask(absorber_strength, absorber_width_frac)).astype(np.complex64)

        # Initial wavepacket forced to complex64
        self.psi = self.initPsi(self.X, self.Y, self.Z).astype(np.complex64)

    # ---------------- potential ----------------

    def doubleSlit(self, X, Y, Z):
        """Wall in the X=0 plane, two rectangular channels running along Z."""
        wall = np.abs(X) <= self.slit_thickness
        openings = (
            (np.abs(Y - self.slit_sep) <= self.slit_width) |
            (np.abs(Y + self.slit_sep) <= self.slit_width)
        )
        return np.where(wall & ~openings, self.potential, 0.0).astype(np.float32)

    def absorberMask(self, strength, width_frac):
        """Smooth (quadratic) complex absorbing potential near all 6 faces."""
        edge = self.size * (1 - width_frac)
        L = self.size - edge
        dist_x = np.abs(self.X) - edge
        dist_y = np.abs(self.Y) - edge
        dist_z = np.abs(self.Z) - edge
        dist = np.maximum(np.maximum(dist_x, dist_y), dist_z)
        dist = np.maximum(dist, 0.0)
        s = np.clip(dist / L, 0.0, 1.0)
        return (strength * s ** 2).astype(np.float32)

    # ---------------- initial wavepacket ----------------

    def initPsi(self, X, Y, Z):
        x, y, z = X - self.x_0, Y - self.y_0, Z - self.z_0
        
        # Explicit casting inside exponents to prevent automatic upcasting to float64
        momentum_phase = np.exp(1j * (self.px * x + self.py * y + self.pz * z))
        norm = 1.0 / ((2.0 * np.pi)**(3/2) * self.kx * self.ky * self.kz) ** 0.5
        envelope = np.exp(-(x**2 / (4.0 * self.kx**2) +
                            y**2 / (4.0 * self.ky**2) +
                            z**2 / (4.0 * self.kz**2)))
        return (norm * envelope * momentum_phase).astype(np.complex64)

    # ---------------- propagation (split-step Fourier, 3D) ----------------

    def stepPotential(self, dt):
        # Cast exponential matrix step to complex64
        self.psi *= np.exp(-1j * self.V * (dt / 2.0)).astype(np.complex64)

    def stepMomentum(self, dt):
        psiK = np.fft.fftn(self.psi)
        
        # Force frequency calculation and grid generation to float32
        freq = (2.0 * np.pi * np.fft.fftfreq(self.res, d=self.dx)).astype(np.float32)
        KX, KY, KZ = np.meshgrid(freq, freq, freq, indexing='ij')
        
        # Kinetic step operator in complex64
        kinetic_factor = np.exp(-1j * (KX**2 + KY**2 + KZ**2) * (dt / (2.0 * self.mass))).astype(np.complex64)
        psiK *= kinetic_factor
        
        self.psi = np.fft.ifftn(psiK)

    def step(self, dt):
        self.stepPotential(dt)
        self.stepMomentum(dt)
        self.stepPotential(dt)
        self.time += dt

    def getEnergy(self):
        psiK = np.fft.fftn(self.psi)
        freq = (2.0 * np.pi * np.fft.fftfreq(self.res, d=self.dx)).astype(np.float32)
        KX, KY, KZ = np.meshgrid(freq, freq, freq, indexing='ij')
        N = self.res ** 3
        
        # Keep internal analytical metrics working smoothly
        kinetic_energy = (self.dx**3 / N) * np.sum(
            (KX**2 + KY**2 + KZ**2) * np.abs(psiK)**2
        ) / (2.0 * self.mass)

        potential_energy = np.sum(np.real(self.V) * np.abs(self.psi)**2) * self.dx**3

        return float(kinetic_energy), float(potential_energy)


# ---------------- build + run ----------------

def main():
    sim = QM_Sim_3D(
        size=10.0, res=128,
        slit_params=(0.03, 0.075, 0.1),
        potential=000,
        initialPos=(0, 0, 0),
        initialP=(0, 0, 10),
        initialSpread=(1, 1, 1.5),
        absorber_strength=0,
        mass=1.0,
    )

    dt = 0.1
    substeps_per_frame = 2
    n_frames = 6000

    grid = pv.ImageData(
        dimensions=(sim.res, sim.res, sim.res),
        spacing=(sim.dx, sim.dx, sim.dx),
        origin=(-sim.size, -sim.size, -sim.size),
    )

    plotter = pv.Plotter()
    plotter.set_background("black")

    plotter.camera_set = True  # Ensures the camera tracking system initializes cleanly
    plotter.view_vector(vector=(2.5, -3.0, 2.0))
    plotter.camera.up = (0.0, 0.0, 1.0)

    # 2. Physically move the camera position backward away from the origin to zoom out cleanly
    plotter.camera.position = [p * 1.4 for p in plotter.camera.position]

    # 3. Enable the terrain style AFTER defining the vector (this locks Z-up safely)
    plotter.enable_terrain_style(mouse_wheel_zooms=True)

    plotter.add_axes(interactive=True, color="white")
    plotter.show_grid(
        color="white",
        xtitle="x", ytitle="y", ztitle="z",
        grid=False,
        location="all",
    )

    plotter.open_gif("qm_double_slit_3d.gif")

    # Modulus squared yields float32 density arrays
    prob = (np.abs(sim.psi) ** 2).get()
    grid["density"] = prob.flatten(order="F")

    vol = plotter.add_volume(
        grid, scalars="density", cmap="viridis",
        opacity="sigmoid", clim=[0, 2.5/sim.size**3],
    )
    plotter.add_text("t = 0.000", name="time_label", color="white")

    for frame in range(n_frames):
        for _ in range(substeps_per_frame):
            sim.step(dt)

        KE, PE = sim.getEnergy()

        prob = np.abs(sim.psi) ** 2
        total = np.sum(prob*sim.dx**3) 
        prob = prob.get()
        grid["density"] = prob.flatten(order="F")
        vol.mapper.dataset["density"] = grid["density"]
        
        plotter.add_text(f"t = {sim.time:.3f}  frame {frame}  KE: {KE:.2f}  PE: {PE:.2f}  E: {(KE+PE):.2f}  P: {total:.2f}",
                          name="time_label", color="white")
        plotter.write_frame()

    plotter.close()
    print("Saved animation to qm_double_slit_3d.gif")


if __name__ == "__main__":
    main()