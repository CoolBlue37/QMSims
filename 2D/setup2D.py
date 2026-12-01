import numpy as np
from scipy.ndimage import laplace
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

class QM_Sim:
    def __init__(self, size, res, width, potential, initialPos, initialP, initialSpread, mass, noiseThresh):
        self.size = size
        self.res = res
        self.r1, self.r2 = width
        self.potential = potential
        self.initialPos = initialPos
        (self.x_0, self.y_0) = initialPos
        self.initalP = initialP
        (self.px, self.py) = initialP
        self.initialSpread = initialSpread
        (self.kx, self.ky) = initialSpread
        self.mass = mass
        self.noiseThresh = noiseThresh
        self.time = 0

        # Create 2D Meshgrid
        self.xValues, self.yValues = np.meshgrid(
            np.linspace(-self.size, self.size, self.res), 
            np.linspace(-self.size, self.size, self.res)
        )
        self.dx = self.xValues[0][1] - self.xValues[0][0]

        self.V = self.initPot()
        self.Absorber = self.initAbsorber()
        self.psi = self.initVals()

    def initAbsorber(self, strength=50.0, width_frac=0.15):
        edge = self.size * (1 - width_frac)
        dist_x = np.maximum(np.abs(self.xValues) - edge, 0) / (self.size - edge)
        dist_y = np.maximum(np.abs(self.yValues) - edge, 0) / (self.size - edge)
        mask = np.clip(np.maximum(dist_x, dist_y), 0, 1)
        return -1j * strength * mask**2  # imaginary potential = absorption
    
    def doubleSlit(self, X, Y):
        noise = np.random.uniform(0.0, self.noiseThresh, size=self.xValues.shape)
        
        # Physical tuning parameters for the slits (scaled to grid dimensions)
        slit_thickness = 0.03 * self.size  # Thickness of the wall along X
        slit_width = 0.075 * self.size     # Narrow 'a' maximizes diffraction spread
        slit_sep = 0.20 * self.size        # Small 'd' pushes bands further apart
        
        # Define the coordinates for the two open channels
        slit1_center = slit_sep
        slit2_center = -slit_sep
        
        # Construct the physical barrier
        wall = (abs(X) <= slit_thickness)
        openings = (
            (abs(Y - slit1_center) <= slit_width) | 
            (abs(Y - slit2_center) <= slit_width)
        )
        
        # Return the potential grid: potential barrier where the wall stands, except at the openings
        return np.where(wall & ~openings, self.potential, noise)

    def ringPotential(self, X, Y):
        return np.where((X**2 + Y**2 <= (self.r2*self.size)**2) & (X**2 + Y**2 >= self.r1*self.size), 
            0.0, self.potential)
    def QHO(self, X, Y):
        return 1/2*self.potential*(X**2 + Y**2)
    def Linear(self, X, Y):
        return self.potential*self.mass*(X+self.size)
    def HPotential(self, X, Y):   
        # INCREASED EPSILON: A smoother potential prevents RK4 numerical overflow
        eps = 0.35 
        r = np.sqrt(X**2 + Y**2 + eps**2)
        
        # A controlled smooth attracting well
        central_well = -15.0 / r
        
        return np.where((X**2 + Y**2 <= (self.r2*self.size)**2) & (X**2 + Y**2 >= self.r1*self.size), 
                        central_well, -self.potential)
    
    def initPot(self):
        return self.doubleSlit(self.xValues, self.yValues)
    
    def initPsi(self, X, Y):
        x = X - self.x_0
        y = Y - self.y_0
        momentumPart = np.exp((self.px*x + self.py*y)*1j)
        out = (1 / (2 * np.pi * self.kx * self.ky))**0.5 * np.exp(-(x**2/(4*self.kx**2) + y**2/(4*self.ky**2))) * momentumPart
        return out

    def initVals(self):
        return self.initPsi(self.xValues, self.yValues)
    
    def compute_derivative(self, psi_vals):
        L = np.zeros_like(psi_vals)
        L[1:-1, 1:-1] = (
            psi_vals[2:, 1:-1] + psi_vals[:-2, 1:-1] +  # Up + Down
            psi_vals[1:-1, 2:] + psi_vals[1:-1, :-2] -  # Right + Left
            4 * psi_vals[1:-1, 1:-1]
        ) / (self.dx ** 2)
        kinetic = -L / (2 * self.mass)
        potential = self.V * psi_vals
        H_psi = kinetic + potential
        return -1j * H_psi
    
    def step(self, dt):
        self.stepPotential(dt)
        self.stepMomentum(dt)
        self.stepPotential(dt)
        # pass

    def stepPotential(self, dt):
        self.psi *= np.exp(-1j*(self.V+self.Absorber)*dt/2)

    def stepMomentum(self, dt):
        psiK = np.fft.fft2(self.psi)

        freq_rows = np.fft.fftfreq(np.size(psiK, axis=0), d=self.dx)
        freq_cols = np.fft.fftfreq(np.size(psiK, axis=1), d=self.dx)

        kx, ky = np.meshgrid(freq_rows, freq_cols, indexing='ij')

        psiK *= np.exp(-1j*(kx**2 + ky**2)*dt/(2*self.mass))

        self.psi = np.fft.ifft2(psiK)

    def stepRK4(self, dt):
        k1 = self.compute_derivative(self.psi)
        k2 = self.compute_derivative(self.psi + dt * k1 / 2)
        k3 = self.compute_derivative(self.psi + dt * k2 / 2)
        k4 = self.compute_derivative(self.psi + dt * k3)
        self.psi += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    
    def get_energy_expectation(self):
        L = np.zeros_like(self.psi)
        L[1:-1, 1:-1] = (
            self.psi[2:, 1:-1] + self.psi[:-2, 1:-1] +  # Up + Down
            self.psi[1:-1, 2:] + self.psi[1:-1, :-2] -  # Right + Left
            4 * self.psi[1:-1, 1:-1]
        ) / (self.dx ** 2)
        kinetic_part = -L / (2 * self.mass)
        potential_part = self.V * self.psi
        H_psi = kinetic_part + potential_part
        energy_density = np.real(np.conj(self.psi) * H_psi)
        expected_energy = np.sum(energy_density) * self.dx**2
        return expected_energy

# --- CRITICAL FIXED SIMULATION PARAMETERS ---
# Packet size spread increased to 0.18, and shifted off-center with an incoming trajectory
simulator = QM_Sim(size=1.0, res=300, width=(0.3, 0.5), potential=3000, 
                   initialPos=(-0.4, 0), initialP=(40, 0), initialSpread=(0.06, 0.25), mass=1.0, noiseThresh=0)

# 1. CREATE SIDE-BY-SIDE LAYOUT
fig = plt.figure(figsize=(14, 6)) 
gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1], wspace=0.3)

ax1 = fig.add_subplot(gs[0, 0])  
ax2 = fig.add_subplot(gs[0, 1])  

# --- WAVE FUNCTION PLOT ---
ax1.set_xlim(-simulator.size, simulator.size)
ax1.set_ylim(-simulator.size, simulator.size)
ax1.set_xlabel("Position (x)", fontsize=10)
ax1.set_ylabel("Position (y)", fontsize=10)
ax1.set_title("2D Quantum Wave Function", fontsize=12, fontweight='bold', pad=15)
ax1.set_box_aspect(1) 

grid_prob = ax1.imshow(np.zeros_like(simulator.psi.real), 
                       cmap='viridis', extent=[-simulator.size, simulator.size, -simulator.size, simulator.size],
                       origin='lower', vmin=0, vmax=0.35, animated=True)

cax1 = ax1.inset_axes([1.03, 0.0, 0.04, 1.0])
fig.colorbar(grid_prob, cax=cax1, label=r'Probability Density $|\psi|^2$')

# Real-time hardware-blitted text badge overlay
metrics_text = ax1.text(0.02, 0.93, '', transform=ax1.transAxes, fontsize=10, color='white',
                        family='monospace', fontweight='bold', animated=True,
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.6, edgecolor='none'))

# --- POTENTIAL PLOT ---
ax2.set_xlim(-simulator.size, simulator.size)
ax2.set_ylim(-simulator.size, simulator.size)
ax2.set_xlabel("Position (x)", fontsize=10)
ax2.set_ylabel("Position (y)", fontsize=10)
ax2.set_title("Potential Energy $V(x, y)$", fontsize=12, fontweight='bold', pad=15)
ax2.set_box_aspect(1) 

grid_pot = ax2.imshow(simulator.V, 
                      cmap='Reds', extent=[-simulator.size, simulator.size, -simulator.size, simulator.size],
                      origin='lower', vmin=0, vmax=simulator.potential)

cax2 = ax2.inset_axes([1.03, 0.0, 0.04, 1.0])
fig.colorbar(grid_pot, cax=cax2, label='Potential Energy (V)')

plt.tight_layout()

# --- Blitting Initialization ---
def init():
    grid_prob.set_array(np.zeros_like(simulator.psi.real))
    metrics_text.set_text('')
    return grid_prob, metrics_text

# 2. Animation Framework
def update(frame):
    # SMALLER TIME STEP + HIGHER SUBSTEPS = Guarantees strict stability criteria
    dt = 0.0005
    iterations = 5
    for _ in range(iterations):
        simulator.step(dt)
        
    simulator.time += dt*iterations

    prob_density = np.abs(simulator.psi) ** 2
    total_probability = np.sum(prob_density) * simulator.dx**2
    expected_energy = simulator.get_energy_expectation()
    
    # Text string values update smoothly here
    metrics_text.set_text(
        rf'P: {total_probability:.5f} | <E>: {expected_energy:.2f}'
        '\n'
        rf'Time: {simulator.time:.3f}    Frame: {frame}'
        )
    
    grid_prob.set_array(prob_density)
    return grid_prob, metrics_text

# Execute Animation with hardware blitting active
ani = FuncAnimation(fig, update, init_func=init, frames=400, interval=1, blit=True)
plt.show()