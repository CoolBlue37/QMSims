from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
import numpy as np

STEPS=15
def run(simulator, dt, lenPot, lenPsi, units="Hartree"):
    # 1. Initialize simulation with physically interesting parameters
    # High resolution (500), distinct packet position (-0.6), moving right (momentum = 20)
    auLen = 5.29177210544*10**-11
    auTime = 2.4188843265864*10**-17
    auEnergy = 4.3597447222060*10**-18
    eV=1.602*10**-19

    # 2. Set up the Matplotlib plot
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlim(-simulator.size, simulator.size)
    ax1.set_ylim(lenPsi[0]/simulator.size, lenPsi[1]/simulator.size)
    ax1.set_xlabel("Position (x)")
    ax1.set_ylabel("Wave Amplitude / Probability Density", color='black')

    # 2. CREATE THE RIGHT AXIS (For Potential Barrier Energy Units)
    ax2 = ax1.twinx()
    ax2.set_ylim(lenPot[0], lenPot[1]) # Set limits appropriate for a barrier height of 200
    ax2.set_ylabel("Energy / Potential Barrier Height (arb. units)", color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    # Plot the static potential barrier mapped to the RIGHT axis (ax2)
    ax2.fill_between(simulator.X, simulator.V, color='red', alpha=0.15, label='Potential Barrier V(x)')

    # Line placeholders mapped to the LEFT axis (ax1)
    line_prob, = ax1.plot([], [], color='black', lw=2, label=r'Probability Density $|\psi|^2$')
    line_real, = ax1.plot([], [], color='blue', alpha=0.5, label=r'Real Part $Re(\psi)$')
    v_line, = ax1.plot([], [], color='purple', linestyle='--', lw=1.5, label=r'Expected Position $\langle x \rangle$')
    e_line, = ax2.plot([], [], color='cyan', linestyle='--', lw=1.5, label=r'Expected Energy $\langle H \rangle$')

    # Combine legends from both axes
    lines = [line_prob, line_real, v_line]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')

    # --- Add the text box for tracking metrics ---
    metrics_text = ax1.text(0.02, 0.80, '', transform=ax1.transAxes, fontsize=11,
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    ax1.set_title("Quantum Wave Packet Scattering Simulation")

    # 3. Animation Functions (Using blit=False to ensure stable rendering of everything)
    def init():
        line_prob.set_data([], [])
        line_real.set_data([], [])
        v_line.set_data([], [])
        e_line.set_data([], [])
        metrics_text.set_text('')
        return line_prob, line_real, v_line, e_line, metrics_text

    def update(frame):
        # 1. Evolve (the sim owns time, convergence, and state switching)
        simulator.advance(dt, STEPS)

        # 2. Pull everything the GUI needs in one call
        s = simulator.snapshot()

        # 3. Lines
        line_prob.set_data(simulator.X, s["prob"] * 5)
        line_real.set_data(simulator.X, s["real"])
        v_line.set_data([s["x"], s["x"]], [lenPsi[0]/simulator.size, lenPsi[1]/simulator.size])
        e_line.set_data([-simulator.size, simulator.size], [s["E"], s["E"]])

        # 4. Status: label the time as tau while searching in imaginary time
        searching = s.get("searching", False)
        time_label = r'$\tau$' if searching else 'Time'
        ax1.set_title(
            f"Finding state {s['n_found'] + 1}" if searching
            else "Quantum Wave Packet Scattering Simulation"
        )

        E_unit = 'Ha'
        t_unit = rf'$\tau_0$'
        x_unit = rf'$a_0$'

        E = s["E"]
        t = s["time"]
        x = s["x"]

        if units == "Real":
            E *= auEnergy / eV
            E_unit = 'eV'
            t *= auTime
            t_unit = 's'
            x *= auLen
            x_unit = 'm'

        # 5. Metrics box (unit conversions stay here, since they're display only)
        metrics_text.set_text(
            rf'$\int |\psi|^2 dx$: {s["norm"]:.5f}'
            '\n'
            rf'$\langle E \rangle$: {E:.4e} {E_unit}'
            '    '
            rf'{time_label}: {t:.4e} {t_unit}'
            '\n'
            rf'$\langle X \rangle$: {x:.4e} {x_unit}'
        )

        return line_prob, line_real, v_line, e_line, metrics_text

    # 4. Run Animation
    # Note: blit=False avoids issues with the dual-axis setup layout changing
    ani = FuncAnimation(fig, update, init_func=init, frames=300, interval=20, blit=False)
    plt.show()