from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
import numpy as np

STEPS = 10


def run(simulator, dt, lenPot, lenPsi, units="Hartree", frames=400, interval=20):
    """Animate a 2D simulation. Matplotlib receives CPU arrays only."""
    au_len = 5.29177210544e-11
    au_time = 2.4188843265864e-17
    au_energy = 4.3597447222060e-18
    electron_volt = 1.602176634e-19

    fig, (ax_prob, ax_real, ax_pot) = plt.subplots(
        1, 3, figsize=(16, 6), constrained_layout=True
    )
    extent = [-simulator.size, simulator.size, -simulator.size, simulator.size]

    for ax in (ax_prob, ax_real, ax_pot):
        ax.set_xlim(-simulator.size, simulator.size)
        ax.set_ylim(-simulator.size, simulator.size)
        ax.set_xlabel("Position (x)")
        ax.set_ylabel("Position (y)")
        ax.set_aspect("equal")

    ax_prob.set_title(r"Probability density $|\psi(x,y)|^2$")
    ax_real.set_title(r"Real part $\mathrm{Re}(\psi)$")
    ax_pot.set_title(r"Potential energy $V(x,y)$")

    s0 = simulator.snapshot()
    prob_image = ax_prob.imshow(
        s0["prob"], extent=extent, origin="lower", cmap="viridis",
        interpolation="nearest", animated=True
    )
    real_image = ax_real.imshow(
        s0["real"], extent=extent, origin="lower", cmap="RdBu_r",
        vmin=lenPsi[0], vmax=lenPsi[1], interpolation="nearest", animated=True
    )
    pot_image = ax_pot.imshow(
        s0["potential"], extent=extent, origin="lower", cmap="Reds",
        vmin=lenPot[0], vmax=lenPot[1], interpolation="nearest"
    )

    fig.colorbar(prob_image, ax=ax_prob, label=r"$|\psi|^2$")
    fig.colorbar(real_image, ax=ax_real, label=r"$\mathrm{Re}(\psi)$")
    fig.colorbar(pot_image, ax=ax_pot, label="Potential energy")

    marker, = ax_prob.plot([], [], "x", color="white", markersize=9,
                           markeredgewidth=2, linestyle="none")
    metrics = fig.text(
        0.02, 0.98, "", va="top",
        fontsize=9, color="white", family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="black",
                  alpha=0.65, edgecolor="none")
    )

    def init():
        metrics.set_text("")
        marker.set_data([], [])
        return prob_image, real_image, marker, metrics

    def update(frame):
        simulator.advance(dt, STEPS)
        s = simulator.snapshot()
        prob_image.set_data(s["prob"])
        real_image.set_data(s["real"])
        pmax = float(np.max(s["prob"]))
        prob_image.set_clim(0.0, pmax if pmax > 0 else 1.0)
        marker.set_data([s["x"]], [s["y"]])

        E, t, x, y = s["E"], s["time"], s["x"], s["y"]
        e_unit, t_unit, x_unit = "Ha", r"$\tau_0$", r"$a_0$"
        if units.lower() in ("real", "si"):
            E *= au_energy / electron_volt
            t *= au_time
            x *= au_len
            y *= au_len
            e_unit, t_unit, x_unit = "eV", "s", "m"

        metrics.set_text(
            rf"$\iint|\psi|^2 dxdy$: {s['norm']:.6f}" "\n"
            rf"$\langle E\rangle$: {E:.5e} {e_unit}" "\n"
            rf"Time: {t:.5e} {t_unit}" "\n"
            rf"$\langle x\rangle$: {x:.5e} {x_unit}" "\n"
            rf"$\langle y\rangle$: {y:.5e} {x_unit}" "\n"
            f"Frame: {frame}"
        )
        return prob_image, real_image, marker, metrics

    animation = FuncAnimation(
        fig, update, init_func=init, frames=frames,
        interval=interval, blit=False
    )
    plt.show()
    return animation
