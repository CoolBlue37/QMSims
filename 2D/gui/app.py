from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np

STEPS = 10


def run(simulator, dt, lenPot, lenPsi, units="Hartree", frames=400, interval=20, scrollLower=False):
    """Animate a 2D simulation. Matplotlib receives CPU arrays only."""
    au_len = 5.29177210544e-11
    au_time = 2.4188843265864e-17
    au_energy = 4.3597447222060e-18
    electron_volt = 1.602176634e-19

    fig, (ax_prob, ax_real, ax_pot) = plt.subplots(
        1, 3, figsize=(16, 6), constrained_layout=True
    )
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.82))   # reserve top strip
    ax_txt = fig.add_axes((0.0, 0.82, 0.3, 0.18))             # top-left text axes
    ax_txt.axis("off")
    extent = [-simulator.size[0], simulator.size[0], -simulator.size[1], simulator.size[1]]

    for ax in (ax_prob, ax_real, ax_pot):
        ax.set_xlim(-simulator.size[0], simulator.size[0])
        ax.set_ylim(-simulator.size[1], simulator.size[1])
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

    metrics = ax_txt.text(
        0.02, 0.98, "", va="top", ha="left",
        transform=ax_txt.transAxes,
        fontsize=9, color="white", family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="black",
                alpha=0.65, edgecolor="none"),
        animated=True,
    )

    if (scrollLower):
        simulator.eigenId=0
        simulator.load_state(0)

        def next(event):
            simulator.eigenId=min(simulator.eigenId+1, len(simulator.lower)-1)
            simulator.load_state(simulator.eigenId)

        def prev(event):
            simulator.eigenId=max(simulator.eigenId-1, 0)
            simulator.load_state(simulator.eigenId)

        axprev = fig.add_axes((0.7, 0.05, 0.1, 0.075))
        axnext = fig.add_axes((0.81, 0.05, 0.1, 0.075))
        bnext = Button(axnext, 'Next')
        bnext.on_clicked(next)
        bprev = Button(axprev, 'Previous')
        bprev.on_clicked(prev)

    CLIM_EVERY = 30   # frames between color-limit updates

    def init():
        metrics.set_text("")
        marker.set_data([], [])
        return prob_image, real_image, marker, metrics

    def update(frame):
        simulator.advance(dt, STEPS)
        s = simulator.snapshot()   # ideally: snapshot(include_potential=False)
        prob_image.set_data(s["prob"])
        real_image.set_data(s["real"])
        marker.set_data([s["x"]], [s["y"]])

        if frame % CLIM_EVERY == 0:
            pmax = float(np.max(s["prob"]))
            prob_image.set_clim(0.0, pmax if pmax > 0 else 1.0)
            real_image.set_clim(-pmax**0.5, pmax**0.5)
            fig.canvas.draw_idle()   # refresh colorbar; blit cache is rebuilt after

        E, t, x, y = s["E"], s["time"], s["x"], s["y"]
        e_unit, t_unit, x_unit = "Ha", "τ₀", "a₀"
        if units.lower() in ("real", "si"):
            E *= au_energy / electron_volt
            t *= au_time
            x *= au_len
            y *= au_len
            e_unit, t_unit, x_unit = "eV", "s", "m"

        metrics.set_text(
            f"∬|ψ|²: {s['norm']:.6f}\n"
            f"<E>: {E:.5e} {e_unit}\n"
            f"t: {t:.5e} {t_unit}\n"
            f"<x>: {x:.5e} {x_unit}\n"
            f"<y>: {y:.5e} {x_unit}\n"
            f"Frame: {frame}"
        )
        return prob_image, real_image, marker, metrics

    animation = FuncAnimation(
        fig, update, init_func=init, frames=frames,
        interval=interval, blit=True, cache_frame_data=False
    )
    plt.show()
    return animation
