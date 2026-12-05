"""PyVista volume-rendering GUI for the scalar 3D QMSims simulator.

The interface follows the 2D GUI's ``run(simulator, dt, ...)`` entry point,
while using the Pauli GUI's PyVista-based 3D rendering approach. Numerical
arrays are transferred to CPU only for visualization; propagation remains
inside the simulator's NumPy/CuPy backend.

Install with: ``pip install pyvista vtk``
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from core.backend import to_cpu

from vtk.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkRenderingCore import (
    vtkActor2D,
    vtkPolyDataMapper2D,
)
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray

from pathlib import Path

pv.global_theme.font.family = "courier"

def apply_custom_font(plotter, font_path):
    font_path = str(Path(font_path).resolve(strict=True))

    def apply(prop):
        if prop is None:
            return

        prop.SetFontFamily(4)  # VTK_FONT_FILE
        prop.SetFontFile(font_path)

    # Regular text actors
    for actor in plotter.actors.values():
        if hasattr(actor, "GetTextProperty"):
            apply(actor.GetTextProperty())

    # Scalar bars
    for bar in plotter.scalar_bars.values():
        apply(bar.GetTitleTextProperty())
        apply(bar.GetLabelTextProperty())

    plotter.render()

def update_vtk_array(grid, name, values):
    vtk_array = grid.GetPointData().GetArray(name)
    if vtk_array is None:
        return

    target = vtk_to_numpy(vtk_array)
    source = np.asarray(values).ravel(order="F")

    target[:] = source
    vtk_array.Modified()

    grid.Modified()


def _volume_data(simulator):
    """Return full-volume visualization arrays as CPU NumPy arrays."""
    xp = simulator.xp
    psi = simulator.psi
    probability = to_cpu(xp.abs(psi) ** 2).astype(np.float32, copy=False)
    real = to_cpu(xp.real(psi)).astype(np.float32, copy=False)
    potential = to_cpu(xp.real(simulator.V)).astype(np.float32, copy=False)
    return probability, real, potential


def _metrics(simulator, units):
    au_len = 5.29177210544e-11
    au_time = 2.4188843265864e-17
    au_energy = 4.3597447222060e-18
    electron_volt = 1.602176634e-19

    norm = simulator.norm()
    energy = simulator.get_energy_expectation()
    position = simulator.expectation_position()
    time = float(np.real(simulator.time))

    if str(units).lower() in ("si", "real"):
        energy = energy * au_energy / electron_volt
        position = tuple(v * au_len for v in position)
        time *= au_time
        e_unit, x_unit, t_unit = "eV", "m", "s"
    else:
        e_unit, x_unit, t_unit = "Ha", "a₀", "a.u."

    return (
        f"QMSims 3D:\n"
        f"Norm: {norm:.8f}    t = {time:.5e} {t_unit}    <E>: {energy:.5e} {e_unit}\n"
        f"<r>: ({position[0]:.4e}, {position[1]:.4e}, "
        f"{position[2]:.4e}) {x_unit}"
    )


def run(
    simulator,
    dt,
    lenPot=None,
    lenPsi=None,
    units="Hartree",
    frames=400,
    interval=30,
    scrollLower=False,
    steps=5,
    verbose=False,
):
    """Open an interactive PyVista 3D view and animate ``simulator``.

    Parameters
    ----------
    simulator:
        A ``QMSim3D`` instance.
    dt:
        Time increment passed to ``simulator.advance``.
    lenPot, lenPsi:
        Accepted for compatibility with the 2D GUI. Volume color limits are
        determined from the actual 3D data instead.
    units:
        ``"Hartree"`` for atomic units or ``"SI"`` for display conversion.
    frames:
        Maximum number of timer callbacks (not a fixed simulation duration).
    interval:
        Animation timer interval in milliseconds.
    scrollLower:
        Accepted for compatibility; eigenstate navigation is not currently
        exposed by the scalar 3D GUI.
    steps:
        Number of simulation steps per animation callback.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if interval < 1:
        raise ValueError("interval must be >= 1 ms")

    nx, ny, nz = simulator.res
    dx, dy, dz = (float(to_cpu(v)) for v in simulator.dX)
    x0, y0, z0 = (-simulator.size[0], -simulator.size[1], -simulator.size[2])

    probability, real, potential = _volume_data(simulator)

    # VTK stores x as the fastest-varying index. For an (nx, ny, nz)
    # NumPy array this corresponds to Fortran-order flattening.
    grid = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=(dx, dy, dz),
        origin=(x0, y0, z0),
    )
    grid.point_data["probability"] = probability.ravel(order="F")
    grid.point_data["real"] = real.ravel(order="F")
    grid.point_data["potential"] = potential.ravel(order="F")

    pmax = max(float(np.nanmax(probability)), 1e-12)
    p = pv.Plotter(window_size=(1440, 900), title="QMSims · 3D Quantum Simulator")

    def add_top_right_checkbox(callback, label, y, size=24):
        width, height = p.window_size

        x = width - size - 20

        p.add_checkbox_button_widget(
            callback,
            value=False,
            position=(x, height - y - size),
            size=size,
            color_on="#4f91c8",
            color_off="#718096",
            background_color="#26364b",
        )

        p.add_text(
            label,
            position=(x - 150, height - y - size + 5),
            font_size=10,
            color="white",
            font="courier"
        )

    p.set_background("#05080B", top="#101720")
    p.add_axes(line_width=2, color="white")
    p.show_bounds(
        grid="back", location="outer", all_edges=True,
        color="#aebdce", xtitle="x", ytitle="y", ztitle="z",
        fmt="%.2f", font_size=10,
    )

    volume = p.add_volume(
        grid,
        scalars="probability",
        cmap="inferno",
        clim=(lenPsi[0]/(-x0*y0*z0), lenPsi[1]/(-x0*y0*z0)),
        opacity="sigmoid",
        opacity_unit_distance=max(dx, dy, dz) * 3.0,
        shade=False,
        blending="composite",
        scalar_bar_args={
            "title": "Probability density |ψ|²",
            "font_family": "courier",
            "color": "white",
            "vertical": True,
            "position_x": 0.88,
            "position_y": 0.18,
            "height": 0.62,
            "width": 0.08,
            "bold": True,
            "italic": False,
            "shadow": True,
            "use_opacity": False,
        },
    )

    pv.global_theme.allow_empty_mesh = True

    # Three interactive orthogonal cut planes expose the internal structure
    # without reducing the main view to a collection of 2D plots.
    center = (0.0, 0.0, 0.0)
    slice_actors = {}

    def make_slice(axis, value):
        origin = list(center)
        origin[axis] = float(value)
        normals = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        mesh = grid.slice(normal=normals[axis], origin=origin)
        name = f"slice-{axis}"
        if name in slice_actors:
            p.remove_actor(slice_actors[name], render=False)
        slice_actors[name] = p.add_mesh(
            mesh,
            scalars="probability",
            cmap="inferno",
            clim=(lenPsi[0]/(-x0*y0*z0), lenPsi[1]/(-x0*y0*z0)),
            opacity=0.3,
            show_scalar_bar=False,
            lighting=False,
            name=name,
        )
        return mesh

    slice_values = [0.0, 0.0, 0.0]
    for axis in range(3):
        make_slice(axis, slice_values[axis])

    # Potential contours are optional: useful for seeing the confining
    # geometry, but hidden initially to keep the probability volume legible.
    potential_actor = None
    finite_potential = potential[np.isfinite(potential)]
    if finite_potential.size and float(np.max(finite_potential)) > float(np.min(finite_potential)):
        levels = np.linspace(
            float(np.min(finite_potential)),
            float(np.max(finite_potential)),
            7,
        )[1:-1]
        try:
            contours = grid.contour(isosurfaces=levels, scalars="potential")
            if contours.n_points:
                potential_actor = p.add_mesh(
                    contours, scalars="potential", cmap="viridis",
                    opacity=0.22, line_width=1, show_scalar_bar=False,
                    name="potential-contours",
                )
                potential_actor.SetVisibility(False)
        except Exception:
            potential_actor = None

    metrics_actor = p.add_text(
        _metrics(simulator, units),
        position="upper_left",
        font_size=11,
        color="white",
        font="courier",
        shadow=True,
        name="simulation-metrics",
        viewport=False,
    )

    state = {
        "paused": False,
        "frame": 0,
        "show_slices": False,
        "show_potential": False,
        "closed": False,
        "hide_volume": False,
    }

    def update_metrics():
        metrics_actor.SetText(2, _metrics(simulator, units))

    def refresh_volume():
        density = np.abs(to_cpu(simulator.psi)) ** 2

        update_vtk_array(grid, "probability", density)

        volume.visibility = not state["hide_volume"]

        volume.mapper.SetInputData(grid)
        volume.mapper.Update()
        volume.mapper.Modified()

    def refresh_slices():
        if not state["show_slices"]: return
        for axis in range(3):
            make_slice(axis, slice_values[axis])

    def set_slice(axis, value):
        slice_values[axis] = float(value)
        make_slice(axis, value)
        slice_actors[f"slice-{axis}"].SetVisibility(state["show_slices"])
        p.render()

    slider_specs = [
        ("X slice", (-simulator.size[0], simulator.size[0]), 0.175, 0.375),
        ("Y slice", (-simulator.size[1], simulator.size[1]), 0.4, 0.6),
        ("Z slice", (-simulator.size[2], simulator.size[2]), 0.625, 0.825),
    ]
    for axis, (label, bounds, left, right) in enumerate(slider_specs):
        p.add_slider_widget(
            lambda value, a=axis: set_slice(a, value),
            bounds,
            value=0.0,
            title=label,
            pointa=(left, 0.08),
            pointb=(right, 0.08),
            style="modern",
            color="#e5edf7",
            title_height=0.025,
            slider_width=0.018,
            tube_width=0.006,
        )

    def toggle_pause(value):
        state["paused"] = bool(value)

    def toggle_volume(value):
        state["hide_volume"] = bool(value)

    def toggle_slices(value):
        state["show_slices"] = bool(value)
        for actor in slice_actors.values():
            actor.SetVisibility(state["show_slices"])
        p.render()

    if potential_actor is not None:
        def toggle_potential(value):
            state["show_potential"] = bool(value)
            potential_actor.SetVisibility(state["show_potential"])
            p.render()

        add_top_right_checkbox(toggle_potential, "Potential", 70)

    add_top_right_checkbox(toggle_slices, "Slices", 100)
    add_top_right_checkbox(toggle_volume, "Hide Volume", 130)

    def toggle_pause_key():
        state["paused"] = not state["paused"]

    p.add_key_event("space", toggle_pause_key)
    p.add_key_event("r", p.reset_camera)

    def tick(step):
        if verbose: print("tick entered:", step, flush=True)

        try:
            simulator.advance(dt, steps=3)
            if verbose: print("advance done", flush=True)

            update_metrics()
            if verbose: print("metrics done", flush=True)

            refresh_volume()
            if verbose: print("volume done", flush=True)

            refresh_slices()
            if verbose: print("slices done", flush=True)

            p.render()
            if verbose: print("render done", flush=True)

        except Exception:
            import traceback
            traceback.print_exc()

    p.iren.initialize()

    p.add_timer_event(
        max_steps=max(1, int(frames)),
        duration=int(interval),
        callback=tick,
    )

    p.camera_position = "iso"
    p.enable_terrain_style(mouse_wheel_zooms=True)
    p.reset_camera()
    # font_path = Path(__file__).parent / "fonts" / "SynteticAsrocuus.otf"

    # apply_custom_font(p, font_path)
    try:
        p.show()
    finally:
        state["closed"] = True
        p.close()
    return p


__all__ = ["run"]
