"""PyVista volume-rendering GUI for the scalar 3D QMSims simulator.

The interface follows the 2D GUI's ``run(simulator, dt, ...)`` entry point,
while using the Pauli GUI's PyVista-based 3D rendering approach. Numerical
arrays are transferred to CPU only for visualization; propagation remains
inside the simulator's NumPy/CuPy backend.

Install with: ``pip install pyvista vtk matplotlib``

Keys: space = pause, r = reset camera, a = rescale color range to current data.
"""
from __future__ import annotations

import traceback
import warnings
from pathlib import Path
import time

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from vtk.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
from vtkmodules.vtkRenderingCore import vtkColorTransferFunction
import vtk

from core.backend import to_cpu

pv.global_theme.allow_empty_mesh = True
pv.global_theme.font.family = "courier"

warnings.filterwarnings("ignore", module="pyvista")
vtk.vtkObject.GlobalWarningDisplayOff()

# --------------------------------------------------------------------------
# Visual tuning
# --------------------------------------------------------------------------
CLIP_FRACTION = 0.5        # initial value; |psi|^2 range tops out at this fraction of the reference peak
                            # (Re(psi) uses sqrt of it, i.e. the same cut in amplitude). Live slider.
OPACITY_GAIN = 0.8          # max per-sample opacity
OPACITY_MIDPOINT = 0.5      # where the opacity sigmoid crosses 50% (0..1 of the color range)
OPACITY_SHARPNESS = 10.0    # higher = crisper cloud edges, lower = softer/blurrier
N_TF_POINTS = 64

FIELDS = {
    "probability": {
        "cmap": "inferno",
        "signed": False,
        "title": "Probability density |psi|^2",
    },
    "real": {
        "cmap": "coolwarm",
        "signed": True,
        "title": "Real wavefunction Re(psi)",
    },
}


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


def _volume_data(simulator, s=2):
    """Return full-volume visualization arrays as CPU NumPy arrays.

    s=0 or 1 selects one spinor component, s=2 gives total density.
    """
    xp = simulator.xp
    psi = simulator.psi

    if s == 2:
        density = xp.sum(xp.abs(psi) ** 2, axis=-1)
        comp = psi[..., 0]  # "real" has no two-component total
    else:
        comp = psi[..., s]
        density = xp.abs(comp) ** 2

    probability = to_cpu(density).astype(np.float32, copy=False)
    real = to_cpu(xp.real(comp)).astype(np.float32, copy=False)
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
        e_unit, x_unit, t_unit = "Ha", "au", "aut"

    return (
        f"QMSims 3D:\n"
        f"Norm: {norm:.8f}    t = {time:.5e} {t_unit}    <E>: {energy:.5e} {e_unit}\n"
        f"<r>: ({position[0]:.4e}, {position[1]:.4e}, "
        f"{position[2]:.4e}) {x_unit}"
    )


def _sigmoid01(x):
    """Sigmoid rescaled so that 0 -> 0 and 1 -> 1 exactly."""
    def s(v):
        return 1.0 / (1.0 + np.exp(-OPACITY_SHARPNESS * (v - OPACITY_MIDPOINT)))
    s0, s1 = s(0.0), s(1.0)
    return float((s(x) - s0) / (s1 - s0))


def _build_transfer_functions(cmap_name, clim, signed):
    """Color + opacity transfer functions over the data range ``clim``.

    VTK volume rendering reads these from the vtkVolumeProperty, in data
    units. They must be rebuilt whenever the displayed field or its range
    changes. Opacity is exactly zero at the low end (or at zero for signed
    data) so that near-zero voxels, which are black in inferno, do not
    accumulate into an opaque black box.
    """
    lo, hi = float(clim[0]), float(clim[1])
    if hi <= lo:
        hi = lo + 1e-12

    cmap = colormaps[cmap_name]
    ctf = vtkColorTransferFunction()
    otf = vtkPiecewiseFunction()

    for i in range(N_TF_POINTS + 1):
        t = i / N_TF_POINTS
        value = lo + t * (hi - lo)

        r, g, b, _ = cmap(t)
        ctf.AddRGBPoint(value, r, g, b)

        a = abs(2.0 * t - 1.0) if signed else t
        otf.AddPoint(value, OPACITY_GAIN * _sigmoid01(a))

    return ctf, otf


def run(
    simulator,
    dt,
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
        Paused ticks still count toward this limit.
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
    xp = simulator.xp

    state = {
        "paused": False,
        "show_slices": False,
        "show_potential": False,
        "closed": False,
        "hide_volume": False,
        "show_real": False,
        "clip": float(CLIP_FRACTION),
        "show_up": True,
        "show_down": False,
    }

    def active():
        return "real" if state["show_real"] else "probability"

    if scrollLower and len(simulator.lower) == 0:
        raise IndexError("Simulator Object has no eigenstates in .lower, run find_states or load_states first.")

    if scrollLower:
        simulator.load_state(0)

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

    # Fixed reference scales for color limits. Re-capturing them every frame
    # makes the colors pulse as the packet spreads; press "a" to rescale.
    pmax = max(float(np.nanmax(probability)), 1e-12)
    ref = {"probability": pmax, "real": float(np.sqrt(pmax))}

    def get_clim(field):
        if field == "real":
            r = float(np.sqrt(state["clip"])) * ref["real"]
            return (-r, r)
        return (0.0, state["clip"] * ref["probability"])

    p = pv.Plotter(window_size=(1440, 900), title="QMSims · 3D Quantum Simulator")

    def add_top_right_checkbox(callback, label, y, xInt=0, size=24, init=False):
        width, height = p.window_size

        x = width - size - 20 - xInt*220

        p.add_checkbox_button_widget(
            callback,
            value=init,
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
            font="courier",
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
        clim=get_clim("probability"),
        opacity="linear",  # replaced by our own transfer function below
        opacity_unit_distance=max(dx, dy, dz) * 3.0,
        shade=False,
        blending="composite",
        scalar_bar_args={
            "title": FIELDS["probability"]["title"],
            "font_family": "courier",
            "color": "white",
            "vertical": True,
            "position_x": 0.88,
            "position_y": 0.18,
            "height": 0.62,
            "width": 0.08,
            "bold": True,
            "italic": False,
            "use_opacity": False,
        },
    )
    # The only scalar bar that exists at this point is the volume's.
    # (pv.Volume has no .scalar_bar attribute; the bar lives on the plotter.)
    volume_bar = next(iter(p.scalar_bars.values()), None)

    # ----------------------------------------------------------------------
    # Slices (created hidden; geometry rebuilt in place only while visible)
    # ----------------------------------------------------------------------
    normals = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    # Offset by half a cell: a cut plane exactly through grid nodes gives
    # coplanar / degenerate triangles.
    slice_values = [0.5 * dx, 0.5 * dy, 0.5 * dz]
    slice_meshes = [None, None, None]
    slice_actors = {}

    def update_slice(axis):
        origin = [0.0, 0.0, 0.0]
        origin[axis] = float(slice_values[axis])
        new = grid.slice(normal=normals[axis], origin=origin)

        if slice_meshes[axis] is None:
            slice_meshes[axis] = new
            slice_actors[axis] = p.add_mesh(
                new,
                scalars=active(),
                cmap="inferno",
                opacity=0.3,
                show_scalar_bar=False,
                lighting=False,
                name=f"slice-{axis}",
                reset_camera=False,
                render=False,
            )
            slice_actors[axis].SetVisibility(False)
        else:
            slice_meshes[axis].copy_from(new)

        slice_actors[axis].SetVisibility(state["show_slices"])

    for axis in range(3):
        update_slice(axis)

    def refresh_slices():
        if not state["show_slices"]:
            return
        for axis in range(3):
            update_slice(axis)

    # ----------------------------------------------------------------------
    # Field / color handling
    # ----------------------------------------------------------------------
    def select_array():
        """(Re)select the displayed array; cheap, safe to call every frame."""
        mapper = volume.mapper
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectScalarArray(active())
        mapper.SetArrayAccessMode(1)  # by name

    def apply_visualization_settings():
        field = active()
        cfg = FIELDS[field]
        clim = get_clim(field)

        select_array()

        ctf, otf = _build_transfer_functions(cfg["cmap"], clim, cfg["signed"])
        volume.prop.SetColor(ctf)
        volume.prop.SetScalarOpacity(otf)

        lut = pv.LookupTable(cmap=cfg["cmap"], n_values=256)
        lut.scalar_range = clim

        if volume_bar is not None:
            try:
                volume_bar.SetLookupTable(lut)
                volume_bar.SetTitle(cfg["title"])
            except Exception:
                if verbose:
                    traceback.print_exc()

        for actor in slice_actors.values():
            m = actor.mapper
            m.SetScalarModeToUsePointFieldData()
            m.SelectColorArray(field)
            m.SetLookupTable(lut)
            m.SetScalarRange(*clim)

        volume.mapper.Modified()

    def refresh_volume():
        """Push the displayed field from the simulator into the VTK grid."""
        field = active()
        u, d = state["show_up"], state["show_down"]
        psi = simulator.psi

        s = 1

        if u or d:
            if state["hide_volume"]: toggle_volume(False)
            if u and d: s = 2; field = "probability"
            elif u and not d: s = 0
            else: s = 1
        else: toggle_volume(True)

        values = xp.real(psi[..., s]) if field == "real" else (xp.sum(xp.abs(psi) ** 2, axis=-1) if s == 2 else xp.abs(psi[..., s])**2)
        update_vtk_array(grid, field, to_cpu(values))

        # The mapper can end up holding a stale copy of the dataset, so
        # re-point it at the live grid and reselect the array.
        volume.mapper.SetInputData(grid)
        select_array()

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
                    reset_camera=False, render=False,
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
        name="simulation-metrics",
        viewport=False,
    )

    def update_metrics():
        metrics_actor.SetText(2, _metrics(simulator, units))

    apply_visualization_settings()

    # ----------------------------------------------------------------------
    # Widgets
    # ----------------------------------------------------------------------
    def set_slice(axis, value):
        slice_values[axis] = float(value)
        update_slice(axis)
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
            value=slice_values[axis],
            title=label,
            pointa=(left, 0.08),
            pointb=(right, 0.08),
            style="modern",
            color="#e5edf7",
            title_height=0.025,
            slider_width=0.018,
            tube_width=0.006,
        )

    def set_clip(value):
        state["clip"] = float(10.0 ** value)
        apply_visualization_settings()
        p.render()

    p.add_slider_widget(
        set_clip,
        (-3.0, 1.0),
        value=float(np.log10(CLIP_FRACTION)),
        title="log10 clip",
        pointa=(0.1, 0.2),
        pointb=(0.1, 0.8),
        style="modern",
        color="#e5edf7",
        title_height=0.025,
        slider_width=0.018,
        tube_width=0.006,
        fmt="%.2f",
    )

    if scrollLower:
        def set_func(value, widget):
            int_val = int(round(value))
            widget.GetSliderRepresentation().SetValue(int_val)

            simulator.load_state(int_val - 1)

            # Update immediately so it works while paused.
            update_metrics()
            refresh_volume()
            refresh_slices()
            p.render()

        p.add_slider_widget(
            set_func,
            (1, len(simulator.lower)),
            value=1,
            style="modern",
            color="#e5edf7",
            slider_width=0.018,
            tube_width=0.006,
            pointa=(0.8, 0.15),
            pointb=(0.8, 0.85),
            fmt="%.0f",
            pass_widget=True,
        )

    def toggle_volume(value):
        state["hide_volume"] = bool(value)
        volume.SetVisibility(not state["hide_volume"])
        p.render()

    def toggle_slices(value):
        state["show_slices"] = bool(value)

        if state["show_slices"]:
            refresh_slices()
        else:
            for actor in slice_actors.values():
                actor.SetVisibility(False)

        p.render()

    def toggle_real(value):
        state["show_real"] = bool(value)
        if (state["show_up"] and state["show_down"]): state["show_real"] = False
        refresh_volume()               # load the newly selected field
        apply_visualization_settings()
        refresh_slices()
        p.render()

    if potential_actor is not None:
        def toggle_potential(value):
            state["show_potential"] = bool(value)
            potential_actor.SetVisibility(state["show_potential"])
            p.render()

        add_top_right_checkbox(toggle_potential, "Potential", 70, 0)

    def toggle_spin_up(value):
        state["show_up"] = bool(value)

    def toggle_spin_down(value):
            state["show_down"] = bool(value)

    add_top_right_checkbox(toggle_volume, "Hide Volume", 70, 1)
    add_top_right_checkbox(toggle_slices, "Slices", 100, 1)
    add_top_right_checkbox(toggle_real, "Real Part", 100, 0)
    add_top_right_checkbox(toggle_spin_up, "Spin Up", 130, 1, init=True)
    add_top_right_checkbox(toggle_spin_down, "Spin Down", 130, 0)

    def toggle_pause_key():
        state["paused"] = not state["paused"]

    def rescale_key():
        field = active()
        values = grid.point_data[field]
        if field == "real":
            ref["real"] = max(float(np.max(np.abs(values))), 1e-12)
        else:
            ref["probability"] = max(float(np.max(values)), 1e-12)
        apply_visualization_settings()
        p.render()

    p.add_key_event("space", toggle_pause_key)
    p.add_key_event("r", p.reset_camera)
    p.add_key_event("a", rescale_key)

    def tick(step):
        if state["closed"] or state["paused"]:
            return

        if verbose:
            print("tick entered:", step, flush=True)

        try:
            start = time.perf_counter()
            simulator.advance(dt, steps=steps)
            end = time.perf_counter()

            # print(f"Elapsed time: {end - start:.4f} seconds")
            update_metrics()
            refresh_volume()
            refresh_slices()
            p.render()
        except Exception:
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