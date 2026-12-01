import warnings
warnings.filterwarnings("ignore")

import vtk
vtk.vtkObject.GlobalWarningDisplayOff()

import time
import queue
import threading
import math
from collections import deque
import tkinter as tk
from tkinter import ttk

import cupy as cp
import numpy as np
import pyvista as pv

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from qm_sim import (
    QM_Sim_3D, taper_field_fn, uniform_field, uniform_a_symmetric,
    uniform_a_landau_x, uniform_a_landau_y, stern_gerlach_field,
    stern_gerlach_a_field, stern_gerlach_a_field_2, LightWaveB, 
    LightWaveA, HAtomE
)

# Global thread-safe configuration state
sim_lock = threading.Lock()

config = {
    "paused": False,
    "restart_requested": True,
    "purge_graph": False,
    "px": 0.0,
    "py": 0.0,
    "pz": 0.0,
    "kx": 0.316,
    "ky": 0.316,
    "kz": 0.316,
    "pos_x": 0.0,
    "pos_y": 0.0,
    "pos_z": 0.0,
    "e": 1.0,
    "mu": 0,
    "b0_z": 10.0,       # Uniform B-field magnitude along Z
    "b_grad": 10.0,     # Stern-Gerlach field gradient (dB/dz)
    "show_b_field": False,
    "show_a_field": False,
    "res_x": 64,
    "res_y": 128,
    "res_z": 64,
    "spin_choice": "Spin Up (+Z)",
    "a_field_idx": 5,
    "mode": 0
}

GAUGE_NAMES = [
    "Uniform (Symmetric Gauge)",
    "Uniform (Landau Gauge X)",
    "Uniform (Landau Gauge Y)",
    "Stern-Gerlach A1 Gauge",
    "Stern-Gerlach A2 Gauge",
    "Light Wave"
]

SPIN_PRESETS = {
    "Superposition": cp.array([1/math.sqrt(2), (1+1j)/2], dtype=cp.complex64),
    "Spin Up (+Z)": cp.array([1.0, 0.0], dtype=cp.complex64),
    "Spin Down (-Z)": cp.array([0.0, 1.0], dtype=cp.complex64),
    "Spin Plus X (+X)": cp.array([1/math.sqrt(2), 1/math.sqrt(2)], dtype=cp.complex64),
    "Spin Minus Y (-X)": cp.array([1/math.sqrt(2), -1/math.sqrt(2)], dtype=cp.complex64),
    "Spin Plus Y (+Y)": cp.array([1/math.sqrt(2), 1j/math.sqrt(2)], dtype=cp.complex64),
    "Spin Minus Y (-Y)": cp.array([1/math.sqrt(2), -1j/math.sqrt(2)], dtype=cp.complex64),
}

MODE_NAMES = [
    "Total Density (|psi_0|^2 + |psi_1|^2)", 
    "Spin Up (|psi_0|^2)", 
    "Spin Down (|psi_1|^2)"
]

def build_field_functions(a_idx, size, b0_z, b_grad):
    if a_idx == 0:
        b_fn = taper_field_fn(uniform_field(B0=(0,0,b0_z)), size[0], size[1], size[2], 0.1)
        a_fn = taper_field_fn(uniform_a_symmetric(B0=(0,0,b0_z)), size[0], size[1], size[2], 0.1)
    elif a_idx == 1:
        b_fn = taper_field_fn(uniform_field(B0=(0,0,b0_z)), size[0], size[1], size[2], 0.1)
        a_fn = taper_field_fn(uniform_a_landau_x(B0=(0,0,b0_z)), size[0], size[1], size[2], 0.1)
    elif a_idx == 2:
        b_fn = taper_field_fn(uniform_field(B0=(0,0,b0_z)), size[0], size[1], size[2], 0.1)
        a_fn = taper_field_fn(uniform_a_landau_y(B0=(0,0,b0_z)), size[0], size[1], size[2], 0.1)
    elif a_idx == 3:
        b_fn = taper_field_fn(stern_gerlach_field(gradient=b_grad, B0=b0_z), size[0], size[1], size[2], 0.1)
        a_fn = taper_field_fn(stern_gerlach_a_field(gradient=b_grad, B0=b0_z), size[0], size[1], size[2], 0.1)
    elif a_idx == 4:
        b_fn = taper_field_fn(stern_gerlach_field(gradient=b_grad, B0=b0_z), size[0], size[1], size[2], 0.1)
        a_fn = taper_field_fn(stern_gerlach_a_field_2(gradient=b_grad, B0=b0_z), size[0], size[1], size[2], 0.1)
    else:
        b_fn = taper_field_fn(LightWaveB(), size[0], size[1], size[2], 0.1)
        a_fn = taper_field_fn(LightWaveA(), size[0], size[1], size[2], 0.1)
    return b_fn, a_fn

def eval_field_on_grid(fn, xs, ys, zs, t):
    """Evaluates field function on 3D grid in a single vectorized CuPy operation."""
    gx, gy, gz = cp.meshgrid(
        cp.asarray(xs, dtype=cp.float32), 
        cp.asarray(ys, dtype=cp.float32), 
        cp.asarray(zs, dtype=cp.float32), 
        indexing='ij'
    )
    try:
        res = fn(gx, gy, gz, t)
    except TypeError:
        res = fn((gx, gy, gz, t))
    
    if isinstance(res, (tuple, list)):
        res = [cp.asnumpy(v) if hasattr(v, 'get') else np.asarray(v) for v in res]
        vecs = np.stack(res, axis=-1)
    else:
        vecs = cp.asnumpy(res) if hasattr(res, 'get') else np.asarray(res)
        
    return vecs.reshape(-1, 3).astype(np.float32)

def compute_density_from_psi(psi_data, mode):
    if mode == 1: return cp.abs(psi_data[..., 0]) ** 2
    elif mode == 2: return cp.abs(psi_data[..., 1]) ** 2
    else: return cp.abs(psi_data[..., 0]) ** 2 + cp.abs(psi_data[..., 1]) ** 2

def compute_spin_expectations(psi_data, dx, dy, dz):
    p0, p1 = psi_data[..., 0], psi_data[..., 1]
    norm = float(cp.sum(cp.abs(p0)**2 + cp.abs(p1)**2)) * dx * dy * dz
    if norm < 1e-12: return 0.0, 0.0, 0.0
    Sx = float(cp.sum(cp.conj(p0)*p1 + cp.conj(p1)*p0).real) * dx*dy*dz / norm
    Sy = float(cp.sum(1j*(cp.conj(p0)*p1 - cp.conj(p1)*p0)).real) * dx*dy*dz / norm
    Sz = float(cp.sum(cp.abs(p0)**2 - cp.abs(p1)**2)) * dx*dy*dz / norm
    return Sx, Sy, Sz

def request_restart():
    config["restart_requested"] = True
    config["purge_graph"] = True

def add_slider(parent, label, min_val, max_val, init_val, key_name, auto_restart=False):
    lbl = ttk.Label(parent, text=f"{label}: {init_val:.3f}")
    lbl.pack(anchor="w", padx=4, pady=(1,0))
    def update_val(v):
        val = float(v)
        config[key_name] = val
        lbl.config(text=f"{label}: {val:.3f}")
        if auto_restart:
            request_restart()
    sld = ttk.Scale(parent, from_=min_val, to=max_val, value=init_val, command=update_val)
    sld.pack(fill="x", padx=4, pady=(0,1))

def add_textbox(parent, label_text, default_val, key_name):
    f = ttk.Frame(parent)
    f.pack(fill="x", padx=4, pady=1)
    ttk.Label(f, text=label_text, width=22, anchor="w").pack(side="left")
    e = ttk.Entry(f, width=10)
    e.insert(0, str(default_val))
    e.pack(side="right", expand=True, fill="x")
    def apply_val(event=None):
        try:
            config[key_name] = float(e.get())
            request_restart()
        except ValueError: pass
    e.bind("<Return>", apply_val)
    e.bind("<FocusOut>", apply_val)

def add_res_slider(parent, label, min_val, max_val, init_val, key_name):
    lbl = ttk.Label(parent, text=f"{label}: {init_val}")
    lbl.pack(anchor="w", padx=4, pady=(1,0))
    def update_val(v):
        val = int(float(v))
        config[key_name] = val
        lbl.config(text=f"{label}: {val}")
        request_restart()
    sld = ttk.Scale(parent, from_=min_val, to=max_val, value=init_val, command=update_val)
    sld.pack(fill="x", padx=4, pady=(0,1))

def build_control_window():
    root = tk.Tk()
    root.title("Quantum Controls & Diagnostics")
    root.geometry("980x660")
    root.resizable(True, True)

    style = ttk.Style()
    style.theme_use('clam')

    root.columnconfigure(0, weight=1)
    root.columnconfigure(1, weight=1)
    root.rowconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)

    quad_top_left = ttk.Frame(root)
    quad_top_left.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

    quad_top_right = ttk.Frame(root)
    quad_top_right.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)

    quad_bot_left = ttk.Frame(root)
    quad_bot_left.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)

    quad_bot_right = ttk.Frame(root)
    quad_bot_right.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)

    # QUADRANT 1: SETTINGS 1
    frame_state = ttk.LabelFrame(quad_top_left, text=" Playback ")
    frame_state.pack(fill="x", padx=2, pady=1)

    pause_btn = ttk.Button(frame_state, text="Pause", command=lambda: toggle_pause())
    pause_btn.pack(side="left", expand=True, fill="x", padx=4, pady=2)

    restart_btn = ttk.Button(frame_state, text="Restart Simulation", command=request_restart)
    restart_btn.pack(side="right", expand=True, fill="x", padx=4, pady=2)

    def toggle_pause():
        config["paused"] = not config["paused"]
        pause_btn.config(text="Play" if config["paused"] else "Pause")

    frame_mode = ttk.LabelFrame(quad_top_left, text=" Visualization Density Component ")
    frame_mode.pack(fill="x", padx=2, pady=1)

    mode_cb = ttk.Combobox(frame_mode, values=MODE_NAMES, state="readonly")
    mode_cb.current(0)
    mode_cb.pack(fill="x", padx=4, pady=2)
    mode_cb.bind("<<ComboboxSelected>>", lambda e: config.update({"mode": mode_cb.current()}))

    frame_fields = ttk.LabelFrame(quad_top_left, text=" Gauge & Spin Presets ")
    frame_fields.pack(fill="x", padx=2, pady=1)

    ttk.Label(frame_fields, text="Vector Potential Gauge (A):").pack(anchor="w", padx=4, pady=1)
    gauge_cb = ttk.Combobox(frame_fields, values=GAUGE_NAMES, state="readonly")
    gauge_cb.current(0)
    gauge_cb.pack(fill="x", padx=4, pady=1)
    gauge_cb.bind("<<ComboboxSelected>>", lambda e: (config.update({"a_field_idx": gauge_cb.current()}), request_restart()))

    ttk.Label(frame_fields, text="Initial Spin State (chi):").pack(anchor="w", padx=4, pady=(1,1))
    spin_cb = ttk.Combobox(frame_fields, values=list(SPIN_PRESETS.keys()), state="readonly")
    spin_cb.current(0)
    spin_cb.pack(fill="x", padx=4, pady=1)
    spin_cb.bind("<<ComboboxSelected>>", lambda e: (config.update({"spin_choice": spin_cb.get()}), request_restart()))

    frame_momentum = ttk.LabelFrame(quad_top_left, text=" Initial Momentum & Position ")
    frame_momentum.pack(fill="x", padx=2, pady=1)

    add_slider(frame_momentum, "Momentum Px", -25.0, 25.0, 0.0, "px")
    add_slider(frame_momentum, "Momentum Py", -25.0, 25.0, 0.0, "py")
    add_slider(frame_momentum, "Momentum Pz", -25.0, 25.0, 0.0, "pz")

    frame_pos = ttk.Frame(frame_momentum)
    frame_pos.pack(fill="x", padx=4, pady=1)
    ttk.Label(frame_pos, text="Initial Pos (X, Y, Z):").pack(anchor="w")
    pos_entries_frame = ttk.Frame(frame_pos)
    pos_entries_frame.pack(fill="x", pady=1)

    for k in ["pos_x", "pos_y", "pos_z"]:
        e = ttk.Entry(pos_entries_frame, width=6)
        e.insert(0, "0.0")
        e.pack(side="left", expand=True, fill="x", padx=2)
        def make_pos_handler(key_name, entry_widget):
            def handler(event=None):
                try:
                    config[key_name] = float(entry_widget.get())
                    request_restart()
                except ValueError: pass
            return handler
        e.bind("<Return>", make_pos_handler(k, e))
        e.bind("<FocusOut>", make_pos_handler(k, e))

    # QUADRANT 2: SETTINGS 2 (Physics, B-Field, Field Vectors, Spread, Res)
    frame_physics = ttk.LabelFrame(quad_top_right, text=" Physical Constants ")
    frame_physics.pack(fill="x", padx=2, pady=1)

    add_textbox(frame_physics, "Particle Charge (e):", 1.0, "e")
    add_textbox(frame_physics, "Magnetic Moment (mu):", 2.5, "mu")

    frame_bfield = ttk.LabelFrame(quad_top_right, text=" Magnetic Field Controls ")
    frame_bfield.pack(fill="x", padx=2, pady=1)

    add_slider(frame_bfield, "Uniform B_z Strength", -50.0, 50.0, 10.0, "b0_z", auto_restart=True)
    # add_slider(frame_bfield, "")
    add_slider(frame_bfield, "SG Gradient (dB/dz)", -25.0, 25.0, 10.0, "b_grad", auto_restart=True)

    frame_vec_vis = ttk.LabelFrame(quad_top_right, text=" Field Vector Overlays ")
    frame_vec_vis.pack(fill="x", padx=2, pady=1)

    b_var = tk.BooleanVar(value=config["show_b_field"])
    a_var = tk.BooleanVar(value=config["show_a_field"])

    def toggle_b():
        config["show_b_field"] = b_var.get()

    def toggle_a():
        config["show_a_field"] = a_var.get()

    cb_b = ttk.Checkbutton(frame_vec_vis, text="Show B-Field Vectors (Blue)", variable=b_var, command=toggle_b)
    cb_b.pack(anchor="w", padx=6, pady=2)

    cb_a = ttk.Checkbutton(frame_vec_vis, text="Show A-Field Vectors (Red)", variable=a_var, command=toggle_a)
    cb_a.pack(anchor="w", padx=6, pady=2)

    frame_spread = ttk.LabelFrame(quad_top_right, text=" Wavepacket Spread ")
    frame_spread.pack(fill="x", padx=2, pady=1)

    add_slider(frame_spread, "Spread Kx", 0.05, 1.0, 0.316, "kx")
    add_slider(frame_spread, "Spread Ky", 0.05, 1.0, 0.316, "ky")
    add_slider(frame_spread, "Spread Kz", 0.05, 1.0, 0.316, "kz")

    frame_res = ttk.LabelFrame(quad_top_right, text=" Grid Resolution ")
    frame_res.pack(fill="x", padx=2, pady=1)

    add_res_slider(frame_res, "Resolution X", 16, 128, 96, "res_x")
    add_res_slider(frame_res, "Resolution Y", 16, 128, 96, "res_y")
    add_res_slider(frame_res, "Resolution Z", 16, 128, 96, "res_z")

    # QUADRANT 3: METRICS
    frame_metrics = ttk.LabelFrame(quad_bot_left, text=" Real-Time Metrics ")
    frame_metrics.pack(fill="both", expand=True, padx=2, pady=1)

    metrics_label = tk.Label(
        frame_metrics, 
        text="Initializing simulation...", 
        font=("Courier", 8), 
        justify="left", 
        anchor="nw",
        bg="#1e1e1e",
        fg="#00ffcc",
        padx=6,
        pady=4
    )
    metrics_label.pack(fill="both", expand=True)

    # QUADRANT 4: CHART
    frame_spin_chart = ttk.LabelFrame(quad_bot_right, text=" Real-Time Spin Expectations ")
    frame_spin_chart.pack(fill="both", expand=True, padx=2, pady=1)

    fig = Figure(figsize=(4.0, 1.6), dpi=90)
    fig.patch.set_facecolor('#181818')
    ax = fig.add_subplot(111)
    ax.set_facecolor('#181818')
    ax.tick_params(colors='white', labelsize=7)
    for spine in ax.spines.values():
        spine.set_color('#444444')
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlim(0.0, 0.025)

    line_sx, = ax.plot([], [], color='#ff4444', label='Sx', lw=1.5)
    line_sy, = ax.plot([], [], color='#00cc66', label='Sy', lw=1.5)
    line_sz, = ax.plot([], [], color='#3399ff', label='Sz', lw=1.5)
    ax.legend(loc='upper right', facecolor='#181818', edgecolor='none', labelcolor='white', fontsize=7)

    canvas = FigureCanvasTkAgg(fig, master=frame_spin_chart)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    chart_components = (canvas, ax, line_sx, line_sy, line_sz)
    return root, metrics_label, chart_components

def main():
    dt = 0.1
    size = (10, 25, 10)
    substeps_per_frame = 50
    frame_queue = queue.Queue(maxsize=10)   # volumetric density: bounded + evictable (visual smoothing only)
    scalar_queue = queue.Queue()            # time/energy/momenta/spin: unbounded, never dropped

    # --- Physics loop timing instrumentation ---
    # CuPy kernels are launched async: sim.step() returns as soon as the kernels are
    # queued, not when they finish. Without an explicit stream sync at each phase
    # boundary, "step" would time near-instantly and silently dump the real GPU cost
    # onto whichever line happens to force a sync next (the first cp.asnumpy/float()
    # call in the metrics phase). Sync after each phase so the split is honest.
    TIMING_WINDOW = 30
    step_times = deque(maxlen=TIMING_WINDOW)
    metrics_times = deque(maxlen=TIMING_WINDOW)
    loop_times = deque(maxlen=TIMING_WINDOW)
    timing_frame_count = 0

    def physics_worker():
        global active_sim
        nonlocal timing_frame_count
        sim = None
        while True:
            with sim_lock:
                if config["restart_requested"]:
                    b_fn, a_fn = build_field_functions(
                        config["a_field_idx"], size, config["b0_z"], config["b_grad"]
                    )
                    init_spin = SPIN_PRESETS[config["spin_choice"]]
                    res_tuple = (int(config["res_x"]), int(config["res_y"]), int(config["res_z"]))
                    pos_tuple = (config["pos_x"], config["pos_y"], config["pos_z"])
                    
                    sim = QM_Sim_3D(
                        size=size, res=res_tuple, potential=0, initialPos=pos_tuple,
                        initialP=(config["px"], config["py"], config["pz"]),
                        initialSpread=(config["kx"], config["ky"], config["kz"]),
                        mass=1.0, dt=dt, e=config["e"], mu=config["mu"],
                        initSpin=init_spin, b_field_fn=b_fn, a_field_fn=a_fn, phi_fn=HAtomE(config["e"]),
                        time_dependent=True
                    )
                    active_sim = sim
                    config["restart_requested"] = False
                    while not frame_queue.empty(): frame_queue.get()
                    while not scalar_queue.empty(): scalar_queue.get()
                    step_times.clear(); metrics_times.clear(); loop_times.clear()
                    timing_frame_count = 0

                if not config["paused"] and sim is not None:
                    t_loop_start = time.perf_counter()

                    t0 = time.perf_counter()
                    for _ in range(substeps_per_frame):
                        sim.step(dt)
                    cp.cuda.Stream.null.synchronize()
                    t_step = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    density_gpu = compute_density_from_psi(sim.psi, config["mode"])
                    density_cpu = cp.asnumpy(density_gpu)
                    Sx, Sy, Sz = compute_spin_expectations(sim.psi, sim.dx, sim.dy, sim.dz)
                    
                    energies = sim.getEnergy()
                    KE, PaE, VPE, MPE, PE, p, pi, gS, pS = energies
                    energies_cpu = (
                        float(KE), float(PaE), float(VPE), float(MPE), float(PE),
                        cp.asnumpy(p), cp.asnumpy(pi), float(gS), float(pS)
                    )
                    total_prob = float(cp.sum(cp.abs(sim.psi)**2) * sim.dx * sim.dy * sim.dz)
                    cp.cuda.Stream.null.synchronize()
                    t_metrics = time.perf_counter() - t0
                    
                    # Volumetric density: bounded + evictable. Dropping these only costs
                    # visual smoothness of the volume render, never correctness.
                    if frame_queue.full():
                        try: frame_queue.get_nowait()
                        except queue.Empty: pass
                    
                    if not frame_queue.full():
                        frame_queue.put({
                            "density": density_cpu,
                            "time": sim.time
                        })

                    # 2. Push scalar HUD payload separately
                    if not scalar_queue.full():
                        scalar_queue.put({
                            "time": sim.time,
                            "energies": (KE, PaE, VPE, MPE, PE, p, pi, gS, pS),
                            "total_prob": float(total_prob),
                            "spin": (float(Sx), float(Sy), float(Sz))
                        })

                    t_loop_total = time.perf_counter() - t_loop_start

                    step_times.append(t_step)
                    metrics_times.append(t_metrics)
                    loop_times.append(t_loop_total)
                    timing_frame_count += 1

                    if timing_frame_count % TIMING_WINDOW == 0:
                        avg_step = sum(step_times) / len(step_times) * 1000
                        avg_metrics = sum(metrics_times) / len(metrics_times) * 1000
                        avg_loop = sum(loop_times) / len(loop_times) * 1000
                        overhead = avg_loop - (avg_step + avg_metrics)
                        print(
                            f"[timing] step: {avg_step:6.2f} ms | metrics: {avg_metrics:6.2f} ms | "
                            f"loop total: {avg_loop:6.2f} ms | queue/lock overhead: {overhead:6.2f} ms | "
                            f"step is {100*avg_step/avg_loop:4.1f}% of loop"
                        )

            if config["paused"] or sim is None:
                time.sleep(0.01)

    physics_thread = threading.Thread(target=physics_worker, daemon=True)
    physics_thread.start()

    root, metrics_label, (canvas, ax, line_sx, line_sy, line_sz) = build_control_window()

    plotter = pv.Plotter(title="3D Quantum Wavefunction Dynamics")
    plotter.set_background("black")
    plotter.enable_terrain_style()

    plotter.add_axes()
    grid_actor = plotter.show_grid(color="gray", grid=False)
    grid_actor.SetFlyModeToStaticTriad()

    HISTORY_LEN = 2000
    t_hist, sx_hist, sy_hist, sz_hist = deque(maxlen=HISTORY_LEN), deque(maxlen=HISTORY_LEN), deque(maxlen=HISTORY_LEN), deque(maxlen=HISTORY_LEN)

    plotter.show(interactive_update=True)

    prev_frame, next_frame = None, None
    prev_scalar = None  # <--- Add this
    next_scalar = None
    alpha = 0.0
    frame_duration = 1.0 / 60
    frame_counter = 0
    WINDOW_SIZE = 0.025

    main.b_actor = None
    main.a_actor = None
    last_vec_state = None

    def update_vector_fields():
        # Remove actors only if toggled OFF in UI
        if not config["show_b_field"] and getattr(main, "b_actor", None) is not None:
            plotter.remove_actor(main.b_actor)
            main.b_actor = None

        if not config["show_a_field"] and getattr(main, "a_actor", None) is not None:
            plotter.remove_actor(main.a_actor)
            main.a_actor = None

        if not config["show_b_field"] and not config["show_a_field"]:
            return

        b_fn, a_fn = build_field_functions(
            config["a_field_idx"], size, config["b0_z"], config["b_grad"]
        )

        sample_res = (6, 6, 6)
        xs = np.linspace(-size[0]*0.7, size[0]*0.7, sample_res[0], dtype=np.float32)
        ys = np.linspace(-size[1]*0.7, size[1]*0.7, sample_res[1], dtype=np.float32)
        zs = np.linspace(-size[2]*0.7, size[2]*0.7, sample_res[2], dtype=np.float32)

        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        sim_time = active_sim.time if active_sim else 0.0

        # Smooth update for B-field
        if config["show_b_field"]:
            b_vecs_t0 = eval_field_on_grid(b_fn, xs, ys, zs, 0.0)
            mags_t0 = np.linalg.norm(b_vecs_t0, axis=1)
            max_m = float(np.max(mags_t0)) if len(mags_t0) > 0 and np.max(mags_t0) > 1e-6 else 1.0

            b_vecs = eval_field_on_grid(b_fn, xs, ys, zs, sim_time)
            pdata_b = pv.PolyData(pts)
            pdata_b["B_vec"] = b_vecs
            glyphs_b = pdata_b.glyph(orient="B_vec", scale="B_vec", factor=1 / max_m)

            if getattr(main, "b_actor", None) is None:
                main.b_actor = plotter.add_mesh(glyphs_b, color="#00bbff", opacity=0.75)
            else:
                main.b_actor.mapper.dataset.shallow_copy(glyphs_b)
                main.b_actor.mapper.dataset.Modified()

        # Smooth update for A-field
        if config["show_a_field"]:
            a_vecs_t0 = eval_field_on_grid(a_fn, xs, ys, zs, 0.0)
            mags_a_t0 = np.linalg.norm(a_vecs_t0, axis=1)
            max_ma = float(np.max(mags_a_t0)) if len(mags_a_t0) > 0 and np.max(mags_a_t0) > 1e-6 else 1.0

            a_vecs = eval_field_on_grid(a_fn, xs, ys, zs, sim_time)
            pdata_a = pv.PolyData(pts)
            pdata_a["A_vec"] = a_vecs
            glyphs_a = pdata_a.glyph(orient="A_vec", scale="A_vec", factor=1 / max_ma)

            if getattr(main, "a_actor", None) is None:
                main.a_actor = plotter.add_mesh(glyphs_a, color="#ff0000", opacity=0.75)
            else:
                main.a_actor.mapper.dataset.shallow_copy(glyphs_a)
                main.a_actor.mapper.dataset.Modified()

    # Real-time clock tracking anchors
    last_wall_time = time.perf_counter()
    wall_anchor = None
    sim_anchor = None

    def render_loop():
        nonlocal prev_frame, next_frame, prev_scalar, next_scalar, alpha, frame_counter
        nonlocal last_wall_time, wall_anchor, sim_anchor
        frame_counter += 1

        # Calculate exact wall-clock time elapsed since last render tick
        current_wall_time = time.perf_counter()
        dt_wall = current_wall_time - last_wall_time
        last_wall_time = current_wall_time

        # --- RESET / PURGE ---
        if config["purge_graph"]:
            prev_frame, next_frame = None, None
            prev_scalar, next_scalar = None, None
            wall_anchor, sim_anchor = None, None
            while not frame_queue.empty():
                try: frame_queue.get_nowait()
                except queue.Empty: break
            while not scalar_queue.empty():
                try: scalar_queue.get_nowait()
                except queue.Empty: break
            config["purge_graph"] = False

        # --- QUEUE OVERFLOW HANDLING ---
        # If GPU physics thread runs too far ahead, skip intermediate frames & re-anchor
        if frame_queue.qsize() > 3:
            while frame_queue.qsize() > 2:
                try:
                    prev_frame = frame_queue.get_nowait()
                    if not scalar_queue.empty():
                        prev_scalar = scalar_queue.get_nowait()
                except queue.Empty:
                    break
            wall_anchor = current_wall_time
            sim_anchor = prev_frame["time"] if prev_frame else None

        # Pop initial frames if missing
        if prev_frame is None and not frame_queue.empty():
            prev_frame = frame_queue.get()
            if not scalar_queue.empty(): 
                prev_scalar = scalar_queue.get()
            wall_anchor = current_wall_time
            sim_anchor = prev_frame["time"]

        if next_frame is None and not frame_queue.empty():
            next_frame = frame_queue.get()
            if not scalar_queue.empty(): 
                next_scalar = scalar_queue.get()
            alpha = 0.0

        # --- REAL-TIME CLOCK SYNC & INTERPOLATION ---
        if prev_frame is not None and next_frame is not None:
            physics_dt = next_frame["time"] - prev_frame["time"]

            if physics_dt > 0:
                # Establish anchor if not set
                if wall_anchor is None or sim_anchor is None:
                    wall_anchor = current_wall_time
                    sim_anchor = prev_frame["time"]

                time_scale = config.get("time_scale", 1.0)

                # 1. Target simulation time based on real wall-clock elapsed
                target_sim_time = sim_anchor + (current_wall_time - wall_anchor) * time_scale

                # 2. Current rendered simulation time
                current_sim_time = prev_frame["time"] + alpha * physics_dt

                # 3. Calculate drift error (Target - Current)
                drift = target_sim_time - current_sim_time

                # 4. Advance alpha: Base rate + Proportional correction (Kp = 0.25)
                base_delta_alpha = (dt_wall * time_scale) / physics_dt
                corr_delta_alpha = 0.25 * (drift / physics_dt)
                
                alpha += base_delta_alpha + corr_delta_alpha

            if alpha >= 1.0:
                alpha = 0.0
                prev_frame = next_frame
                prev_scalar = next_scalar
                next_frame = None
                next_scalar = None
                # Re-anchor clock at frame transition to eliminate long-term drift accumulation
                wall_anchor = current_wall_time
                sim_anchor = prev_frame["time"]

        if prev_frame is not None:
            density_prev = prev_frame["density"]
            if next_frame is not None:
                density_next = next_frame["density"]
                prob_density = (1.0 - alpha) * density_prev + alpha * density_next
            else:
                prob_density = density_prev

            # Create or update PyVista grid geometry on resolution change
            current_res = (int(config["res_x"]), int(config["res_y"]), int(config["res_z"]))
            if not hasattr(main, "grid") or getattr(main, "grid_res", None) != current_res:
                main.grid_res = current_res
                main.grid = pv.ImageData(
                    dimensions=current_res,
                    spacing=(
                        2 * size[0] / (current_res[0] - 1),
                        2 * size[1] / (current_res[1] - 1),
                        2 * size[2] / (current_res[2] - 1)
                    ),
                    origin=(-size[0], -size[1], -size[2])
                )
                if hasattr(main, "vol_actor"):
                    plotter.remove_actor(main.vol_actor)
                    del main.vol_actor

            main.grid["density"] = prob_density.flatten(order="F")

            # Initialize or refresh VTK volume actor
            if not hasattr(main, "vol_actor"):
                main.vol_actor = plotter.add_volume(
                    main.grid,
                    scalars="density",
                    cmap="viridis",
                    opacity="sigmoid",
                    clim=[0, 2.5 / (size[0] * size[1] * size[2])],
                    show_scalar_bar=False
                )
            else:
                main.vol_actor.mapper.dataset["density"] = main.grid["density"]
                main.vol_actor.mapper.dataset.Modified()

        # --- HUD METRICS UPDATE ---
        # Use prev_scalar (or next_scalar) which matches the currently rendering volume
        display_scalar = prev_scalar if prev_scalar is not None else next_scalar
        if display_scalar is not None:
            KE, PaE, VPE, MPE, PE, p, pi, gS, pS = display_scalar["energies"]
            totalE = float(KE + PaE + VPE + MPE + PE)
            total_prob = display_scalar["total_prob"]
            Sx, Sy, Sz = display_scalar["spin"]
            frame_time = display_scalar["time"]

            norm = math.sqrt(total_prob) if total_prob > 0 else 1.0

            formatted_text = (
                f"TIME & PROBABILITY\n"
                f"  Time t   : {frame_time:8.5f} s\n"
                f"  Norm ∫|ψ|²: {total_prob:8.6f}\n"
                f"----------------------------------------\n"
                f"ENERGIES\n"
                f"  KE : {float(KE/norm):9.4f}   PaE: {float(PaE/norm):9.4f}\n"
                f"  VPE: {float(VPE/norm):9.4f}   MPE: {float(MPE/norm):9.4f}\n"
                f"  PE : {float(PE/norm):9.4f}   <E>: {totalE:9.4f}\n"
                f"----------------------------------------\n"
                f"MOMENTA\n"
                f"  Canonical <p> : [{float(p[0].real):.2f}, {float(p[1].real):.2f}, {float(p[2].real):.2f}]\n"
                f"  Kinematic <π> : [{float(pi[0].real):.2f}, {float(pi[1].real):.2f}, {float(pi[2].real):.2f}]\n"
                f"----------------------------------------\n"
                f"SPIN EXPECTATIONS\n"
                f"  <Sx>: {Sx:6.3f} | <Sy>: {Sy:6.3f} | <Sz>: {Sz:6.3f}\n"
                f"State Probs\n"
                f"  1S: {gS:6.3f} | 2Py: {pS:6.3f} | Residual: {1 - gS - pS:6.3f}"
            )
            metrics_label.config(text=formatted_text)

        plotter.update()
        root.after(33, render_loop)

    def on_closing():
        plotter.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.after(10, render_loop)
    root.mainloop()

if __name__ == "__main__":
    main()