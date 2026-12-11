"""Final states of all the replicas of a REGC run tiled into one frame: one slab per (T, p/μ) replica, T along one
axis of the grid and the pressure (or μ) along the other, for a visual phase diagram in the viewport.

The states come from final_states.extxyz (written by snow.regc.driver after every chunk) or, for older runs, from
the last frame of each trajectories/replica_T{i}_mu{j}.xyz. Every atom carries the properties of its replica
(T_index, y_index, Temperature, Pressure or Mu, N_adsorbed = all gas atoms in the box, Coverage, and N_ads/N_sub/
N_gas when the run classified them) and 'Adsorbate' (1 for gas atoms) and 'Site_class' (-1 slab, 0 adsorbed,
1 subsurface, 2 gas phase, 3 top, 4 bridge, 5 fcc, 6 hcp, 7 four-fold hollow, 8 three-fold hollow of a cluster,
when classified; clusters also 'Site_region': 1 vertex, 2 edge, 3 (111) facet, 4 (100) facet), so the pipeline can
colour or select by them; 'TileLabel' marks one atom per tile for the labels annotation.

Nanoparticles (no periodicity) are not wrapped or repeated: each cluster is centred in its tile, seen along z.
"""

import os

import numpy as np

LABEL_EXPRESSION = "TileLabel == 1"


def is_cluster(results):
    """Whether the run is a nanoparticle (no periodicity) one."""
    return (results.get("geometry") or {}).get("kind") == "cluster"


def _periodic(frame, results):
    if is_cluster(results):
        return False
    return bool(frame.box is not None and frame.pbc[0] and frame.pbc[1])


def _extent(states):
    """(lx, ly) of the tiles: the cells of slabs, the atoms' extent (plus a margin) of clusters."""
    if all(s.get("periodic", True) for s in states):
        cells = [s["cell"] for s in states if s["cell"] is not None]
        if not cells:
            raise ValueError("The replica states have no cell")
        return float(max(c[0] for c in cells)), float(max(c[1] for c in cells))
    spans = np.array([np.ptp(s["positions"][:, :2], axis=0) for s in states if len(s["positions"])])
    return float(spans[:, 0].max()) + 1.0, float(spans[:, 1].max()) + 1.0


def load_states(directory, results):
    """[{i, j, T, p, mu, N, elements, positions, cell}] of the replicas (final states, or last saved frames)."""
    from snow.gui.core.io import open_source
    path = os.path.join(directory, "final_states.extxyz")
    pressures = results.get("pressures_bar")
    mus = np.asarray(results["mu_grid"], float)
    temps = results["temperatures_K"]
    out = []

    def entry(i, j, frame, n=None):
        info = frame.attributes
        return {"i": i, "j": j, "T": float(temps[i]), "p": float(pressures[j]) if pressures else None,
                "mu": float(mus[i, j]), "N": int(n if n is not None else info.get("N", -1)),
                "elements": np.asarray(frame.elements).astype(str), "positions": np.asarray(frame.positions, float),
                "cell": np.diag(frame.box) if frame.box is not None else None,
                "periodic": _periodic(frame, results),
                "site_class": (np.asarray(frame.properties["site_class"], float)
                               if "site_class" in frame.properties else None),
                "site_region": (np.asarray(frame.properties["site_region"], float)
                                if "site_region" in frame.properties else None),
                "classes": [info.get(k) for k in ("N_ads", "N_sub", "N_gas")] if "N_ads" in info else None}

    if os.path.isfile(path):
        source = open_source(path)
        for k in range(source.n_frames):
            frame = source.get_frame(k)
            a = frame.attributes
            out.append(entry(int(a.get("T_index", k // mus.shape[1])), int(a.get("y_index", k % mus.shape[1])),
                             frame))
        return out, "final states"
    gas = results["gas"]
    for i in range(mus.shape[0]):
        for j in range(mus.shape[1]):
            tp = os.path.join(directory, "trajectories", f"replica_T{i}_mu{j}.xyz")
            if not os.path.isfile(tp):
                continue
            source = open_source(tp)
            frame = source.get_frame(source.n_frames - 1)
            out.append(entry(i, j, frame, n=int(np.sum(np.asarray(frame.elements).astype(str) == gas))))
    if not out:
        raise FileNotFoundError("No replica states: the run has neither final_states.extxyz nor saved trajectories")
    return out, "last saved trajectory frames"


def tile(states, results, t_axis="y", gap=4.0, repeat=1, high_T_first=False):
    """Frame with the replicas side by side: T along `t_axis` ('x' or 'y') and p/μ along the other, each slab
    wrapped into its cell and repeated `repeat` × `repeat` in the surface plane, `gap` Å between the tiles."""
    from snow.gui.core.frame import Frame
    gas = results["gas"]
    n_surf = max(1, int(results.get("n_surface", 1)))
    n_T = len(results["temperatures_K"])
    n_y = len(results["mu_grid"][0])
    lx, ly = _extent(states)
    if not all(s.get("periodic", True) for s in states):
        repeat = 1                      # nanoparticles: no periodic images, each cluster centred in its tile
    width, height = lx * repeat + gap, ly * repeat + gap
    elements, positions, props = [], [], {k: [] for k in ("T_index", "y_index", "Temperature", "N_adsorbed",
                                                          "Coverage", "Adsorbate", "TileLabel", "Replica")}
    diatomic = results.get("pressures_bar") is not None
    props["Pressure" if diatomic else "Mu"] = []
    for s in states:
        cell = s["cell"] if s["cell"] is not None else np.array([lx, ly, 0.0])
        pos = s["positions"].copy()
        if s.get("periodic", True):
            pos[:, :2] = np.mod(pos[:, :2], cell[:2])             # wrap into the cell (periodic in x, y)
        else:                                                     # cluster: centre the atoms in the tile
            mid = 0.5 * (pos.min(axis=0) + pos.max(axis=0)) if len(pos) else np.zeros(3)
            pos += np.array([0.5 * lx - mid[0], 0.5 * ly - mid[1], -mid[2]])
        shifts = [(a * cell[0], b * cell[1]) for a in range(repeat) for b in range(repeat)]
        pos = np.concatenate([pos + np.array([dx, dy, 0.0]) for dx, dy in shifts])
        el = np.tile(s["elements"], len(shifts))
        ti = (n_T - 1 - s["i"]) if high_T_first else s["i"]
        col, row = (ti, s["j"]) if t_axis == "x" else (s["j"], ti)
        pos += np.array([col * width, row * height, 0.0])
        n = len(el)
        label = np.zeros(n, int)
        top = np.flatnonzero(np.isclose(pos[:, 1], pos[:, 1].max(), atol=0.5))   # one atom on the top edge
        label[top[np.argmin(pos[top, 0])]] = 1
        elements.append(el)
        positions.append(pos)
        values = {"T_index": s["i"], "y_index": s["j"], "Temperature": s["T"], "N_adsorbed": s["N"],
                  "Coverage": s["N"] / n_surf, "Replica": s["i"] * n_y + s["j"]}
        if diatomic:
            values["Pressure"] = s["p"]
        else:
            values["Mu"] = s["mu"]
        for k, v in values.items():
            props[k].append(np.full(n, v, float))
        props["Adsorbate"].append((el == gas).astype(float))
        if s.get("site_class") is not None:   # -1 slab, 0 adsorbed, 1 subsurface, 2 gas phase
            props.setdefault("Site_class", []).append(np.tile(s["site_class"], len(shifts)))
            if s.get("site_region") is not None:     # clusters: 1 vertex, 2 edge, 3 (111), 4 (100) facet
                props.setdefault("Site_region", []).append(np.tile(s["site_region"], len(shifts)))
            for name, v in zip(("N_ads", "N_sub", "N_gas"), s["classes"] or [np.nan] * 3):
                props.setdefault(name, []).append(np.full(n, v if v is not None else np.nan, float))
        props["TileLabel"].append(label.astype(float))
    pos = np.concatenate(positions)
    lo, hi = pos.min(axis=0) - gap / 2, pos.max(axis=0) + gap / 2
    frame = Frame(np.concatenate(elements), pos, box=np.diag(hi - lo), origin=lo, pbc=(False, False, False))
    for k, v in props.items():
        if len(v) == len(states):       # (class properties only when every replica has them)
            frame.properties[k] = np.concatenate(v)
    frame.attributes.update({"Replicas": len(states), "Grid": f"{n_T} T x {n_y} {'p' if diatomic else 'mu'}",
                             "T axis": t_axis, "Gas": gas})
    return frame


def _frames(path):
    from snow.gui.core.io import open_source
    source = open_source(path)
    return source, source.n_frames


def write_grid_movie(directory, results, **options):
    """replica_grid_movie.extxyz: the grid of every saved trajectory frame (all replicas at the same step)."""
    from snow.gui.core.io import open_source, write_frame_xyz
    mus = np.asarray(results["mu_grid"], float)
    temps, pressures = results["temperatures_K"], results.get("pressures_bar")
    gas = results["gas"]
    sources = {}
    for i in range(mus.shape[0]):
        for j in range(mus.shape[1]):
            tp = os.path.join(directory, "trajectories", f"replica_T{i}_mu{j}.xyz")
            if os.path.isfile(tp):
                sources[(i, j)] = open_source(tp)
    if not sources:
        raise FileNotFoundError("No saved trajectories (set 'Save replica configurations every')")
    n = min(src.n_frames for src in sources.values())
    path = os.path.join(directory, "replica_grid_movie.extxyz")
    for k in range(n):
        states = []
        for (i, j), src in sources.items():
            frame = src.get_frame(k)
            el = np.asarray(frame.elements).astype(str)
            states.append({"i": i, "j": j, "T": float(temps[i]), "p": float(pressures[j]) if pressures else None,
                           "mu": float(mus[i, j]), "N": int(np.sum(el == gas)), "elements": el,
                           "positions": np.asarray(frame.positions, float),
                           "cell": np.diag(frame.box) if frame.box is not None else None,
                           "periodic": _periodic(frame, results),
                           "site_class": None, "classes": None})
        grid = tile(states, results, **options)
        grid.index = k
        write_frame_xyz(path, grid, mode="w" if k == 0 else "a")
    return path, f"{n} saved frames of {len(sources)} replicas"


def representative_frame(directory, results, T, y, n_target):
    """(trajectory path, frame index, description) of a saved configuration with n_target gas atoms from the
    replica nearest to (T, y) (y: log10 p or μ, as in the results), or the closest N when none has it."""
    gas = results["gas"]
    mus = np.asarray(results["mu_grid"], float)
    temps = np.asarray(results["temperatures_K"], float)
    diatomic = results.get("pressures_bar") is not None
    ys = (np.tile(np.log10(results["pressures_bar"]), (len(temps), 1)) if diatomic else mus)
    t_scale = max(np.ptp(temps), 1.0)
    y_scale = max(np.ptp(ys), 1e-6)
    best = None
    for i in range(mus.shape[0]):
        for j in range(mus.shape[1]):
            tp = os.path.join(directory, "trajectories", f"replica_T{i}_mu{j}.xyz")
            if not os.path.isfile(tp):
                continue
            dist = np.hypot((temps[i] - T) / t_scale, (ys[i, j] - y) / y_scale)
            counts = _gas_counts(tp, gas)
            if not len(counts):
                continue
            miss = np.abs(counts - n_target)
            k = int(np.flatnonzero(miss == miss.min())[-1])           # the latest frame with the closest N
            key = (miss.min(), dist)
            if best is None or key < best[0]:
                best = (key, tp, k, i, j, int(counts[k]))
    if best is None:
        raise FileNotFoundError("no saved trajectories (set 'Save replica configurations every')")
    (_, dist), tp, k, i, j, n = best
    state = (f"{results['pressures_bar'][j]:.3g} bar" if diatomic else f"μ = {mus[i, j]:.3f} eV")
    return tp, k, (f"Replica T{i}_mu{j} ({temps[i]:.0f} K, {state}), frame {k}: N = {n}"
                   + ("" if n == n_target else f" (no saved frame with the most stable N = {n_target})"))


def _gas_counts(path, gas):
    """Number of gas atoms in every frame of an xyz trajectory (read from the text, fast)."""
    counts = []
    with open(path) as f:
        while True:
            line = f.readline()
            if not line.strip():
                break
            n = int(line.split()[0])
            f.readline()
            counts.append(sum(1 for _ in range(n) if f.readline().split()[0] == gas))
    return np.asarray(counts)


def top_view(state, gas, size=96):
    """RGBA image (size × size px) of a replica state seen from above (Agg, no 3D renderer)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from snow.gui.core.elements import element_color, element_radius
    cell = state["cell"] if state.get("periodic", True) else None
    pos = state["positions"].copy()
    if cell is not None:
        pos[:, :2] = np.mod(pos[:, :2], cell[:2])
    else:                                    # cluster: seen along -z, framed on its atoms
        pos[:, :2] -= pos[:, :2].min(axis=0) - 1.0
    order = np.argsort(pos[:, 2])
    fig = Figure(figsize=(1, 1), dpi=size)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_aspect("equal")
    from matplotlib.patches import Circle
    for a in order:
        el = str(state["elements"][a])
        ax.add_patch(Circle(pos[a, :2], element_radius(el) * (0.8 if el == gas else 0.95),
                            facecolor=element_color(el), edgecolor="k", linewidth=0.3))
    lx, ly = (cell[0], cell[1]) if cell is not None else (np.ptp(pos[:, 0]) + 2, np.ptp(pos[:, 1]) + 2)
    span = max(lx, ly)
    ax.set_xlim(-0.05 * span, lx + 0.05 * span)
    ax.set_ylim(-0.05 * span, ly + 0.05 * span)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def label_annotation(results, size=12, classes=False):
    """Labels annotation of the tiles (on the atoms with TileLabel = 1); classes: adsorbed/subsurface/gas counts."""
    state = ("{Temperature:.0f} K, {Pressure:.2g} bar" if results.get("pressures_bar") is not None
             else "{Temperature:.0f} K, μ={Mu:.2f} eV")
    counts = (": ads {N_ads:.0f}, sub {N_sub:.0f}, gas {N_gas:.0f}" if classes
              else ": N={N_adsorbed:.0f} ({Coverage:.2f} ML)")
    template = state + counts
    return {"type": "labels", "expression": LABEL_EXPRESSION, "template": template, "size": size, "color": "",
            "regc_grid": True}


def write_grid(directory, results, **options):
    """replica_grid.extxyz in the run directory; returns (path, source description)."""
    from snow.gui.core.io import write_frame_xyz
    states, origin = load_states(directory, results)
    frame = tile(states, results, **options)
    path = os.path.join(directory, "replica_grid.extxyz")
    write_frame_xyz(path, frame)
    return path, origin


__all__ = ["load_states", "tile", "label_annotation", "write_grid", "write_grid_movie", "representative_frame",
           "top_view", "LABEL_EXPRESSION"]
