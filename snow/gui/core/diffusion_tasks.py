"""Diffusion analysis of a whole trajectory (any source: LAMMPS dump, xyz, ASE runs, ...): windowed MSD per
species and direction, diffusion coefficients with error bars, velocity autocorrelation and vibrational density of
states, and Arrhenius fits over several runs. The results ('diffusion' kind, diffusion.json) are shown by
results_diffusion.py.

Times are in ps, distances in Å, D in Å²/ps (1 Å²/ps = 1e-4 cm²/s)."""

import json
import os

import numpy as np

from snow.descriptors import diffusion as dif
from snow.descriptors import vibrational as vib

RESULTS_NAME = "diffusion.json"
MAX_POINTS = 2000          # stored points of the MSD / VACF curves (longer ones are thinned)
VELOCITY_KEYS = ("Velocity", "velo", "vel", "velocities")


def detect_timing(source, start=0, step=1):
    """Time between the analysed frames from the frames themselves.

    Returns {frame_dt (ps) or None, md_dt (ps) or None, steps_per_frame or None, how}: 'Time (ps)' attributes
    (e.g. LAMMPS runs with their log, ASE MD), or the 'Timestep' numbers of LAMMPS dumps (then the MD time step
    is needed)."""
    out = {"frame_dt": None, "md_dt": None, "steps_per_frame": None, "how": "not found in the frames"}
    n = source.n_frames
    if n < 2:
        return out
    i0, i1 = start, min(start + step, n - 1)
    a, b = source.get_frame(i0).attributes, source.get_frame(i1).attributes
    out["md_dt"] = a.get("Time step (ps)")
    if a.get("Timestep") is not None and b.get("Timestep") is not None and i1 > i0:
        out["steps_per_frame"] = int(round((b["Timestep"] - a["Timestep"]) / ((i1 - i0) / step)))
    if a.get("Time (ps)") is not None and b.get("Time (ps)") is not None and i1 > i0:
        dt = (b["Time (ps)"] - a["Time (ps)"]) / ((i1 - i0) / step)
        if dt > 0:
            out["frame_dt"] = float(dt)
            out["how"] = "'Time (ps)' of the frames"
            if out["steps_per_frame"] and not out["md_dt"]:
                out["md_dt"] = dt / out["steps_per_frame"]
            return out
    if out["steps_per_frame"] and out["md_dt"]:
        out["frame_dt"] = out["steps_per_frame"] * out["md_dt"]
        out["how"] = "timestep numbers × time step of the log"
    elif out["steps_per_frame"]:
        out["how"] = f"{out['steps_per_frame']} MD steps per frame (timestep numbers): give the MD time step"
    return out


def _velocities(frame):
    p = frame.properties
    if all(k in p for k in ("vx", "vy", "vz")):
        return np.column_stack([p["vx"], p["vy"], p["vz"]])
    for k in VELOCITY_KEYS:
        if k in p and np.ndim(p[k]) == 2:
            return np.asarray(p[k], float)
    return None


class _Raw:
    """The parts of a frame needed here, taken directly from the steps of a run output (much faster than
    building every Frame with its attributes and tables)."""

    def __init__(self, step):
        self.positions = step.positions
        self.properties = step.extra.get("properties", {})
        self.box = step.cell
        self.n_atoms = len(step.positions)
        self.attributes = {} if step.temperature is None else {"Temperature (K)": step.temperature}


def _frames(source, indices):
    steps = getattr(getattr(source, "output", None), "steps", None)
    first = None
    for i in indices:
        if first is None:
            first = source.get_frame(i)
            yield first
        elif steps is not None and len(steps) == source.n_frames:
            yield _Raw(steps[i])
        else:
            yield source.get_frame(i)


def read_trajectory(source, indices, progress=None, cancelled=None):
    """Unwrapped positions (n, N, 3), velocities (if every frame has them), elements, masses and the mean
    temperature of the frames `indices` of a source. Periodic jumps are undone with the image flags of the frames
    (LAMMPS ix iy iz) or else with the minimum image convention between consecutive frames."""
    from snow.misc.constants import mass as ATOMIC_MASS
    pos, vel, images, cells, temps = [], [], [], [], []
    first = None
    for k, f in enumerate(_frames(source, indices)):
        if cancelled is not None and cancelled():
            return None
        if progress is not None and k % 50 == 0:
            progress(k)
        if first is None:
            first = f
        if f.n_atoms != first.n_atoms:
            raise ValueError("The diffusion analysis needs the same atoms in every frame")
        pos.append(np.asarray(f.positions, float))
        v = _velocities(f)
        vel.append(v)
        images.append(f.properties.get("Periodic image"))
        cells.append(f.box if f.box is not None else first.box)
        t = f.attributes.get("Temperature (K)")
        if t is not None:
            temps.append(float(t))
    warnings = []
    pbc = tuple(first.pbc) if first.box is not None else (False, False, False)
    if all(im is not None for im in images) and first.box is not None:
        movie = dif.unwrap_images(pos, images, cells)
        how = "image flags"
    elif any(pbc):
        movie = dif.unwrap(pos, first.box, pbc)
        how = "minimum image between consecutive frames"
        moved = np.linalg.norm(np.diff(np.asarray(movie), axis=0), axis=2)
        if moved.size and np.max(moved) > 0.25 * np.min(np.linalg.norm(first.box, axis=1)):
            warnings.append("Some atoms move more than a quarter of the cell between frames: the unwrapping can "
                            "be wrong (dump more often, or dump the image flags ix iy iz)")
    else:
        movie = pos
        how = "not periodic"
    elements = np.asarray(first.elements).astype(str)
    masses = np.array([ATOMIC_MASS.get(e, 1.0) for e in elements], float)
    return {"positions": np.asarray(movie, float), "velocities": None if any(v is None for v in vel)
            else np.asarray(vel, float), "elements": elements, "masses": masses,
            "temperature": float(np.mean(temps)) if temps else None, "unwrap": how, "warnings": warnings,
            "pbc": [bool(p) for p in pbc], "n_atoms": int(first.n_atoms)}


def _thin(n):
    """Indices of at most MAX_POINTS points of a curve of n points."""
    return np.arange(n) if n <= MAX_POINTS else np.unique(np.linspace(0, n - 1, MAX_POINTS).round().astype(int))


def _curves(names, msd, keep, groups):
    """{group: {direction: list}} from a (lags, groups, 3) array."""
    return {g: {d: dif.msd_direction(msd[keep, names.index(g)], d).round(8).tolist() for d in dif.DIRECTIONS}
            for g in groups if g in names}


def _with_all(names, msd, counts):
    """Append the count-weighted average 'all' to per-species curves (lags, groups, 3)."""
    w = np.array([counts[n] for n in names], float)
    total = np.einsum("lgc,g->lc", msd, w) / w.sum()
    return names + ["all"], np.concatenate([msd, total[:, None, :]], axis=1)


DEFAULTS = {"max_lag_fraction": 0.5, "fit_from": 0.2, "fit_to": 0.8, "n_blocks": 5, "remove_drift": True,
            "vacf": True, "vacf_max_ps": 2.0, "velocities": "auto"}


def analyse(traj, frame_dt, settings=None, selection=None):
    """Results dict ('diffusion' kind) from read_trajectory output sampled every frame_dt ps.

    settings: DEFAULTS keys; fit_from/fit_to are fractions of the longest lag (the fit window can be changed
    later, see fit_all). selection: optional boolean mask adding the group 'selected'."""
    s = dict(DEFAULTS, **(settings or {}))
    pos = traj["positions"]
    n = len(pos)
    if n < 8:
        raise ValueError("At least 8 frames are needed for a diffusion analysis")
    if frame_dt is None or frame_dt <= 0:
        raise ValueError("The time between frames is needed")
    if s["remove_drift"]:
        pos = dif.remove_drift(pos, traj["masses"])
    elements = traj["elements"]
    species = list(dict.fromkeys(elements.tolist()))
    counts = {e: int(np.sum(elements == e)) for e in species}
    max_lag = max(4, int(n * s["max_lag_fraction"]))
    names, msd = dif.msd_windowed(pos, elements, max_lag)
    names, msd = _with_all(names, msd, counts)
    groups = ["all"] + species if len(species) > 1 else ["all"]
    if selection is not None and np.any(selection) and not np.all(selection):
        sel_names, sel_msd = dif.msd_windowed(pos, np.where(selection, "selected", "other"), max_lag)
        names += ["selected"]
        msd = np.concatenate([msd, sel_msd[:, [sel_names.index("selected")]]], axis=1)
        groups.append("selected")
        counts["selected"] = int(np.sum(selection))
    counts["all"] = int(len(elements))
    keep = _thin(max_lag)
    lag = keep * frame_dt
    # independent blocks of the trajectory for the error bars
    blocks = {}
    nb = int(s["n_blocks"])
    if nb > 1 and n // nb >= 8:
        b_names, b_msds, b_lag = dif.block_msds(pos, elements, nb, max_lag)
        b_keep = keep[keep < b_lag]
        for m in b_msds:
            bn, bm = _with_all(list(b_names), m, counts)
            # (the 'selected' group is not split into blocks: its error bar is the one of the regression)
            for g, curves in _curves(bn, bm, b_keep, groups).items():
                for d, y in curves.items():
                    blocks.setdefault(g, {}).setdefault(d, []).append(y)
    t_lag = lag[-1]
    results = {"pysnow_results": "diffusion", "n_frames": int(n), "frame_dt_ps": float(frame_dt),
               "n_atoms": traj["n_atoms"], "temperature": traj["temperature"], "unwrap": traj["unwrap"],
               "warnings": list(traj["warnings"]), "pbc": traj["pbc"], "remove_drift": bool(s["remove_drift"]),
               "groups": groups, "counts": counts, "lag_ps": lag.round(10).tolist(),
               "msd": _curves(names, msd, keep, groups), "block_lag_ps": None, "msd_blocks": blocks,
               "n_blocks": nb if blocks else 0,
               "fit": [float(s["fit_from"] * t_lag), float(s["fit_to"] * t_lag)], "settings": s}
    if blocks:
        results["block_lag_ps"] = (b_keep * frame_dt).round(10).tolist()
    if s["vacf"]:
        results["vacf"] = _vacf(traj, pos, frame_dt, s, groups, selection)
    results["D"] = fit_all(results, *results["fit"])
    return results


def _vacf(traj, pos, frame_dt, s, groups, selection):
    vel = traj["velocities"]
    if vel is not None and s["velocities"] != "finite differences":
        source = "velocities of the frames"
    else:
        vel = np.gradient(pos, frame_dt, axis=0)
        source = "finite differences of the positions"
    n = len(vel)
    max_lag = max(4, min(n // 2, int(round(s["vacf_max_ps"] / frame_dt)) + 1))
    elements = traj["elements"]
    names, c = dif.vacf_groups(vel, elements, max_lag)
    counts = {e: int(np.sum(elements == e)) for e in names}
    names, c = _with_all(list(names), c, counts)
    if "selected" in groups:
        sn, sc = dif.vacf_groups(vel, np.where(selection, "selected", "other"), max_lag)
        names.append("selected")
        c = np.concatenate([c, sc[:, [sn.index("selected")]]], axis=1)
    keep = _thin(max_lag)
    out = {"source": source, "lag_ps": (keep * frame_dt).round(10).tolist(), "C": {}, "D": {}, "D_t": {},
           "freq_THz": None, "vdos": {}}
    for g in groups:
        cg = c[:, names.index(g)].sum(axis=1)                      # <v(0)·v(t)>
        out["C"][g] = (cg[keep] / cg[0]).round(8).tolist() if cg[0] else [0.0] * len(keep)
        integral = np.concatenate([[0.0], np.cumsum(0.5 * (cg[1:] + cg[:-1]) * frame_dt)]) / 3.0
        out["D_t"][g] = integral[keep].round(10).tolist()
        out["D"][g] = float(integral[-1])
        freq, spec = vib.vdos(cg / cg[0] if cg[0] else cg, frame_dt)
        f_keep = _thin(len(freq))
        out["freq_THz"] = freq[f_keep].round(6).tolist()
        out["vdos"][g] = spec[f_keep].round(8).tolist()
    return out


def fit_all(results, t_min, t_max):
    """D of every group and direction for the fit window [t_min, t_max] (ps): the fit of the whole trajectory
    (with its regression error) and the spread of the fits of the independent blocks (err = σ / √n_blocks)."""
    t = np.asarray(results["lag_ps"], float)
    out = {}
    for g, curves in results["msd"].items():
        out[g] = {}
        for d, y in curves.items():
            dims = len(dif.DIRECTIONS[d])
            fit = dif.fit_msd(t, y, t_min, t_max, dims) or {"D": float("nan"), "stderr": float("nan"),
                                                            "intercept": float("nan"), "n": 0}
            values = []
            for yb in results.get("msd_blocks", {}).get(g, {}).get(d, []):
                tb = np.asarray(results["block_lag_ps"], float)
                fb = dif.fit_msd(tb, yb, t_min, min(t_max, tb[-1]), dims)
                if fb is not None:
                    values.append(fb["D"])
            err = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else fit["stderr"]
            fit.update(err=err, blocks=values, err_from="blocks" if len(values) > 1 else "regression")
            out[g][d] = fit
    return out


def arrhenius_entry(results, label="", path=""):
    """Summary of a run for the Arrhenius fit: temperature and D ± err of every group and direction."""
    return {"label": label or os.path.basename(os.path.dirname(path) or path), "path": path,
            "T": results.get("temperature"),
            "D": {g: {d: {"D": v["D"], "err": v["err"]} for d, v in dirs.items()}
                  for g, dirs in results["D"].items()}}


def arrhenius(entries, group, direction):
    """Fit of D(T) = D0 exp(-Ea / kB T) over the entries that have T and D for the group and direction."""
    rows = [(e["T"], e["D"][group][direction]["D"], e["D"][group][direction].get("err"))
            for e in entries if e.get("T") and group in e["D"] and direction in e["D"][group]]
    rows = [r for r in rows if r[1] is not None and np.isfinite(r[1]) and r[1] > 0]
    if len(rows) < 2:
        raise ValueError("At least two runs with a temperature and D > 0 are needed")
    t, d, e = (np.array([r[k] if r[k] is not None else np.nan for r in rows], float) for k in range(3))
    fit = dif.arrhenius_fit(t, d, e if np.all(np.isfinite(e) & (e > 0)) else None)
    fit["T"], fit["D"], fit["err"] = t.tolist(), d.tolist(), e.tolist()
    return fit


def analyse_path(path, settings=None, frame_dt=None, temperature=None, step=1):
    """Read and analyse a trajectory file (for runs added to an Arrhenius fit)."""
    from snow.gui.core.io import open_source
    source = open_source(path)
    timing = detect_timing(source, 0, step)
    frame_dt = frame_dt or timing["frame_dt"]
    if not frame_dt:
        raise ValueError(f"{os.path.basename(path)}: time between frames unknown ({timing['how']})")
    traj = read_trajectory(source, range(0, source.n_frames, step))
    if temperature:
        traj["temperature"] = temperature
    results = analyse(traj, frame_dt, settings)
    results["source"] = source.path
    return results


def save(results, path):
    with open(path, "w") as f:
        json.dump(results, f)


def export_csv(results, base):
    """Curves and tables as CSV files base_msd.csv, base_D.csv, base_vacf.csv, base_vdos.csv (and
    base_arrhenius.csv). Returns the paths written."""
    written = []
    groups = results["groups"]
    cols, data = ["t_ps"], [results["lag_ps"]]
    for g in groups:
        for d in dif.DIRECTIONS:
            cols.append(f"msd_{g}_{d}_A2")
            data.append(results["msd"][g][d])
    path = base + "_msd.csv"
    np.savetxt(path, np.column_stack(data), delimiter=",", header=",".join(cols), comments="")
    written.append(path)
    path = base + "_D.csv"
    with open(path, "w") as f:
        f.write("group,direction,D_A2/ps,err_A2/ps,D_cm2/s,err_cm2/s,regression_stderr_A2/ps,fit_points\n")
        for g in groups:
            for d, v in results["D"][g].items():
                f.write(f"{g},{d},{v['D']:.6g},{v['err']:.6g},{v['D'] * dif.A2PS_TO_CM2S:.6g},"
                        f"{v['err'] * dif.A2PS_TO_CM2S:.6g},{v['stderr']:.6g},{v['n']}\n")
    written.append(path)
    v = results.get("vacf")
    if v:
        path = base + "_vacf.csv"
        cols = ["t_ps"] + [f"vacf_{g}" for g in groups] + [f"D_vacf_{g}_A2/ps" for g in groups]
        np.savetxt(path, np.column_stack([v["lag_ps"]] + [v["C"][g] for g in groups] + [v["D_t"][g] for g in groups]),
                   delimiter=",", header=",".join(cols), comments="")
        written.append(path)
        path = base + "_vdos.csv"
        np.savetxt(path, np.column_stack([v["freq_THz"]] + [v["vdos"][g] for g in groups]), delimiter=",",
                   header=",".join(["freq_THz"] + [f"vdos_{g}" for g in groups]), comments="")
        written.append(path)
    entries = [e for e in results.get("arrhenius", []) if "D" in e]       # (with the coefficients)
    if entries:
        path = base + "_arrhenius.csv"
        with open(path, "w") as f:
            f.write("label,T_K,group,direction,D_A2/ps,err_A2/ps\n")
            for e in entries:
                for g, dirs in e["D"].items():
                    for d, x in dirs.items():
                        f.write(f"{e['label']},{e['T']},{g},{d},{x['D']:.6g},{x['err']:.6g}\n")
        written.append(path)
    return written
