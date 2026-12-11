"""Green-Kubo thermal conductivity from the heat flux of equilibrium molecular dynamics.

κ_αα = V / (kB T²) ∫₀^∞ <J_α(0) J_α(t)> dt, with J the heat flux (energy per area and time). LAMMPS' compute
heat/flux gives J·V (eV·Å/ps in metal units), so κ = 1 / (V kB T²) ∫ <(JV)(0) (JV)(t)> dt.

The heat current autocorrelation (HCACF) is computed from the flux series (fix ave/time output: every time origin,
by FFT) or read from the running average of fix ave/correlate. The running integral κ(t) has a plateau once the
HCACF has decayed; κ is its average over a window of correlation times chosen by the user, the error bar the spread
over independent runs or over consecutive segments of a run.

Reference: Schelling, Phillpot & Keblinski, Phys. Rev. B 65, 144306 (2002)."""

import json
import os

import numpy as np

KB_EV = 8.617333262e-5                       # eV/K
EV = 1.602176634e-19                         # J
# eV / (ps Å K) -> W / (m K): the units of (eV Å/ps)² ps / (Å³ eV/K K²)
METAL_TO_SI = EV / (1e-12 * 1e-10)
COMPONENTS = ("x", "y", "z")


# ---------------------------------------------------------------------------------------------
# LAMMPS outputs
# ---------------------------------------------------------------------------------------------

def file_kind(path):
    """'series' (fix ave/time: a flux per line), 'correlate' (fix ave/correlate) or 'columns' (plain table)."""
    with open(path, errors="replace") as f:
        head = [f.readline() for _ in range(4)]
    text = "".join(head)
    if "Time-correlated data" in text or "TimeDelta" in text:
        return "correlate"
    return "series" if "Time-averaged data" in text else "columns"


def _header(lines):
    """Column names of the last '#' header line."""
    names = []
    for line in lines:
        if line.startswith("#"):
            names = line[1:].split()
        else:
            break
    return names


def read_flux_series(path):
    """Heat flux series of a fix ave/time file (or a plain table of step Jx Jy Jz [T] columns).

    Returns {steps (n,), flux (n, 3) in the units of the file, temperature (n,) or None, columns}."""
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    names = _header(lines[:5])
    rows = [line.split() for line in lines if line.strip() and not line.startswith("#")]
    width = max(len(r) for r in rows) if rows else 0
    data = np.array([[float(x) for x in r] for r in rows if len(r) == width], float)
    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError(f"{os.path.basename(path)}: expected columns step Jx Jy Jz")
    names = names[1:] if len(names) == width else [f"c{k}" for k in range(1, width)]
    temperature = None
    for k, name in enumerate(names[3:], 4):
        if "temp" in name.lower():
            temperature = data[:, k]
    # duplicated steps (a restarted fix writes the first step again): keep the last value
    _, index = np.unique(data[::-1, 0], return_index=True)
    keep = np.sort(len(data) - 1 - index)
    return {"steps": data[keep, 0], "flux": data[keep, 1:4],
            "temperature": None if temperature is None else temperature[keep], "columns": names}


def read_correlate(path):
    """Blocks of a fix ave/correlate file with 'ave running' (cumulative averages) or 'ave one'.

    Returns [(timestep, lags in steps (p,), counts (p,), correlations (p, 3))] for the first three correlated
    columns (the auto-correlations of Jx, Jy, Jz)."""
    with open(path, errors="replace") as f:
        lines = [line for line in f.read().splitlines() if line.strip() and not line.startswith("#")]
    blocks = []
    i = 0
    while i < len(lines):
        head = lines[i].split()
        if len(head) != 2:
            i += 1
            continue
        step, n = int(float(head[0])), int(head[1])
        rows = [r.split() for r in lines[i + 1:i + 1 + n]]
        if len(rows) < n or any(len(r) < 6 for r in rows):
            break                                      # still being written
        a = np.array([[float(x) for x in r[:6]] for r in rows])
        blocks.append((step, a[:, 1], a[:, 2], a[:, 3:6]))
        i += 1 + n
    if not blocks:
        raise ValueError(f"{os.path.basename(path)}: no fix ave/correlate data")
    return blocks


def find_run_files(directory):
    """Settings ('green_kubo.json' written with the input) and flux or correlation files of a Green-Kubo run
    folder: (info dict or {}, [paths])."""
    info = {}
    path = os.path.join(directory, "green_kubo.json")
    if os.path.isfile(path):
        with open(path) as f:
            info = json.load(f)
    names = info.get("flux_files") or []
    files = [os.path.join(directory, n) for n in names if os.path.isfile(os.path.join(directory, n))]
    if not files:
        names = info.get("correlation_files") or []
        files = [os.path.join(directory, n) for n in names if os.path.isfile(os.path.join(directory, n))]
    if not files:
        import glob
        files = sorted(glob.glob(os.path.join(directory, "heatflux_*.dat"))) or \
            sorted(glob.glob(os.path.join(directory, "hcacf_*.dat")))
    return info, files


# ---------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------

def autocorrelation(flux, max_lag):
    """<J_α(0) J_α(t)> (max_lag, 3) averaged over every time origin (FFT, unbiased)."""
    j = np.asarray(flux, float)
    n = len(j)
    max_lag = max(2, min(int(max_lag), n))
    size = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(j, size, axis=0)
    c = np.fft.irfft(np.abs(spec) ** 2, size, axis=0)[:max_lag]
    return c / (n - np.arange(max_lag))[:, None]


def running_integral(c, dt):
    """Cumulative trapezoidal integral of c (lags, ...) sampled every dt, starting at 0."""
    c = np.asarray(c, float)
    out = np.zeros_like(c)
    out[1:] = np.cumsum(0.5 * (c[1:] + c[:-1]) * dt, axis=0)
    return out


def kappa_factor(volume, temperature):
    """Factor converting ∫ <(JV)(0)(JV)(t)> dt (metal units, (eV Å/ps)² ps) to κ in W/(m K)."""
    return METAL_TO_SI / (KB_EV * temperature ** 2 * volume)


def plateau(times, kappa_t, t_min, t_max):
    """Mean of κ(t) (n, ...) over t_min <= t <= t_max (the plateau of the running integral)."""
    t = np.asarray(times, float)
    ok = (t >= t_min) & (t <= t_max)
    if not ok.any():
        ok = t >= t[-1]
    return np.asarray(kappa_t, float)[ok].mean(axis=0)


def analyse_series(flux, dt_sample, max_lag, n_segments=8, n_cumulative=12):
    """HCACF of a flux series (n, 3) for the whole run, for `n_segments` consecutive segments (independent
    estimates for the error bar) and for growing fractions of the run (convergence with the simulation time).

    Returns {hcacf (lags, 3), segments [(lags, 3)], cumulative [(time_ps, (lags, 3))]}."""
    j = np.asarray(flux, float)
    n = len(j)
    max_lag = max(2, min(int(max_lag), n // 2))
    out = {"hcacf": autocorrelation(j, max_lag), "segments": [], "cumulative": []}
    n_segments = min(int(n_segments), n // (2 * max_lag))         # segments at least twice the longest lag
    length = n // max(1, n_segments)
    if n_segments > 1:
        out["segments"] = [autocorrelation(j[k * length:(k + 1) * length], max_lag) for k in range(n_segments)]
    for k in range(1, n_cumulative + 1):
        m = int(round(n * k / n_cumulative))
        if m >= 2 * max_lag:
            out["cumulative"].append((m * dt_sample, autocorrelation(j[:m], max_lag)))
    return out


def analyse_correlate(blocks, dt_step, n_cumulative=12):
    """HCACF from fix ave/correlate blocks (lags in steps): the last block, and a selection of the earlier
    cumulative ones (convergence with the simulation time, if the file was written with 'ave running')."""
    first = blocks[0][0]
    pick = np.unique(np.linspace(0, len(blocks) - 1, min(n_cumulative, len(blocks))).round().astype(int))
    cumulative = [((blocks[k][0] - first) * dt_step, blocks[k][3]) for k in pick if blocks[k][0] > first]
    step, lags, counts, corr = blocks[-1]
    return {"hcacf": corr, "lags_steps": lags, "segments": [], "cumulative": cumulative}


def kappa_summary(results, t_min, t_max):
    """κ (W/m/K) from a results dict of 'thermal' kind (see snow.gui.core.thermal_tasks) for a plateau window:
    per run and component, the average over runs (and its standard error), per segment, and the convergence
    with the simulation time. Pure function of the stored HCACFs."""
    t = np.asarray(results["lag_ps"], float)
    dt = t[1] - t[0]
    runs = []
    for run in results["runs"]:
        f = kappa_factor(results["volume"], run.get("temperature") or results["temperature"])
        c = np.asarray(run["hcacf"], float)
        k_t = running_integral(c, dt) * f
        seg = [plateau(t, running_integral(np.asarray(s, float), dt) * f, t_min, t_max)
               for s in run.get("segments", [])]
        conv = [(ct, plateau(t, running_integral(np.asarray(cc, float), dt) * f, t_min, t_max))
                for ct, cc in run.get("cumulative", [])]
        runs.append({"kappa_t": k_t, "kappa": plateau(t, k_t, t_min, t_max), "segments": seg,
                     "convergence": conv})
    k_t = np.mean([r["kappa_t"] for r in runs], axis=0)
    values = np.array([r["kappa"] for r in runs])                  # (runs, 3)
    mean = values.mean(axis=0)
    if len(runs) > 1:
        err = values.std(axis=0, ddof=1) / np.sqrt(len(runs))
        avg_err = values.mean(axis=1).std(ddof=1) / np.sqrt(len(runs))
        how = f"standard error over {len(runs)} runs"
    else:
        seg = np.array(runs[0]["segments"])
        if len(seg) > 1:
            err = seg.std(axis=0, ddof=1) / np.sqrt(len(seg))
            avg_err = seg.mean(axis=1).std(ddof=1) / np.sqrt(len(seg))
            how = f"standard error over {len(seg)} segments of the run"
        else:
            err, avg_err, how = np.full(3, np.nan), float("nan"), "no error estimate (single correlation)"
    return {"kappa_t": k_t, "kappa": mean, "kappa_err": err, "kappa_avg": float(mean.mean()),
            "kappa_avg_err": float(avg_err), "error_from": how, "runs": runs}
