"""Green-Kubo thermal conductivity of LAMMPS runs: from the heat flux files of the run folder (or any
fix ave/time / fix ave/correlate heat flux output) to a results file 'thermal.json' shown by results_thermal.py."""

import json
import os

import numpy as np

from snow.descriptors import green_kubo as gk

RESULTS_NAME = "thermal.json"


def _lists(a):
    return np.round(np.asarray(a, float), 10).tolist()


def default_plateau(lag_ps, hcacf_runs):
    """(t_min, t_max) of the plateau window: from the first zero of the run- and component-averaged HCACF to
    three times later (bounded by the longest correlation time)."""
    t = np.asarray(lag_ps, float)
    c = np.mean([np.asarray(h, float).mean(axis=1) for h in hcacf_runs], axis=0)
    neg = np.flatnonzero(c <= 0)
    t0 = t[neg[0]] if len(neg) else t[-1] / 3
    t0 = max(t0, t[min(2, len(t) - 1)])
    return float(t0), float(min(t[-1], 3 * t0))


def analyse_files(paths, temperature=None, volume=None, timestep=None, sample_every=None, max_corr_ps=None,
                  n_segments=8, progress=None):
    """Results dict ('thermal' kind) from heat flux series or correlation files of independent runs (metal
    units: J·V in eV·Å/ps, time step in ps, volume in Å³).

    temperature: K, or None to use the mean temperature column of each flux file; sample_every: steps between
    flux samples (None: from the file); max_corr_ps: longest correlation time (None: 1/10 of the run, or the
    length of fix ave/correlate)."""
    if not paths:
        raise ValueError("Choose at least one heat flux file")
    if not volume or volume <= 0:
        raise ValueError("The volume of the cell is needed (Å³)")
    if not timestep or timestep <= 0:
        raise ValueError("The MD time step is needed (ps)")
    runs = []
    dt_sample = None
    for k, path in enumerate(paths):
        if progress:
            progress(k, os.path.basename(path))
        kind = gk.file_kind(path)
        if kind == "correlate":
            blocks = gk.read_correlate(path)
            lags = blocks[-1][1]
            dts = float(np.median(np.diff(lags))) * timestep if len(lags) > 1 else timestep
            run = gk.analyse_correlate(blocks, timestep)
            t_run = temperature
            n_samples = int(blocks[-1][2][0])
        else:
            data = gk.read_flux_series(path)
            steps = data["steps"]
            every = float(np.median(np.diff(steps))) if len(steps) > 1 and kind == "series" else (sample_every or 1)
            if sample_every and kind != "series":
                every = sample_every
            dts = every * timestep
            n = len(data["flux"])
            max_lag = int(round(max_corr_ps / dts)) + 1 if max_corr_ps else max(2, n // 10)
            run = gk.analyse_series(data["flux"], dts, max_lag, n_segments)
            t_run = temperature or (float(np.mean(data["temperature"])) if data["temperature"] is not None
                                    else None)
            n_samples = n
        if t_run is None or t_run <= 0:
            raise ValueError(f"{os.path.basename(path)}: no temperature column, give the temperature")
        if dt_sample is not None and abs(dts - dt_sample) > 1e-9 * dt_sample:
            raise ValueError("The files have different sampling intervals")
        dt_sample = dts
        runs.append({"file": os.path.abspath(path), "kind": kind, "temperature": t_run, "n_samples": n_samples,
                     "hcacf": run["hcacf"], "segments": run["segments"], "cumulative": run["cumulative"]})
    n_lag = min(len(r["hcacf"]) for r in runs)
    if max_corr_ps:
        n_lag = min(n_lag, int(round(max_corr_ps / dt_sample)) + 1)
    for r in runs:                                       # common lag grid
        r["hcacf"] = _lists(np.asarray(r["hcacf"])[:n_lag])
        r["segments"] = [_lists(np.asarray(s)[:n_lag]) for s in r["segments"]]
        r["cumulative"] = [[float(t), _lists(np.asarray(c)[:n_lag])] for t, c in r["cumulative"]]
    lag = np.arange(n_lag) * dt_sample
    t_min, t_max = default_plateau(lag, [r["hcacf"] for r in runs])
    return {"pysnow_results": "thermal", "method": "Green-Kubo", "units": "metal", "volume": float(volume),
            "temperature": float(np.mean([r["temperature"] for r in runs])), "timestep": float(timestep),
            "dt_sample_ps": float(dt_sample), "lag_ps": _lists(lag), "plateau": [t_min, t_max], "runs": runs}


def analyse_run_folder(directory, max_corr_ps=None, out=None):
    """Analyse the outputs of a Green-Kubo run written by pySNOW (green_kubo.json + heat flux files) and write
    the results file. Returns its path."""
    info, files = gk.find_run_files(directory)
    if not files:
        raise ValueError(f"No heat flux files in {directory}")
    if not info:
        raise ValueError(f"{directory}: green_kubo.json (settings of the run) not found")
    # the correlation length of the input sets the longest correlation time
    corr = max_corr_ps or info["sample_every"] * info["correlation_length"] * info["timestep"]
    results = analyse_files(files, None, info["volume"], info["timestep"], info["sample_every"], corr)
    results["settings"] = info
    path = out or os.path.join(directory, RESULTS_NAME)
    save(results, path)
    return path


def save(results, path):
    with open(path, "w") as f:
        json.dump(results, f)


def export_csv(results, summary, path):
    """κ(t) and the HCACF of the average over runs, one row per correlation time."""
    t = np.asarray(results["lag_ps"], float)
    c = np.mean([np.asarray(r["hcacf"], float) for r in results["runs"]], axis=0)
    k = summary["kappa_t"]
    header = ("t_ps,hcacf_x,hcacf_y,hcacf_z,kappa_x_W/mK,kappa_y_W/mK,kappa_z_W/mK,kappa_avg_W/mK")
    data = np.column_stack([t, c, k, k.mean(axis=1)])
    np.savetxt(path, data, delimiter=",", header=header, comments="")
