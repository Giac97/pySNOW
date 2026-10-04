"""Statistics of time series (attributes along a trajectory): running averages, block averaging, autocorrelation
and integrated correlation time, effective number of independent samples, equilibration detection and drift.

References: Flyvbjerg & Petersen, J. Chem. Phys. 91, 461 (1989) (block averaging); Sokal, Monte Carlo methods in
statistical mechanics (1997) (automatic windowing of the integrated correlation time); Chodera, J. Chem. Theory
Comput. 12, 1799 (2016) (equilibration by maximum number of uncorrelated samples).
"""

import numpy as np


def running_average(y, window):
    """Centred moving average (window in samples, shrunk at the ends); NaNs are ignored."""
    y = np.asarray(y, float)
    window = max(1, int(window))
    if window == 1 or len(y) < 2:
        return y.copy()
    ok = np.isfinite(y)
    values = np.where(ok, y, 0.0)
    c = np.concatenate([[0.0], np.cumsum(values)])
    n = np.concatenate([[0], np.cumsum(ok)])
    half = window // 2
    lo = np.clip(np.arange(len(y)) - half, 0, len(y))
    hi = np.clip(np.arange(len(y)) + window - half, 0, len(y))
    counts = n[hi] - n[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, (c[hi] - c[lo]) / np.maximum(counts, 1), np.nan)


def autocorrelation(y, max_lag=None):
    """Normalized autocorrelation function C(t) (C(0) = 1) by FFT."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 2:
        return np.ones(1)
    d = y - y.mean()
    var = np.dot(d, d)
    if var == 0:
        return np.concatenate([[1.0], np.zeros(n - 1)])[: max_lag or n]
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(d, size)
    acf = np.fft.irfft(f * np.conj(f), size)[:n] / var
    return acf[: max_lag or n]


def correlation_time(y, c=5.0):
    """Integrated autocorrelation time τ (in samples, τ = 1/2 + Σ C(t)) with Sokal's automatic window (t < c τ).
    Uncorrelated data give τ ≈ 0.5; the statistical inefficiency is g = 2τ."""
    acf = autocorrelation(y)
    if len(acf) < 3:
        return 0.5
    tau = 0.5 + np.cumsum(acf[1:])
    for m in range(1, len(tau)):
        if m >= c * tau[m - 1]:
            return float(max(tau[m - 1], 0.5))
    return float(max(tau[-1], 0.5))


def statistical_inefficiency(y):
    return 2.0 * correlation_time(y)


def block_averages(y, min_blocks=4):
    """Flyvbjerg-Petersen blocking: (block sizes, standard error of the mean at each size, error of the error).
    The plateau of the SEM estimates the true error of the mean of correlated data."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    sizes, sems, errs = [], [], []
    size = 1
    data = y.copy()
    while len(data) >= min_blocks:
        n = len(data)
        var = np.var(data, ddof=1) if n > 1 else 0.0
        sem = np.sqrt(var / n)
        sizes.append(size)
        sems.append(sem)
        errs.append(sem / np.sqrt(2 * (n - 1)) if n > 1 else 0.0)
        m = n // 2
        data = 0.5 * (data[: 2 * m: 2] + data[1: 2 * m: 2])
        size *= 2
    return np.array(sizes), np.array(sems), np.array(errs)


def block_sem(y):
    """Error of the mean from the blocking plateau (largest SEM within the error bars of the following ones)."""
    sizes, sems, errs = block_averages(y)
    if not len(sems):
        return float("nan")
    for k in range(len(sems)):
        rest = sems[k:]
        if np.all(np.abs(rest - sems[k]) <= errs[k:] + errs[k]) and len(rest) >= 2:
            return float(sems[k])
    return float(sems.max())


def detect_equilibration(y, n_points=50):
    """Start t0 of the production part maximizing the number of uncorrelated samples (N - t0) / g(t0) (Chodera).
    Returns (t0, g at t0, effective number of samples)."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 10:
        return 0, statistical_inefficiency(y) if n > 2 else 1.0, float(n)
    best = (0, 1.0, -1.0)
    for t0 in np.unique(np.linspace(0, n - 5, min(n_points, n - 4)).astype(int)):
        g = statistical_inefficiency(y[t0:])
        neff = (n - t0) / g
        if neff > best[2]:
            best = (int(t0), g, neff)
    return best


def drift(x, y):
    """Slope of a linear fit (per unit of x) and its standard error."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan"), float("nan")
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    dof = len(x) - 2
    s2 = (res[0] / dof) if len(res) and dof > 0 else np.var(y - A @ coef) * len(x) / max(dof, 1)
    se = np.sqrt(s2 / np.sum((x - x.mean()) ** 2))
    return float(coef[0]), float(se)


def summary(y, x=None, discard=0):
    """Statistics of a series after discarding the first `discard` samples: mean, std, min, max, SEM (blocking),
    correlation time τ and effective samples, automatically detected equilibration, drift per unit of x."""
    y = np.asarray(y, float)
    x = np.arange(len(y), dtype=float) if x is None else np.asarray(x, float)
    t0_auto, _g, _n = detect_equilibration(y)
    yp, xp = y[discard:], x[discard:]
    finite = yp[np.isfinite(yp)]
    if not len(finite):
        return {}
    tau = correlation_time(finite)
    slope, slope_err = drift(xp, yp)
    return {"mean": float(finite.mean()), "std": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
            "min": float(finite.min()), "max": float(finite.max()), "sem": block_sem(finite),
            "tau": tau, "n_eff": len(finite) / (2 * tau), "n": len(finite), "equilibration": int(t0_auto),
            "drift": slope, "drift_err": slope_err}
