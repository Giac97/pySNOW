"""Equations of state E(V): third-order Birch-Murnaghan, Vinet and Murnaghan fits of energies computed at scaled
volumes (QE task 'eos', snow.electronic.qe_analysis_tasks; results panel results_qe_eos).

Energies in eV, volumes in Å³; bulk moduli are returned in GPa (1 eV/Å³ = 160.21766 GPa).
"""

import numpy as np

EV_A3_GPA = 160.21766208


def birch_murnaghan(v, e0, v0, b0, bp):
    """Third-order Birch-Murnaghan E(V) (b0 in eV/Å³)."""
    eta = (v0 / np.asarray(v, float)) ** (2.0 / 3.0)
    return e0 + 9.0 * v0 * b0 / 16.0 * ((eta - 1.0) ** 3 * bp + (eta - 1.0) ** 2 * (6.0 - 4.0 * eta))


def vinet(v, e0, v0, b0, bp):
    """Vinet (Rose-Vinet universal) E(V)."""
    x = (np.asarray(v, float) / v0) ** (1.0 / 3.0)
    eta = 1.5 * (bp - 1.0)
    return e0 + 2.0 * b0 * v0 / (bp - 1.0) ** 2 * (2.0 - (5.0 + 3.0 * bp * (x - 1.0) - 3.0 * x)
                                                     * np.exp(-eta * (x - 1.0)))


def murnaghan(v, e0, v0, b0, bp):
    """Murnaghan E(V)."""
    v = np.asarray(v, float)
    return e0 + b0 * v / bp * ((v0 / v) ** bp / (bp - 1.0) + 1.0) - v0 * b0 / (bp - 1.0)


MODELS = {"Birch-Murnaghan": birch_murnaghan, "Vinet": vinet, "Murnaghan": murnaghan}


def fit_eos(volumes, energies, models=None):
    """Fit every model to the points: {model: {'e0' (eV), 'v0' (Å³), 'b0' (GPa), 'bp', 'rms_meV', 'residuals'
    (meV, per point)}} (a model whose fit fails gets {'error': message}). At least 4 points are needed."""
    from scipy.optimize import curve_fit
    v = np.asarray(volumes, float)
    e = np.asarray(energies, float)
    ok = np.isfinite(v) & np.isfinite(e)
    v, e = v[ok], e[ok]
    if len(v) < 4:
        raise ValueError("At least 4 volumes are needed for an equation of state")
    # starting point from a parabola in V
    a, b, c = np.polyfit(v, e, 2)
    v0 = -b / (2 * a) if a > 0 else v[np.argmin(e)]
    if not v.min() * 0.7 < v0 < v.max() * 1.3:
        v0 = v[np.argmin(e)]
    b0 = max(2 * a * v0, 1e-3)
    guess = [float(np.polyval([a, b, c], v0)), float(v0), float(b0), 4.0]
    out = {}
    for name, f in (models or MODELS).items():
        try:
            p, _cov = curve_fit(f, v, e, p0=guess, maxfev=20000)
            res = (e - f(v, *p)) * 1000.0
            out[name] = {"e0": float(p[0]), "v0": float(p[1]), "b0": float(p[2] * EV_A3_GPA), "bp": float(p[3]),
                         "rms_meV": float(np.sqrt(np.mean(res ** 2))), "residuals": res.tolist()}
        except Exception as err:            # (RuntimeError: no convergence, overflow of exotic points)
            out[name] = {"error": f"{type(err).__name__}: {err}"}
    return out


def evaluate(model, v, fit):
    """E(V) of a fit result (b0 in GPa) at volumes v."""
    return MODELS[model](v, fit["e0"], fit["v0"], fit["b0"] / EV_A3_GPA, fit["bp"])


def scale_cell(cell, positions, volume_factor, origin=None):
    """Cell and positions scaled isotropically to volume × volume_factor (fractional coordinates kept)."""
    cell = np.asarray(cell, float)
    origin = np.zeros(3) if origin is None else np.asarray(origin, float)
    s = float(volume_factor) ** (1.0 / 3.0)
    frac = (np.asarray(positions, float) - origin) @ np.linalg.inv(cell)
    new = cell * s
    return new, frac @ new + origin


__all__ = ["EV_A3_GPA", "MODELS", "birch_murnaghan", "vinet", "murnaghan", "fit_eos", "evaluate", "scale_cell"]
