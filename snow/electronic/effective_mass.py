"""Effective masses at the band edges (QE task 'effective_mass', snow.electronic.qe_analysis_tasks; results panel
results_effective_mass).

The valence band maximum and the conduction band minimum are located on a band structure along a path; fine k-lines
through each edge along chosen directions (those of the path through the edge and/or Cartesian ones) are then
computed and fitted within an energy window from the edge:

* parabolic       E(k) = E₀ + b·t + ħ²t²/2m*  (t: distance along the line, 1/Å; the linear term absorbs an edge
                  slightly off the line centre)
* non-parabolic   Kane: ε(1 + αε) = ħ²t²/2m*  (ε = |E − E_edge|)
* finite differences  m* = ħ² / (d²E/dt²) from the three points closest to the edge

Masses are in units of the electron mass; hole masses are given as positive numbers (a band curving the wrong way
along a direction, e.g. a saddle point, gives a negative value and is flagged).
"""

import re

import numpy as np

HBAR2_2ME = 3.80998212       # ħ²/2mₑ, eV·Å²


def band_edges(energies, n_electrons, nspin=1, fermi=None):
    """{'vbm': (k index, band index, energy), 'cbm': (...), 'gap'} of a band structure (n_k, n_b) eV (spin channel
    0); None for a metal. Insulators: occupied bands = electrons / 2 (nspin 1)."""
    e = np.asarray(energies, float)
    if e.ndim == 3:
        e = e[:, :, 0]
    n_occ = n_electrons / (1 if nspin == 2 else 2) if n_electrons else None
    if n_occ is None or abs(n_occ - round(n_occ)) > 1e-6 or not 0 < round(n_occ) < e.shape[1]:
        if fermi is None:
            return None
        n_occ = int(np.sum(e.mean(axis=0) <= fermi))
    n_occ = int(round(n_occ))
    vb, cb = e[:, n_occ - 1], e[:, n_occ]
    kv, kc = int(np.argmax(vb)), int(np.argmin(cb))
    if cb[kc] <= vb[kv] + 1e-4:
        return None
    return {"vbm": (kv, n_occ - 1, float(vb[kv])), "cbm": (kc, n_occ, float(cb[kc])),
            "gap": float(cb[kc] - vb[kv]), "n_occ": n_occ}


def path_directions(kpoints, k0, breaks=(), tolerance=1e-4):
    """Unit directions (Cartesian) of the path segments through the k-point k0 (every occurrence on the path),
    antiparallel duplicates removed."""
    k = np.asarray(kpoints, float)
    hits = np.where(np.linalg.norm(k - np.asarray(k0), axis=1) < tolerance)[0]
    breaks = set(breaks or ())
    dirs = []
    for i in hits:
        for j in (i - 1, i + 1):
            if not 0 <= j < len(k):
                continue
            if (j == i + 1 and (i + 1) in breaks) or (j == i - 1 and i in breaks):
                continue
            d = k[j] - k[i]
            n = np.linalg.norm(d)
            if n > 1e-9:
                dirs.append(d / n)
    return _unique_directions(dirs)


def _unique_directions(dirs, angle=3.0):
    out = []
    for d in dirs:
        d = np.asarray(d, float) / np.linalg.norm(d)
        if all(abs(np.dot(d, o)) < np.cos(np.radians(angle)) for o in out):
            out.append(d)
    return out


def parse_directions(text):
    """Tokens of the directions setting: 'path' and Cartesian directions as '100', '1-10', '1 1 0' (separated by
    ',' or ';'). Returns (use_path, [unit vectors])."""
    use_path, dirs = False, []
    for tok in re.split(r"[;,]", text or ""):
        tok = tok.strip()
        if not tok:
            continue
        if tok.lower() == "path":
            use_path = True
            continue
        if " " in tok:
            v = [float(x) for x in tok.split()]
        else:
            v, k = [], 0
            while k < len(tok):
                if tok[k] == "-":
                    v.append(-float(tok[k + 1]))
                    k += 2
                else:
                    v.append(float(tok[k]))
                    k += 1
        if len(v) != 3 or not np.any(v):
            raise ValueError(f"Direction '{tok}': three numbers, e.g. 100, 1-10 or '1 1 0'")
        dirs.append(np.asarray(v) / np.linalg.norm(v))
    return use_path, dirs


def direction_label(d):
    """'[1 0 0]'-like label of a Cartesian direction (small integers when possible)."""
    d = np.asarray(d, float)
    m = np.max(np.abs(d))
    for scale in (1, 2, 3, 4, 6):
        v = d / m * scale
        if np.allclose(v, np.round(v), atol=0.03):
            return "[" + " ".join(f"{int(round(x))}" for x in v) + "]"
    return "[" + " ".join(f"{x:.2f}" for x in d) + "]"


def k_lines(k0, directions, k_range, n_half):
    """Cartesian k-points (1/Å) of lines k0 + t·d, t in [−k_range, k_range] (2·n_half + 1 points each), and t."""
    t = np.linspace(-k_range, k_range, 2 * int(n_half) + 1)
    return [np.asarray(k0, float) + t[:, None] * np.asarray(d, float)[None, :] for d in directions], t


def edge_bands(energies_at_k0, edge_band, edge_energy, kind, tolerance=0.01):
    """Bands degenerate with the edge band at the edge (within tolerance eV): the valence ones below/at the VBM
    or the conduction ones at the CBM."""
    e = np.asarray(energies_at_k0, float)
    if kind == "vbm":
        return [b for b in range(edge_band, -1, -1) if abs(e[b] - edge_energy) < tolerance] or [edge_band]
    return [b for b in range(edge_band, len(e)) if abs(e[b] - edge_energy) < tolerance] or [edge_band]


def fit_line(t, energies, kind, window_meV=50.0):
    """Fits of one band along one line through an edge (t = 0 at the edge). Returns {'m_parabolic', 'm_kane',
    'alpha' (1/eV), 'm_fd', 'n_points', 'rms_meV', 'curvature_ok', 'edge_offset' (1/Å), 'coef' (c, b, a)}; masses
    in mₑ, positive for electrons at a minimum and holes at a maximum."""
    t, e = np.asarray(t, float), np.asarray(energies, float)
    i0 = int(np.argmin(np.abs(t)))
    sign = 1.0 if kind == "cbm" else -1.0
    eps = sign * (e - e[i0])                       # ≥ 0 near a proper extremum
    sel = np.abs(e - e[i0]) <= window_meV / 1000.0
    # a contiguous window around the edge
    lo = hi = i0
    while lo - 1 >= 0 and sel[lo - 1]:
        lo -= 1
    while hi + 1 < len(t) and sel[hi + 1]:
        hi += 1
    idx = np.arange(lo, hi + 1)
    if len(idx) < 3:
        idx = np.arange(max(0, i0 - 1), min(len(t), i0 + 2))
    out = {"n_points": int(len(idx)), "t_range": [float(t[idx[0]]), float(t[idx[-1]])]}
    a2, b1, c0 = np.polyfit(t[idx], e[idx], 2)
    out["coef"] = [float(c0), float(b1), float(a2)]
    out["rms_meV"] = float(np.sqrt(np.mean((np.polyval([a2, b1, c0], t[idx]) - e[idx]) ** 2)) * 1000)
    out["m_parabolic"] = float(sign * HBAR2_2ME / a2) if abs(a2) > 1e-12 else None
    out["edge_offset"] = float(-b1 / (2 * a2)) if abs(a2) > 1e-12 else 0.0
    out["curvature_ok"] = bool(sign * a2 > 0)
    # finite differences (three points closest to the edge, uniform step)
    if 0 < i0 < len(t) - 1:
        h = t[i0 + 1] - t[i0]
        d2 = (e[i0 + 1] - 2 * e[i0] + e[i0 - 1]) / h ** 2
        out["m_fd"] = float(sign * 2 * HBAR2_2ME / d2) if abs(d2) > 1e-12 else None
    # Kane: t² = p ε + q ε², m = ħ²/2mₑ · p, α = q / p (points on the proper side only)
    ok = idx[(eps[idx] > 1e-6)]
    if len(ok) >= 2 and out["curvature_ok"]:
        a = np.column_stack([eps[ok], eps[ok] ** 2])
        (p, q), *_ = np.linalg.lstsq(a, t[ok] ** 2, rcond=None)
        if p > 0:
            out["m_kane"] = float(HBAR2_2ME * p)
            out["alpha"] = float(q / p)
    return out


def analyze(lines, window_meV=50.0):
    """Rows of fits of every band of every line (see fit_line) for the panel and the results."""
    rows = []
    for line in lines:
        t = np.asarray(line["t"], float)
        for label, energies in line["bands"].items():
            r = fit_line(t, energies, line["edge"], window_meV)
            r.update(edge=line["edge"], direction=line["direction"], band=label, line=line["name"])
            rows.append(r)
    return rows


__all__ = ["HBAR2_2ME", "band_edges", "path_directions", "parse_directions", "direction_label", "k_lines",
           "edge_bands", "fit_line", "analyze"]
