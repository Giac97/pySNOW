"""Melting and phase detection: Lindemann index, solid/liquid classification of atoms from Steinhardt bond order
(q6 connectivity), and the melting temperature from caloric curves of heating runs."""

import numpy as np
from scipy.spatial.distance import pdist, squareform

from snow.descriptors.steinhardt import peratom_qlm


def lindemann_index(movie, peratom=True):
    """Lindemann index of a sequence of configurations (same atoms in the same order).

    delta_i = 1/(N-1) sum_j sqrt(<r_ij^2> - <r_ij>^2) / <r_ij>, delta = mean_i delta_i (Zhou et al.). Values above
    ~0.1 (bulk) or ~0.03-0.05 (clusters, per pair fluctuations) indicate melting.

    Parameters
    ----------
    movie : sequence of (N, 3) arrays
    peratom : bool
        also return the per-atom values

    Returns
    -------
    delta : float, and delta_i (N,) if peratom
    """
    frames = [np.asarray(c, float) for c in movie]
    if len(frames) < 2:
        raise ValueError("The Lindemann index needs at least two frames")
    n = len(frames[0])
    if any(len(f) != n for f in frames):
        raise ValueError("The Lindemann index needs the same atoms in every frame")
    s1 = np.zeros(n * (n - 1) // 2)
    s2 = np.zeros_like(s1)
    for f in frames:
        d = pdist(f)
        s1 += d
        s2 += d * d
    mean = s1 / len(frames)
    var = np.maximum(s2 / len(frames) - mean ** 2, 0.0)
    ratio = np.sqrt(var) / np.maximum(mean, 1e-12)
    per_atom = squareform(ratio).sum(axis=1) / max(n - 1, 1)
    delta = float(per_atom.mean())
    return (delta, per_atom) if peratom else delta


def solid_like(coords, cut_off, threshold=0.5, min_bonds=7, l=6, pbc=False, box=None):
    """Solid/liquid classification of atoms by bond-order connectivity (ten Wolde, Ruiz-Montero, Frenkel).

    Two neighbours are 'connected' when the normalized q_l vectors are aligned, Re(q(i)·q(j)*) > threshold; an atom
    is solid-like with at least `min_bonds` connections (7 for bulk; use ~5-6 for small clusters whose surface atoms
    have few neighbours).

    Returns
    -------
    solid : (N,) bool
    bonds : (N,) int, number of connections of every atom
    """
    coords = np.asarray(coords, float)
    qlm, neigh = peratom_qlm(coords, l, cut_off, pbc=pbc, box=box)
    norm = np.linalg.norm(qlm, axis=1)
    q = qlm / np.where(norm > 0, norm, 1.0)[:, None]
    bonds = np.zeros(len(coords), int)
    for i, nb in enumerate(neigh):
        nb = np.asarray([j for j in nb if j != i], int)
        if len(nb):
            bonds[i] = int(np.sum(np.real(q[nb] @ np.conj(q[i])) > threshold))
    return bonds >= min_bonds, bonds


def solid_like_cna(movie, cut_off, extra=None, pbc=False, box=None):
    """Solid-like atoms: those whose environment is a recognized CNA pattern (crystal, surface, twin or
    icosahedral motifs; see snow.descriptors.cna) in the positions averaged over the frames of `movie` (a few
    frames remove the thermal noise). Works for clusters (where q6 connectivity fails for icosahedral order) and
    crystals; liquid environments are not recognized.

    extra: user patterns {key: id} (snow.descriptors.cnap_library.CNAPLibrary().extra())."""
    from snow.descriptors.cna import cnap_peratom
    frames = [np.asarray(m, float) for m in (movie if isinstance(movie, (list, tuple)) else [movie])]
    avg = np.mean(frames, axis=0)
    ids = np.asarray(cnap_peratom(avg, cut_off, pbc=pbc, box=box, extra=extra))
    return ids != 0, ids


def smooth(y, window):
    """Moving average with a window of `window` points (odd), edges with the available points."""
    y = np.asarray(y, float)
    window = max(1, int(window) | 1)
    if window == 1 or len(y) < 3:
        return y.copy()
    kernel = np.ones(window)
    num = np.convolve(y, kernel, "same")
    den = np.convolve(np.ones_like(y), kernel, "same")
    return num / den


def caloric_curve(temperature, energy, n_bins=40):
    """Energy averaged in temperature bins: (T centres, <E>, number of points per bin)."""
    t, e = np.asarray(temperature, float), np.asarray(energy, float)
    ok = np.isfinite(t) & np.isfinite(e)
    t, e = t[ok], e[ok]
    if len(t) < 4:
        raise ValueError("Too few points for a caloric curve")
    edges = np.linspace(t.min(), t.max(), n_bins + 1)
    idx = np.clip(np.digitize(t, edges) - 1, 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins)
    sums = np.bincount(idx, weights=e, minlength=n_bins)
    keep = counts > 0
    centres = 0.5 * (edges[1:] + edges[:-1])
    return centres[keep], sums[keep] / counts[keep], counts[keep]


def melting_temperature(temperature, energy, n_bins=40, smoothing=3):
    """Melting temperature from a heating run: the maximum of the heat capacity C = d<E>/dT of the caloric curve.

    Returns a dict with Tm, the latent-heat-like energy jump across the peak, and the curves (T, <E>, C)."""
    t, e, _ = caloric_curve(temperature, energy, n_bins)
    e_s = smooth(e, smoothing)
    c = np.gradient(e_s, t)
    k = int(np.argmax(c))
    # energy jump: difference between linear fits of the solid and liquid branches extrapolated at Tm
    lo, hi = slice(0, max(2, k - 2)), slice(min(len(t) - 2, k + 3), len(t))
    jump = np.nan
    if len(t[lo]) >= 2 and len(t[hi]) >= 2:
        fs, fl = np.polyfit(t[lo], e[lo], 1), np.polyfit(t[hi], e[hi], 1)
        jump = float(np.polyval(fl, t[k]) - np.polyval(fs, t[k]))
    return {"Tm": float(t[k]), "C_max": float(c[k]), "jump": jump, "T": t, "E": e, "C": c}


def crossing(x, y, level):
    """First x where y crosses `level` upwards (linear interpolation), or None."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    above = np.flatnonzero((y[:-1] < level) & (y[1:] >= level))
    if not len(above):
        return None
    k = above[0]
    return float(x[k] + (level - y[k]) * (x[k + 1] - x[k]) / (y[k + 1] - y[k]))


def analyse_heating_run(temperatures, energies, movie, cut_off, block=20, min_bonds=6, threshold=0.5, pbc=False,
                        box=None, n_bins=30, method="cna", average=5, extra=None):
    """Melting of a heating run, in blocks of `block` consecutive frames.

    For every block: mean temperature and energy, Lindemann index of the block, solid fraction around its middle
    frame (method 'cna': recognized CNA patterns of the positions averaged over `average` frames; 'q6': bond-order
    connectivity of the middle frame). The melting temperature is estimated from the heat capacity peak of the
    caloric curve, from the crossing of the Lindemann index halfway between its low and high temperature values, and
    from the 50% crossing of the solid fraction.

    temperatures, energies: per frame (energies may be None); movie: positions per frame.
    """
    n = len(movie)
    t = np.asarray(temperatures, float)
    out = {"T": [], "E": [], "lindemann": [], "solid": []}
    for start in range(0, n - block + 1, block):
        frames = movie[start:start + block]
        out["T"].append(float(np.nanmean(t[start:start + block])))
        out["E"].append(float(np.nanmean(np.asarray(energies[start:start + block], float)))
                        if energies is not None else np.nan)
        out["lindemann"].append(lindemann_index(frames, peratom=False))
        mid = len(frames) // 2
        if method == "cna":
            half = max(0, int(average) // 2)
            solid, _ = solid_like_cna(frames[max(0, mid - half):mid + half + 1], cut_off, extra, pbc, box)
        else:
            solid, _ = solid_like(frames[mid], cut_off, threshold, min_bonds, pbc=pbc, box=box)
        out["solid"].append(float(solid.mean()))
    for k in out:
        out[k] = np.asarray(out[k], float)
    if len(out["T"]) < 3:
        raise ValueError(f"Too few blocks ({len(out['T'])}): use a smaller block or a longer run")
    order = np.argsort(out["T"])
    for k in out:
        out[k] = out[k][order]
    estimates = {}
    if energies is not None and np.isfinite(out["E"]).sum() >= 4:
        res = melting_temperature(out["T"], out["E"], n_bins=min(n_bins, len(out["T"])))
        out["caloric"] = res
        estimates["heat capacity peak"] = res["Tm"]
    lin = smooth(out["lindemann"], 3)
    n_end = max(1, len(lin) // 6)
    level = 0.5 * (np.mean(lin[:n_end]) + np.mean(lin[-n_end:]))
    tm = crossing(out["T"], lin, level)
    if tm is not None:
        estimates["Lindemann midpoint"] = tm
    tm = crossing(out["T"], 1.0 - smooth(out["solid"], 3), 0.5)
    if tm is not None:
        estimates["50% solid"] = tm
    out["estimates"] = estimates
    return out
