"""Wide-angle scattering of nanoparticles and crystals: powder X-ray/neutron diffraction from the Debye scattering
equation, total scattering structure functions S(q), F(q) and the reduced pair distribution function G(r), and
fits of computed patterns to experimental data.

The Debye equation I(q) = sum_ij f_i f_j sin(q r_ij) / (q r_ij) is exact for a finite set of atoms (clusters, or a
crystallite cut from a periodic structure); it is evaluated from histograms of the distances of every pair of
elements, which makes it fast for 10^4-10^5 atoms.
"""

import numpy as np
from scipy.spatial import cKDTree

from snow.misc.scattering_factors import NEUTRON_B, WAASMAIER_KIRFEL

# characteristic wavelengths (Å)
WAVELENGTHS = {"Cu Kα": 1.54056, "Mo Kα": 0.70930, "Co Kα": 1.78897, "Cr Kα": 2.28970, "Fe Kα": 1.93604,
               "Ag Kα": 0.55941}


def xray_form_factor(element, q):
    """Atomic X-ray form factor f(q) (electrons) of a neutral atom (Waasmaier-Kirfel)."""
    if element not in WAASMAIER_KIRFEL:
        raise ValueError(f"No X-ray form factor for '{element}'")
    a, b, c = WAASMAIER_KIRFEL[element]
    s2 = (np.asarray(q, float) / (4 * np.pi)) ** 2
    return c + sum(ai * np.exp(-bi * s2) for ai, bi in zip(a, b))


def neutron_length(element):
    """Coherent neutron scattering length (fm) of the natural element."""
    if element not in NEUTRON_B:
        raise ValueError(f"No neutron scattering length for '{element}'")
    return NEUTRON_B[element]


def scattering_factors(species, q, radiation="xray", debye_waller=0.0):
    """{element: f(q) array} including the Debye-Waller damping exp(-B s^2), s = q / 4 pi (B in Å², one value or
    {element: B})."""
    q = np.asarray(q, float)
    out = {}
    for el in species:
        f = xray_form_factor(el, q) if radiation == "xray" else np.full_like(q, neutron_length(el))
        b = debye_waller.get(el, 0.0) if isinstance(debye_waller, dict) else float(debye_waller)
        out[el] = f * np.exp(-b * (q / (4 * np.pi)) ** 2)
    return out


def pair_histograms(elements, coords, bin_width=0.005, r_max=None, chunk=2000):
    """Histograms of the distances between atoms of every pair of elements (each unordered pair counted once).

    Returns (bin centres, {(A, B): counts}) with A <= B."""
    elements = np.asarray(elements).astype(str)
    coords = np.asarray(coords, float)
    species = sorted(set(elements.tolist()))
    if r_max is None:
        r_max = float(np.linalg.norm(np.ptp(coords, axis=0))) + bin_width
    n_bins = int(np.ceil(r_max / bin_width)) + 1
    edges = np.arange(n_bins + 1) * bin_width
    hist = {(a, b): np.zeros(n_bins) for i, a in enumerate(species) for b in species[i:]}
    index = {el: np.flatnonzero(elements == el) for el in species}
    for i, a in enumerate(species):
        pa = coords[index[a]]
        for b in species[i:]:
            pb = coords[index[b]]
            tree = cKDTree(pb)
            for start in range(0, len(pa), chunk):
                block = pa[start:start + chunk]
                # all distances of the block to the B atoms, within r_max
                d = tree.sparse_distance_matrix(cKDTree(block), r_max, output_type="ndarray")
                dist = d["v"]
                if a == b:          # each pair once, no self distances
                    rows, cols = d["i"], d["j"] + start
                    dist = dist[rows > cols]
                dist = dist[dist > 0]
                hist[(a, b)] += np.histogram(dist, edges)[0]
    return 0.5 * (edges[1:] + edges[:-1]), hist


def debye_intensity(elements, coords, q, radiation="xray", debye_waller=0.0, bin_width=0.005, histograms=None):
    """Debye scattering intensity I(q) (electron units² for X-rays, fm² for neutrons) of a finite set of atoms."""
    elements = np.asarray(elements).astype(str)
    q = np.asarray(q, float)
    species = sorted(set(elements.tolist()))
    f = scattering_factors(species, q, radiation, debye_waller)
    r, hist = histograms if histograms is not None else pair_histograms(elements, coords, bin_width)
    counts = {el: int(np.sum(elements == el)) for el in species}
    intensity = sum(counts[el] * f[el] ** 2 for el in species)
    qr = np.outer(q, r)
    sinc = np.sinc(qr / np.pi)                     # sin(qr)/(qr)
    for (a, b), h in hist.items():
        nz = h > 0
        intensity = intensity + 2 * f[a] * f[b] * (sinc[:, nz] @ h[nz])
    return intensity


def two_theta_to_q(two_theta, wavelength):
    return 4 * np.pi * np.sin(np.radians(np.asarray(two_theta, float)) / 2) / wavelength


def q_to_two_theta(q, wavelength):
    x = np.clip(np.asarray(q, float) * wavelength / (4 * np.pi), -1, 1)
    return 2 * np.degrees(np.arcsin(x))


def crystallite(elements, coords, cell, diameter, center=None):
    """Spherical crystallite of `diameter` (Å) cut from a periodic structure (replicated as needed): the finite
    size gives the Scherrer broadening of the peaks."""
    elements = np.asarray(elements).astype(str)
    cell = np.asarray(cell, float)
    radius = diameter / 2
    heights = np.abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
    reps = np.ceil(radius / heights).astype(int) + 1
    shifts = np.array([[i, j, k] for i in range(-reps[0], reps[0] + 1) for j in range(-reps[1], reps[1] + 1)
                       for k in range(-reps[2], reps[2] + 1)], float) @ cell
    center = np.asarray(coords, float).mean(axis=0) if center is None else np.asarray(center, float)
    pos = (np.asarray(coords, float)[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    el = np.tile(elements, len(shifts))
    keep = np.linalg.norm(pos - center, axis=1) <= radius
    return el[keep], pos[keep]


def instrumental_broadening(x, y, fwhm):
    """Convolution with a Gaussian of full width at half maximum `fwhm` (units of x, uniform grid)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if fwhm <= 0 or len(x) < 3:
        return y.copy()
    dx = x[1] - x[0]
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2))) / dx
    half = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(y, half, mode="edge")
    return np.convolve(padded, k, mode="valid")


def powder_pattern(elements, coords, two_theta, wavelength=WAVELENGTHS["Cu Kα"], radiation="xray",
                   debye_waller=0.0, polarization=True, fwhm=0.0, bin_width=0.005, histograms=None):
    """Powder diffraction pattern I(2θ): Debye intensity, unpolarized-source polarization factor
    (1 + cos² 2θ)/2 for X-rays, and Gaussian instrumental broadening (fwhm in degrees)."""
    two_theta = np.asarray(two_theta, float)
    q = two_theta_to_q(two_theta, wavelength)
    intensity = debye_intensity(elements, coords, q, radiation, debye_waller, bin_width, histograms)
    if polarization and radiation == "xray":
        intensity = intensity * (1 + np.cos(np.radians(two_theta)) ** 2) / 2
    return instrumental_broadening(two_theta, intensity, fwhm)


def total_scattering(elements, coords, q, r, radiation="xray", lorch=False, debye_waller=0.0, bin_width=0.005,
                     histograms=None):
    """Total scattering functions in the Faber-Ziman normalization.

    S(q) = 1 + [I(q) - N <f²>] / (N <f>²), F(q) = q [S(q) - 1] and the reduced pair distribution function
    G(r) = (2/π) ∫ F(q) sin(qr) dq over the given q range (termination ripples as in experiments with that q_max;
    `lorch` damps them with the Lorch function).

    Returns (S, F, G)."""
    elements = np.asarray(elements).astype(str)
    q, r = np.asarray(q, float), np.asarray(r, float)
    species = sorted(set(elements.tolist()))
    n = len(elements)
    c = {el: np.sum(elements == el) / n for el in species}
    f = scattering_factors(species, q, radiation, debye_waller)
    mean_f2 = sum(c[el] * f[el] ** 2 for el in species)
    mean_f = sum(c[el] * f[el] for el in species)
    intensity = debye_intensity(elements, coords, q, radiation, debye_waller, bin_width, histograms)
    s = 1 + (intensity - n * mean_f2) / (n * mean_f ** 2)
    fq = q * (s - 1)
    window = np.ones_like(q)
    if lorch:
        qmax = q.max()
        window = np.sinc(q / qmax)                  # sin(pi q/qmax)/(pi q/qmax)
    integrand = fq * window
    g = 2 / np.pi * np.trapezoid(integrand[None, :] * np.sin(np.outer(r, q)), q, axis=1)
    return s, fq, g


# ---------------------------------------------------------------------------------------------
# Experimental data
# ---------------------------------------------------------------------------------------------

def load_pattern(path):
    """Two (or more) column text file (x, y[, ...]): .xy, .dat, .csv, .chi, .gr ... Comment and header lines are
    skipped. Returns (x, y) sorted by x."""
    xs, ys = [], []
    with open(path, errors="replace") as f:
        for line in f:
            parts = line.replace(",", " ").replace(";", " ").split()
            if len(parts) < 2:
                continue
            try:
                x, y = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            xs.append(x)
            ys.append(y)
    if len(xs) < 3:
        raise ValueError(f"No data columns found in {path}")
    x, y = np.array(xs), np.array(ys)
    order = np.argsort(x)
    return x[order], y[order]


def fit_pattern(x_exp, y_exp, x_model, y_model, background=2, weights="none", x_range=None):
    """Least squares fit of y_exp ≈ scale · y_model + polynomial background (degree `background`, -1 = none) on the
    experimental grid (the model is interpolated).

    weights: 'none' (unit weights) or 'poisson' (1/y). Returns dict with scale, background coefficients, fitted
    curve, residual and Rwp = sqrt(Σ w (y - y_calc)² / Σ w y²)."""
    x_exp, y_exp = np.asarray(x_exp, float), np.asarray(y_exp, float)
    mask = (x_exp >= np.min(x_model)) & (x_exp <= np.max(x_model))
    if x_range is not None:
        mask &= (x_exp >= x_range[0]) & (x_exp <= x_range[1])
    if mask.sum() < 3:
        raise ValueError("The experimental and computed patterns do not overlap")
    x, y = x_exp[mask], y_exp[mask]
    model = np.interp(x, x_model, y_model)
    xs = (x - x.mean()) / (np.ptp(x) or 1.0)
    columns = [model] + [xs ** k for k in range(background + 1)]
    a = np.column_stack(columns)
    w = 1.0 / np.maximum(np.abs(y), 1e-12) if weights == "poisson" else np.ones_like(y)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(a * sw[:, None], y * sw, rcond=None)
    calc = a @ coef
    rwp = float(np.sqrt(np.sum(w * (y - calc) ** 2) / np.sum(w * y ** 2)))
    return {"scale": float(coef[0]), "background": coef[1:].tolist(), "x": x, "y": y, "fit": calc,
            "difference": y - calc, "Rwp": rwp}
