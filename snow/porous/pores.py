"""Geometric pore analysis of porous crystals (MOFs, COFs, zeolites), in the spirit of Zeo++.

Atoms are hard spheres (van der Waals radii, CCDC-like as in Zeo++). On a grid spanning the cell, the distance of
every point to the nearest atomic surface (minimum image) gives:

* the largest cavity diameter (LCD, largest included sphere) and the geometric void fraction,
* for a probe of radius r_p: the probe-accessible regions (points farther than r_p from all surfaces), split into
  channels (connected through the periodic boundaries; dimensionality 0 = inaccessible pocket, 1/2/3) and pockets,
* the pore limiting diameter (PLD, largest free sphere that can travel through the framework),
* the accessible surface area (Monte Carlo on the probe-centre surface, only facing accessible channels),
* the pore size distribution (diameter of the largest sphere containing each void point).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from snow.porous.periodic import components

# van der Waals radii (Å) of the CCDC used by Zeo++ (H 1.09); others from snow.descriptors.microscopy
_ZEOPP = {"H": 1.09, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85,
          "I": 1.98, "Si": 2.10, "B": 1.92}

PROBES = {"He": 1.29, "H2": 1.45, "CO2": 1.65, "N2": 1.82, "CH4": 1.86, "H2O": 1.40, "Ar": 1.70, "Xe": 2.05}


def radius(element):
    from snow.descriptors.microscopy import VDW_RADII
    return _ZEOPP.get(element, VDW_RADII.get(element, 2.0))


def _images(positions, cell, margin):
    """Atom positions with their periodic images within `margin` Å outside the cell; (images, atom index)."""
    inv = np.linalg.inv(cell)
    frac = (np.asarray(positions, float) @ inv) % 1.0
    heights = abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
    reps = np.ceil(margin / heights).astype(int)
    shifts = np.array([[i, j, k] for i in range(-reps[0], reps[0] + 1) for j in range(-reps[1], reps[1] + 1)
                       for k in range(-reps[2], reps[2] + 1)], float)
    f = (frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    idx = np.tile(np.arange(len(frac)), len(shifts))
    m = margin / heights
    keep = np.all((f > -m) & (f < 1 + m), axis=1)
    return f[keep] @ cell, idx[keep]


@dataclass
class PoreAnalysis:
    cell: np.ndarray
    shape: tuple
    distance: np.ndarray                # (na, nb, nc) distance to the nearest atomic surface (Å)
    lcd: float = 0.0                    # largest included sphere diameter (Å)
    lcd_position: np.ndarray = None
    void_fraction: float = 0.0          # geometric (point probe)
    probe: float = 0.0
    accessible: np.ndarray = None       # (na, nb, nc) bool: probe centre accessible through channels
    channel_labels: np.ndarray = None
    channels: list = field(default_factory=list)   # [(label, dimensionality, fraction of the cell)]
    pockets: int = 0
    probe_occupiable_fraction: float = 0.0
    accessible_fraction: float = 0.0
    pld: float = 0.0
    asa: float = 0.0                    # Å² per cell
    nasa: float = 0.0                   # non-accessible surface (pockets)

    def grid_points(self):
        na, nb, nc = self.shape
        f = np.stack(np.meshgrid((np.arange(na) + 0.5) / na, (np.arange(nb) + 0.5) / nb,
                                 (np.arange(nc) + 0.5) / nc, indexing="ij"), axis=-1)
        return f.reshape(-1, 3) @ self.cell


def distance_field(elements, positions, cell, spacing=0.2, k=12):
    """Distance (Å) of every grid point (cell divided in steps of ~spacing) to the nearest atomic surface."""
    cell = np.asarray(cell, float)
    lengths = np.linalg.norm(cell, axis=1)
    shape = tuple(int(max(8, np.ceil(L / spacing))) for L in lengths)
    radii = np.array([radius(e) for e in elements])
    images, idx = _images(positions, cell, 8.0)
    tree = cKDTree(images)
    na, nb, nc = shape
    f = np.stack(np.meshgrid((np.arange(na) + 0.5) / na, (np.arange(nb) + 0.5) / nb, (np.arange(nc) + 0.5) / nc,
                             indexing="ij"), axis=-1).reshape(-1, 3)
    points = f @ cell
    out = np.empty(len(points))
    k = min(k, len(images))
    for start in range(0, len(points), 400000):
        d, j = tree.query(points[start:start + 400000], k=k, workers=-1)
        out[start:start + 400000] = np.min(d - radii[idx[j]], axis=1)
    return out.reshape(shape), radii, (tree, idx)


def periodic_regions(mask):
    """Connected regions of a periodic boolean grid: (labels, {region: dimensionality}) where labels are merged
    across the periodic boundaries (-1 outside the mask)."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.full(mask.shape, -1), {}
    edges_i, edges_j, shifts = [], [], []
    for axis in range(3):
        last = np.take(lab, -1, axis=axis)
        first = np.take(lab, 0, axis=axis)
        both = (last > 0) & (first > 0)
        pairs = np.unique(np.stack([last[both], first[both]], axis=1), axis=0)
        s = np.zeros(3, int)
        s[axis] = 1
        for a, b in pairs:
            edges_i.append(a - 1)
            edges_j.append(b - 1)
            shifts.append(s)
    merged, dims = components(n, np.array(edges_i, int), np.array(edges_j, int),
                              np.array(shifts, int).reshape(-1, 3))
    labels = np.where(lab > 0, merged[np.maximum(lab - 1, 0)], -1)
    return labels, dims


def _percolates(distance, probe):
    labels, dims = periodic_regions(distance >= probe)
    return any(d > 0 for d in dims.values())


def analyse(elements, positions, cell, probe=PROBES["N2"], spacing=0.15, asa_samples=400, seed=0, field_data=None):
    """Pore analysis of a periodic structure for a probe radius (Å). See the module documentation.

    Accuracy: LCD and void fraction are converged at spacing 0.15-0.2 Å; the PLD found on the grid underestimates
    the true bottleneck by about half the spacing (smaller spacing: more accurate, slower)."""
    cell = np.asarray(cell, float)
    dist, radii, (tree, idx) = field_data if field_data is not None else distance_field(elements, positions, cell,
                                                                                         spacing)
    res = PoreAnalysis(cell, dist.shape, dist, probe=probe)
    flat = dist.ravel()
    best = int(np.argmax(flat))
    res.lcd_position = res.grid_points()[best]
    res.lcd = 2 * float(flat[best])
    # refine the largest sphere around the best grid point
    from scipy.optimize import minimize

    def neg(p):
        d, j = tree.query(p, k=min(12, tree.n))
        return -float(np.min(d - radii[idx[j]]))
    opt = minimize(neg, res.lcd_position, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4})
    if -opt.fun * 2 > res.lcd:
        res.lcd, res.lcd_position = -2 * opt.fun, opt.x
    res.void_fraction = float(np.mean(dist > 0))
    res.probe_occupiable_fraction = float(np.mean(dist > -probe))   # occupiable by the probe sphere (approx.)
    labels, dims = periodic_regions(dist >= probe)
    res.channel_labels = labels
    total = labels.size
    for lab, d in dims.items():
        frac = float(np.sum(labels == lab)) / total
        if d > 0:
            res.channels.append((lab, d, frac))
        else:
            res.pockets += 1
    channel_ids = [c[0] for c in res.channels]
    res.accessible = np.isin(labels, channel_ids)
    res.accessible_fraction = float(res.accessible.mean())
    # pore limiting diameter: bisection on the probe radius for percolation
    lo, hi = 0.0, max(float(flat.max()), 0.0)
    if hi > 0 and _percolates(dist, 1e-6):
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if _percolates(dist, mid):
                lo = mid
            else:
                hi = mid
        res.pld = 2 * lo
    res.asa, res.nasa = surface_area(elements, positions, cell, probe, res, asa_samples, seed, radii)
    return res


def surface_area(elements, positions, cell, probe, res, samples=400, seed=0, radii=None):
    """Monte Carlo surface of the probe centres around every atom (Å² per cell): (accessible, non-accessible)."""
    rng = np.random.default_rng(seed)
    radii = np.array([radius(e) for e in elements]) if radii is None else radii
    images, idx = _images(positions, cell, 8.0)
    tree = cKDTree(images)
    inv = np.linalg.inv(cell)
    pos = (np.asarray(positions, float) @ inv % 1.0) @ cell
    acc, nacc = 0.0, 0.0
    shape = np.array(res.shape)
    # the sampled points are exactly at the probe distance from their atom: the nearest grid points can be just
    # below it, so the accessible region is widened by two voxels (periodically) for the lookup
    lookup = None
    if res.accessible is not None:
        w = 2
        padded = np.pad(res.accessible, w, mode="wrap")
        lookup = ndimage.binary_dilation(padded, iterations=w)[w:-w, w:-w, w:-w]
    v = rng.normal(size=(samples, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    for i, (p, r) in enumerate(zip(pos, radii)):
        rr = r + probe
        pts = p + rr * v
        d, j = tree.query(pts, k=min(12, len(images)))
        free = np.all(d >= radii[idx[j]] + probe - 1e-9, axis=1)
        if not free.any():
            continue
        frac = (pts[free] @ inv) % 1.0
        g = np.minimum((frac * shape).astype(int), shape - 1)
        accessible = lookup[g[:, 0], g[:, 1], g[:, 2]] if lookup is not None else np.ones(len(g), bool)
        area = 4 * np.pi * rr * rr / samples
        acc += area * accessible.sum()
        nacc += area * (~accessible).sum()
    return acc, nacc


def _undominated(distance, cell):
    """Grid points whose empty sphere is not contained in the sphere of a neighbouring grid point (d(q) >= d(p) +
    |q - p|): an approximation of the medial axis, enough to find the largest sphere containing any point."""
    shape = np.array(distance.shape)
    step = cell / shape[:, None]
    keep = distance > 0
    for off in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]:
        h = np.linalg.norm(np.array(off, float) @ step)
        neighbour = np.roll(distance, shift=(-off[0], -off[1], -off[2]), axis=(0, 1, 2))
        keep &= neighbour < distance + 0.9 * h     # tolerance of the grid directions (checked: mean error 0.005 Å)
    return keep


def pore_size_distribution(res, n_samples=10000, bins=60, seed=0, max_centres=200000):
    """Distribution of the diameter of the largest sphere (free of atoms) containing each void point, sampled.

    Candidate spheres are centred on the grid points not dominated by a neighbour (approximate medial axis; at most
    `max_centres`), with their periodic images near the cell, and visited from the largest.
    Returns (bin centres (Å), normalized distribution, cumulative pore volume fraction)."""
    rng = np.random.default_rng(seed)
    pts = res.grid_points()
    d = res.distance.ravel()
    void = np.flatnonzero(d > 0)
    if not len(void):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    sample = pts[rng.choice(void, min(n_samples, len(void)), replace=False)]
    medial = np.flatnonzero(_undominated(res.distance, res.cell).ravel())
    order = np.argsort(-d[medial])
    centres = medial[order[:: max(1, int(np.ceil(len(order) / max_centres)))]]
    c_pos, c_r = pts[centres], d[centres]
    rmax = float(c_r.max())
    # periodic images of the centres, kept if they can reach the cell
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    c_all = (c_pos[None] + (shifts @ res.cell)[:, None]).reshape(-1, 3)
    r_all = np.tile(c_r, len(shifts))
    margin = rmax / np.linalg.norm(res.cell, axis=1)
    frac = c_all @ np.linalg.inv(res.cell)
    near = np.all((frac > -margin) & (frac < 1 + margin), axis=1)
    c_all, r_all = c_all[near], r_all[near]
    # largest spheres first: the first sphere containing a sample is its largest one, so covered samples are
    # removed from the search as soon as they are found
    order = np.argsort(-r_all, kind="stable")
    c_all, r_all = c_all[order], r_all[order]
    best = np.zeros(len(sample))
    left = np.arange(len(sample))
    chunk = 512
    for start in range(0, len(c_all), chunk):
        if not len(left):
            break
        tree = cKDTree(sample[left])
        hits = tree.query_ball_point(c_all[start:start + chunk], r_all[start:start + chunk], return_sorted=False)
        lengths = np.fromiter((len(h) for h in hits), int, len(hits))
        if not lengths.sum():
            continue
        local = np.concatenate([np.asarray(h, int) for h in hits if len(h)])
        radius_of = np.repeat(r_all[start:start + chunk], lengths)
        idx = left[local]
        np.maximum.at(best, idx, radius_of)
        left = left[best[left] == 0]
    diam = 2 * best[best > 0]
    hist, edges = np.histogram(diam, bins=bins, range=(0, max(2 * rmax, 1.0)))
    centres_b = 0.5 * (edges[1:] + edges[:-1])
    dist = hist / max(hist.sum(), 1) / (edges[1] - edges[0])
    cumulative = np.cumsum(hist[::-1])[::-1] / max(hist.sum(), 1)
    return centres_b, dist, cumulative


def summary(res, elements):
    """Readable numbers: Å, fractions, m²/cm³ and m²/g."""
    from snow.misc.constants import mass
    volume = abs(np.linalg.det(res.cell))
    grams = sum(mass[e] for e in elements) / 6.02214076e23
    density = grams / (volume * 1e-24)
    return {"LCD (Å)": res.lcd, "PLD (Å)": res.pld, "Void fraction (geometric)": res.void_fraction,
            "Accessible fraction (probe centres)": res.accessible_fraction,
            "Channel dimensionality": max([d for _, d, _ in res.channels], default=0),
            "Channels": len(res.channels), "Pockets": res.pockets,
            "ASA (m²/cm³)": res.asa / volume * 1e4, "ASA (m²/g)": res.asa * 1e-20 / grams,
            "NASA (m²/g)": res.nasa * 1e-20 / grams, "Density (g/cm³)": density,
            "Probe radius (Å)": res.probe}
