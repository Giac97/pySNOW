"""Per-atom ambient occlusion: how much of the sky each atom sees (as the ambient occlusion of OVITO and QuteMol).

The atoms are projected along many directions spread over the sphere onto a pixel grid (pixels of a fraction of the
atomic radius) and painted from the farthest to the nearest, so that every pixel keeps the atom nearest to the light;
the visible area of each atom, summed over the directions, is its exposure. Buried atoms get 0, atoms of flat
surfaces about 0.5, protruding atoms (adatoms, corners) the most. The brightness factor darkens the atom colors, so
the effect works with any renderer, including the fast sphere impostors of the viewport.

Cost: with the directions of `occlusion_directions`, 2 s for 200,000 atoms and 5.5 s for 1,000,000 atoms (~300 MB,
bounded by stamping the atoms in chunks).
"""

import numpy as np


def sphere_directions(n):
    """`n` directions evenly spread over the sphere (Fibonacci lattice)."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5 ** 0.5) * k
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]


def ambient_occlusion(positions, radii, directions=32, pixel=0.7, chunk=100_000):
    """Exposure of each atom to the sky, scaled so that the most exposed atoms (99th percentile) have 1.

    Parameters
    ----------
    positions : (N, 3) array
    radii : (N,) array
        radii of the spheres as drawn
    directions : int
        number of light directions (more: smoother, slower)
    pixel : float
        pixel size in units of the median radius
    chunk : int
        atoms stamped at once (bounds the memory)
    """
    pos = np.asarray(positions, float)
    radii = np.broadcast_to(np.asarray(radii, float), (len(pos),))
    n = len(pos)
    if n == 0:
        return np.zeros(0)
    cell = pixel * max(float(np.median(radii)), 1e-6)
    r = radii / cell
    reach = int(np.ceil(r.max()))
    ox, oy = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1))
    ox, oy = ox.ravel(), oy.ravel()
    light = np.zeros(n)
    for d in sphere_directions(directions):
        u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        order = np.argsort(pos @ d)          # far from the light first: the nearer atoms overwrite them
        p, rr = pos[order], r[order]
        x = np.floor(p @ u / cell).astype(np.int64)
        y = np.floor(p @ v / cell).astype(np.int64)
        x -= x.min() - reach
        y -= y.min() - reach
        rows = int(y.max()) + reach + 1
        buffer = np.full((int(x.max()) + reach + 1) * rows, -1, np.int64)
        for start in range(0, n, chunk):      # in order, so that the nearer atoms are still written last
            part = slice(start, start + chunk)
            inside = (ox ** 2 + oy ** 2)[None, :] <= (rr[part] ** 2)[:, None]
            key = ((x[part, None] + ox[None]) * rows + (y[part, None] + oy[None]))[inside]
            buffer[key] = np.broadcast_to(order[part, None], inside.shape)[inside]   # the last write stays
        light += np.bincount(buffer[buffer >= 0], minlength=n)
    exposure = light / (directions * np.pi * r ** 2)
    return np.clip(exposure / max(float(np.percentile(exposure, 99)), 1e-12), 0.0, 1.0)


def occlusion_directions(n_atoms):
    """Number of directions for interactive use: fewer for large systems (at most a few seconds up to 1e6 atoms)."""
    for limit, directions in ((50_000, 48), (300_000, 24)):
        if n_atoms <= limit:
            return directions
    return 12


def brightness(exposure, strength=0.7):
    """Color factor: 1 - strength for buried atoms, 1 for fully exposed ones (gamma 0.6 lifts the surfaces)."""
    strength = float(np.clip(strength, 0.0, 1.0))
    return (1.0 - strength) + strength * np.clip(exposure, 0.0, 1.0) ** 0.6
