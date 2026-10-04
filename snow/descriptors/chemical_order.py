"""Chemical ordering of alloys and bimetallic nanoparticles: Warren-Cowley short-range order, surface/core
segregation, radial composition profiles and excess (mixing) energy."""

import numpy as np

from snow.descriptors.utils import nearest_neighbours


def _neighbours(coords, cut_off, pbc=False, box=None):
    return [np.asarray([j for j in nb if j != i], int)
            for i, nb in enumerate(nearest_neighbours(coords=np.asarray(coords, float), cut_off=cut_off, pbc=pbc,
                                                      box=box))]


def warren_cowley(elements, coords, cut_off, pbc=False, box=None):
    """Warren-Cowley parameters of the first neighbour shell.

    alpha_AB = 1 - P(B | A) / c_B, with P(B | A) the fraction of B among the neighbours of A atoms and c_B the
    concentration of B. alpha_AB < 0: A prefers B neighbours (mixing/ordering); > 0: A avoids B (segregation,
    clustering); 0: random alloy. For A = B, alpha_AA < 0 means that A atoms cluster together.

    Returns
    -------
    alpha : dict {(A, B): value}
    hetero : (N,) fraction of neighbours of every atom with a different element
    """
    elements = np.asarray(elements).astype(str)
    neigh = _neighbours(coords, cut_off, pbc, box)
    species = sorted(set(elements.tolist()))
    conc = {b: float(np.mean(elements == b)) for b in species}
    counts = {(a, b): 0 for a in species for b in species}
    totals = {a: 0 for a in species}
    hetero = np.zeros(len(elements))
    for i, nb in enumerate(neigh):
        if not len(nb):
            continue
        a = elements[i]
        totals[a] += len(nb)
        for b in species:
            counts[(a, b)] += int(np.sum(elements[nb] == b))
        hetero[i] = float(np.mean(elements[nb] != a))
    alpha = {}
    for a in species:
        for b in species:
            p = counts[(a, b)] / totals[a] if totals[a] else np.nan
            alpha[(a, b)] = 1.0 - p / conc[b] if conc[b] > 0 else np.nan
    return alpha, hetero


def surface_core_composition(elements, coords, cut_off, surface_cn=12, pbc=False, box=None):
    """Composition (fractions of each element) of the surface atoms (CN < surface_cn), of the subsurface (non-surface
    atoms bonded to the surface) and of the core.

    Returns {'surface': {el: x}, 'subsurface': {...}, 'core': {...}, 'shell': (N,) 0 surface / 1 subsurface /
    2 core}."""
    elements = np.asarray(elements).astype(str)
    neigh = _neighbours(coords, cut_off, pbc, box)
    cn = np.array([len(nb) for nb in neigh])
    shell = np.full(len(elements), 2, int)
    surface = cn < surface_cn
    shell[surface] = 0
    for i in np.flatnonzero(~surface):
        if surface[neigh[i]].any():
            shell[i] = 1
    species = sorted(set(elements.tolist()))
    out = {"shell": shell}
    for k, name in enumerate(("surface", "subsurface", "core")):
        sel = elements[shell == k]
        out[name] = {el: (float(np.mean(sel == el)) if len(sel) else np.nan) for el in species}
        out[f"n_{name}"] = int(len(sel))
    return out


def radial_composition(elements, coords, n_bins=20, center=None):
    """Composition vs distance from the centre (default: geometric centre).

    Returns (r bin centres, {el: fraction per bin}, atoms per bin)."""
    elements = np.asarray(elements).astype(str)
    coords = np.asarray(coords, float)
    center = coords.mean(axis=0) if center is None else np.asarray(center, float)
    r = np.linalg.norm(coords - center, axis=1)
    edges = np.linspace(0, r.max() + 1e-9, n_bins + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, n_bins - 1)
    total = np.bincount(idx, minlength=n_bins)
    fractions = {el: np.bincount(idx, weights=(elements == el).astype(float), minlength=n_bins)
                 / np.maximum(total, 1) for el in sorted(set(elements.tolist()))}
    return 0.5 * (edges[1:] + edges[:-1]), fractions, total


def excess_energy(energy, elements, reference):
    """Excess energy of a nanoalloy (Ferrando et al.): Delta = (E - sum_i N_i e_i) / N^(2/3), with e_i the energy per
    atom of the pure element i (e.g. of a pure cluster of the same size, or bulk cohesive energies). Negative values
    favour mixing.

    reference: {element: energy per atom (eV)}"""
    elements = np.asarray(elements).astype(str)
    missing = sorted(set(elements.tolist()) - set(reference))
    if missing:
        raise ValueError(f"No reference energy for {', '.join(missing)}")
    n = len(elements)
    return (float(energy) - sum(reference[el] for el in elements)) / n ** (2 / 3)


def parse_references(text):
    """'Au: -3.81, Cu=-3.49' -> {'Au': -3.81, 'Cu': -3.49}."""
    out = {}
    for item in text.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.replace(":", " ").replace("=", " ").split()
        if len(parts) != 2:
            raise ValueError(f"Cannot read '{item}': use Element: energy, e.g. Au: -3.81")
        out[parts[0]] = float(parts[1])
    return out
