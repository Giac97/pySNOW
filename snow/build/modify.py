"""Structure modifications: replication, random substitutional alloys, interstitial sites and defects, rattling.

All functions work on plain arrays (chemical symbols and (N, 3) coordinates, cell vectors as rows).
"""

import numpy as np
from scipy.spatial import Delaunay, cKDTree


def replicate(elements, positions, cell, reps):
    """
    Repeat a periodic structure nx × ny × nz times along its cell vectors.

    Parameters
    ----------
    elements : list[str]
        chemical symbols
    positions : np.ndarray
        (N, 3) coordinates
    cell : np.ndarray
        (3, 3) cell vectors (rows)
    reps : tuple[int, int, int]
        repetitions along the three cell vectors

    Returns
    -------
    elements : np.ndarray
        symbols of the replicated structure
    positions : np.ndarray
        (N·nx·ny·nz, 3) coordinates
    cell : np.ndarray
        cell vectors of the supercell
    index : np.ndarray
        index of the original atom of each new atom (to replicate per-atom properties)
    """
    reps = [int(r) for r in reps]
    if len(reps) != 3 or min(reps) < 1:
        raise ValueError("Repetitions must be three positive integers")
    cell = np.asarray(cell, float)
    positions = np.asarray(positions, float)
    shifts = np.array([[i, j, k] for i in range(reps[0]) for j in range(reps[1]) for k in range(reps[2])]) @ cell
    new_positions = (positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    index = np.tile(np.arange(len(positions)), len(shifts))
    return np.asarray(elements)[index], new_positions, cell * np.array(reps)[:, None], index


def random_substitution(elements, substitutions: dict, host=None, mask=None, seed=None, exact=True):
    """
    Random substitutional alloy: replace a fraction of the host atoms with other elements.

    Parameters
    ----------
    elements : list[str]
        chemical symbols of the structure
    substitutions : dict
        {element: fraction of the eligible host atoms}, e.g. {'Pt': 0.25, 'Ni': 0.1}; the sum must be ≤ 1
    host : str or list[str], optional
        only atoms of these elements are replaced (default: all)
    mask : array of bool, optional
        only these atoms are replaced (e.g. a selection)
    seed : int, optional
        seed of the random number generator
    exact : bool, default True
        if True, exactly round(fraction × N_host) atoms of each element are placed; otherwise every host atom
        is replaced independently with the given probabilities

    Returns
    -------
    elements : np.ndarray
        new chemical symbols
    substituted : np.ndarray
        boolean mask of the replaced atoms
    """
    elements = np.asarray(elements).astype(str)
    if sum(substitutions.values()) > 1 + 1e-9 or min(substitutions.values(), default=0) < 0:
        raise ValueError("Concentrations must be non-negative and sum to at most 1")
    eligible = np.ones(len(elements), bool)
    if host:
        eligible &= np.isin(elements, [host] if isinstance(host, str) else list(host))
    if mask is not None:
        eligible &= np.asarray(mask, bool)
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        raise ValueError("No atoms can be substituted (check the host element or the selection)")
    rng = np.random.default_rng(seed)
    new = elements.copy()
    if exact:
        order = rng.permutation(candidates)
        start = 0
        for element, fraction in substitutions.items():
            n = int(round(fraction * len(candidates)))
            new[order[start:start + n]] = element
            start += n
    else:
        names = list(substitutions) + [None]
        probs = list(substitutions.values()) + [1 - sum(substitutions.values())]
        draws = rng.choice(len(names), size=len(candidates), p=probs)
        for k, element in enumerate(names[:-1]):
            new[candidates[draws == k]] = element
    return new, new != elements


def rattle(positions, stdev=0.05, seed=None, mask=None, distribution="gaussian"):
    """Random displacements of the atoms: gaussian with standard deviation `stdev` (Å) per component, or uniform
    in [-stdev, stdev]; only the atoms in `mask` move, if given."""
    positions = np.asarray(positions, float)
    rng = np.random.default_rng(seed)
    if distribution == "gaussian":
        delta = rng.normal(0.0, stdev, positions.shape)
    elif distribution == "uniform":
        delta = rng.uniform(-stdev, stdev, positions.shape)
    else:
        raise ValueError(f"Unknown distribution '{distribution}'")
    if mask is not None:
        delta[~np.asarray(mask, bool)] = 0.0
    return positions + delta


def _circumcenters(points, simplices):
    a = points[simplices[:, 0]]
    m = points[simplices[:, 1:]] - a[:, None, :]          # (n, 3, 3)
    rhs = 0.5 * np.einsum("nij,nij->ni", m, m)
    ok = np.abs(np.linalg.det(m)) > 1e-10                  # skip flat tetrahedra
    centers = np.full((len(simplices), 3), np.nan)
    centers[ok] = a[ok] + np.linalg.solve(m[ok], rhs[ok][..., None])[..., 0]
    return centers


def interstitial_sites(positions, cell=None, pbc=(False, False, False), min_radius=0.3, merge_tol=0.15,
                       coordination_tol=0.05):
    """
    Interstitial sites: centres of the largest empty spheres between atoms (vertices of the Voronoi diagram,
    i.e. circumcentres of the Delaunay tetrahedra), merged when they coincide.

    Parameters
    ----------
    positions : np.ndarray
        (N, 3) coordinates
    cell : np.ndarray, optional
        (3, 3) cell vectors, needed for periodic directions
    pbc : tuple[bool, bool, bool]
        periodic directions (periodic images are included and sites are wrapped in the cell)
    min_radius : float
        minimum distance (Å) between a site and the nearest atom
    merge_tol : float
        sites closer than this (Å) are merged (e.g. the octahedral site of fcc, shared by several tetrahedra)
    coordination_tol : float
        relative tolerance on the distances defining the coordination of a site

    Returns
    -------
    dict with 'positions' (M, 3), 'radius' (distance to the nearest atom), 'coordination' (atoms at that
    distance), 'kind' ('tetrahedral', 'octahedral', 'trigonal', '<n>-fold')
    """
    positions = np.asarray(positions, float)
    pbc = tuple(bool(p) for p in pbc)
    if any(pbc):
        if cell is None:
            raise ValueError("A cell is needed for periodic directions")
        cell = np.asarray(cell, float)
        inv = np.linalg.inv(cell)
        frac = positions @ inv
        frac[:, list(np.flatnonzero(pbc))] %= 1.0
        # periodic images close to the cell (pad of about two nearest-neighbour distances)
        nn = cKDTree(frac @ cell).query(frac @ cell, k=2)[0][:, 1].max() if len(positions) > 1 else 3.0
        pad = 2.5 * nn / np.linalg.norm(cell, axis=1)
        shifts = np.array([[i, j, k] for i in ((-1, 0, 1) if pbc[0] else (0,)) for j in ((-1, 0, 1) if pbc[1] else (0,))
                           for k in ((-1, 0, 1) if pbc[2] else (0,))])
        images = (frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        keep = np.all((images > -pad) & (images < 1 + pad), axis=1) | np.all(shifts == 0, axis=1).repeat(len(frac))
        points = images[keep] @ cell
        base = frac @ cell
    else:
        points = base = positions
    if len(points) < 5:
        raise ValueError("Too few atoms to find interstitial sites")
    tri = Delaunay(points)
    centers = _circumcenters(points, tri.simplices)
    centers = centers[np.isfinite(centers).all(axis=1)]
    tree = cKDTree(points)
    # inside the material: in the cell along periodic directions, inside the atoms' hull otherwise
    if any(pbc):
        f = centers @ np.linalg.inv(cell)
        inside = np.ones(len(centers), bool)
        for d in range(3):
            if pbc[d]:
                inside &= (f[:, d] >= -1e-9) & (f[:, d] < 1 - 1e-9)
        if not all(pbc):
            inside &= Delaunay(base).find_simplex(centers) >= 0
    else:
        inside = tri.find_simplex(centers) >= 0
    centers = centers[inside]
    radius = tree.query(centers)[0]
    centers = centers[radius >= min_radius]
    if not len(centers):
        return {"positions": np.zeros((0, 3)), "radius": np.zeros(0), "coordination": np.zeros(0, int), "kind": []}
    # merge coincident sites (union-find on close pairs)
    parent = np.arange(len(centers))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(centers).query_pairs(merge_tol):
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(len(centers))])
    groups = [np.flatnonzero(roots == r) for r in np.unique(roots)]
    merged = np.array([centers[g].mean(axis=0) for g in groups])
    radius, _ = tree.query(merged)
    coordination = np.array([len(tree.query_ball_point(c, r * (1 + coordination_tol))) for c, r in zip(merged, radius)])
    names = {3: "trigonal", 4: "tetrahedral", 6: "octahedral"}
    kind = [names.get(int(c), f"{int(c)}-fold") for c in coordination]
    return {"positions": merged, "radius": radius, "coordination": coordination, "kind": kind}


def insert_interstitials(elements, positions, sites, element, number, seed=None, min_separation=2.0):
    """
    Insert `number` atoms of `element` at randomly chosen sites (from `interstitial_sites`), keeping inserted
    atoms at least `min_separation` Å apart.

    Returns
    -------
    elements, positions : the structure with the new atoms appended
    inserted : indices (in `sites`) of the sites that were filled
    """
    rng = np.random.default_rng(seed)
    chosen = []
    for i in rng.permutation(len(sites)):
        if len(chosen) >= number:
            break
        if all(np.linalg.norm(sites[i] - sites[j]) >= min_separation for j in chosen):
            chosen.append(i)
    if len(chosen) < number:
        raise ValueError(f"Only {len(chosen)} sites can be filled with a separation of {min_separation} Å")
    new_elements = np.concatenate([np.asarray(elements).astype(str), [element] * len(chosen)])
    new_positions = np.vstack([positions, np.asarray(sites)[chosen]]) if chosen else np.asarray(positions)
    return new_elements, new_positions, np.array(chosen, int)
