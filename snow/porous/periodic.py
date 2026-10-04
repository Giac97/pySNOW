"""Periodic neighbour search and connectivity (bonds with their lattice image shifts, connected components and
their dimensionality)."""

import numpy as np
from scipy.spatial import cKDTree

# covalent radii (Å), Cordero et al. Dalton Trans. 2008 (mid values for spin-state dependent metals)
COVALENT_RADII = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.50, "Fe": 1.42, "Co": 1.38,
    "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46, "Rh": 1.42,
    "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01, "Sm": 1.98, "Eu": 1.98, "Gd": 1.96,
    "Tb": 1.94, "Dy": 1.92, "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75, "Ta": 1.70,
    "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46,
    "Bi": 1.48, "Th": 2.06, "U": 1.96,
}

METALS = set("Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Cs Ba La "
             "Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Th U".split())


def neighbor_pairs(positions, cell, cutoff, pbc=(True, True, True)):
    """All pairs closer than `cutoff`: (i, j, shift) with |r_j + shift·cell - r_i| < cutoff, i < j or i == j with a
    nonzero shift (each pair once)."""
    pos = np.asarray(positions, float)
    cell = np.asarray(cell, float)
    inv = np.linalg.inv(cell)
    frac = pos @ inv
    frac -= np.floor(frac) * np.asarray(pbc, float)
    pos = frac @ cell
    heights = abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
    reps = [int(np.ceil(cutoff / h)) if p else 0 for h, p in zip(heights, pbc)]
    shifts = np.array([[i, j, k] for i in range(-reps[0], reps[0] + 1) for j in range(-reps[1], reps[1] + 1)
                       for k in range(-reps[2], reps[2] + 1)])
    tree = cKDTree(pos)
    out_i, out_j, out_s = [], [], []
    for s in shifts:
        shifted = pos + s @ cell
        pairs = tree.query_ball_tree(cKDTree(shifted), cutoff)
        zero = not s.any()
        for i, js in enumerate(pairs):
            for j in js:
                if zero and j <= i:
                    continue
                if not zero and (j < i or (j == i and tuple(s) < (0, 0, 0))):
                    continue        # the same pair is found with the opposite shift
                out_i.append(i)
                out_j.append(j)
                out_s.append(s)
    return np.array(out_i, int), np.array(out_j, int), np.array(out_s, int).reshape(-1, 3), pos


def bonds(elements, positions, cell, tolerance=0.45, pbc=(True, True, True), radii=None):
    """Covalent bonds d < r_i + r_j + tolerance (H-H bonds only below 1 Å): (i, j, shift), wrapped positions."""
    radii = radii or COVALENT_RADII
    el = np.asarray(elements).astype(str)
    r = np.array([radii.get(e, 1.5) for e in el])
    i, j, s, pos = neighbor_pairs(positions, cell, 2 * r.max() + tolerance, pbc)
    d = np.linalg.norm(pos[j] + s @ np.asarray(cell, float) - pos[i], axis=1)
    ok = (d < r[i] + r[j] + tolerance) & (d > 0.4)
    hh = (el[i] == "H") & (el[j] == "H")
    ok &= ~hh | (d < 1.0)
    return i[ok], j[ok], s[ok], pos


def components(n, i, j, shift, return_images=False):
    """Connected components of a periodic graph and their dimensionality (0 molecule/cluster, 1 chain, 2 layer,
    3 framework): a breadth-first search places every atom image; an edge reaching an already placed atom in
    another image closes a loop through the lattice. Returns (labels (n,), {label: dimensionality}) and, with
    return_images, the lattice image (n, 3) of every atom in the unwrapped component."""
    adjacency = [[] for _ in range(n)]
    for a, b, s in zip(i, j, np.asarray(shift, int).reshape(-1, 3)):
        adjacency[a].append((b, s))
        adjacency[b].append((a, -s))
    labels = np.full(n, -1, int)
    image = np.zeros((n, 3), int)
    dims = {}
    for start in range(n):
        if labels[start] >= 0:
            continue
        k = len(dims)
        labels[start] = k
        stack, loops = [start], []
        while stack:
            a = stack.pop()
            for b, s in adjacency[a]:
                target = image[a] + s
                if labels[b] < 0:
                    labels[b] = k
                    image[b] = target
                    stack.append(b)
                elif (image[b] != target).any():
                    loops.append(target - image[b])
        dims[k] = int(np.linalg.matrix_rank(np.array(loops))) if loops else 0
    if return_images:
        return labels, dims, image
    return labels, dims
