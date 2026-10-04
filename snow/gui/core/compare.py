"""Comparison of structures: RMSD after optimal alignment (optionally matching atoms of the same element),
rotation- and permutation-invariant fingerprints, clustering of frames into distinct isomers, and a motif label
from the CNA patterns (icosahedral, decahedral, twinned fcc, fcc, ...)."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def kabsch(P, Q):
    """Rotation R minimizing |P R - Q| for centred (n, 3) arrays (proper rotation, det = +1)."""
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    return U @ D @ Vt


def _assign(A, B, elements_a, elements_b):
    """Permutation p (B[p] ~ A, atoms of the same element) minimizing the squared distances."""
    perm = np.arange(len(A))
    for el in np.unique(elements_a):
        ia, ib = np.flatnonzero(elements_a == el), np.flatnonzero(elements_b == el)
        rows, cols = linear_sum_assignment(cdist(A[ia], B[ib], "sqeuclidean"))
        perm[ia[rows]] = ib[cols]
    return perm


def _start_rotations(A, B):
    """Candidate initial rotations aligning the principal axes of B onto those of A (all proper sign choices)."""
    def axes(X):
        w, v = np.linalg.eigh(X.T @ X)
        return v[:, np.argsort(w)[::-1]]
    a, b = axes(A), axes(B)
    out = [np.eye(3)]
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        bs = b * np.array(signs, float)
        if np.linalg.det(bs) * np.linalg.det(a) < 0:
            bs[:, 2] *= -1
        out.append(bs @ a.T)
    return out


def _frame_rotation(u, v):
    """Orthonormal frame (rows) from two non-collinear vectors."""
    e1 = u / np.linalg.norm(u)
    w = v - np.dot(v, e1) * e1
    e2 = w / np.linalg.norm(w)
    return np.array([e1, e2, np.cross(e1, e2)])


def _landmark_rotations(A, B, ea, eb, tol=0.2, max_candidates=3000):
    """Rotations R (B @ R ~ A) mapping a pair of characteristic atoms of A (the farthest from the centre and a
    non-collinear one) onto pairs of atoms of B with the same elements, radii and angle (works for symmetric
    clusters, whose principal axes are degenerate)."""
    ra, rb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    i1 = int(np.argmax(ra))
    cos = A @ A[i1] / np.maximum(ra * ra[i1], 1e-12)
    ok = (ra > 0.5 * ra[i1]) & (np.abs(cos) < 0.95)
    if not ok.any():
        return []
    i2 = int(np.flatnonzero(ok)[np.argmax(ra[ok])])
    angle = np.dot(A[i1], A[i2]) / (ra[i1] * ra[i2])
    Fa = _frame_rotation(A[i1], A[i2])
    out = []
    first = np.flatnonzero((eb == ea[i1]) & (np.abs(rb - ra[i1]) < tol))
    second = np.flatnonzero((eb == ea[i2]) & (np.abs(rb - ra[i2]) < tol))
    for j1 in first:
        for j2 in second:
            if j1 == j2:
                continue
            c = np.dot(B[j1], B[j2]) / max(rb[j1] * rb[j2], 1e-12)
            if abs(c - angle) > 0.05 or abs(c) > 0.99:
                continue
            out.append(_frame_rotation(B[j1], B[j2]).T @ Fa)
            if len(out) >= max_candidates:
                return out
    return out


def _screen(A, B, ea, eb, rotations, keep=6):
    """The `keep` rotations with the smallest mean distance of every atom of B @ R to the nearest atom of A of the
    same element (symmetry operations of the geometry that do not match the chemical ordering score badly)."""
    from scipy.spatial import cKDTree
    if not rotations:
        return []
    species = np.unique(ea)
    trees = {el: cKDTree(A[ea == el]) for el in species}
    groups = [(trees[el], eb == el) for el in species]
    scores = [sum(float(tree.query(B[mask] @ R)[0].sum()) for tree, mask in groups) for R in rotations]
    return [rotations[k] for k in np.argsort(scores)[:keep]]


@dataclass
class Match:
    rmsd: float
    permutation: np.ndarray        # B[permutation] corresponds to A
    rotation: np.ndarray           # applied to centred B
    aligned: np.ndarray            # B (permuted) rotated and translated onto A
    displacements: np.ndarray = field(default=None)   # per atom |A - aligned| (Å)


def match(A, B, elements_a, elements_b=None, align=True, permute=False, iterations=20) -> Match:
    """RMSD between two structures with the same atoms.

    align: remove the rigid translation and rotation; permute: also find the best correspondence between atoms of
    the same element (alloys, isomers from different runs), iterating assignment and alignment from several
    starting orientations.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    ea = np.asarray(elements_a).astype(str)
    eb = ea if elements_b is None else np.asarray(elements_b).astype(str)
    if A.shape != B.shape:
        raise ValueError(f"Different numbers of atoms ({len(A)} and {len(B)})")
    if sorted(ea.tolist()) != sorted(eb.tolist()):
        raise ValueError("The structures have a different composition")
    if not permute and not np.array_equal(ea, eb):
        raise ValueError("The atoms are in a different order: enable the matching of the atoms")
    ca = A.mean(axis=0) if align else np.zeros(3)
    cb = B.mean(axis=0) if align else np.zeros(3)
    A0, B0 = A - ca, B - cb
    candidates = []
    if not permute:
        perm = np.arange(len(A))
        candidates.append((perm, kabsch(B0, A0) if align else np.eye(3)))
    else:
        starts = [np.eye(3)]
        if align:
            starts = _start_rotations(A0, B0) + _screen(A0, B0, ea, eb, _landmark_rotations(A0, B0, ea, eb))
        for R in starts:
            perm = None
            for _ in range(iterations):
                new = _assign(A0, B0 @ R, ea, eb)
                if align:
                    R = kabsch(B0[new], A0)
                if perm is not None and np.array_equal(new, perm):
                    break
                perm = new
            candidates.append((perm, R))
    best = None
    for perm, R in candidates:
        Bm = B0[perm] @ R
        r = float(np.sqrt(np.mean(np.sum((A0 - Bm) ** 2, axis=1))))
        if best is None or r < best.rmsd - 1e-12:
            best = Match(r, perm, R, Bm + ca)
    best.displacements = np.linalg.norm(A - best.aligned, axis=1)
    return best


def fingerprint(elements, positions, r_max=None, sigma=0.1, bins=200):
    """Rotation, translation and permutation invariant fingerprint: Gaussian-smeared distributions of the pair
    distances for every pair of elements, normalized (concatenated in a fixed element order)."""
    elements = np.asarray(elements).astype(str)
    positions = np.asarray(positions, float)
    d = cdist(positions, positions)
    if r_max is None:
        r_max = min(float(d.max()) + 3 * sigma, 30.0) if len(d) > 1 else 1.0
    grid = np.linspace(0, r_max, bins)
    species = sorted(set(elements.tolist()))
    parts = []
    iu = np.triu_indices(len(positions), 1)
    for a in range(len(species)):
        for b in range(a, len(species)):
            ea, eb = elements[iu[0]], elements[iu[1]]
            mask = ((ea == species[a]) & (eb == species[b])) | ((ea == species[b]) & (eb == species[a]))
            dist = d[iu][mask]
            dist = dist[dist <= r_max]
            if len(dist):
                hist = np.exp(-0.5 * ((grid[None, :] - dist[:, None]) / sigma) ** 2).sum(axis=0)
            else:
                hist = np.zeros(bins)
            parts.append(hist)
    v = np.concatenate(parts)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def fingerprint_distance(f1, f2):
    """Cosine distance between two fingerprints (0 = identical)."""
    if len(f1) != len(f2):
        return 1.0
    return float(max(0.0, 1.0 - np.dot(f1, f2)))


def cluster(fingerprints, threshold=0.02):
    """(labels 0, 1, ..., distance matrix) of fingerprints, merging structures closer than `threshold` (average
    linkage)."""
    n = len(fingerprints)
    if n < 2:
        return np.zeros(n, int), np.zeros((n, n))
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = fingerprint_distance(fingerprints[i], fingerprints[j])
    labels = fcluster(linkage(squareform(D, checks=False), "average"), threshold, criterion="distance")
    # renumber by first appearance
    mapping = {}
    return np.array([mapping.setdefault(l, len(mapping)) for l in labels]), D


def motif(positions, cutoff, pbc=False, box=None):
    """Structural motif from the CNA patterns of the atoms."""
    from snow.descriptors.cna import cnap_peratom
    ids = np.asarray(cnap_peratom(np.asarray(positions, float), cutoff, pbc=pbc, box=box)).astype(int)
    n = len(ids)
    count = {k: int(np.sum(ids == k)) for k in range(19)}
    if count[5] > 0:
        return "icosahedral"
    if count[3] + count[13] + count[14] > 0:
        return "decahedral"
    if count[16] > 0 or count[7] > 0:
        return "twinned fcc"
    if count[4] > 0 or count[15] + count[12] > 0.3 * n:
        return "fcc"
    return "amorphous / other"


@dataclass
class IsomerCluster:
    label: int
    frames: list
    representative: int
    energy: float = None
    motif: str = ""
    spread: float = 0.0            # largest fingerprint distance to the representative


def find_isomers(frames, indices, threshold=0.02, energies=None, cutoff=None, pbc=False, box=None):
    """Group `frames` (lists of (elements, positions)) into isomers.

    The representative of a cluster is its lowest energy frame (if energies are given) or its medoid. Clusters are
    sorted by energy (or by size)."""
    fps = [fingerprint(e, p) for e, p in frames]
    labels, D = cluster(fps, threshold)
    out = []
    for lab in sorted(set(labels.tolist())):
        members = np.flatnonzero(labels == lab)
        if energies is not None and all(energies[m] is not None for m in members):
            rep = members[int(np.argmin([energies[m] for m in members]))]
        else:
            rep = members[int(np.argmin(D[np.ix_(members, members)].sum(axis=1)))]
        c = IsomerCluster(lab, [indices[m] for m in members], indices[rep],
                          None if energies is None else energies[rep],
                          spread=float(D[rep, members].max()) if len(members) > 1 else 0.0)
        if cutoff:
            try:
                c.motif = motif(frames[rep][1], cutoff, pbc, box)
            except Exception:
                c.motif = "?"
        out.append(c)
    if energies is not None and all(c.energy is not None for c in out):
        out.sort(key=lambda c: c.energy)
    else:
        out.sort(key=lambda c: -len(c.frames))
    return out
