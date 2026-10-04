"""Surface meshes of nanoparticles (alpha shapes) and coordination polyhedra."""

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, cKDTree


def _circumradii(points, tets):
    """Circumradius of every tetrahedron (inf for degenerate ones)."""
    a = points[tets[:, 0]]
    m = np.stack([points[tets[:, k]] - a for k in (1, 2, 3)], axis=1)          # (n, 3, 3)
    rhs = 0.5 * np.sum(m ** 2, axis=2)                                           # (n, 3)
    det = np.linalg.det(m)
    ok = np.abs(det) > 1e-10
    r = np.full(len(tets), np.inf)
    centers = np.linalg.solve(m[ok], rhs[ok][..., None])[..., 0]
    r[ok] = np.linalg.norm(centers, axis=1)
    return r


def alpha_shape(points, alpha):
    """Alpha shape of a set of points (atom centres): Delaunay tetrahedra with circumradius < alpha, and their
    boundary.

    alpha ~ 1.2-1.5 times the nearest-neighbour distance gives the envelope of a compact nanoparticle; larger values
    tend to the convex hull.

    Returns
    -------
    faces : (m, 3) int, boundary triangles (indices of points), oriented outwards
    volume : float (Å³)
    area : float (Å²)
    """
    points = np.asarray(points, float)
    if len(points) < 4:
        raise ValueError("At least four atoms are needed for a surface")
    tri = Delaunay(points)
    tets = tri.simplices[_circumradii(points, tri.simplices) < alpha]
    if not len(tets):
        raise ValueError("No tetrahedron is smaller than alpha: increase alpha")
    a = points[tets[:, 0]]
    vol = np.abs(np.einsum("ij,ij->i", points[tets[:, 1]] - a,
                           np.cross(points[tets[:, 2]] - a, points[tets[:, 3]] - a))) / 6.0
    # boundary faces appear in exactly one kept tetrahedron; keep the opposite vertex for the orientation
    faces, opposite = [], []
    for k, (i, j, l) in enumerate(((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))):
        faces.append(tets[:, [i, j, l]])
        opposite.append(tets[:, k])
    faces, opposite = np.vstack(faces), np.concatenate(opposite)
    key = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = counts[inverse.ravel()] == 1
    faces, opposite = faces[boundary], opposite[boundary]
    p0, p1, p2 = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    normal = np.cross(p1 - p0, p2 - p0)
    inward = np.einsum("ij,ij->i", normal, points[opposite] - p0) > 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    area = 0.5 * np.linalg.norm(normal, axis=1).sum()
    return faces, float(vol.sum()), float(area)


def sphericity(volume, area):
    """pi^(1/3) (6V)^(2/3) / A: 1 for a sphere."""
    return float(np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area) if area > 0 else 0.0


def coordination_polyhedra(coords, centers, cut_off, neighbor_mask=None):
    """Convex hulls of the neighbours of the `centers` atoms (indices).

    neighbor_mask: atoms that can be vertices (e.g. only oxygens). Centres with fewer than 4 non-coplanar
    neighbours are skipped.

    Returns [(center, vertices (atom indices), faces (k, 3) indices into vertices, volume)]."""
    coords = np.asarray(coords, float)
    tree = cKDTree(coords)
    out = []
    for c in np.asarray(centers, int):
        nb = [j for j in tree.query_ball_point(coords[c], cut_off) if j != c]
        if neighbor_mask is not None:
            nb = [j for j in nb if neighbor_mask[j]]
        if len(nb) < 4:
            continue
        nb = np.asarray(sorted(nb))
        try:
            hull = ConvexHull(coords[nb])
        except Exception:          # coplanar neighbours
            continue
        out.append((int(c), nb, hull.simplices, float(hull.volume)))
    return out
