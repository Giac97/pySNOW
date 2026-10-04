"""Measurements between picked atoms: distances, angles and dihedrals (minimum image for periodic cells)."""

import numpy as np


def minimum_image(vector, cell=None, pbc=(False, False, False)):
    """Shortest periodic image of a displacement `vector` (or of each row of an (n, 3) array)."""
    v = np.asarray(vector, float)
    if cell is None or not any(pbc):
        return v
    cell = np.asarray(cell, float)
    frac = np.linalg.solve(cell.T, v.T).T
    frac = frac - np.round(frac) * np.asarray(pbc, float)
    return frac @ cell


def _bond_vectors(positions, cell, pbc):
    p = np.asarray(positions, float)
    return [minimum_image(p[k + 1] - p[k], cell, pbc) for k in range(len(p) - 1)]


def distance(p1, p2, cell=None, pbc=(False, False, False)) -> float:
    return float(np.linalg.norm(minimum_image(np.asarray(p2, float) - np.asarray(p1, float), cell, pbc)))


def angle(p1, p2, p3, cell=None, pbc=(False, False, False)) -> float:
    """Angle p1-p2-p3 at p2, in degrees."""
    a, b = _bond_vectors([p1, p2, p3], cell, pbc)
    u, v = -a, b
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def dihedral(p1, p2, p3, p4, cell=None, pbc=(False, False, False)) -> float:
    """Dihedral angle p1-p2-p3-p4 in degrees, in (-180, 180] (IUPAC sign convention)."""
    b1, b2, b3 = _bond_vectors([p1, p2, p3, p4], cell, pbc)
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    m1 = np.cross(n1, b2 / np.linalg.norm(b2))
    return float(np.degrees(np.arctan2(np.dot(m1, n2), np.dot(n1, n2))))


def measure(frame, picks):
    """(label, value, unit) of the measurement defined by 2, 3 or 4 picked atoms, or None."""
    picks = [i for i in picks if 0 <= i < frame.n_atoms]
    if not 2 <= len(picks) <= 4:
        return None
    pos = frame.positions[picks]
    cell = frame.box
    pbc = tuple(frame.pbc) if cell is not None else (False, False, False)
    names = "–".join(f"{frame.elements[i]}{i}" for i in picks)
    if len(picks) == 2:
        return f"d({names})", distance(*pos, cell=cell, pbc=pbc), "Å"
    if len(picks) == 3:
        return f"∠({names})", angle(*pos, cell=cell, pbc=pbc), "°"
    return f"φ({names})", dihedral(*pos, cell=cell, pbc=pbc), "°"


ROTATION_CENTERS = {
    "free": "Free (where it is)",
    "com": "Center of mass",
    "geometric": "Geometric center",
    "cell": "Cell center",
    "selection": "Selected atoms (Selection)",
    "picked": "Picked atoms",
    "atom": "Atom",
    "origin": "Origin",
    "point": "Point",
}


def rotation_center(frame, mode, atom=0, picks=(), point=(0.0, 0.0, 0.0)):
    """Point (Å) around which the view rotates for a rotation-center mode, or None ('free', or nothing to center
    on: no selection, no picks, atom index out of range, no cell)."""
    pos = np.asarray(frame.positions, float)
    n = len(pos)
    if mode == "free":
        return None
    if mode == "point":
        return np.asarray(point, float)
    if mode == "origin":
        return np.zeros(3)
    if mode == "cell":
        if frame.box is None:
            return None
        return np.asarray(frame.origin, float) + 0.5 * np.asarray(frame.box, float).sum(axis=0)
    if not n:
        return None
    if mode == "atom":
        return pos[int(atom)].copy() if 0 <= int(atom) < n else None
    if mode == "geometric":
        return pos.mean(axis=0)
    if mode == "com":
        from snow.misc.constants import mass
        m = np.array([mass.get(e, 1.0) for e in frame.elements], float)
        return (pos * m[:, None]).sum(axis=0) / m.sum()
    if mode == "selection":
        sel = frame.properties.get("Selection")
        if sel is None:
            return None
        sel = np.asarray(sel).astype(bool)
        return pos[sel].mean(axis=0) if sel.any() else None
    if mode == "picked":
        idx = [i for i in picks if 0 <= i < n]
        return pos[idx].mean(axis=0) if idx else None
    raise ValueError(f"Unknown rotation center '{mode}'")
