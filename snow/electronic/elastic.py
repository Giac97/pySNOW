"""Elastic constants from stress-strain relations (QE task 'elastic', snow.electronic.qe_analysis_tasks; results
panel results_elastic).

Strains and stresses use Voigt notation (1 = xx, 2 = yy, 3 = zz, 4 = yz, 5 = xz, 6 = xy) with engineering shear
strains (ε4 = 2 ε_yz). The cell is deformed as r' = r (1 + ε), the fractional coordinates are kept (or the ions are
relaxed). C_ij = dσ_i/dε_j from linear fits of the stress over the applied strains; with symmetry only the strain
types that determine the independent constants are applied:

* cubic       ε1 → C11, C12;  ε4 → C44                                   (3 constants, 2 strain types)
* hexagonal   ε1 → C11, C12, C13;  ε3 → C33, C13;  ε4 → C44;  C66 = (C11 − C12)/2   (5 constants, 3 types)
* general     ε1 … ε6 → the 36 slopes, symmetrized                      (21 constants, 6 types)

Hexagonal cells must have c along z; the constants are in the Cartesian frame of the cell (cubic: cubic axes along
x, y, z, as in the conventional and the usual primitive cells).
"""

import re

import numpy as np

SYMMETRIES = {"cubic": (0, 3), "hexagonal": (0, 2, 3), "general": (0, 1, 2, 3, 4, 5)}
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
LABELS = ("xx", "yy", "zz", "yz", "xz", "xy")


def detect_symmetry(cell, tolerance=1e-3):
    """'cubic', 'hexagonal' or 'general' from the Bravais lattice of the cell (ASE; the basis is not checked)."""
    try:
        from ase.cell import Cell
        name = Cell(np.asarray(cell, float)).get_bravais_lattice(eps=tolerance).name
    except Exception:
        return "general"
    if name in ("CUB", "FCC", "BCC"):
        return "cubic"
    if name == "HEX":
        c = np.asarray(cell, float)
        long = c[np.argmax([abs(np.dot(v / np.linalg.norm(v), (0, 0, 1))) for v in c])]
        return "hexagonal" if abs(abs(long[2]) / np.linalg.norm(long) - 1) < 1e-3 else "general"
    return "general"


def strain_matrix(voigt_index, value):
    """Symmetric strain tensor of one Voigt component (engineering shear)."""
    e = np.zeros((3, 3))
    i, j = VOIGT[voigt_index]
    if i == j:
        e[i, i] = value
    else:
        e[i, j] = e[j, i] = value / 2.0
    return e


def strained_cell(cell, positions, voigt_index, value, origin=None):
    """Cell and positions deformed by the strain (fractional coordinates kept)."""
    cell = np.asarray(cell, float)
    origin = np.zeros(3) if origin is None else np.asarray(origin, float)
    f = np.eye(3) + strain_matrix(voigt_index, value)
    frac = (np.asarray(positions, float) - origin) @ np.linalg.inv(cell)
    new = cell @ f.T
    return new, frac @ new + origin


def strain_values(max_strain, n_points):
    """Strains ±max_strain/n … ±max_strain (n_points per sign), without zero."""
    n = max(1, int(n_points))
    mags = max_strain * np.arange(1, n + 1) / n
    return sorted(np.concatenate([-mags, mags]).tolist())


def read_stress(text):
    """Last stress tensor of a pw.x output in GPa, with the physical sign (tension positive), as a 3×3 array; None
    if absent. pw.x prints the pressure-like tensor −σ in kbar (columns 4-6)."""
    blocks = re.findall(r"total\s+stress\s*\(Ry/bohr\*\*3\)\s*\(kbar\)\s*P=\s*[-\d.]+\s*\n((?:[^\n]*\n){3})", text)
    if not blocks:
        return None
    rows = [[float(x) for x in line.split()[3:6]] for line in blocks[-1].strip().splitlines()]
    return -np.array(rows) / 10.0


def to_voigt(stress):
    s = np.asarray(stress, float)
    return np.array([s[i, j] for i, j in VOIGT])


def fit_constants(points, symmetry):
    """C (6×6, GPa) and the fits from stress-strain points [{'voigt': j, 'strain': ε, 'stress': [6 Voigt GPa]}]
    (the zero-strain point has voigt None and enters every fit). Returns (C, slopes {j: [6 slopes]}, fits
    {j: {'strains', 'stresses' (n×6), 'intercepts'}}), the slopes being dσ_i/dε_j."""
    zero = [p for p in points if p.get("voigt") is None and p.get("stress") is not None]
    slopes, fits = {}, {}
    for j in SYMMETRIES[symmetry]:
        pts = [p for p in points if p.get("voigt") == j and p.get("stress") is not None] + zero
        if len(pts) < 2:
            continue
        x = np.array([p["strain"] for p in pts], float)
        y = np.array([p["stress"] for p in pts], float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        coef = np.polyfit(x, y, 1)            # (2, 6): slope, intercept per stress component
        slopes[j] = coef[0].tolist()
        fits[j] = {"strains": x.tolist(), "stresses": y.tolist(), "intercepts": coef[1].tolist()}
    c = np.full((6, 6), np.nan)
    s = {j: np.asarray(v) for j, v in slopes.items()}
    if symmetry == "cubic":
        if 0 in s:
            c11, c12 = s[0][0], 0.5 * (s[0][1] + s[0][2])
            for i in range(3):
                for k in range(3):
                    c[i, k] = c11 if i == k else c12
        if 3 in s:
            for i in range(3, 6):
                c[i, i] = s[3][3]
        _zero_rest(c)
    elif symmetry == "hexagonal":
        if 0 in s:
            c[0, 0] = c[1, 1] = s[0][0]
            c[0, 1] = c[1, 0] = s[0][1]
            c13 = [s[0][2]] + ([0.5 * (s[2][0] + s[2][1])] if 2 in s else [])
            c[0, 2] = c[2, 0] = c[1, 2] = c[2, 1] = float(np.mean(c13))
            c[5, 5] = 0.5 * (c[0, 0] - c[0, 1])
        if 2 in s:
            c[2, 2] = s[2][2]
        if 3 in s:
            c[3, 3] = c[4, 4] = s[3][3]
        _zero_rest(c)
    else:
        for j, col in s.items():
            c[:, j] = col
        c = 0.5 * (c + c.T)
    return c, slopes, fits


def _zero_rest(c):
    """Constants that vanish by symmetry (the ones not set) are zero."""
    known = np.isfinite(c)
    if known.any():
        c[~known] = 0.0


def vrh(c):
    """Voigt, Reuss and Hill bulk and shear moduli, Young's modulus and Poisson ratio (GPa) of a 6×6 C."""
    c = np.asarray(c, float)
    kv = ((c[0, 0] + c[1, 1] + c[2, 2]) + 2 * (c[0, 1] + c[1, 2] + c[0, 2])) / 9.0
    gv = ((c[0, 0] + c[1, 1] + c[2, 2]) - (c[0, 1] + c[1, 2] + c[0, 2]) + 3 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15.0
    out = {"K_V": kv, "G_V": gv}
    try:
        s = np.linalg.inv(c)
        kr = 1.0 / ((s[0, 0] + s[1, 1] + s[2, 2]) + 2 * (s[0, 1] + s[1, 2] + s[0, 2]))
        gr = 15.0 / (4 * (s[0, 0] + s[1, 1] + s[2, 2]) - 4 * (s[0, 1] + s[1, 2] + s[0, 2])
                     + 3 * (s[3, 3] + s[4, 4] + s[5, 5]))
        out.update(K_R=kr, G_R=gr)
    except np.linalg.LinAlgError:
        kr, gr = np.nan, np.nan
    kh, gh = 0.5 * (kv + kr), 0.5 * (gv + gr)
    out.update(K_H=kh, G_H=gh)
    if np.isfinite(kh) and np.isfinite(gh) and 3 * kh + gh != 0:
        out["E_H"] = 9 * kh * gh / (3 * kh + gh)
        out["nu_H"] = (3 * kh - 2 * gh) / (2 * (3 * kh + gh))
        out["pugh_ratio"] = kh / gh if gh else np.nan
    return {k: float(v) for k, v in out.items()}


def born_stability(c, symmetry):
    """[(criterion, value, satisfied)] of the Born stability conditions, plus the general one (all eigenvalues of
    C positive, necessary and sufficient)."""
    c = np.asarray(c, float)
    out = []
    if symmetry == "cubic":
        out += [("C11 − C12 > 0", c[0, 0] - c[0, 1]), ("C11 + 2 C12 > 0", c[0, 0] + 2 * c[0, 1]),
                ("C44 > 0", c[3, 3])]
    elif symmetry == "hexagonal":
        out += [("C11 − |C12| > 0", c[0, 0] - abs(c[0, 1])),
                ("(C11 + C12) C33 − 2 C13² > 0", (c[0, 0] + c[0, 1]) * c[2, 2] - 2 * c[0, 2] ** 2),
                ("C44 > 0", c[3, 3]), ("C66 > 0", c[5, 5])]
    eig = np.linalg.eigvalsh(0.5 * (c + c.T)) if np.all(np.isfinite(c)) else np.array([np.nan])
    out.append(("smallest eigenvalue of C > 0", float(np.min(eig))))
    return [(name, float(v), bool(np.isfinite(v) and v > 0)) for name, v in out]


__all__ = ["SYMMETRIES", "VOIGT", "LABELS", "detect_symmetry", "strain_matrix", "strained_cell", "strain_values",
           "read_stress", "to_voigt", "fit_constants", "vrh", "born_stability"]
