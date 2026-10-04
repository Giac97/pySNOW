"""Shell-by-shell construction of (multi-component) icosahedral clusters.

Implements the construction of N. Canestrari, D. Nelli and R. Ferrando, "General theory for packing icosahedral
shells into multi-component aggregates", Nat. Commun. 16, 1655 (2025), https://doi.org/10.1038/s41467-025-56952-1

* Caspar-Klug (CK) shells (h, k): T = h² + k² + hk, 10T + 2 particles, edge d·√T and radius d·sin(2π/5)·√T
  (Eq. 2). Shells on the coordinate axes are achiral Mackay (MC) shells, those on the diagonal achiral
  Bergman (BG) shells, all others chiral; (h, k) and (k, h) are enantiomers.
* Anti-Mackay (AM) shells, identified by (h, k) with h, k ≥ 1 through the indices n = |k - h| + 1,
  m = min(h, k) - 1: 10(n² + 3m² + 3nm + n + 3m + 1) + 2 particles, edge d·(n - 1 + √3(m + 1)).
* Shell sequences are paths in the hexagonal lattice: each step is (h, k) -> (h, k + 1) or (h + 1, k).

Ported from the icobuild code of the authors' group. With respect to the original code: the radius of CK shells
uses sin(2π/5) as in Eq. 2 (the original sin(π/5) gave radii 0.618 times too small, while the coordinates were
correct), and the rows of the (100)-like edge regions of anti-Mackay shells are complete for every m (the
original left one row per edge empty for even m, and overflowed for m = n odd); all shells are checked to
have the full icosahedral rotation symmetry.
"""

from dataclasses import dataclass

import numpy as np

SIN_2PI_5 = np.sin(2 * np.pi / 5)

# vertices of the reference icosahedron and its 20 facets (vertex indices), as in the original code
_FACETS = np.array([
    [1, 2, 0], [2, 3, 0], [3, 4, 0], [4, 5, 0], [5, 1, 0],
    [6, 10, 11], [10, 9, 11], [9, 8, 11], [8, 7, 11], [7, 6, 11],
    [1, 6, 2], [2, 7, 3], [3, 8, 4], [4, 9, 5], [5, 10, 1],
    [6, 7, 2], [7, 8, 3], [8, 9, 4], [9, 10, 5], [10, 6, 1],
])


def _vertices(radius):
    theta = np.empty(12)
    phi = np.empty(12)
    theta[0], phi[0] = np.pi / 2, 0.0
    for i in range(1, 6):
        theta[i], phi[i] = np.arctan(0.5), 2 * np.pi * (i - 1) / 5
    for i in range(6, 12):
        theta[i], phi[i] = -np.arctan(0.5), 2 * np.pi * (i - 1) / 5 + np.pi / 5
    theta[11], phi[11] = -np.pi / 2, 0.0
    return radius * np.column_stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)])


# ----------------------------------------------------------------------------------------------
# Caspar-Klug shells
# ----------------------------------------------------------------------------------------------

def triangulation_number(h: int, k: int) -> int:
    return h * h + k * k + h * k


def ck_shell_size(h: int, k: int) -> int:
    """Number of particles of the CK shell (h, k): 10T + 2 (1 for the central particle (0, 0))."""
    T = triangulation_number(h, k)
    return 1 if T == 0 else 10 * T + 2


def ck_shell_radius(d: float, h: int, k: int) -> float:
    """Radius (centre-vertex distance) of the CK shell (h, k) of particles of diameter d: d·sin(2π/5)·√T."""
    return SIN_2PI_5 * d * np.sqrt(triangulation_number(h, k))


def ck_shell(d: float, h: int, k: int) -> np.ndarray:
    """Positions (N, 3) of the CK icosahedral shell (h, k) with nearest-neighbour distance d."""
    T = triangulation_number(h, k)
    if T == 0:
        return np.zeros((1, 3))
    edge = d * np.sqrt(T)
    pos = np.zeros((ck_shell_size(h, k), 3))
    pos[:12] = _vertices(edge * SIN_2PI_5)
    cos_g = (2 * h + k) / (2 * np.sqrt(T))          # chiral angle of the CK segment
    sin_g = np.sqrt(3) * k / (2 * np.sqrt(T))
    n = 12
    for f, (v1, v2, v3) in enumerate(_FACETS):
        a1 = (pos[v2] - pos[v1]) / edge
        a2 = (pos[v3] - pos[v1]) / edge
        for i1 in range(-k, h + 1):
            for i2 in range(h + k + 1):
                if (i1, i2) in ((0, 0), (h, k), (-k, h + k)):
                    continue
                if f < 10:  # cap facets keep the points on two of their edges
                    inside = k * i1 - h * i2 <= 0 and (h + k) * i1 + k * i2 >= 0 and h * i1 + (h + k) * i2 < T
                else:
                    inside = k * i1 - h * i2 < 0 and (h + k) * i1 + k * i2 > 0 and h * i1 + (h + k) * i2 <= T
                if inside:
                    alpha1 = d * (i1 * cos_g + (i1 + 2 * i2) * sin_g / np.sqrt(3))
                    alpha2 = d * (i2 * cos_g - (2 * i1 + i2) * sin_g / np.sqrt(3))
                    pos[n] = pos[v1] + alpha1 * a1 + alpha2 * a2
                    n += 1
    assert n == len(pos), f"CK shell ({h},{k}): built {n} of {len(pos)} particles"
    return pos


# ----------------------------------------------------------------------------------------------
# Anti-Mackay shells
# ----------------------------------------------------------------------------------------------

def am_indices(h: int, k: int):
    """(n, m) indices of the anti-Mackay shell associated with (h, k), h, k ≥ 1."""
    if min(h, k) < 1:
        raise ValueError("Anti-Mackay shells require h ≥ 1 and k ≥ 1")
    return abs(k - h) + 1, min(h, k) - 1


def am_shell_size(n: int, m: int) -> int:
    return 10 * (n * n + 3 * m * m + 3 * n * m + n + 3 * m + 1) + 2


def am_shell_radius(d: float, n: int, m: int) -> float:
    return d * SIN_2PI_5 * (n - 1 + np.sqrt(3) * (m + 1))


def am_shell(d: float, n: int, m: int) -> np.ndarray:
    """Positions (N, 3) of the anti-Mackay shell (n, m) with nearest-neighbour distance d."""
    edge = d * (n - 1 + np.sqrt(3) * (m + 1))
    pos = np.zeros((am_shell_size(n, m), 3))
    pos[:12] = _vertices(edge * SIN_2PI_5)
    s3 = np.sqrt(3)
    count = [12]

    def add(p):
        pos[count[0]] = p
        count[0] += 1

    full = (m + 1) // 2      # rows of the (100) edge regions on the two 'full' sides of a facet
    part = m // 2            # rows on the third side: full + part = m rows per edge for any parity of m
    for f, (v1, v2, v3) in enumerate(_FACETS):
        P1, P2, P3 = pos[v1].copy(), pos[v2].copy(), pos[v3].copy()
        a1 = (P2 - P1) / edge
        a2 = (P3 - P1) / edge
        a3 = (a1 + a2) * s3 / 3
        a4 = -a1 * s3 / 3 + a2 * 2 * s3 / 3
        a5 = a1 * 2 * s3 / 3 - a2 * s3 / 3
        a6 = a1 - a2
        # central triangle
        for j in range(n):
            for k in range(n - j):
                add(P1 + (m + 1) * d * a3 + j * d * a2 + k * d * a1)
        # medians
        for j in range(1, m + 1):
            add(P1 + j * d * a3)
            add(P2 - j * d * a5)
            add(P3 - j * d * a4)
        # (100) edge regions
        if f < 10:
            for j in range(n):
                for k in range(1, full + 1):
                    add(P1 + (m + 1) * d * a3 + j * d * a1 - k * d * a4)
                    add(P2 - (m + 1) * d * a5 - j * d * a6 + k * d * a3)
            for j in range(n):
                for k in range(1, part + 1):
                    add(P3 - (m + 1) * d * a4 - j * d * a2 - k * d * a5)
        else:
            for j in range(n):
                for k in range(1, full + 1):
                    add(P2 - (m + 1) * d * a5 - j * d * a6 + k * d * a3)
            for j in range(n):
                for k in range(1, part + 1):
                    add(P1 + (m + 1) * d * a3 + j * d * a1 - k * d * a4)
                    add(P3 - (m + 1) * d * a4 - j * d * a2 - k * d * a5)
        # from the medians to the (100) regions
        if f < 10:
            for j in range(m):
                for k in range(1, m):
                    if j + 2 * k < m + 1:
                        add(P1 + j * d * a3 + k * s3 * d * a1)
                        add(P2 - j * d * a5 - k * s3 * d * a1)
                        add(P2 - j * d * a5 - k * s3 * d * a6)
                        add(P3 - j * d * a4 + k * s3 * d * a6)
            for j in range(1, m):
                for k in range(1, m):
                    if j + 2 * k < m + 1:
                        add(P3 - j * d * a4 - k * s3 * d * a2)
                        add(P1 + j * d * a3 + k * s3 * d * a2)
        else:
            for j in range(m):
                for k in range(1, m):
                    if j + 2 * k < m + 1:
                        add(P2 - j * d * a5 - k * s3 * d * a6)
                        add(P3 - j * d * a4 + k * s3 * d * a6)
            for j in range(1, m):
                for k in range(1, m):
                    if j + 2 * k < m + 1:
                        add(P1 + j * d * a3 + k * s3 * d * a1)
                        add(P2 - j * d * a5 - k * s3 * d * a1)
                        add(P3 - j * d * a4 - k * s3 * d * a2)
                        add(P1 + j * d * a3 + k * s3 * d * a2)
    assert count[0] == len(pos), f"AM shell ({n},{m}): built {count[0]} of {len(pos)} particles"
    return pos


# ----------------------------------------------------------------------------------------------
# Shells, classes and paths
# ----------------------------------------------------------------------------------------------

def shell_size(h: int, k: int, kind: str = "ck") -> int:
    if h == 0 and k == 0:
        return 1
    return ck_shell_size(h, k) if kind == "ck" else am_shell_size(*am_indices(h, k))


def shell_radius(d: float, h: int, k: int, kind: str = "ck") -> float:
    if h == 0 and k == 0:
        return 0.0
    return ck_shell_radius(d, h, k) if kind == "ck" else am_shell_radius(d, *am_indices(h, k))


def shell_positions(d: float, h: int, k: int, kind: str = "ck") -> np.ndarray:
    if h == 0 and k == 0:
        return np.zeros((1, 3))
    return ck_shell(d, h, k) if kind == "ck" else am_shell(d, *am_indices(h, k))


def shell_class(h: int, k: int) -> str:
    """Type of a CK shell: 'centre', 'MC' (Mackay, achiral), 'BG' (Bergman, achiral) or 'Ch<n>' (chiral)."""
    if h == 0 and k == 0:
        return "centre"
    if h == 0 or k == 0:
        return "MC"
    if h == k:
        return "BG"
    return f"Ch{min(h, k)}"


def chirality_class(h: int, k: int) -> int:
    """Chirality class index n of the paper: 0 for MC shells, min(h, k) otherwise (the BG shell (n, n) starts it)."""
    return min(h, k)


def handedness(h: int, k: int) -> str:
    """'achiral', 'right' (k > h) or 'left' (h > k); (h, k) and (k, h) are enantiomers."""
    if min(h, k) == 0 or h == k:
        return "achiral"
    return "right" if k > h else "left"


def is_path_step(a, b) -> bool:
    """Whether (h, k) -> (h', k') is an elementary step of a path: (h, k + 1) or (h + 1, k)."""
    return (b[0] - a[0], b[1] - a[1]) in ((0, 1), (1, 0))


def step_kind(a, b) -> str:
    """'class-conserving' or 'class-changing' step (paper, Fig. 2b)."""
    return "class-conserving" if chirality_class(*a) == chirality_class(*b) else "class-changing"


def optimal_mismatch(inner, outer, xi: float = 0.0) -> float:
    """Optimal size mismatch sm = (d_out - d_in)/d_in between consecutive shells, Eq. (3) of the paper.

    inner, outer: (h, k) of the two shells (CK shells); xi: expansion coefficient of pair distances in the core.
    """
    Ti, To = triangulation_number(*inner), triangulation_number(*outer)
    return (2 * SIN_2PI_5 * (1 + xi) * np.sqrt(Ti) + 1) / (2 * SIN_2PI_5 * np.sqrt(To) - 1) - 1


def mackay_path(n_shells: int) -> list:
    """(h, k) of a Mackay icosahedron of n_shells shells: (0,0), (0,1), ..., (0, n_shells - 1)."""
    return [(0, k) for k in range(n_shells)]


def mackay_magic_number(i: int) -> int:
    """Number of particles of a Mackay icosahedron of i shells: (10i³ - 15i² + 11i - 3)/3 = 1, 13, 55, 147, ..."""
    return (10 * i ** 3 - 15 * i ** 2 + 11 * i - 3) // 3


def bg_path_magic_number(i: int) -> int:
    """Eq. (4): magic numbers of the path through BG and neighbouring chiral shells (1, 13, 45, 117, 239, ...)."""
    b = 4 if i % 2 == 0 else 9
    return (10 * i ** 3 - 15 * i ** 2 + 18 * i - b) // 4


def bg_path(n_shells: int) -> list:
    """(0,0), (0,1), (1,1), (1,2), (2,2), (2,3), ...: the path of Fig. 4a (alternating BG and Ch shells)."""
    path = [(0, 0)]
    h, k = 0, 1
    while len(path) < n_shells:
        path.append((h, k))
        if h == k:
            k += 1
        else:
            h += 1
    return path


@dataclass
class Shell:
    h: int
    k: int
    element: str = "Au"
    d: float = 2.88          # nearest-neighbour distance (particle diameter) in this shell, Å
    kind: str = "ck"         # 'ck' (Caspar-Klug) or 'am' (anti-Mackay)

    @property
    def size(self):
        return shell_size(self.h, self.k, self.kind)

    @property
    def radius(self):
        return shell_radius(self.d, self.h, self.k, self.kind)


def check_shells(shells) -> list:
    """Problems of a shell sequence: non-increasing radii (errors) and steps that are not paths (warnings)."""
    issues = []
    for i, sh in enumerate(shells):
        if sh.kind == "am" and min(sh.h, sh.k) < 1 and (sh.h, sh.k) != (0, 0):
            issues.append(("error", f"shell {i + 1}: anti-Mackay shells need h, k ≥ 1"))
        if sh.kind not in ("ck", "am"):
            issues.append(("error", f"shell {i + 1}: unknown type '{sh.kind}'"))
    for i in range(1, len(shells)):
        a, b = shells[i - 1], shells[i]
        try:
            if b.radius <= a.radius + 1e-8:
                issues.append(("error", f"shell {i + 1} ({b.h},{b.k}) radius {b.radius:.3f} Å is not larger than "
                                        f"shell {i} ({a.radius:.3f} Å)"))
        except ValueError:
            pass
        if not is_path_step((a.h, a.k), (b.h, b.k)):
            issues.append(("warning", f"({a.h},{a.k}) -> ({b.h},{b.k}) is not a path step "
                                      "((h,k)->(h,k+1) or (h+1,k)): the shells may not pack compactly"))
    return issues


def build_icosahedron(shells, check: bool = True):
    """
    Build a multi-shell icosahedral cluster.

    Parameters
    ----------
    shells : list[Shell]
        shells from the innermost; (0, 0) is a single central particle
    check : bool, default True
        raise an error if the radii of the shells do not increase

    Returns
    -------
    elements : list[str]
        chemical symbols of the particles
    positions : np.ndarray
        (N, 3) coordinates, centred in the origin
    """
    if check:
        errors = [msg for level, msg in check_shells(shells) if level == "error"]
        if errors:
            raise ValueError("; ".join(errors))
    elements, positions = [], []
    for sh in shells:
        pos = shell_positions(sh.d, sh.h, sh.k, sh.kind)
        positions.append(pos)
        elements += [sh.element] * len(pos)
    return elements, np.vstack(positions)


def read_parameters(path: str) -> list:
    """Shells from an icobuild parameter file: one line 'h k d element type' per shell (type ck or am)."""
    shells = []
    with open(path) as f:
        for line in f:
            parts = line.split("#")[0].split()
            if len(parts) >= 5:
                shells.append(Shell(int(parts[0]), int(parts[1]), parts[3], float(parts[2]), parts[4].lower()))
    return shells


def write_parameters(path: str, shells):
    with open(path, "w") as f:
        for sh in shells:
            f.write(f"{sh.h}\t{sh.k}\t{sh.d:g}\t{sh.element}\t\t{sh.kind}\n")
