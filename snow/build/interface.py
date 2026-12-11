"""Interfaces: heterostructures by lattice matching (slab on slab, 2D material on a substrate) and supported
clusters.

Lattice matching follows Zur & McGill (J. Appl. Phys. 55, 378, 1984): the superlattices of the two in-plane
lattices (all integer supercells, enumerated as Hermite normal forms up to a maximum area) are reduced to their
Lagrange-Gauss bases and paired when their areas and reduced vectors agree; each pair is scored by the principal
strains of the in-plane deformation that maps the overlayer supercell onto the substrate one (polar decomposition:
the rotation part is the twist angle the overlayer needs). `find_matches` lists the candidates sorted by number of
atoms and strain; `build_interface` makes the supercells, strains the overlayer (or splits the strain between the
two), stacks it at a given distance with a lateral shift and adds vacuum. Inputs are slabs whose first two cell
vectors span the surface (`standardize_slab`), cut from a bulk crystal with Miller indices (`surface_slab`, the
algorithm of ase.build.surface, here in numpy) or taken from the presets (`bulk_crystal`, `layer_2d`).

`support_cluster` places a cluster on a slab with a chosen facet down (by default its largest flat facet), at a
given height above a site (top, bridge, hollow or a free position), repeating the slab laterally until the periodic
images of the cluster are far enough apart.

Every output atom has the property 'Layer' (0 substrate, 1 overlayer/cluster). Frames have cell vectors as rows,
pbc (True, True, False) and vacuum along z.
"""

import itertools
from dataclasses import dataclass, field
from math import gcd

import numpy as np

# name: (lattice, a, c/a or None) — experimental room-temperature lattice constants (Å)
BULK_PRESETS = {
    "Cu": ("fcc", 3.615), "Ni": ("fcc", 3.524), "Ag": ("fcc", 4.086), "Au": ("fcc", 4.078), "Pt": ("fcc", 3.924),
    "Pd": ("fcc", 3.891), "Al": ("fcc", 4.050), "Ir": ("fcc", 3.839), "Rh": ("fcc", 3.803), "Pb": ("fcc", 4.950),
    "Fe": ("bcc", 2.8665), "W": ("bcc", 3.165), "Mo": ("bcc", 3.147), "Cr": ("bcc", 2.910), "Nb": ("bcc", 3.300),
    "Ru": ("hcp", 2.706, 1.582), "Co": ("hcp", 2.507, 1.623), "Ti": ("hcp", 2.951, 1.588),
    "Mg": ("hcp", 3.209, 1.624), "Zn": ("hcp", 2.665, 1.856),
    "Si": ("diamond", 5.431), "Ge": ("diamond", 5.658), "C (diamond)": ("diamond", 3.567),
    "NaCl": ("rocksalt", 5.640), "MgO": ("rocksalt", 4.212), "NiO": ("rocksalt", 4.177),
}
# name: (a, [(element, fractional a, fractional b, z Å)])
LAYER_PRESETS = {
    "graphene": (2.46, [("C", 1 / 3, 1 / 3, 0.0), ("C", 2 / 3, 2 / 3, 0.0)]),
    "h-BN": (2.504, [("B", 1 / 3, 1 / 3, 0.0), ("N", 2 / 3, 2 / 3, 0.0)]),
    "MoS2 (2H)": (3.16, [("Mo", 1 / 3, 1 / 3, 0.0), ("S", 2 / 3, 2 / 3, 1.585), ("S", 2 / 3, 2 / 3, -1.585)]),
    "WS2 (2H)": (3.153, [("W", 1 / 3, 1 / 3, 0.0), ("S", 2 / 3, 2 / 3, 1.571), ("S", 2 / 3, 2 / 3, -1.571)]),
    "MoSe2 (2H)": (3.288, [("Mo", 1 / 3, 1 / 3, 0.0), ("Se", 2 / 3, 2 / 3, 1.67), ("Se", 2 / 3, 2 / 3, -1.67)]),
    "WSe2 (2H)": (3.282, [("W", 1 / 3, 1 / 3, 0.0), ("Se", 2 / 3, 2 / 3, 1.68), ("Se", 2 / 3, 2 / 3, -1.68)]),
    "silicene": (3.87, [("Si", 1 / 3, 1 / 3, 0.22), ("Si", 2 / 3, 2 / 3, -0.22)]),
}


def _frame(elements, positions, box, pbc=(True, True, False), properties=None, attributes=None):
    from snow.gui.core.frame import Frame
    return Frame(np.asarray(elements, str), np.asarray(positions, float).reshape(-1, 3), box=np.asarray(box, float),
                 pbc=tuple(pbc), properties=dict(properties or {}), attributes=dict(attributes or {}))


# --- crystals and slabs ------------------------------------------------------------------------------------------

def bulk_crystal(name, a=None, c=None):
    """Primitive cell of a preset crystal (BULK_PRESETS), optionally with another lattice constant `a` (and `c`)."""
    spec = BULK_PRESETS[name]
    kind, a0 = spec[0], spec[1]
    a = float(a or a0)
    el = name.split(" ")[0]
    conv = {"Conventional cell": np.eye(3) * a}  # Miller indices of the cubic crystals refer to the cubic cell
    if kind == "fcc":
        cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        return _frame([el], [[0, 0, 0]], cell, (True, True, True), attributes=conv)
    if kind == "bcc":
        cell = 0.5 * a * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
        return _frame([el], [[0, 0, 0]], cell, (True, True, True), attributes=conv)
    if kind == "hcp":
        c = float(c or a * spec[2])
        cell = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
        frac = np.array([[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]])
        return _frame([el, el], frac @ cell, cell, (True, True, True))
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    if kind == "diamond":
        return _frame([el, el], [[0, 0, 0], [a / 4, a / 4, a / 4]], cell, (True, True, True), attributes=conv)
    if kind == "rocksalt":
        a_el, b_el = {"NaCl": ("Na", "Cl"), "MgO": ("Mg", "O"), "NiO": ("Ni", "O")}[name]
        return _frame([a_el, b_el], [[0, 0, 0], [a / 2, 0, 0]], cell, (True, True, True), attributes=conv)
    raise ValueError(f"Unknown lattice '{kind}'")


def layer_2d(name, a=None, vacuum=20.0):
    """A 2D material (LAYER_PRESETS) as an oriented slab: hexagonal cell (a, 0, 0), (a/2, a√3/2, 0)."""
    a0, basis = LAYER_PRESETS[name]
    a = float(a or a0)
    cell = np.array([[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, vacuum]])
    pos = [fa * cell[0] + fb * cell[1] + [0, 0, z] for _, fa, fb, z in basis]
    return standardize_slab(_frame([b[0] for b in basis], pos, cell), vacuum=vacuum)


def _ext_gcd(a, b):
    if b == 0:
        return 1, 0
    if a % b == 0:
        return 0, 1
    x, y = _ext_gcd(b, a % b)
    return y, x - y * (a // b)


def primitive_miller(miller, cell, conventional):
    """Miller indices referred to `cell` of the plane (h k l) of the `conventional` cell (e.g. cubic)."""
    g = np.asarray(miller, float) @ np.linalg.inv(np.asarray(conventional, float)).T  # plane normal (reciprocal)
    m = np.asarray(cell, float) @ g
    for scale in range(1, 13):
        v = m * scale
        if np.allclose(v, np.round(v), atol=1e-6):
            v = np.round(v).astype(int)
            div = np.gcd.reduce(np.abs(v[v != 0])) if np.any(v) else 1
            return tuple(int(x) for x in v // div)
    raise ValueError("Cannot express the Miller indices in the primitive cell")


def surface_slab(bulk, miller, layers=4, vacuum=15.0, tol=1e-8, conventional=None):
    """Slab of `layers` repeats of the surface cell of a bulk crystal (Frame with a cell) cut along the Miller
    indices (h, k, l) of its cell vectors (or of `conventional`, default the attribute 'Conventional cell' set by
    `bulk_crystal`): the primitive surface cell, as ase.build.surface."""
    if not any(int(v) for v in miller):
        raise ValueError("Miller indices (0 0 0)")
    lattice = np.asarray(bulk.box, float)
    conventional = bulk.attributes.get("Conventional cell") if conventional is None else conventional
    if conventional is not None:
        miller = primitive_miller(miller, lattice, conventional)
    h, k, l = (int(v) for v in miller)
    zero = [v == 0 for v in (h, k, l)]
    if sum(zero) == 2:
        c1, c2, c3 = {0: [(0, 1, 0), (0, 0, 1), (1, 0, 0)], 1: [(0, 0, 1), (1, 0, 0), (0, 1, 0)],
                      2: [(1, 0, 0), (0, 1, 0), (0, 0, 1)]}[zero.index(False)]
    else:
        p, q = _ext_gcd(k, l)
        a1, a2, a3 = lattice
        k1 = np.dot(p * (k * a1 - h * a2) + q * (l * a1 - h * a3), l * a2 - k * a3)
        k2 = np.dot(l * (k * a1 - h * a2) - k * (l * a1 - h * a3), l * a2 - k * a3)
        if abs(k2) > tol:
            i = -int(round(k1 / k2))
            p, q = p + i * l, q - i * k
        a, b = _ext_gcd(p * k + q * l, h)
        c1 = (p * k + q * l, -p * h, -q * h)
        c2 = np.array((0, l, -k)) // abs(gcd(l, k))
        c3 = (b, a * p, a * q)
    basis = np.array([c1, c2, c3], dtype=float)
    cell = basis @ lattice
    frac = (np.asarray(bulk.positions, float) - bulk.origin) @ np.linalg.inv(cell)
    frac -= np.floor(frac + tol)
    x = frac @ cell
    x = np.vstack([x + n * cell[2] for n in range(int(layers))])
    elements = np.tile(bulk.elements, int(layers))
    # reduced (shortest) in-plane vectors
    e1 = cell[0] / np.linalg.norm(cell[0])
    e2 = np.cross(np.cross(cell[0], cell[1]), e1)
    e2 /= np.linalg.norm(e2)
    M, _ = _reduce(np.eye(2, dtype=int), np.array([[v @ e1, v @ e2] for v in cell[:2]]))
    cell = np.array([M[0, 0] * cell[0] + M[0, 1] * cell[1], M[1, 0] * cell[0] + M[1, 1] * cell[1], cell[2]])
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    a3 = normal * np.dot(int(layers) * cell[2], normal)
    if np.dot(a3, normal) < 0:
        a3 = -a3
    attrs = {k: v for k, v in bulk.attributes.items() if k != "Conventional cell"}
    slab = _frame(elements, x, [cell[0], cell[1], a3], attributes=attrs)
    return standardize_slab(slab, vacuum=vacuum)


def _unwrap_z(z, c):
    """Shift z (periodic with period c) so the slab is contiguous: the cut is put in the largest gap."""
    if len(z) < 2 or c <= 0:
        return z
    zz = np.mod(z, c)
    order = np.sort(zz)
    gaps = np.diff(np.r_[order, order[0] + c])
    k = int(np.argmax(gaps))
    start = order[(k + 1) % len(order)]
    return np.mod(zz - start, c) + start


def standardize_slab(frame, vacuum=None, flip=False):
    """Slab with a1 along x, the surface normal (a1 × a2) along z, a3 = (0, 0, c), atoms wrapped in-plane and the
    lowest atom at vacuum/2. `flip` turns the slab upside down (180° about x). `vacuum` None keeps the cell height
    when it is larger than the slab."""
    if frame.box is None:
        raise ValueError("The structure needs a cell whose first two vectors span the surface")
    a1, a2, a3 = np.asarray(frame.box, float)
    normal = np.cross(a1, a2)
    if np.linalg.norm(normal) < 1e-8:
        raise ValueError("The first two cell vectors are parallel")
    e3 = normal / np.linalg.norm(normal)
    e1 = a1 / np.linalg.norm(a1)
    rot = np.array([e1, np.cross(e3, e1), e3])
    x = (np.asarray(frame.positions, float) - frame.origin) @ rot.T
    b1, b2 = a1 @ rot.T, a2 @ rot.T
    c = abs(np.dot(a3, e3))
    if frame.pbc[2] and c > 0:
        # periodic along the normal: undo a slab cut across the cell boundary
        frac = x @ np.linalg.inv(np.array([b1, b2, [0, 0, c]]))
        x[:, 2] = _unwrap_z(frac[:, 2] * c, c) if len(x) else x[:, 2]
    if flip:
        x[:, 1:] *= -1
        b2 = b2 * np.array([1, -1, -1])
    if b2[1] < 0:
        b2 = -b2
    inplane = np.array([b1[:2], b2[:2]])
    frac = np.linalg.solve(inplane.T, x[:, :2].T).T if len(x) else np.zeros((0, 2))
    frac -= np.floor(frac + 1e-9)
    x[:, :2] = frac @ inplane
    thickness = float(np.ptp(x[:, 2])) if len(x) else 0.0
    if vacuum is None:
        vac = max(c - thickness, 0.0)
        if vac < 1.0:
            vac = 15.0
    else:
        vac = float(vacuum)
    if len(x):
        x[:, 2] += vac / 2 - x[:, 2].min()
    box = np.array([[b1[0], 0.0, 0.0], [b2[0], b2[1], 0.0], [0.0, 0.0, thickness + vac]])
    props = {k: v for k, v in frame.properties.items() if np.asarray(v).dtype.kind in "biuf" and k != "Color"
             and len(v) == frame.n_atoms}
    return _frame(frame.elements, x, box, (True, True, False), props, frame.attributes)


def supercell_2d(slab, matrix):
    """In-plane supercell of a standardized slab: new in-plane vectors = matrix (2x2 integers, rows) @ (a1, a2)."""
    P = np.asarray(matrix, int)
    det = int(round(np.linalg.det(P)))
    if det == 0:
        raise ValueError("Singular supercell matrix")
    if det < 0:
        P, det = P[::-1].copy(), -det
    A = np.asarray(slab.box, float)[:2, :2]
    S = P @ A
    corners = np.array([[0, 0], P[0], P[1], P[0] + P[1]])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    shifts = np.array([(i, j) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)], float)
    x = np.asarray(slab.positions, float)
    n = len(x)
    xy = (x[None, :, :2] + (shifts @ A)[:, None, :]).reshape(-1, 2)
    f = np.linalg.solve(S.T, xy.T).T
    eps = 1e-6
    keep = np.all((f >= -eps) & (f < 1 - eps), axis=1)
    idx = np.tile(np.arange(n), len(shifts))[keep]
    if len(idx) != abs(det) * n:
        raise RuntimeError(f"Supercell has {len(idx)} atoms instead of {abs(det) * n}")
    f = f[keep]
    f -= np.floor(f + 1e-9)
    pos = np.column_stack([f @ S, x[idx, 2]])
    box = np.array([[S[0, 0], S[0, 1], 0.0], [S[1, 0], S[1, 1], 0.0], slab.box[2]])
    props = {k: np.asarray(v)[idx] for k, v in slab.properties.items()}
    return _frame(slab.elements[idx], pos, box, slab.pbc, props, slab.attributes)


# --- lattice matching (Zur-McGill) --------------------------------------------------------------------------------

@dataclass
class Match:
    sub_matrix: np.ndarray          # 2x2 integers: substrate supercell vectors (rows) in the substrate cell basis
    over_matrix: np.ndarray         # same for the overlayer
    area: float                     # Å²
    n_sub: int                      # substrate cells in the supercell
    n_over: int
    n_atoms: int
    strain: tuple                   # principal strains of the overlayer (fractions, overlayer strained fully)
    rotation: float                 # degrees the overlayer turns to match (twist with respect to the input)
    angle_mismatch: float           # degrees, angle between the supercell vectors: substrate − overlayer
    length_mismatch: tuple          # |a_i| / |b_i| − 1 of the two supercell vectors
    extra: dict = field(default_factory=dict)

    @property
    def max_strain(self):
        return float(max(abs(self.strain[0]), abs(self.strain[1])))

    def describe(self):
        def mat(m):
            return "[" + " ".join(f"{int(v)}" for v in np.asarray(m).ravel()) + "]"
        return (f"{self.n_atoms} atoms, area {self.area:.1f} Å², strain {100 * self.strain[0]:+.2f}/"
                f"{100 * self.strain[1]:+.2f} %, twist {self.rotation:+.2f}°, substrate {mat(self.sub_matrix)} "
                f"(×{self.n_sub}), overlayer {mat(self.over_matrix)} (×{self.n_over})")


def _hnf(n):
    out = []
    for a in range(1, n + 1):
        if n % a:
            continue
        d = n // a
        for b in range(d):
            out.append(((a, b), (0, d)))
    return out


def _reduce(M, A):
    """Lagrange-Gauss reduced basis (|v1| ≤ |v2|, |v1·v2| ≤ |v1|²/2, right-handed) of the lattice M @ A."""
    M = np.array(M, int)
    V = M @ A
    for _ in range(200):
        if V[1] @ V[1] < V[0] @ V[0] - 1e-12:
            M, V = M[::-1].copy(), V[::-1].copy()
        mu = int(np.round(V[0] @ V[1] / (V[0] @ V[0])))
        if mu == 0:
            break
        M[1] -= mu * M[0]
        V[1] -= mu * V[0]
    if V[0, 0] * V[1, 1] - V[0, 1] * V[1, 0] < 0:
        M[1], V[1] = -M[1], -V[1]
    return M, V


def _superlattices(A, n_max):
    """{n: (matrices (k,2,2), reduced vectors (k,2,2))} for all superlattices of index n ≤ n_max."""
    out = {}
    for n in range(1, n_max + 1):
        Ms, Vs = [], []
        for H in _hnf(n):
            M, V = _reduce(H, A)
            Ms.append(M)
            Vs.append(V)
        out[n] = (np.array(Ms), np.array(Vs))
    return out


_UNIMODULAR = np.array([m for m in (np.array(v).reshape(2, 2) for v in itertools.product((-1, 0, 1), repeat=4))
                        if round(np.linalg.det(m)) == 1])


def _strain_of(SA, SB):
    """Deformation (column operator) mapping the overlayer vectors SB (rows) onto SA, for arrays (...,2,2):
    principal strains (e1 ≤ e2), rotation (deg), det."""
    A = np.swapaxes(SA, -1, -2)
    B = np.swapaxes(SB, -1, -2)
    detB = B[..., 0, 0] * B[..., 1, 1] - B[..., 0, 1] * B[..., 1, 0]
    invB = np.empty_like(B)
    invB[..., 0, 0], invB[..., 1, 1] = B[..., 1, 1], B[..., 0, 0]
    invB[..., 0, 1], invB[..., 1, 0] = -B[..., 0, 1], -B[..., 1, 0]
    invB /= detB[..., None, None]
    M = A @ invB
    C = np.swapaxes(M, -1, -2) @ M
    p, q, r = C[..., 0, 0], C[..., 0, 1], C[..., 1, 1]
    mean, rad = (p + r) / 2, np.sqrt(((p - r) / 2) ** 2 + q ** 2)
    l1, l2 = np.maximum(mean - rad, 1e-12), mean + rad
    e1, e2 = np.sqrt(l1) - 1, np.sqrt(l2) - 1
    detM = M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    # rotation of the polar decomposition M = R U: U = (C + sqrt(det C) I) / sqrt(tr C + 2 sqrt(det C))
    sdet = np.sqrt(np.maximum(p * r - q * q, 1e-24))
    s = np.sqrt(p + r + 2 * sdet)
    U = (C + sdet[..., None, None] * np.eye(2)) / s[..., None, None]
    detU = U[..., 0, 0] * U[..., 1, 1] - U[..., 0, 1] * U[..., 1, 0]
    invU = np.empty_like(U)
    invU[..., 0, 0], invU[..., 1, 1] = U[..., 1, 1], U[..., 0, 0]
    invU[..., 0, 1], invU[..., 1, 0] = -U[..., 0, 1], -U[..., 1, 0]
    invU /= detU[..., None, None]
    R = M @ invU
    rotation = np.degrees(np.arctan2(R[..., 1, 0], R[..., 0, 0]))
    return e1, e2, rotation, detM, M


def _inplane(slab):
    return np.asarray(slab.box, float)[:2, :2]


def _rotation_order(A):
    """Largest n (6, 4, 3, 2) such that the 2D lattice A (rows) is invariant under a rotation by 360°/n."""
    inv = np.linalg.inv(A)
    for n in (6, 4, 3, 2):
        t = 2 * np.pi / n
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        m = (A @ R.T) @ inv
        if np.allclose(m, np.round(m), atol=1e-6):
            return n
    return 1


def find_matches(substrate, overlayer, max_area=200.0, max_strain=0.03, max_atoms=2000, twist=None, twist_tol=1.0,
                 max_results=200, unique=True):
    """Candidate coincidence supercells of two standardized slabs, sorted by number of atoms then strain.

    `max_strain` (fraction) bounds the principal strains of the overlayer; `twist` (deg) keeps only matches whose
    overlayer rotation is within `twist_tol` of it. `unique` keeps one match per (strains, rotation folded by the overlayer lattice symmetry): use `twist` to
    choose among symmetry-related orientations."""
    A, B = _inplane(substrate), _inplane(overlayer)
    area_a, area_b = abs(np.linalg.det(A)), abs(np.linalg.det(B))
    na_atoms, nb_atoms = substrate.n_atoms, overlayer.n_atoms
    n_a_max = max(1, int(max_area / area_a + 1e-9))
    n_b_max = max(1, int(max_area * (1 + 2.2 * max_strain) / area_b + 1e-9))
    if n_a_max * n_b_max > 400 ** 2:
        raise ValueError("Too many supercells: lower the maximum area")
    sa, sb = _superlattices(A, n_a_max), _superlattices(B, n_b_max)
    found = []
    for na in range(1, n_a_max + 1):
        if na * na_atoms > max_atoms:
            break
        for nb in range(1, n_b_max + 1):
            if na * na_atoms + nb * nb_atoms > max_atoms:
                break
            ratio = na * area_a / (nb * area_b)
            if abs(ratio - 1) > 2.2 * max_strain + 1e-9:
                continue
            MA, VA = sa[na]
            MB, VB = sb[nb]
            la, lb = np.linalg.norm(VA, axis=2), np.linalg.norm(VB, axis=2)
            r = la[:, None, :] / lb[None, :, :]
            ok = np.all(np.abs(r - 1) <= max_strain * 1.05 + 1e-9, axis=2)
            ia, ib = np.nonzero(ok)
            if not len(ia):
                continue
            VBv = np.einsum("uij,kjl->kuil", _UNIMODULAR, VB[ib])  # (p, nU, 2, 2)
            VAe = np.broadcast_to(VA[ia][:, None], VBv.shape)
            e1, e2, rot, det, _ = _strain_of(VAe, VBv)
            emax = np.where(det > 0, np.maximum(np.abs(e1), np.abs(e2)), np.inf)
            if twist is not None:
                diff = np.abs((rot - twist + 180.0) % 360.0 - 180.0)
                emax = np.where(diff <= twist_tol, emax, np.inf)
            # equal strains (lattice symmetry, e.g. v → −v): prefer the smallest rotation
            best = np.argmin(np.round(emax, 9) + 1e-12 * np.abs(rot), axis=1)
            rows = np.arange(len(ia))
            em = emax[rows, best]
            for k in np.flatnonzero(em <= max_strain + 1e-12):
                u = _UNIMODULAR[best[k]]
                va, vb = VA[ia[k]], u @ VB[ib[k]]
                ang_a = np.degrees(np.arctan2(np.cross(va[0], va[1]), va[0] @ va[1]))
                ang_b = np.degrees(np.arctan2(np.cross(vb[0], vb[1]), vb[0] @ vb[1]))
                found.append(Match(
                    sub_matrix=MA[ia[k]].copy(), over_matrix=(u @ MB[ib[k]]).astype(int), area=na * area_a,
                    n_sub=na, n_over=nb, n_atoms=na * na_atoms + nb * nb_atoms,
                    strain=(float(e1[k, best[k]]), float(e2[k, best[k]])), rotation=float(rot[k, best[k]]),
                    angle_mismatch=float(ang_a - ang_b),
                    length_mismatch=tuple(float(v) for v in np.linalg.norm(va, axis=1) / np.linalg.norm(vb, axis=1)
                                          - 1)))
    found.sort(key=lambda m: (m.n_atoms, round(m.max_strain, 6), abs(m.rotation)))
    if unique:
        period = 360.0 / _rotation_order(B)
        seen, out = set(), []
        for m in found:
            if twist is not None:
                folded = round(m.rotation, 1)
            else:
                f = m.rotation % period
                folded = round(min(f, period - f), 1) % round(period, 1)
            key = (round(m.strain[0], 4), round(m.strain[1], 4), folded)
            if key in seen:
                continue
            seen.add(key)
            out.append(m)
        found = out
    return found[:max_results]


def build_interface(substrate, overlayer, match, distance=3.0, vacuum=15.0, shift=(0.0, 0.0), strain_split=0.0):
    """Heterostructure of two standardized slabs for a `Match`. `strain_split` = 0 strains the overlayer only,
    1 the substrate only, 0.5 half each; `shift` = lateral shift of the overlayer (fractions of the supercell
    vectors); `distance` = vertical gap between the top substrate atom and the bottom overlayer atom."""
    sub = supercell_2d(substrate, match.sub_matrix)
    over = supercell_2d(overlayer, match.over_matrix)
    S, O = _inplane(sub), _inplane(over)
    _, _, _, _, M = _strain_of(S[None], O[None])
    M = M[0]
    # rotation of the overlayer without strain (polar decomposition)
    C = M.T @ M
    sdet = np.sqrt(np.linalg.det(C))
    U = (C + sdet * np.eye(2)) / np.sqrt(np.trace(C) + 2 * sdet)
    R = M @ np.linalg.inv(U)
    O_rot = (R @ O.T).T
    w = float(np.clip(strain_split, 0.0, 1.0))
    T = (1 - w) * S + w * O_rot
    L_sub = T.T @ np.linalg.inv(S.T)
    L_over = T.T @ np.linalg.inv(O.T)
    xs, xo = sub.positions.copy(), over.positions.copy()
    xs[:, :2] = xs[:, :2] @ L_sub.T
    xo[:, :2] = xo[:, :2] @ L_over.T
    xo[:, :2] += np.asarray(shift, float) @ T
    top, bottom = xs[:, 2].max(), xo[:, 2].min()
    xo[:, 2] += top + distance - bottom
    x = np.vstack([xs, xo])
    # final orientation: first supercell vector along x
    ang = np.arctan2(T[0, 1], T[0, 0])
    c, s = np.cos(-ang), np.sin(-ang)
    rot = np.array([[c, -s], [s, c]])
    T = (rot @ T.T).T
    x[:, :2] = x[:, :2] @ rot.T
    if T[1, 1] < 0:
        T[1] = -T[1]
    f = np.linalg.solve(T.T, x[:, :2].T).T
    f -= np.floor(f + 1e-9)
    x[:, :2] = f @ T
    x[:, 2] += vacuum / 2 - x[:, 2].min()
    height = float(np.ptp(x[:, 2])) + vacuum
    box = np.array([[T[0, 0], T[0, 1], 0.0], [T[1, 0], T[1, 1], 0.0], [0.0, 0.0, height]])
    layer = np.r_[np.zeros(sub.n_atoms, int), np.ones(over.n_atoms, int)]
    e = np.array(match.strain)
    attrs = {"Interface: substrate supercell": " ".join(str(int(v)) for v in np.ravel(match.sub_matrix)),
             "Interface: overlayer supercell": " ".join(str(int(v)) for v in np.ravel(match.over_matrix)),
             "Interface: overlayer strain (%)": " ".join(f"{100 * (1 - w) * v:.3f}" for v in e),
             "Interface: substrate strain (%)": " ".join(f"{-100 * w * v:.3f}" for v in e),
             "Interface: twist (deg)": round(match.rotation, 3), "Interface: area (A^2)": round(float(match.area), 3),
             "Interface: distance (A)": distance}
    props = {"Layer": layer}
    for name in set(sub.properties) & set(over.properties):
        props.setdefault(name, np.concatenate([np.asarray(sub.properties[name]),
                                               np.asarray(over.properties[name])]))
    out = _frame(np.r_[sub.elements, over.elements], x, box, (True, True, False), props, attrs)
    return out


def interface_min_distance(frame):
    """Closest distance between atoms of different 'Layer' (periodic in-plane)."""
    from scipy.spatial import cKDTree
    layer = np.asarray(frame.properties.get("Layer", np.zeros(frame.n_atoms)))
    a, b = frame.positions[layer == 0], frame.positions[layer == 1]
    if not len(a) or not len(b):
        return np.inf
    T = frame.box[:2]
    imgs = np.array([i * T[0] + j * T[1] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    tree = cKDTree((b[None] + imgs[:, None]).reshape(-1, 3))
    return float(tree.query(a)[0].min())


# --- supported clusters ---------------------------------------------------------------------------------------------

def _rotation_to(u, v):
    """Rotation matrix turning unit vector u onto unit vector v."""
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    c = float(u @ v)
    axis = np.cross(u, v)
    s = np.linalg.norm(axis)
    if s < 1e-10:
        if c > 0:
            return np.eye(3)
        perp = np.cross(u, [1, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1, 0])
        perp /= np.linalg.norm(perp)
        return 2 * np.outer(perp, perp) - np.eye(3)
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def facets(positions, tol=0.15):
    """Flat facets of a cluster: list of (outward unit normal, area Å², atom indices on it), largest first."""
    from scipy.spatial import ConvexHull
    x = np.asarray(positions, float)
    if len(x) < 4:
        return []
    hull = ConvexHull(x)
    groups = []
    for simplex, eq in zip(hull.simplices, hull.equations):
        n, off = eq[:3], eq[3]
        tri = x[simplex]
        area = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
        for g in groups:
            if g[0] @ n > 0.995 and abs(g[1] - off) < tol:
                g[2] += area
                g[3].update(simplex.tolist())
                break
        else:
            groups.append([n, off, area, set(simplex.tolist())])
    out = []
    for n, off, area, _ in groups:
        on = np.flatnonzero(np.abs(x @ n + off) < tol)
        out.append((n / np.linalg.norm(n), float(area), on))
    out.sort(key=lambda g: -g[1])
    return out


def support_cluster(slab, cluster, height=2.2, site="hollow", facet="auto", rotation=0.0, repeat=(0, 0),
                    padding=8.0, vacuum=15.0, position=(0.5, 0.5)):
    """Cluster on a standardized slab. `facet`: 'auto' (largest flat facet down), 'as is', or a direction (3
    numbers, cluster coordinates) that will point down; `rotation` (deg) about the normal; `height`: gap between
    the lowest cluster atoms and the top slab layer; `site`: 'top', 'bridge', 'hollow' or 'free' (nearest to
    `position`, fractions of the supercell); `repeat` (n1, n2) = slab repetitions, (0, 0) for the smallest giving
    `padding` Å between the cluster and its periodic images."""
    from scipy.spatial import cKDTree
    x = np.asarray(cluster.positions, float)
    x = x - x.mean(axis=0)
    if isinstance(facet, str) and facet == "auto":
        fs = facets(x)
        if fs:
            x = x @ _rotation_to(fs[0][0], np.array([0.0, 0.0, -1.0])).T
    elif not isinstance(facet, str):
        x = x @ _rotation_to(np.asarray(facet, float), np.array([0.0, 0.0, -1.0])).T
    if rotation:
        c, s = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
        x = x @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    bottom = x[:, 2] < x[:, 2].min() + 0.4
    anchor = x[bottom, :2].mean(axis=0)
    A = _inplane(slab)
    n1, n2 = (int(v) for v in repeat)
    if n1 <= 0 or n2 <= 0:
        pts = x[:, :2]
        tree = cKDTree(pts)
        best = None
        for total in range(2, 81):
            for m1 in range(1, total):
                m2 = total - m1
                T = np.array([m1 * A[0], m2 * A[1]])
                imgs = [i * T[0] + j * T[1] for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
                d = min(tree.query(pts + im)[0].min() for im in imgs)
                if d >= padding:
                    area = m1 * m2
                    if best is None or area < best[0]:
                        best = (area, m1, m2)
            if best is not None and total > best[1] + best[2] + 2:
                break
        if best is None:
            raise ValueError("No slab repetition up to 80 cells gives the requested padding")
        n1 = n1 if n1 > 0 else best[1]
        n2 = n2 if n2 > 0 else best[2]
    sup = supercell_2d(slab, np.array([[n1, 0], [0, n2]]))
    T = _inplane(sup)
    xs = sup.positions
    top_z = xs[:, 2].max()
    top = xs[xs[:, 2] > top_z - 0.5]
    target = np.asarray(position, float) @ T
    imgs = np.array([i * T[0] + j * T[1] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    top_all = (top[None, :, :2] + imgs[:, None]).reshape(-1, 2)
    order = np.argsort(np.linalg.norm(top_all - target, axis=1))
    if site == "top":
        point = top_all[order[0]]
    elif site == "bridge":
        p0 = top_all[order[0]]
        d = np.linalg.norm(top_all - p0, axis=1)
        d[d < 1e-6] = np.inf
        point = 0.5 * (p0 + top_all[np.argmin(d)])
    elif site == "hollow":
        # hollow sites = vertices of the Voronoi diagram of the top-layer atoms (3-fold, 4-fold…)
        from scipy.spatial import Voronoi
        vertices = Voronoi(top_all).vertices
        point = vertices[np.argmin(np.linalg.norm(vertices - target, axis=1))]
    else:
        point = target
    xc = x.copy()
    xc[:, :2] += point - anchor
    xc[:, 2] += top_z + height - xc[:, 2].min()
    allx = np.vstack([xs, xc])
    allx[:, 2] += vacuum / 2 - allx[:, 2].min()
    box = np.array([[T[0, 0], T[0, 1], 0.0], [T[1, 0], T[1, 1], 0.0], [0.0, 0.0, np.ptp(allx[:, 2]) + vacuum]])
    layer = np.r_[np.zeros(sup.n_atoms, int), np.ones(len(xc), int)]
    attrs = {"Support: repeat": f"{n1} {n2}", "Support: site": site, "Support: height (A)": height}
    return _frame(np.r_[sup.elements, cluster.elements], allx, box, (True, True, False), {"Layer": layer}, attrs)
