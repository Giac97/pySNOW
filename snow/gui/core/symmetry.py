"""Crystal symmetry for the input generators: space-group operations, primitive and standardized cells,
symmetrization within a tolerance, irreducible k-points and the ibrav of Quantum ESPRESSO.

spglib is used when it is installed; otherwise a numpy implementation finds the operations (rotations of the
lattice that map the atoms onto atoms of the same type, with their fractional translations), the point group, the
crystal system and the primitive cell (the Bravais lattice is named with ASE, if available). The space-group
number and symbol need spglib.

Conventions: cells are 3×3 arrays with the lattice vectors as rows (Å), positions are Cartesian (Å) unless the
name says `frac`, rotations act on fractional coordinates as column vectors (x' = R x + t).
"""

import itertools
from dataclasses import dataclass, field
from math import gcd
from typing import Optional

import numpy as np

BOHR = 0.529177210903  # Å

try:                                   # optional
    import spglib as _spglib
except ImportError:                    # pragma: no cover - depends on the environment
    _spglib = None


def have_spglib() -> bool:
    return _spglib is not None


# --------------------------------------------------------------------------------------------
# Lattice helpers
# --------------------------------------------------------------------------------------------

def lll_reduce(cell, delta=0.75):
    """LLL-reduced basis of a lattice: (reduced cell, integer matrix M) with reduced = M @ cell."""
    B = np.array(cell, float)
    M = np.eye(3, dtype=int)
    def gram_schmidt(B):
        Q = np.zeros_like(B)
        mu = np.zeros((3, 3))
        for i in range(3):
            Q[i] = B[i]
            for j in range(i):
                mu[i, j] = B[i] @ Q[j] / (Q[j] @ Q[j])
                Q[i] = Q[i] - mu[i, j] * Q[j]
        return Q, mu
    k = 1
    for _ in range(1000):
        if k >= 3:
            break
        Q, mu = gram_schmidt(B)
        for j in range(k - 1, -1, -1):
            q = int(round(mu[k, j]))
            if q:
                B[k] -= q * B[j]
                M[k] -= q * M[j]
                Q, mu = gram_schmidt(B)
        if Q[k] @ Q[k] >= (delta - mu[k, k - 1] ** 2) * (Q[k - 1] @ Q[k - 1]):
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            M[[k, k - 1]] = M[[k - 1, k]]
            k = max(k - 1, 1)
    if np.linalg.det(B) < 0:           # keep the handedness of the input
        B, M = -B, -M
    return B, M


_CANDIDATES = None


def _candidate_rotations():
    """Integer matrices with entries -1, 0, 1 and determinant ±1 (all the point operations of a reduced cell)."""
    global _CANDIDATES
    if _CANDIDATES is None:
        mats = np.array(list(itertools.product((-1, 0, 1), repeat=9)), int).reshape(-1, 3, 3)
        det = np.rint(np.linalg.det(mats)).astype(int)
        _CANDIDATES = mats[np.abs(det) == 1]
    return _CANDIDATES


def lattice_rotations(cell, tol=1e-3):
    """Rotations (fractional, on the given cell) that leave the lattice invariant within `tol` (Å)."""
    cell = np.asarray(cell, float)
    reduced, M = lll_reduce(cell)
    G = reduced @ reduced.T
    R = _candidate_rotations()
    # metric preserved: R^T G R = G (row convention: cell' = R^T... for fractional column vectors)
    diff = np.einsum("nji,jk,nkl->nil", R, G, R) - G
    scale = np.sqrt(np.outer(np.diag(G), np.diag(G)))
    ok = np.all(np.abs(diff) <= 2 * tol * np.sqrt(scale) + 1e-12, axis=(1, 2))
    rots = R[ok]
    # back to the basis of the input cell: x_red = inv(M)^T x  (reduced = M @ cell)
    Minv_T = np.rint(np.linalg.inv(M).T).astype(int)
    M_T = M.T
    return np.array([M_T @ r @ Minv_T for r in rots], int)


def _wrap(d):
    return d - np.rint(d)


# --------------------------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------------------------

def _mapping(rot, t, frac, numbers, cell, tol):
    """Index of the atom each atom is mapped onto by (rot, t), or None if the operation is not a symmetry."""
    new = frac @ rot.T + t
    perm = np.empty(len(frac), int)
    for z in np.unique(numbers):
        idx = np.flatnonzero(numbers == z)
        d = _wrap(new[idx][:, None, :] - frac[idx][None, :, :])
        dist = np.linalg.norm(d @ cell, axis=2)
        j = np.argmin(dist, axis=1)
        if np.any(dist[np.arange(len(idx)), j] > tol):
            return None
        perm[idx] = idx[j]
    if len(np.unique(perm)) != len(perm):
        return None
    return perm


def find_operations(cell, positions, numbers, tol=1e-3, frac_input=False):
    """(rotations, translations, permutations) of the space group of a periodic structure within `tol` (Å).

    numbers: species of the atoms (atoms of different types — e.g. different initial moments — are not
    equivalent)."""
    cell = np.asarray(cell, float)
    numbers = np.asarray(numbers)
    frac = np.asarray(positions, float) if frac_input else np.asarray(positions, float) @ np.linalg.inv(cell)
    frac = frac - np.floor(frac)
    if len(frac) == 0:
        return np.zeros((0, 3, 3), int), np.zeros((0, 3)), []
    values, counts = np.unique(numbers, return_counts=True)
    ref_type = values[np.argmin(counts)]
    ref = np.flatnonzero(numbers == ref_type)
    x0 = frac[ref[0]]
    rots, trans, perms = [], [], []
    for rot in lattice_rotations(cell, tol):
        image = rot @ x0
        for j in ref:
            t = _wrap(frac[j] - image)
            perm = _mapping(rot, t, frac, numbers, cell, tol)
            if perm is not None:
                # refine the translation: average over all the atoms (least squares for this mapping)
                d = _wrap(frac[perm] - (frac @ rot.T + t))
                t = _wrap(t + d.mean(axis=0))
                t[np.abs(t) < 1e-12] = 0.0
                rots.append(rot)
                trans.append(t)
                perms.append(perm)
                break        # one translation per rotation (others differ by pure translations)
    # pure translations (supercells, centred cells): every one of them combined with every rotation
    pure = _pure_translations(frac, numbers, cell, tol)
    if len(pure) <= 1:
        return np.array(rots, int).reshape(-1, 3, 3), np.array(trans, float).reshape(-1, 3), perms
    out_r, out_t, out_p = [], [], []
    for r, t in zip(rots, trans):
        for p in pure:
            tt = _wrap(t + p)
            perm = _mapping(r, tt, frac, numbers, cell, tol)
            if perm is not None:
                out_r.append(r)
                out_t.append(tt)
                out_p.append(perm)
    return np.array(out_r, int), np.array(out_t, float), out_p


def _is_group(rotations):
    keys = {r.tobytes() for r in np.asarray(rotations, int)}
    return all((a @ b).tobytes() in keys for a in rotations for b in rotations)


def find_group(cell, positions, numbers, tol=1e-3, frac_input=False):
    """find_operations, with the tolerance lowered until the rotations form a group (a tolerance close to the
    distortion of a nearly-symmetric structure can accept some operations of the higher symmetry only)."""
    for k in range(8):
        out = find_operations(cell, positions, numbers, tol / 2 ** k, frac_input)
        unique = {r.tobytes(): r for r in out[0]}.values()
        if len(out[0]) <= 1 or _is_group(list(unique)):
            return out
    return out


def _pure_translations(frac, numbers, cell, tol):
    """Fractional translations (including 0) mapping the structure onto itself."""
    numbers = np.asarray(numbers)
    values, counts = np.unique(numbers, return_counts=True)
    ref = np.flatnonzero(numbers == values[np.argmin(counts)])
    out = [np.zeros(3)]
    eye = np.eye(3, dtype=int)
    for j in ref[1:]:
        t = _wrap(frac[j] - frac[ref[0]])
        mapping = _mapping(eye, t, frac, numbers, cell, tol)
        if mapping is not None:
            d = _wrap(frac[mapping] - (frac + t))
            out.append(_wrap(t + d.mean(axis=0)))
    return out


# --------------------------------------------------------------------------------------------
# Point group
# --------------------------------------------------------------------------------------------

# (det, trace) of a rotation -> its type
_ROT_TYPE = {(1, 3): "1", (1, -1): "2", (1, 0): "3", (1, 1): "4", (1, 2): "6",
             (-1, -3): "-1", (-1, 1): "m", (-1, 0): "-3", (-1, -1): "-4", (-1, -2): "-6"}
_ORDER = ("1", "2", "3", "4", "6", "-1", "m", "-3", "-4", "-6")
# counts of the operation types of the 32 crystallographic point groups (order of _ORDER)
POINT_GROUPS = {
    "1": (1, 0, 0, 0, 0, 0, 0, 0, 0, 0), "-1": (1, 0, 0, 0, 0, 1, 0, 0, 0, 0),
    "2": (1, 1, 0, 0, 0, 0, 0, 0, 0, 0), "m": (1, 0, 0, 0, 0, 0, 1, 0, 0, 0), "2/m": (1, 1, 0, 0, 0, 1, 1, 0, 0, 0),
    "222": (1, 3, 0, 0, 0, 0, 0, 0, 0, 0), "mm2": (1, 1, 0, 0, 0, 0, 2, 0, 0, 0),
    "mmm": (1, 3, 0, 0, 0, 1, 3, 0, 0, 0),
    "4": (1, 1, 0, 2, 0, 0, 0, 0, 0, 0), "-4": (1, 1, 0, 0, 0, 0, 0, 0, 2, 0),
    "4/m": (1, 1, 0, 2, 0, 1, 1, 0, 2, 0), "422": (1, 5, 0, 2, 0, 0, 0, 0, 0, 0),
    "4mm": (1, 1, 0, 2, 0, 0, 4, 0, 0, 0), "-42m": (1, 3, 0, 0, 0, 0, 2, 0, 2, 0),
    "4/mmm": (1, 5, 0, 2, 0, 1, 5, 0, 2, 0),
    "3": (1, 0, 2, 0, 0, 0, 0, 0, 0, 0), "-3": (1, 0, 2, 0, 0, 1, 0, 2, 0, 0), "32": (1, 3, 2, 0, 0, 0, 0, 0, 0, 0),
    "3m": (1, 0, 2, 0, 0, 0, 3, 0, 0, 0), "-3m": (1, 3, 2, 0, 0, 1, 3, 2, 0, 0),
    "6": (1, 1, 2, 0, 2, 0, 0, 0, 0, 0), "-6": (1, 0, 2, 0, 0, 0, 1, 0, 0, 2),
    "6/m": (1, 1, 2, 0, 2, 1, 1, 2, 0, 2), "622": (1, 7, 2, 0, 2, 0, 0, 0, 0, 0),
    "6mm": (1, 1, 2, 0, 2, 0, 6, 0, 0, 0), "-6m2": (1, 3, 2, 0, 0, 0, 4, 0, 0, 2),
    "6/mmm": (1, 7, 2, 0, 2, 1, 7, 2, 0, 2),
    "23": (1, 3, 8, 0, 0, 0, 0, 0, 0, 0), "m-3": (1, 3, 8, 0, 0, 1, 3, 8, 0, 0),
    "432": (1, 9, 8, 6, 0, 0, 0, 0, 0, 0), "-43m": (1, 3, 8, 0, 0, 0, 6, 0, 6, 0),
    "m-3m": (1, 9, 8, 6, 0, 1, 9, 8, 6, 0),
}
CRYSTAL_SYSTEMS = {
    "triclinic": ("1", "-1"), "monoclinic": ("2", "m", "2/m"), "orthorhombic": ("222", "mm2", "mmm"),
    "tetragonal": ("4", "-4", "4/m", "422", "4mm", "-42m", "4/mmm"),
    "trigonal": ("3", "-3", "32", "3m", "-3m"), "hexagonal": ("6", "-6", "6/m", "622", "6mm", "-6m2", "6/mmm"),
    "cubic": ("23", "m-3", "432", "-43m", "m-3m"),
}


def point_group(rotations):
    """Hermann-Mauguin symbol of the point group of a set of rotations ('' if not recognized)."""
    unique = {r.tobytes(): r for r in np.asarray(rotations, int)}.values()
    counts = dict.fromkeys(_ORDER, 0)
    for r in unique:
        key = (int(round(np.linalg.det(r))), int(np.trace(r)))
        if key in _ROT_TYPE:
            counts[_ROT_TYPE[key]] += 1
    signature = tuple(counts[k] for k in _ORDER)
    return next((name for name, sig in POINT_GROUPS.items() if sig == signature), "")


def crystal_system(pg):
    return next((name for name, groups in CRYSTAL_SYSTEMS.items() if pg in groups), "")


_SG_SYSTEM = ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"), (167, "trigonal"),
              (194, "hexagonal"), (230, "cubic"))


def _system_of_number(n):
    return next(name for top, name in _SG_SYSTEM if n <= top)


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------

@dataclass
class SymmetryInfo:
    n_ops: int = 1
    rotations: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=int)[None])
    translations: np.ndarray = field(default_factory=lambda: np.zeros((1, 3)))
    point_group: str = "1"
    crystal_system: str = "triclinic"
    spacegroup: str = ""            # e.g. 'Fd-3m (227)' (spglib only)
    number: Optional[int] = None
    bravais: str = ""               # e.g. 'FCC (face-centred cubic)'
    n_atoms: int = 0
    n_primitive: int = 0            # atoms in the primitive cell
    has_inversion: bool = False
    n_fractional: int = 0           # operations with a fractional translation
    fft_fact: tuple = (1, 1, 1)     # pw.x FFT dimensions must be multiples of these (fractional translations)
    tolerance: float = 1e-3
    backend: str = "numpy"

    def summary(self):
        name = self.spacegroup or (f"point group {self.point_group}" if self.point_group else "")
        text = f"{self.n_ops} symmetry operations"
        if name:
            text += f", {name}"
        if self.crystal_system:
            text += f", {self.crystal_system}"
        if self.bravais:
            text += f"; lattice {self.bravais}"
        if self.n_primitive and self.n_primitive < self.n_atoms:
            text += f"; primitive cell: {self.n_primitive} of {self.n_atoms} atoms"
        return text


def _denominator(x, limit=12, tol=1e-4):
    x = abs(x - round(x))
    if x < tol:
        return 1
    for n in range(2, limit + 1):
        if abs(x * n - round(x * n)) < tol * n:
            return n
    return 0


def _fft_fact(translations):
    fact = [1, 1, 1]
    for t in translations:
        for i in range(3):
            n = _denominator(t[i])
            if n in (2, 3, 4, 6):          # pw.x accepts these fractional translations only
                fact[i] = fact[i] * n // gcd(fact[i], n)
    return tuple(fact)


def _identify(cell, tol):
    """(ASE BravaisLattice, operation) of a cell."""
    from ase.cell import Cell
    from ase.lattice import identify_lattice
    return identify_lattice(Cell(np.asarray(cell, float)), eps=max(2e-4, tol / 5))


def _bravais_name(cell, tol):
    try:
        lat, _op = _identify(cell, tol)
        return f"{lat.name} ({lat.longname})", lat
    except Exception:
        return "", None


def analyze(cell, positions, numbers, tol=1e-3, backend=None):
    """SymmetryInfo of a periodic structure (Cartesian positions, Å)."""
    cell = np.asarray(cell, float)
    positions = np.asarray(positions, float)
    numbers = _as_numbers(numbers)
    use_spglib = have_spglib() if backend is None else backend == "spglib" and have_spglib()
    info = SymmetryInfo(n_atoms=len(positions), tolerance=tol)
    if use_spglib:
        frac = positions @ np.linalg.inv(cell)
        try:
            data = _spglib.get_symmetry_dataset((cell, frac, numbers), symprec=tol)
        except Exception:
            data = None
        if data is not None:
            get = (lambda k: getattr(data, k)) if not isinstance(data, dict) else (lambda k: data[k])
            info.rotations = np.asarray(get("rotations"), int)
            info.translations = _wrap(np.asarray(get("translations"), float))
            info.number = int(get("number"))
            info.spacegroup = f"{get('international')} ({info.number})"
            info.point_group = str(get("pointgroup")).strip()
            info.crystal_system = _system_of_number(info.number)
            info.backend = "spglib"
            prim = _spglib.find_primitive((cell, frac, numbers), symprec=tol)
            info.n_primitive = len(prim[2]) if prim is not None else len(positions)
    if info.backend != "spglib":
        rots, trans, _perms = find_group(cell, positions, numbers, tol)
        if len(rots):
            info.rotations, info.translations = rots, trans
        info.point_group = point_group(info.rotations)
        info.crystal_system = crystal_system(info.point_group)
        n_pure = sum(1 for r, t in zip(info.rotations, info.translations)
                     if np.array_equal(r, np.eye(3, dtype=int)))
        info.n_primitive = len(positions) // max(n_pure, 1)
    info.n_ops = len(info.rotations)
    info.has_inversion = any(np.array_equal(r, -np.eye(3, dtype=int)) for r in info.rotations)
    info.n_fractional = int(sum(np.any(np.abs(_wrap(t)) > 1e-5) for t in info.translations))
    info.fft_fact = _fft_fact(info.translations)
    try:
        prim_cell = primitive(cell, positions, numbers, tol)[0]
    except Exception:
        prim_cell = cell
    info.bravais, _ = _bravais_name(prim_cell, tol)
    return info


def _as_numbers(numbers):
    """Integer types from element symbols or labels."""
    numbers = np.asarray(numbers)
    if numbers.dtype.kind in "iu":
        return numbers.astype(int)
    _, inverse = np.unique(numbers.astype(str), return_inverse=True)
    return inverse.astype(int) + 1


def pw_operations(cell, positions, numbers, accuracy=1e-5):
    """Operations pw.x finds: fractional accuracy 1e-5 (accep), fractional translations 1/2, 1/3, 1/4, 1/6 only, and
    none at all in supercells (pw.x disables them when a pure translation exists)."""
    cell = np.asarray(cell, float)
    numbers = _as_numbers(numbers)
    frac = np.asarray(positions, float) @ np.linalg.inv(cell)
    frac -= np.floor(frac)
    tol = accuracy * float(np.min(np.linalg.norm(cell, axis=1)))
    rots, trans, _ = find_operations(cell, frac, numbers, tol, frac_input=True)
    if len(_pure_translations(frac, numbers, cell, tol)) > 1:
        keep = [k for k, t in enumerate(trans) if np.all(np.abs(_wrap(t)) < 1e-5)]
    else:
        keep = [k for k, t in enumerate(trans) if all(_denominator(x) in (1, 2, 3, 4, 6) for x in t)]
    return rots[keep], trans[keep]


# --------------------------------------------------------------------------------------------
# Primitive cell, standardization, symmetrization
# --------------------------------------------------------------------------------------------

def primitive(cell, positions, numbers, tol=1e-3):
    """(cell, positions, numbers) of the primitive cell (LLL-reduced), from the pure translations."""
    cell = np.asarray(cell, float)
    numbers = np.asarray(numbers)
    ints = _as_numbers(numbers)
    frac = np.asarray(positions, float) @ np.linalg.inv(cell)
    frac -= np.floor(frac)
    pure = _pure_translations(frac, ints, cell, tol)
    if len(pure) <= 1:
        red, M = lll_reduce(cell)
        return _recell(cell, frac, numbers, red, tol)
    # shortest lattice vectors generated by the translations and the cell vectors
    vecs = []
    for t in pure:
        for n in itertools.product((-1, 0, 1), repeat=3):
            v = (np.asarray(t) + np.array(n)) @ cell
            if np.linalg.norm(v) > 1e-6:
                vecs.append(v)
    vecs = np.array(sorted(vecs, key=np.linalg.norm))
    target = abs(np.linalg.det(cell)) / len(pure)
    best = None
    short = vecs[:min(len(vecs), 40)]
    for i, j, k in itertools.combinations(range(len(short)), 3):
        vol = abs(np.linalg.det(short[[i, j, k]]))
        if abs(vol - target) < 1e-3 * target:
            best = short[[i, j, k]]
            break
    if best is None:
        return cell, np.asarray(positions, float), numbers
    if np.linalg.det(best) < 0:
        best = best[[1, 0, 2]]
    red, _ = lll_reduce(best)
    return _recell(cell, frac, numbers, red, tol)


def _recell(cell, frac, numbers, new_cell, tol):
    cart = frac @ cell
    nf = cart @ np.linalg.inv(new_cell)
    nf -= np.floor(nf)
    nf[np.abs(nf - 1) < 1e-10] = 0.0
    keep = []
    for i, x in enumerate(nf):
        if any(numbers[i] == numbers[j] and np.linalg.norm(_wrap(x - nf[j]) @ new_cell) < tol for j in keep):
            continue
        keep.append(i)
    keep = np.array(keep, int)
    return new_cell, nf[keep] @ new_cell, np.asarray(numbers)[keep]


def _rotation_between(a, b):
    """Orthogonal matrix Q with a @ Q ≈ b (Kabsch, rows are vectors)."""
    u, _s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt


def standardize(cell, positions, numbers, tol=1e-3, to_primitive=False):
    """(cell, positions, numbers) of the standardized cell: spglib's conventional (or primitive) standard cell, or
    with numpy + ASE the standard primitive cell of the Bravais lattice (Setyawan-Curtarolo, as ASE)."""
    cell = np.asarray(cell, float)
    numbers = np.asarray(numbers)
    if have_spglib():
        ints = _as_numbers(numbers)
        lookup = {int(i): n for i, n in zip(ints, numbers)}
        frac = np.asarray(positions, float) @ np.linalg.inv(cell)
        out = _spglib.standardize_cell((cell, frac, ints), to_primitive=to_primitive, no_idealize=False,
                                       symprec=tol)
        if out is not None:
            c, f, n = out
            return np.asarray(c), np.asarray(f) @ np.asarray(c), np.array([lookup[int(i)] for i in n])
    pcell, ppos, pnum = primitive(cell, positions, numbers, tol)
    try:
        lat, _op = _identify(pcell, tol)
        target = np.asarray(lat.tocell(), float)
    except Exception:
        return pcell, ppos, pnum
    # integer change of basis with the metric of the standard cell
    R = _candidate_rotations()
    G, Gt = pcell @ pcell.T, target @ target.T
    err = np.abs(np.einsum("nij,jk,nlk->nil", R, G, R) - Gt).max(axis=(1, 2))
    best = int(np.argmin(err))
    if err[best] > 0.05 * np.abs(Gt).max():
        return pcell, ppos, pnum
    new = R[best] @ pcell
    if np.linalg.det(new) < 0:
        new = -new
    frac = ppos @ np.linalg.inv(new)
    frac -= np.floor(frac)
    q = _rotation_between(new, target)
    new = new @ q
    return new, frac @ new, pnum


def best_origin(cell, positions, numbers, tol=1e-3):
    """(shift, n) of the origin (Cartesian shift added to the positions) giving the most operations without a
    fractional translation (what pw.x keeps in supercells): atoms, midpoints of bonds or the cell centre."""
    cell = np.asarray(cell, float)
    ints = _as_numbers(numbers)
    frac = np.asarray(positions, float) @ np.linalg.inv(cell)
    rots, trans, _ = find_group(cell, frac, ints, tol, frac_input=True)
    pure = _pure_translations(frac - np.floor(frac), ints, cell, tol)

    def count(s):
        n = 0
        for r, t in zip(rots, trans):
            t2 = _wrap(t + (np.eye(3) - r) @ s)       # translation after moving the origin to -s
            if any(np.all(np.abs(_wrap(t2 - p)) < 1e-4) for p in pure):
                n += 1
        return n // max(len(pure), 1)
    candidates = [np.zeros(3)]
    for i in range(min(len(frac), 24)):
        candidates.append(-frac[i])
        d = _wrap(frac - frac[i])
        near = np.argsort(np.linalg.norm(d @ cell, axis=1))[1:4]
        candidates += [-(frac[i] + d[j] / 2) for j in near]
    scores = [count(c) for c in candidates]
    k = int(np.argmax(scores))
    return candidates[k] @ cell, scores[k]


def symmetrize(cell, positions, numbers, tol=1e-3, iterations=3):
    """(cell, positions) with the symmetry found within `tol` made exact: the metric is averaged over the
    rotations (orientation kept) and every atom over the images of its equivalent atoms. Atom order kept."""
    cell = np.asarray(cell, float)
    ints = _as_numbers(numbers)
    pos = np.asarray(positions, float)
    for _ in range(iterations):
        frac = pos @ np.linalg.inv(cell)
        rots, trans, perms = find_group(cell, frac, ints, tol, frac_input=True)
        if len(rots) <= 1:
            return cell, pos
        G = cell @ cell.T
        Gs = np.mean([r.T @ G @ r for r in rots], axis=0)
        # same orientation: cell = S Q (polar), new cell = Gs^(1/2) Q
        w, v = np.linalg.eigh(G)
        S = v @ np.diag(np.sqrt(w)) @ v.T
        Q = np.linalg.solve(S, cell)
        ws, vs = np.linalg.eigh(Gs)
        new_cell = vs @ np.diag(np.sqrt(np.maximum(ws, 0))) @ vs.T @ Q
        f = frac - np.floor(frac)
        acc = np.zeros_like(f)
        for r, t, perm in zip(rots, trans, perms):
            image = f @ r.T + t                         # image of atom i lands on atom perm[i]
            target = f[perm]
            acc[perm] += target + _wrap(image - target)
        f_new = acc / len(rots) + np.floor(frac)        # keep the periodic image of every atom
        cell, pos = new_cell, f_new @ new_cell
    return cell, pos


# --------------------------------------------------------------------------------------------
# k-points
# --------------------------------------------------------------------------------------------

def irreducible_kpoints(grid, shift=(0, 0, 0), rotations=None, time_reversal=True):
    """Number of irreducible points of a Monkhorst-Pack grid (as pw.x's kpoint_grid) and their weights."""
    n = np.asarray(grid, int)
    s = np.asarray(shift, float) / 2
    idx = np.array(list(itertools.product(*(range(k) for k in n))), float)
    k = (idx + s) / n
    rots = [np.eye(3, dtype=int)] if rotations is None or not len(rotations) else list(rotations)
    # fractional reciprocal coordinates transform with the transposed rotations
    ops = [np.asarray(r).T for r in rots]
    if time_reversal:
        ops += [-o for o in ops]
    index = {tuple(i.astype(int)): m for m, i in enumerate(idx)}
    seen = np.full(len(k), -1)
    weights = []
    for m in range(len(k)):
        if seen[m] >= 0:
            continue
        seen[m] = len(weights)
        w = 1
        for o in ops:
            q = o @ k[m]
            g = q * n - s
            if np.all(np.abs(g - np.rint(g)) < 1e-5):
                j = index.get(tuple(np.rint(g).astype(int) % n))
                if j is not None and seen[j] < 0:
                    seen[j] = seen[m]
                    w += 1
        weights.append(w)
    return len(weights), np.array(weights, float) / len(k)


# --------------------------------------------------------------------------------------------
# Quantum ESPRESSO ibrav
# --------------------------------------------------------------------------------------------

_IBRAV = {"CUB": 1, "FCC": 2, "BCC": 3, "HEX": 4, "RHL": 5, "TET": 6, "BCT": 7, "ORC": 8, "ORCC": 9, "ORCF": 10,
          "ORCI": 11, "MCL": -12, "MCLC": 13, "TRI": 14}


def qe_ibrav(cell, tol=1e-3):
    """Suggested ibrav and celldm for a cell (from its Bravais lattice, via ASE): (ibrav, {i: celldm(i)}, text) or
    (0, {}, reason)."""
    try:
        lat, _op = _identify(cell, tol)
    except Exception as err:
        return 0, {}, f"lattice not identified ({type(err).__name__})"
    v = lat.vars()
    a = v.get("a")
    ibrav = _IBRAV.get(lat.name, 0)
    celldm = {}
    if a:
        celldm[1] = a / BOHR
    b, c = v.get("b"), v.get("c")
    if lat.name in ("HEX", "TET", "BCT"):
        celldm[3] = c / a
    elif lat.name in ("ORC", "ORCC", "ORCF", "ORCI"):
        celldm[2], celldm[3] = b / a, c / a
    elif lat.name == "RHL":
        celldm[4] = np.cos(np.radians(v["alpha"]))
    elif lat.name in ("MCL", "MCLC"):
        celldm[2], celldm[3] = b / a, c / a
        celldm[5 if ibrav == -12 else 4] = np.cos(np.radians(v["alpha"]))
    elif lat.name == "TRI":
        p = np.asarray(lat.tocell().cellpar())
        celldm = {1: p[0] / BOHR, 2: p[1] / p[0], 3: p[2] / p[0], 4: np.cos(np.radians(p[3])),
                  5: np.cos(np.radians(p[4])), 6: np.cos(np.radians(p[5]))}
    text = f"ibrav = {ibrav}, " + ", ".join(f"celldm({i}) = {x:.6f}" for i, x in sorted(celldm.items()))
    return ibrav, celldm, f"{lat.longname}: {text}"
