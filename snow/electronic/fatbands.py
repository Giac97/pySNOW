"""Orbital-projected ("fat") band structures and band unfolding.

* projections   weights of the atomic orbitals (atom, l) in every Kohn-Sham state along the band path: QE projwfc.x
                run on a 'bands' calculation (its k-resolved `filproj` file, |<φ_atomic|ψ_nk>|², Löwdin), or GPAW
                (|<p̃_i|ψ̃_nk>|² of the bound PAW projectors, the weights of GPAW's projected DOS)
* unfolding     the bands of a supercell seen in the Brillouin zone of the primitive cell: spectral weights
                P_Km(k) = Σ_g |C_Km(g + k − K)|² (Popescu & Zunger, PRB 85, 085201 (2012); gpaw.unfold), broadened
                into the spectral function A(k, E)

Both are stored in a fatbands.npz file next to the results JSON (written by the GPAW script or the QE task):
x (n_k) path distances, kpoints (n_k, 3), energies (n_k, n_b, n_spin) eV, weights (n_k, n_b, n_spin, n_proj),
proj_atom, proj_element, proj_l (n_proj), and for unfolding unfold_x, unfold_energies (n_k, n_b) eV,
unfold_weights (n_k, n_b).
"""

import os
import re
from dataclasses import dataclass, field

import numpy as np

L_NAMES = "spdfg"


@dataclass
class FatBands:
    x: np.ndarray                   # (n_k,) path distance
    energies: np.ndarray            # (n_k, n_b, n_spin) eV
    weights: np.ndarray             # (n_k, n_b, n_spin, n_proj)
    proj_atom: np.ndarray           # (n_proj,) atom index (0-based)
    proj_element: np.ndarray        # (n_proj,) element
    proj_l: np.ndarray              # (n_proj,) angular momentum
    fermi: float = None
    ticks: list = field(default_factory=list)       # [(x, label)] of the special points
    kpoints: np.ndarray = None

    def grouped(self, by="element+l", atoms=None):
        """{label: (n_k, n_b, n_spin) weights} summed over the projections of each group: 'element', 'element+l',
        'l', 'atom' or 'atom+l'; atoms: only these atoms (0-based indices) if given."""
        groups = {}
        for p in range(len(self.proj_atom)):
            a, el, lq = int(self.proj_atom[p]), str(self.proj_element[p]), int(self.proj_l[p])
            if atoms is not None and a not in atoms:
                continue
            ln = L_NAMES[lq] if lq < len(L_NAMES) else str(lq)
            key = {"element": el, "l": ln, "atom": f"{el}{a + 1}", "atom+l": f"{el}{a + 1}-{ln}"}.get(by, f"{el}-{ln}")
            groups.setdefault(key, []).append(p)
        return {k: self.weights[..., idx].sum(axis=-1) for k, idx in groups.items()}


@dataclass
class Unfolded:
    x: np.ndarray                   # (n_k,) path distance in the primitive Brillouin zone
    energies: np.ndarray            # (n_k, n_b) eV
    weights: np.ndarray             # (n_k, n_b) spectral weights 0-1
    fermi: float = None
    ticks: list = field(default_factory=list)


def spectral_function(unfolded: Unfolded, grid, width=0.05, shape="lorentzian"):
    """A(k, E) on an energy grid (n_k, n_E): Σ_m P_m(k) δ(E − ε_m(k)) broadened (width = FWHM, eV)."""
    e = np.asarray(grid, float)[None, None, :]
    eps = np.asarray(unfolded.energies, float)[..., None]
    w = np.asarray(unfolded.weights, float)[..., None]
    if shape == "gaussian":
        sigma = width / 2.3548
        kernel = np.exp(-0.5 * ((e - eps) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    else:
        gamma = width / 2
        kernel = gamma / np.pi / ((e - eps) ** 2 + gamma ** 2)
    return (w * kernel).sum(axis=1)


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------

def save_npz(path, fat: FatBands = None, unfolded: Unfolded = None):
    data = {}
    if fat is not None:
        data.update(x=fat.x, energies=fat.energies, weights=fat.weights, proj_atom=fat.proj_atom,
                    proj_element=np.asarray(fat.proj_element, str), proj_l=fat.proj_l,
                    kpoints=fat.kpoints if fat.kpoints is not None else np.zeros((len(fat.x), 3)))
    if unfolded is not None:
        data.update(unfold_x=unfolded.x, unfold_energies=unfolded.energies, unfold_weights=unfolded.weights)
    np.savez_compressed(path, **data)


def load(results, directory):
    """(FatBands or None, Unfolded or None) of a 'fatbands' results dictionary (its npz file in `directory`)."""
    path = results.get("data", "fatbands.npz")
    path = path if os.path.isabs(path) else os.path.join(directory, path)
    d = np.load(path, allow_pickle=False)
    fermi = results.get("fermi")
    fat = unf = None
    if "weights" in d:
        fat = FatBands(d["x"], d["energies"], d["weights"], d["proj_atom"], d["proj_element"], d["proj_l"], fermi,
                       [(float(x), str(t)) for x, t in results.get("ticks", [])], d["kpoints"])
    if "unfold_weights" in d:
        unf = Unfolded(d["unfold_x"], d["unfold_energies"], d["unfold_weights"], fermi,
                       [(float(x), str(t)) for x, t in results.get("unfold_ticks", [])])
    return fat, unf


_STATE = re.compile(r"^\s*(\d+)\s+(\d+)\s+([A-Za-z]+\w*)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
_STATE_SO = re.compile(r"^\s*(\d+)\s+(\d+)\s+([A-Za-z]+\w*)\s+(\S+)\s+(\d+)\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s*$")


def read_filproj(path):
    """k-resolved projections of projwfc.x (the `filproj`.projwfc_up / _down file): (weights (n_k, n_b, n_states),
    states [{'atom' (0-based), 'species', 'label', 'l', 'm'}])."""
    with open(path) as f:
        lines = f.read().splitlines()
    # 'natomwfc nkstot nbnd' is the line before the 'noncolin lspinorb' flags (T/F T/F)
    start = next(i for i, ln in enumerate(lines) if re.fullmatch(r"\s*[TF]\s+[TF]\s*", ln))
    n_states, n_k, n_b = (int(x) for x in lines[start - 1].split()[:3])
    weights = np.zeros((n_k, n_b, n_states))
    states = []
    i = start + 1
    while i < len(lines) and len(states) < n_states:
        m = _STATE.match(lines[i]) or _STATE_SO.match(lines[i])
        if not m:
            i += 1
            continue
        s = len(states)
        states.append({"atom": int(m.group(2)) - 1, "species": m.group(3), "label": m.group(4),
                       "l": int(m.group(6)), "m": m.group(7)})
        block = np.array([ln.split() for ln in lines[i + 1:i + 1 + n_k * n_b]], float)
        k = (block[:, 0].astype(int) - 1) % n_k            # LSDA: the down file counts on from n_k + 1
        b = block[:, 1].astype(int) - 1
        weights[k, b, s] = block[:, 2]
        i += 1 + n_k * n_b
    return weights, states


def qe_fatbands(bands_output, filproj, elements, fermi=None, ticks=None):
    """FatBands of a pw.x 'bands' output and the projwfc.x filproj files (prefix of .projwfc_up/_down)."""
    from snow.electronic.bands import read_pw_bands
    bs = read_pw_bands(bands_output)
    spins = [s for s in ("up", "down") if os.path.isfile(f"{filproj}.projwfc_{s}")]
    if not spins:
        raise FileNotFoundError(f"No {filproj}.projwfc_up file")
    per_spin, states = [], None
    for s in spins:
        w, states = read_filproj(f"{filproj}.projwfc_{s}")
        per_spin.append(w)
    n_k, n_b = bs.energies.shape[:2]
    if any(w.shape[0] != n_k for w in per_spin):
        raise ValueError(f"{filproj}: {per_spin[0].shape[0]} k-points, {n_k} in {bands_output}")
    nb = min(n_b, min(w.shape[1] for w in per_spin))
    weights = np.stack([w[:n_k, :nb] for w in per_spin], axis=2)     # (n_k, n_b, n_spin, n_states)
    energies = bs.energies[:, :nb, :weights.shape[2]]
    atoms = np.array([st["atom"] for st in states])
    els = np.array([elements[a] if a < len(elements) else st["species"] for a, st in zip(atoms, states)])
    # sum over m (and over the radial functions of the same l: 3S + 0S ...): one projection per (atom, l)
    keys = sorted({(int(a), int(st["l"])) for a, st in zip(atoms, states)})
    merged = np.zeros(weights.shape[:3] + (len(keys),))
    for j, (a, lq) in enumerate(keys):
        idx = [s for s, st in enumerate(states) if st["atom"] == a and st["l"] == lq]
        merged[..., j] = weights[..., idx].sum(axis=-1)
    proj_atom = np.array([a for a, _ in keys])
    proj_l = np.array([lq for _, lq in keys])
    proj_el = np.array([els[np.flatnonzero(atoms == a)[0]] for a in proj_atom])
    return FatBands(bs.distances, energies, merged, proj_atom, proj_el, proj_l,
                    fermi if fermi is not None else bs.fermi, ticks or [], bs.kpoints)


# --------------------------------------------------------------------------------------------
# Primitive cell of a supercell
# --------------------------------------------------------------------------------------------

def _lattice_basis(rows):
    """Basis (3 × 3, upper triangular) of the integer lattice generated by the integer row vectors."""
    rows = [np.array(r, dtype=np.int64) for r in rows if np.any(r)]
    basis = []
    for col in range(3):
        while True:
            nz = [r for r in rows if r[col] != 0]
            if len(nz) <= 1:
                break
            pivot = min(nz, key=lambda r: abs(r[col]))
            new = [pivot]
            for r in rows:
                if r is pivot:
                    continue
                if r[col] != 0:
                    r = r - (r[col] // pivot[col]) * pivot
                if np.any(r):
                    new.append(r)
            rows = new
        pivot = next((r for r in rows if r[col] != 0), None)
        if pivot is None:
            raise ValueError("The translations do not span three dimensions")
        basis.append(pivot * (1 if pivot[col] > 0 else -1))
        rows = [r for r in rows if r is not pivot]
    return np.array(basis)


def pure_translations(frac, elements, tol=1e-3):
    """Fractional translations (in [0, 1)) mapping the structure onto itself, the zero translation first."""
    frac = np.asarray(frac, float) % 1.0
    elements = np.asarray(elements)
    first = 0
    candidates = (frac[elements == elements[first]] - frac[first]) % 1.0
    found = []
    for t in candidates:
        moved = (frac + t) % 1.0
        ok = True
        for el in np.unique(elements):
            a, b = moved[elements == el], frac[elements == el]
            d = a[:, None, :] - b[None, :, :]
            d -= np.round(d)
            if not np.all(np.min(np.linalg.norm(d, axis=2), axis=1) < tol):
                ok = False
                break
        if ok:
            found.append(t)
    found.sort(key=lambda t: float(np.linalg.norm(t)))
    return np.array(found)


def primitive_cell(cell, positions, elements, tol=1e-3):
    """(primitive cell (3, 3), M (3, 3) integers with supercell = M @ primitive) from the pure translations of
    the structure. M is the identity when the cell is already primitive."""
    cell = np.asarray(cell, float)
    frac = np.asarray(positions, float) @ np.linalg.inv(cell)
    t = pure_translations(frac, elements, tol)
    n = len(t)
    if n <= 1:
        return cell.copy(), np.eye(3, dtype=int)
    gens = [n * row for row in np.eye(3, dtype=np.int64)] + [np.round(n * x).astype(np.int64) for x in t]
    basis = _lattice_basis(gens) / n                         # primitive vectors in fractions of the supercell
    m = np.round(np.linalg.inv(basis)).astype(int)
    pc = basis @ cell
    if abs(round(abs(np.linalg.det(m)))) != n:
        raise ValueError("Inconsistent primitive cell")
    return pc, m


def parse_matrix(text):
    """3 × 3 integer supercell matrix from '2 0 0 0 2 0 0 0 1', '2 2 1' (diagonal) or '2x2x1'."""
    values = [int(round(float(x))) for x in re.split(r"[\s,;x×]+", text.strip()) if x]
    if len(values) == 3:
        return np.diag(values)
    if len(values) == 9:
        return np.array(values).reshape(3, 3)
    raise ValueError(f"Supercell matrix: 3 (diagonal) or 9 integers, got '{text}'")


__all__ = ["FatBands", "Unfolded", "spectral_function", "save_npz", "load", "read_filproj", "qe_fatbands",
           "primitive_cell", "pure_translations", "parse_matrix", "L_NAMES"]
