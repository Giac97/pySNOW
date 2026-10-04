"""Densities of states: projected DOS of Quantum ESPRESSO projwfc.x (prefix.pdos_tot and
prefix.pdos_atm#N(El)_wfc#M(l) files), VASP DOSCAR (total and LORBIT projections), DOS broadened from
eigenvalues; d-band centre and width.

Arrays have the spin channel last: (n_energies, n_spin) with n_spin 1 or 2 (up, down).
"""

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np

ORBITAL_L = {"s": 0, "p": 1, "d": 2, "f": 3}


@dataclass
class Projection:
    atom: int                # 1-based as in the codes
    element: str
    orbital: str             # 's', 'p', 'd', 'f' (or e.g. 'd' for 'wfc#2(d)', '4d' in labels)
    dos: np.ndarray          # (n_e, n_spin)
    label: str = ""


@dataclass
class DOS:
    energy: np.ndarray                       # eV
    total: np.ndarray                        # (n_e, n_spin)
    projections: list = field(default_factory=list)
    fermi: float = None                      # eV
    source: str = ""

    @property
    def spin(self):
        return self.total.shape[1] == 2

    def elements(self):
        return sorted({p.element for p in self.projections})

    def grouped(self, by="element", atoms=None):
        """Sum of the projections grouped 'element', 'element+orbital', 'orbital' or 'atom'; atoms: only these
        (1-based) atoms. Returns {label: (n_e, n_spin)}."""
        out = {}
        for p in self.projections:
            if atoms is not None and p.atom not in atoms:
                continue
            key = {"element": p.element, "element+orbital": f"{p.element} {p.orbital}", "orbital": p.orbital,
                   "atom": f"{p.element}{p.atom}"}.get(by, p.element)
            out[key] = out.get(key, 0) + p.dos
        return out


# --------------------------------------------------------------------------------------------
# Quantum ESPRESSO projwfc.x
# --------------------------------------------------------------------------------------------

_ATM = re.compile(r"\.pdos_atm#(\d+)\(([^)]+)\)_wfc#(\d+)\(([^)]+)\)$")


def _qe_columns(path):
    with open(path) as f:
        header = f.readline()
    data = np.loadtxt(path, comments="#")
    return header, np.atleast_2d(data)


def find_pdos_files(path):
    """(pdos_tot, [atom files]) next to `path` (any file of the set, or the directory)."""
    directory = path if os.path.isdir(path) else os.path.dirname(path)
    if os.path.isdir(path):
        tots = sorted(glob.glob(os.path.join(directory, "*.pdos_tot")))
        if not tots:
            raise FileNotFoundError(f"No *.pdos_tot file in {directory}")
        tot = tots[0]
    else:
        base = os.path.basename(path)
        prefix = base.split(".pdos_")[0] if ".pdos_" in base else os.path.splitext(base)[0]
        tot = os.path.join(directory, prefix + ".pdos_tot")
    prefix = os.path.basename(tot)[: -len(".pdos_tot")]
    atoms = sorted(glob.glob(os.path.join(glob.escape(directory), glob.escape(prefix) + ".pdos_atm#*")))
    return tot, atoms


def qe_fermi(directory, prefix=None):
    """Fermi energy (or highest occupied level) from the pw.x outputs of a directory (only the files starting with
    `prefix` if given; scf runs preferred), or None."""
    best = None
    pattern = (glob.escape(prefix) + "*") if prefix else "*"
    for path in sorted(glob.glob(os.path.join(glob.escape(directory), pattern))):
        if not os.path.isfile(path) or os.path.getsize(path) > 200e6:
            continue
        try:
            with open(path, errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        if "Program PWSCF" not in text:
            continue
        m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", text) or \
            re.findall(r"the spin up/dw Fermi energies are\s+([-\d.]+)", text) or \
            re.findall(r"highest occupied, lowest unoccupied level \(ev\):\s+([-\d.]+)", text) or \
            re.findall(r"highest occupied level \(ev\):\s+([-\d.]+)", text)
        if m:
            best = float(m[-1])
            if "scf" in os.path.basename(path).lower():
                return best
    return best


def read_projwfc(path, fermi=None):
    tot_path, atom_paths = find_pdos_files(path)
    header, data = _qe_columns(tot_path)
    energy = data[:, 0]
    spin = "dosup" in header
    total = data[:, 1:3] if spin else data[:, 1:2]
    projections = []
    for p in atom_paths:
        m = _ATM.search(os.path.basename(p))
        if not m:
            continue
        atom, element, orbital = int(m.group(1)), m.group(2), m.group(4)
        h, d = _qe_columns(p)
        if "ldosup" in h:
            dos = d[:, 1:3]
        else:
            dos = d[:, 1:2]
        orb = re.sub(r"[^spdf]", "", orbital)[:1] or orbital
        projections.append(Projection(atom, re.sub(r"\d", "", element), orb, dos, f"{element}{atom} {orbital}"))
    if fermi is None:
        fermi = qe_fermi(os.path.dirname(tot_path))
    return DOS(energy, total, projections, fermi, tot_path)


# --------------------------------------------------------------------------------------------
# VASP DOSCAR
# --------------------------------------------------------------------------------------------

_LM_11 = ["s", "p", "p", "p", "d", "d", "d", "d", "d", "f", "f", "f", "f", "f", "f", "f"]


def _poscar_elements(directory):
    for name in ("CONTCAR", "POSCAR"):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            with open(path) as f:
                lines = f.read().split("\n")
            tokens = lines[5].split()
            if tokens and not tokens[0].isdigit():
                counts = [int(x) for x in lines[6].split()]
                return [t.split("/")[0].split("_")[0] for t, c in zip(tokens, counts) for _ in range(c)]
    return None


def read_doscar(path, fermi=None):
    with open(path) as f:
        lines = f.read().split("\n")
    natoms = int(lines[0].split()[0])
    head = lines[5].split()
    nedos, efermi = int(head[2]), float(head[3])
    block = np.array([[float(x) for x in lines[6 + k].split()] for k in range(nedos)])
    energy = block[:, 0]
    spin = block.shape[1] == 5          # E up down int_up int_down
    total = block[:, 1:3] if spin else block[:, 1:2]
    elements = _poscar_elements(os.path.dirname(path)) or [f"X{k + 1}" for k in range(natoms)]
    projections = []
    k = 6 + nedos
    for atom in range(natoms):
        if k >= len(lines) or not lines[k].strip():
            break
        k += 1                           # header line of the atom block
        rows = np.array([[float(x) for x in lines[k + j].split()] for j in range(nedos)])
        k += nedos
        cols = rows.shape[1] - 1
        if spin:
            names = ["s", "p", "d", "f"][: cols // 2] if cols in (6, 8) else _LM_11[: cols // 2]
        else:
            names = ["s", "p", "d", "f"][:cols] if cols in (3, 4) else _LM_11[:cols]
        el = elements[atom] if atom < len(elements) else f"X{atom + 1}"
        for orb in dict.fromkeys(names):
            idx = [j for j, n in enumerate(names) if n == orb]
            if spin:
                up = rows[:, [1 + 2 * j for j in idx]].sum(1)
                dn = rows[:, [2 + 2 * j for j in idx]].sum(1)
                dos = np.stack([up, -dn if np.all(dn <= 0) else dn], 1)
            else:
                dos = rows[:, [1 + j for j in idx]].sum(1)[:, None]
            projections.append(Projection(atom + 1, el, orb, dos, f"{el}{atom + 1} {orb}"))
    return DOS(energy, total, projections, efermi if fermi is None else fermi, path)


def read_dos(path, fermi=None):
    name = os.path.basename(path)
    if name.upper().startswith("DOSCAR"):
        return read_doscar(path, fermi)
    if ".pdos_" in name or os.path.isdir(path):
        return read_projwfc(path, fermi)
    raise ValueError(f"Unknown DOS format: {path}")


def is_dos_file(path):
    name = os.path.basename(path)
    return ".pdos_tot" in name or bool(_ATM.search(name)) or name.upper().startswith("DOSCAR")


# --------------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------------

def broaden(energies, values, grid, sigma=0.1, weights=None):
    """Gaussian broadening of levels `values` (any shape, flattened) with optional weights."""
    v = np.asarray(values, float).ravel()
    if weights is None:
        w = np.ones_like(v)
    else:
        w = np.asarray(weights, float)
        w = w.ravel() if w.size == v.size else np.broadcast_to(w, np.shape(values)).ravel()
    out = np.zeros(len(grid))
    norm = 1.0 / (sigma * np.sqrt(2 * np.pi))
    for start in range(0, len(v), 2000):
        d = (grid[:, None] - v[None, start:start + 2000]) / sigma
        out += (np.exp(-0.5 * d * d) * w[start:start + 2000]).sum(1) * norm
    del energies
    return out


def dos_from_bands(bands, sigma=0.1, step=0.01, weights=None):
    """Total DOS from a BandStructure (k-weights uniform unless given)."""
    e = bands.energies                          # (n_k, n_b, n_spin)
    grid = np.arange(e.min() - 5 * sigma, e.max() + 5 * sigma, step)
    nk = e.shape[0]
    wk = np.full(nk, 1.0 / nk) if weights is None else np.asarray(weights) / np.sum(weights)
    total = np.stack([broaden(None, e[:, :, s], grid, sigma, np.repeat(wk[:, None], e.shape[1], 1)) for s in
                      range(e.shape[2])], 1)
    return DOS(grid, total, [], bands.fermi, bands.source)


def band_moments(energy, pdos, emin=None, emax=None):
    """Centre (first moment) and width (sqrt of the second central moment) of a projected DOS between emin and
    emax (eV): the d-band centre model of Hammer and Nørskov uses the d projection of surface atoms."""
    e = np.asarray(energy, float)
    rho = np.asarray(pdos, float)
    if rho.ndim == 2:
        rho = np.abs(rho).sum(1)
    mask = np.ones_like(e, bool)
    if emin is not None:
        mask &= e >= emin
    if emax is not None:
        mask &= e <= emax
    weight = np.trapezoid(rho[mask], e[mask]) if hasattr(np, "trapezoid") else np.trapz(rho[mask], e[mask])
    if weight <= 0:
        return float("nan"), float("nan"), 0.0
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    centre = trap(rho[mask] * e[mask], e[mask]) / weight
    width = np.sqrt(trap(rho[mask] * (e[mask] - centre) ** 2, e[mask]) / weight)
    return float(centre), float(width), float(weight)


def integrated(energy, dos, upto):
    """Number of states up to an energy (e.g. electrons below the Fermi level)."""
    e = np.asarray(energy)
    rho = np.asarray(dos, float)
    if rho.ndim == 2:
        rho = np.abs(rho).sum(1)
    m = e <= upto
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trap(rho[m], e[m]))
