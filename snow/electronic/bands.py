"""Band structures: eigenvalues along a k-path from Quantum ESPRESSO pw.x outputs (bands, nscf or scf), bands.x
files (filband.gnu), VASP EIGENVAL; path distances, high-symmetry points (kinks of the path), band gap."""

import os
import re
from dataclasses import dataclass, field

import numpy as np

BOHR = 0.529177210903
_FLOAT = re.compile(r"-?\d+\.\d+(?:[eE][-+]?\d+)?")


@dataclass
class BandStructure:
    kpoints: np.ndarray            # (n_k, 3), Cartesian 1/Å (or fractional if the cell is unknown)
    energies: np.ndarray           # (n_k, n_b, n_spin) eV
    fermi: float = None
    labels: dict = field(default_factory=dict)      # {k index: label}
    source: str = ""
    n_electrons: float = None      # to find the valence band maximum of insulators without a Fermi level
    distances: np.ndarray = None   # cumulative path length; jumps between disconnected segments have length 0
    breaks: list = field(default_factory=list)       # k indices where a new segment starts

    def __post_init__(self):
        if self.distances is None:
            self.distances, self.breaks = path_distances(self.kpoints)

    def special_points(self, angle=5.0):
        """Indices of the ends of the path, its kinks (direction change > angle degrees) and segment breaks."""
        k = self.kpoints
        idx = {0, len(k) - 1}
        for b in self.breaks:
            idx |= {b - 1, b}
        for i in range(1, len(k) - 1):
            if i in self.breaks or i + 1 in self.breaks:
                continue
            a, b = k[i] - k[i - 1], k[i + 1] - k[i]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na < 1e-9 or nb < 1e-9:
                idx.add(i)
                continue
            if np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))) > angle:
                idx.add(i)
        return sorted(idx)

    def gap(self, fermi=None):
        """Band gap: {'gap', 'direct', 'vbm', 'cbm', 'k_vbm', 'k_cbm', 'metal'}.

        With the number of electrons, the occupied bands are counted (robust for insulators, whose Fermi level from
        an scf k-grid may miss the valence band maximum); otherwise the Fermi level separates the states. A band
        crossing the Fermi level means a metal (gap 0)."""
        e = self.energies
        if self.n_electrons and fermi is None:
            per_band = 1 if e.shape[2] == 2 else 2
            n_occ = self.n_electrons / per_band
            if abs(n_occ - round(n_occ)) < 1e-6 and 0 < round(n_occ) < e.shape[1]:
                n_occ = int(round(n_occ))
                vb, cb = e[:, :n_occ], e[:, n_occ:]
                vbm, cbm = vb.max(), cb.min()
                if cbm > vbm:
                    kv = int(np.argwhere(vb == vbm)[0][0])
                    kc = int(np.argwhere(cb == cbm)[0][0])
                    return {"gap": float(cbm - vbm), "direct": kv == kc, "vbm": float(vbm), "cbm": float(cbm),
                            "k_vbm": kv, "k_cbm": kc, "metal": False}
        ef = self.fermi if fermi is None else fermi
        if ef is None:
            return None
        occ, emp = e[e <= ef], e[e > ef]
        if not len(occ) or not len(emp):
            return None
        vbm, cbm = occ.max(), emp.min()
        flat = e.transpose(0, 2, 1).reshape(-1, e.shape[1])
        crossing = bool(np.any((flat.min(0) <= ef) & (flat.max(0) > ef)))
        kv = int(np.argwhere(e == vbm)[0][0])
        kc = int(np.argwhere(e == cbm)[0][0])
        return {"gap": 0.0 if crossing else float(cbm - vbm), "direct": kv == kc and not crossing,
                "vbm": float(vbm), "cbm": float(cbm), "k_vbm": kv, "k_cbm": kc, "metal": crossing}


def path_distances(kpoints, jump_factor=3.0):
    """Cumulative distances along the path; a step much longer than both neighbouring steps is a jump between
    disconnected segments (e.g. X|K): it is a break of length 0."""
    k = np.asarray(kpoints, float)
    if len(k) < 2:
        return np.zeros(len(k)), []
    steps = np.linalg.norm(np.diff(k, axis=0), axis=1)
    breaks = []
    for i, st in enumerate(steps):
        neighbours = [steps[j] for j in (i - 1, i + 1) if 0 <= j < len(steps) and steps[j] > 1e-9]
        if neighbours and st > jump_factor * max(neighbours):
            breaks.append(i + 1)
    steps = steps.copy()
    for b in breaks:
        steps[b - 1] = 0.0
    return np.concatenate([[0.0], np.cumsum(steps)]), breaks


# --------------------------------------------------------------------------------------------
# Quantum ESPRESSO
# --------------------------------------------------------------------------------------------

def read_pw_bands(path):
    """Eigenvalues of the last calculation of a pw.x output (k in 2π/alat converted to 1/Å)."""
    with open(path, errors="replace") as f:
        text = f.read()
    m = re.search(r"lattice parameter \(alat\)\s*=\s*([\d.]+)", text)
    alat = float(m.group(1)) * BOHR if m else 1.0
    starts = [x.end() for x in re.finditer(r"End of (?:band structure|self-consistent) calculation", text)]
    if not starts:
        raise ValueError("No eigenvalues in the pw.x output (missing 'End of ... calculation')")
    body = text[starts[-1]:]
    stop = re.search(r"(the Fermi energ|highest occupied|Writing output|!\s+total energy|convergence has been)",
                     body)
    tail = body[stop.start():] if stop else ""
    block = body[: stop.start()] if stop else body
    spins = re.split(r"-+\s*SPIN DOWN\s*-+", block)
    channels = []
    kpts = None
    for part in spins:
        ks, es = [], []
        for km in re.finditer(r"k =\s*([-\d. ]+?)\s*\(\s*\d+ PWs\)\s+bands \(ev\):\s*\n(.*?)(?=\n\s*k =|\n\s*occupation|\Z)",
                              part, re.S):
            coords = [float(x) for x in _FLOAT.findall(km.group(1).replace("-", " -"))][:3]
            values = [float(x) for x in _FLOAT.findall(km.group(2))]
            ks.append(coords)
            es.append(values)
        if ks:
            nb = min(len(e) for e in es)
            channels.append(np.array([e[:nb] for e in es]))
            kpts = np.array(ks)
    if not channels:
        raise ValueError("No 'k = ... bands (ev)' blocks found")
    nb = min(c.shape[1] for c in channels)
    energies = np.stack([c[:, :nb] for c in channels], axis=2)
    fermi = None
    for pat in (r"the Fermi energy is\s+([-\d.]+)", r"highest occupied, lowest unoccupied level \(ev\):\s+([-\d.]+)",
                r"highest occupied level \(ev\):\s+([-\d.]+)"):
        mm = re.findall(pat, tail) or re.findall(pat, text)
        if mm:
            fermi = float(mm[-1])
            break
    kcart = kpts * (2 * np.pi / alat)
    ne = re.search(r"number of electrons\s*=\s*([\d.]+)", text)
    if fermi is None:                    # a bands/nscf run: the Fermi level of the scf run of the same prefix
        from snow.electronic.dos import qe_fermi
        fermi = qe_fermi(os.path.dirname(path), prefix=os.path.basename(path).split(".")[0])
    return BandStructure(kcart, energies, fermi, {}, path, n_electrons=float(ne.group(1)) if ne else None)


def read_gnu(path, fermi=None):
    """bands.x 'filband.gnu' (or any two-column k, E file with blank lines between bands)."""
    bands, current = [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                if current:
                    bands.append(current)
                    current = []
                continue
            if line.lstrip().startswith("#"):
                continue
            current.append((float(p[0]), float(p[1])))
    if current:
        bands.append(current)
    nk = min(len(b) for b in bands)
    x = np.array([b[0] for b in bands[0][:nk]])
    energies = np.array([[b[k][1] for b in bands] for k in range(nk)])[:, :, None]
    k = np.zeros((nk, 3))
    k[:, 0] = x
    bs = BandStructure(k, energies, fermi, {}, path, distances=x.copy(), breaks=[])
    return bs


# --------------------------------------------------------------------------------------------
# VASP EIGENVAL
# --------------------------------------------------------------------------------------------

def read_eigenval(path, fermi=None):
    with open(path) as f:
        lines = [ln for ln in f.read().split("\n")]
    ispin = int(lines[0].split()[3])
    nelect, nk, nb = (int(x) for x in lines[5].split()[:3])
    k = 7
    kpts, energies = [], []
    for _ in range(nk):
        while not lines[k].strip():
            k += 1
        kpts.append([float(x) for x in lines[k].split()[:3]])
        k += 1
        rows = [lines[k + j].split() for j in range(nb)]
        k += nb
        e = np.array([[float(r[1])] + ([float(r[2])] if ispin == 2 and len(r) >= 5 else []) for r in rows])
        if ispin == 2 and len(rows[0]) >= 5:
            e = np.array([[float(r[1]), float(r[2])] for r in rows])
        energies.append(e)
    kpts = np.array(kpts)
    directory = os.path.dirname(path)
    for name in ("CONTCAR", "POSCAR"):
        p = os.path.join(directory, name)
        if os.path.isfile(p):
            with open(p) as f:
                pl = f.read().split("\n")
            scale = float(pl[1].split()[0])
            cell = np.array([[float(x) for x in pl[j].split()[:3]] for j in (2, 3, 4)]) * abs(scale)
            kpts = kpts @ (2 * np.pi * np.linalg.inv(cell).T)
            break
    if fermi is None:
        doscar = os.path.join(directory, "DOSCAR")
        if os.path.isfile(doscar):
            with open(doscar) as f:
                fermi = float(f.read().split("\n")[5].split()[3])
    return BandStructure(kpts, np.array(energies), fermi, {}, path, n_electrons=float(nelect))


def read_bands(path, fermi=None):
    name = os.path.basename(path)
    if name.upper().startswith("EIGENVAL"):
        return read_eigenval(path, fermi)
    if name.endswith(".gnu"):
        return read_gnu(path, fermi)
    bs = read_pw_bands(path)
    if fermi is not None:
        bs.fermi = fermi
    return bs


def is_bands_file(path):
    name = os.path.basename(path)
    return name.upper().startswith("EIGENVAL") or name.endswith(".gnu")
