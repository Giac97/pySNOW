"""Bonding analysis from Quantum ESPRESSO projections (QE task 'bonding', snow.electronic.qe_analysis_tasks;
results panel results_bonding), charge density differences (task 'density_difference') and LOBSTER inputs/outputs.

* Löwdin charges and spilling parameter of projwfc.x (its standard output)
* bond indices from the projections on the Löwdin-orthogonalized atomic orbitals (atomic_proj.xml):
  P_μν(R) = Σ_nk w_k f_nk c_μ,nk c*_ν,nk e^{−ik·R} (real part) between the orbitals μ of atom A (cell 0) and ν of
  atom B (cell R); Wiberg-Mayer index W_AB = Σ_μν P_μν² (spin-unpolarized runs; the basis is incomplete by the
  spilling parameter, so the values are approximate)
* LOBSTER: lobsterin (COHP, ICOHP of the neighbour pairs) and its ICOHPLIST.lobster output when LOBSTER is run
* Δρ = ρ(AB) − ρ(A) − ρ(B) from three densities on the same FFT grid: cube and planar average / charge
  displacement curve along an axis
"""

import os
import re
import xml.etree.ElementTree as ET

import numpy as np

RY = 13.605693122994
BOHR = 0.529177210903


# --------------------------------------------------------------------------------------------
# projwfc.x output
# --------------------------------------------------------------------------------------------

def read_lowdin(text, n_atoms=None):
    """{'charges' [per atom total Löwdin population], 'shells' [{'s': ..., 'p': ...}], 'spilling'} of a projwfc.x
    output (spin-polarized runs: the total of both spins)."""
    block = text.split("Lowdin Charges:")[-1] if "Lowdin Charges:" in text else ""
    totals, shells = {}, {}
    for m in re.finditer(r"Atom #\s*(\d+):\s*total charge\s*=\s*([-\d.]+),\s*(\w+)\s*=\s*([-\d.]+)", block):
        atom = int(m.group(1)) - 1
        totals[atom] = float(m.group(2))
        shells.setdefault(atom, {})[m.group(3)] = float(m.group(4))
    n = n_atoms or (max(totals) + 1 if totals else 0)
    spill = re.search(r"Spilling Parameter:\s*([-\d.]+)", text)
    return {"populations": [totals.get(k) for k in range(n)], "shells": [shells.get(k, {}) for k in range(n)],
            "spilling": float(spill.group(1)) if spill else None}


def read_states(text):
    """[(atom index (0-based), element, l, m)] of the atomic states listed by projwfc.x."""
    out = []
    for m in re.finditer(r"state #\s*\d+:\s*atom\s+(\d+)\s*\(\s*(\w+)\s*\)\s*,\s*wfc\s+\d+\s*\(l=\s*(\d+)\s*m=\s*(-?\d+)",
                         text):
        out.append((int(m.group(1)) - 1, m.group(2), int(m.group(3)), int(m.group(4))))
    return out


def valence_charges(scf_text):
    """{species label: valence charge} from the pw.x output table of the species."""
    out = {}
    # labels may contain "-" (C-h) as well as digits and "_" (Fe1, O_h)
    for m in re.finditer(r"^\s*(\S+)\s+([\d.]+)\s+[\d.]+\s+\w+\s*\(\s*[\d.]+\s*\)\s*$", scf_text, re.M):
        out[m.group(1)] = float(m.group(2))
    return out


# --------------------------------------------------------------------------------------------
# Projections and bond indices
# --------------------------------------------------------------------------------------------

def _numbers(text):
    return np.array(text.split(), float)


def read_projections(save_dir):
    """Projections of atomic_proj.xml (Löwdin-orthogonalized): (k (n_k, 3) in 2π/alat, weights (n_k), eigenvalues
    (n_k, n_b) Ry, proj (n_k, n_wfc, n_b) complex, nspin)."""
    root = ET.parse(os.path.join(save_dir, "atomic_proj.xml")).getroot()
    head = root.find("HEADER")
    nb, nk = int(head.get("NUMBER_OF_BANDS")), int(head.get("NUMBER_OF_K-POINTS"))
    nwfc = int(head.get("NUMBER_OF_ATOMIC_WFC"))
    nspin = int(head.get("NUMBER_OF_SPIN_COMPONENTS"))
    ks, ws, es, ps = [], [], [], []
    states = root.find("EIGENSTATES")
    children = list(states)
    for k in range(0, len(children), 3):
        kp, e, pr = children[k:k + 3]
        ks.append(_numbers(kp.text))
        ws.append(float(kp.get("Weight")))
        es.append(_numbers(e.text))
        mat = np.zeros((nwfc, nb), complex)
        for w in pr:
            v = _numbers(w.text)
            mat[int(w.get("index")) - 1] = v[0::2] + 1j * v[1::2]
        ps.append(mat)
    return np.array(ks), np.array(ws), np.array(es), np.array(ps), nspin, nk


def read_occupations(save_dir):
    """Occupations (n_k, n_b) between 0 and 1 and alat (Å) of data-file-schema.xml."""
    root = ET.parse(os.path.join(save_dir, "data-file-schema.xml")).getroot()
    occ = [_numbers(ks.find("occupations").text) for ks in root.iter("ks_energies")]
    alat = root.find(".//atomic_structure")
    return np.array(occ), float(alat.get("alat")) * BOHR if alat is not None else None


def bond_indices(save_dir, states, cell, positions, elements, cutoff_factor=1.2, max_distance=3.5):
    """Bond indices of the neighbour pairs (distance < factor × sum of covalent radii, ≤ max_distance Å):
    [{'i', 'j', 'elements', 'distance', 'shift', 'wiberg'}] and the Löwdin populations from the
    density matrix (a check of the projections)."""
    from ase.data import covalent_radii, atomic_numbers
    k, w, _e, proj, nspin, _nk = read_projections(save_dir)
    if nspin != 1:
        raise ValueError("Bond indices are computed for spin-unpolarized runs only")
    occ, alat = read_occupations(save_dir)
    occ = occ[:, :proj.shape[2]]
    kcart = k * 2 * np.pi / alat                 # 1/Å
    weights = w / w.sum() * 2.0                  # two electrons per orbital, the k weights of the full zone
    atom_of = np.array([s[0] for s in states])
    cell = np.asarray(cell, float)
    pos = np.asarray(positions, float)
    n = len(pos)
    # density matrix at R = 0 for the populations
    f = occ * weights[:, None]                   # (n_k, n_b)
    p0 = np.einsum("kb,kmb,knb->mn", f, proj, proj.conj()).real
    populations = [float(np.trace(p0[np.ix_(atom_of == a, atom_of == a)])) for a in range(n)]
    pairs = []
    radii = [covalent_radii[atomic_numbers.get(el, 0)] for el in elements]
    shifts = [np.array(s) for s in np.ndindex(3, 3, 3)]
    shifts = [s - 1 for s in shifts]
    for a in range(n):
        for b in range(a, n):
            for s in shifts:
                d = pos[b] + s @ cell - pos[a]
                dist = float(np.linalg.norm(d))
                if dist < 0.1 or dist > min(max_distance, cutoff_factor * (radii[a] + radii[b])):
                    continue
                if a == b and tuple(s) < (0, 0, 0):
                    continue
                rvec = s @ cell
                phase = np.exp(-1j * kcart @ rvec)           # (n_k)
                ma, mb = atom_of == a, atom_of == b
                pab = np.einsum("k,kb,kmb,knb->mn", phase, f, proj[:, ma], proj[:, mb].conj()).real
                pairs.append({"i": a, "j": b, "elements": f"{elements[a]}-{elements[b]}", "distance": dist,
                              "shift": s.tolist(), "wiberg": float(np.sum(pab ** 2))})
    pairs.sort(key=lambda p: (p["distance"], p["i"], p["j"]))
    return pairs, populations


# --------------------------------------------------------------------------------------------
# LOBSTER
# --------------------------------------------------------------------------------------------

_SHELLS = ["1s", "2s", "2p", "3s", "3p", "4s", "3d", "4p", "5s", "4d", "5p", "6s", "4f", "5d", "6p", "7s", "5f", "6d"]
_CAPACITY = {"s": 2, "p": 6, "d": 10, "f": 14}


def valence_basis(element):
    """Valence orbitals for the LOBSTER basis (outermost s and p, d of transition metals): e.g. Si → '3s 3p'."""
    from ase.data import atomic_numbers
    z = atomic_numbers[element]
    filled, left = [], z
    for sh in _SHELLS:
        if left <= 0:
            break
        filled.append(sh)
        left -= _CAPACITY[sh[-1]]
    n_s = max(int(sh[0]) for sh in filled if sh.endswith("s"))
    basis = [f"{n_s}s"]
    if any(sh == f"{n_s - 1}d" for sh in filled) and z not in range(30, 37) and z not in range(48, 55):
        basis.append(f"{n_s - 1}d")
    if element in ("H", "He"):
        return " ".join(basis)
    basis.append(f"{n_s}p")
    return " ".join(basis)


def lobsterin(elements, max_distance=3.0, emin=-15.0, emax=5.0):
    lines = [f"COHPstartEnergy {emin:g}", f"COHPendEnergy {emax:g}", "basisSet pbeVaspFit2015",
             "gaussianSmearingWidth 0.05", f"cohpGenerator from 0.5 to {max_distance:g} orbitalwise"]
    for el in dict.fromkeys(elements):
        lines.append(f"basisfunctions {el} {valence_basis(el)}")
    return "\n".join(lines) + "\n"


def read_icohplist(path):
    """[{'label', 'atom1', 'atom2', 'distance', 'icohp'}] of ICOHPLIST.lobster (the summed, not orbitalwise,
    lines)."""
    out = []
    try:
        with open(path) as f:
            lines = f.readlines()
    except OSError:
        return out
    for line in lines[1:]:
        p = line.split()
        if len(p) >= 8 and "_" not in p[1] and "_" not in p[2]:
            try:
                out.append({"label": p[0], "atom1": p[1], "atom2": p[2], "distance": float(p[3]),
                            "icohp": float(p[7])})
            except ValueError:
                continue
    return out


# --------------------------------------------------------------------------------------------
# Density differences
# --------------------------------------------------------------------------------------------

def density_difference(total_cube, part_cubes, out_cube, axis=2):
    """Δρ = ρ(total) − Σ ρ(parts) on the same grid, written as a cube (e/bohr³ like pp.x). Returns {'cube',
    'axis', 'x' (Å), 'planar' (e/Å, Δρ integrated over the planes), 'displacement' (e, Δq(z) = ∫ planar dz),
    'max', 'min', 'abs_integral' (e, ½∫|Δρ|: the displaced charge)}."""
    from snow.electronic.volumetric import read_cube, write_cube
    total = read_cube(total_cube)
    vol = next(iter(total.volumes.values()))
    data = np.array(vol.data, float)
    for path in part_cubes:
        part = next(iter(read_cube(path).volumes.values()))
        if part.data.shape != data.shape:
            raise ValueError(f"Different FFT grids: {os.path.basename(total_cube)} {data.shape}, "
                             f"{os.path.basename(path)} {part.data.shape}")
        data = data - part.data
    diff = vol.copy(data=data, name="density difference")
    diff.periodic = True
    write_cube(out_cube, diff, total.elements, total.positions, comment="pySNOW density difference")
    x, avg = diff.planar_average(axis)
    others = [i for i in range(3) if i != axis]
    area = float(np.linalg.norm(np.cross(diff.span[others[0]], diff.span[others[1]])))
    planar = avg * area                                    # e/Å
    dx = x[1] - x[0] if len(x) > 1 else 0.0
    return {"cube": out_cube, "axis": "xyz"[axis], "x": x.tolist(), "planar": planar.tolist(),
            "displacement": (np.cumsum(planar) * dx).tolist(), "max": float(data.max()), "min": float(data.min()),
            "abs_integral": float(0.5 * np.sum(np.abs(data)) * diff.voxel_volume),
            "net": float(np.sum(data) * diff.voxel_volume)}


def fft_grid(text):
    """(nr1, nr2, nr3) of the dense FFT grid of a pw.x output, or None."""
    m = re.search(r"Dense\s+grid:\s*\d+\s+G-vectors\s+FFT dimensions:\s*\(\s*(\d+),\s*(\d+),\s*(\d+)\)", text)
    return tuple(int(x) for x in m.groups()) if m else None


__all__ = ["read_lowdin", "read_states", "valence_charges", "read_projections", "read_occupations", "bond_indices",
           "valence_basis", "lobsterin", "read_icohplist", "density_difference", "fft_grid"]
