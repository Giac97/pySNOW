"""Volumetric data on regular grids: Gaussian cube (also written by QE pp.x, GPAW, CP2K...), VASP CHGCAR / LOCPOT /
ELFCAR / PARCHG / AECCAR, and XSF DATAGRID_3D (QE pp.x output_format=5, XCrySDen).

Positions are in Å. The value at grid point (i, j, k) is at origin + i*steps[0] + j*steps[1] + k*steps[2]. A
periodic grid covers the cell once (point n is point 0 again), so that interpolation and isosurfaces can wrap.
CHGCAR-like files store ρ·V: they are divided by the cell volume (e/Å³).
"""

import os
import re
from dataclasses import dataclass, field

import numpy as np

BOHR = 0.529177210903


@dataclass
class Volume:
    data: np.ndarray                    # (n0, n1, n2)
    origin: np.ndarray                  # (3,)
    steps: np.ndarray                   # (3, 3) rows: grid step vectors
    periodic: bool = False
    name: str = "density"
    units: str = ""

    @property
    def shape(self):
        return self.data.shape

    @property
    def voxel_volume(self):
        return float(abs(np.linalg.det(self.steps)))

    @property
    def span(self):
        """Vectors spanned by the grid (the cell for periodic grids)."""
        n = np.array(self.data.shape)[:, None]
        return self.steps * (n if self.periodic else np.maximum(n - 1, 1))

    def points(self):
        n0, n1, n2 = self.data.shape
        idx = np.stack(np.meshgrid(np.arange(n0), np.arange(n1), np.arange(n2), indexing="ij"), axis=-1)
        return self.origin + idx.reshape(-1, 3) @ self.steps

    def integral(self, mask=None):
        """Σ value · dV (e.g. number of electrons for a density in e/Å³)."""
        d = self.data if mask is None else self.data[mask]
        return float(np.sum(d) * self.voxel_volume)

    def interpolate(self, positions):
        """Trilinear interpolation at Cartesian positions (wrapping for periodic grids, clamped otherwise)."""
        f = (np.asarray(positions, float).reshape(-1, 3) - self.origin) @ np.linalg.inv(self.steps)
        n = np.array(self.data.shape)
        i0 = np.floor(f).astype(int)
        t = f - i0
        out = np.zeros(len(f))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    idx = i0 + (dx, dy, dz)
                    idx = idx % n if self.periodic else np.clip(idx, 0, n - 1)
                    w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * \
                        (t[:, 2] if dz else 1 - t[:, 2])
                    out += w * self.data[idx[:, 0], idx[:, 1], idx[:, 2]]
        return out

    def planar_average(self, axis=2):
        """(distance along the axis in Å, average over the planes of the grid perpendicular to it)."""
        others = tuple(a for a in range(3) if a != axis)
        avg = self.data.mean(axis=others)
        # distance between lattice planes along the axis: projection of the step on the plane normal
        normal = np.cross(self.steps[others[0]], self.steps[others[1]])
        normal /= np.linalg.norm(normal)
        spacing = abs(np.dot(self.steps[axis], normal))
        return np.arange(len(avg)) * spacing, avg

    def copy(self, data=None, name=None):
        return Volume(self.data.copy() if data is None else data, self.origin.copy(), self.steps.copy(),
                      self.periodic, name or self.name, self.units)


@dataclass
class VolumetricFile:
    elements: list
    positions: np.ndarray               # Å
    cell: np.ndarray = None             # (3, 3) or None
    volumes: dict = field(default_factory=dict)     # {name: Volume}
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# Gaussian cube
# --------------------------------------------------------------------------------------------

def read_cube(path):
    numbers = _atomic_numbers()
    with open(path) as f:
        title = f.readline().strip()
        comment = f.readline().strip()
        parts = f.readline().split()
        natoms = int(parts[0])
        origin = np.array([float(x) for x in parts[1:4]])
        n_values = int(parts[4]) if len(parts) > 4 else 1
        n, steps = [], []
        for _ in range(3):
            p = f.readline().split()
            n.append(int(p[0]))
            steps.append([float(x) for x in p[1:4]])
        steps = np.array(steps)
        angstrom = n[0] < 0                # negative counts: lengths in Å
        n = [abs(x) for x in n]
        scale = 1.0 if angstrom else BOHR
        elements, positions = [], []
        for _ in range(abs(natoms)):
            p = f.readline().split()
            z = int(float(p[0]))
            elements.append(numbers.get(z, "X"))
            positions.append([float(x) * scale for x in p[2:5]])
        orbitals = []
        if natoms < 0:                     # molecular orbital cube: list of orbital indices follows
            p = f.readline().split()
            count = int(p[0])
            orbitals = [int(x) for x in p[1:]]
            while len(orbitals) < count:
                orbitals += [int(x) for x in f.readline().split()]
            n_values = max(n_values, count)
        values = np.array(f.read().split(), dtype=float)
    total = n[0] * n[1] * n[2]
    m = max(1, len(values) // total)
    values = values[: total * m].reshape(n[0], n[1], n[2], m)
    origin, steps = origin * scale, steps * scale
    # density-like data in e/bohr³ are converted to e/Å³ (orbitals keep their sign and are rescaled consistently)
    conv = 1.0 if angstrom else BOHR ** -3
    name_base = os.path.splitext(os.path.basename(path))[0]
    volumes = {}
    for k in range(m):
        label = f"MO {orbitals[k]}" if orbitals and k < len(orbitals) else (name_base if m == 1 else
                                                                            f"{name_base} {k + 1}")
        volumes[label] = Volume(values[..., k] * conv, origin, steps, False, label,
                                "e/Å³ (if a density)" if not orbitals else "orbital")
    return VolumetricFile(elements, np.array(positions).reshape(-1, 3), None, volumes,
                          {"title": title, "comment": comment})


def _atomic_numbers():
    order = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb "
             "Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf "
             "Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr").split()
    return {k + 1: s for k, s in enumerate(order)}


def write_cube(path, volume, elements, positions, comment="pySNOW"):
    """Gaussian cube (Bohr, values in the units of the volume converted from 1/Å³ to 1/bohr³)."""
    numbers = {v: k for k, v in _atomic_numbers().items()}
    n = volume.data.shape
    with open(path, "w") as f:
        f.write(f"{comment}\n{volume.name}\n")
        o = volume.origin / BOHR
        f.write(f"{len(elements):5d} {o[0]:12.6f} {o[1]:12.6f} {o[2]:12.6f}\n")
        for k in range(3):
            s = volume.steps[k] / BOHR
            f.write(f"{n[k]:5d} {s[0]:12.6f} {s[1]:12.6f} {s[2]:12.6f}\n")
        for e, p in zip(elements, np.asarray(positions) / BOHR):
            f.write(f"{numbers.get(e, 0):5d} {0.0:12.6f} {p[0]:12.6f} {p[1]:12.6f} {p[2]:12.6f}\n")
        flat = (volume.data * BOHR ** 3).reshape(n[0] * n[1], n[2])
        for row in flat:
            for start in range(0, len(row), 6):
                f.write(" ".join(f"{v:13.5e}" for v in row[start:start + 6]) + "\n")


# --------------------------------------------------------------------------------------------
# VASP CHGCAR family
# --------------------------------------------------------------------------------------------

VASP_VOLUMES = ("CHGCAR", "CHG", "LOCPOT", "ELFCAR", "PARCHG", "AECCAR0", "AECCAR1", "AECCAR2", "CHGDIFF")


def is_vasp_volume(path):
    """VASP grid files by name: CHGCAR, LOCPOT, PARCHG.0012, CHGCAR_relax, AECCAR2, x.CHGCAR ..."""
    name = os.path.basename(path).upper()
    if name.endswith((".CHGCAR", ".LOCPOT", ".PARCHG", ".ELFCAR")):
        return True
    stem, _, ext = name.partition(".")
    for p in VASP_VOLUMES:
        if stem == p or stem.startswith(p + "_") or (stem.startswith(p) and stem[len(p):].isdigit()):
            return ext == "" or ext.replace(".", "").isdigit() or p == "PARCHG"
    return False


def read_vasp_volume(path):
    with open(path) as f:
        lines = f.read().split("\n")
    scale = float(lines[1].split()[0])
    cell = np.array([[float(x) for x in lines[k].split()[:3]] for k in (2, 3, 4)])
    if scale < 0:          # negative scale: the volume
        cell *= (-scale / abs(np.linalg.det(cell))) ** (1 / 3)
    else:
        cell *= scale
    k = 5
    tokens = lines[k].split()
    if all(re.match(r"^[A-Z][a-z]?", t) and not t.isdigit() for t in tokens):
        species = [t.split("/")[0].split("_")[0] for t in tokens]
        k += 1
    else:
        species = None
    counts = [int(x) for x in lines[k].split()]
    k += 1
    if species is None:
        species = [f"X{j}" for j in range(len(counts))]
    if lines[k].strip()[:1] in "sS":
        k += 1
    cartesian = lines[k].strip()[:1] in "cCkK"
    k += 1
    natoms = sum(counts)
    coords = np.array([[float(x) for x in lines[k + j].split()[:3]] for j in range(natoms)])
    k += natoms
    positions = coords * scale if cartesian else coords @ cell
    elements = [s for s, c in zip(species, counts) for _ in range(c)]
    while not lines[k].strip():
        k += 1
    volume_cell = abs(np.linalg.det(cell))
    base = os.path.basename(path).upper()
    divide = not base.startswith(("LOCPOT", "ELFCAR"))
    volumes = {}
    labels = ["total", "magnetization", "magnetization y", "magnetization z"]
    name = "potential" if base.startswith("LOCPOT") else "ELF" if base.startswith("ELFCAR") else "density"
    units = "eV" if name == "potential" else "" if name == "ELF" else "e/Å³"
    block = 0
    while k < len(lines):
        parts = lines[k].split()
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            k += 1
            continue
        n = [int(x) for x in parts]
        total = n[0] * n[1] * n[2]
        values = []
        k += 1
        while len(values) < total and k < len(lines):
            values += lines[k].split()
            k += 1
        data = np.array(values[:total], float).reshape(n[2], n[1], n[0]).transpose(2, 1, 0)   # x fastest
        if divide:
            data = data / volume_cell
        label = name if block == 0 else f"{name} ({labels[min(block, 3)]})"
        volumes[label] = Volume(data, np.zeros(3), cell / np.array(n)[:, None], True, label, units)
        block += 1
        # skip augmentation occupancies until the next grid header
        while k < len(lines) and not (len(lines[k].split()) == 3 and all(p.isdigit() for p in lines[k].split())):
            k += 1
    return VolumetricFile(elements, positions, cell, volumes, {"comment": lines[0].strip()})


# --------------------------------------------------------------------------------------------
# XSF
# --------------------------------------------------------------------------------------------

def read_xsf(path):
    numbers = _atomic_numbers()
    with open(path) as f:
        text = f.read()
    lines = [ln.strip() for ln in text.splitlines()]
    cell, elements, positions = None, [], []
    volumes = {}
    k = 0
    while k < len(lines):
        ln = lines[k].upper()
        if ln.startswith("PRIMVEC"):
            cell = np.array([[float(x) for x in lines[k + j].split()[:3]] for j in (1, 2, 3)])
            k += 4
            continue
        if ln.startswith("PRIMCOORD"):
            n = int(lines[k + 1].split()[0])
            elements, positions = [], []
            for j in range(n):
                p = lines[k + 2 + j].split()
                elements.append(numbers.get(int(p[0]), "X") if p[0].isdigit() else p[0])
                positions.append([float(x) for x in p[1:4]])
            k += 2 + n
            continue
        if ln.startswith("ATOMS") and not elements:
            k += 1
            while k < len(lines) and lines[k] and (lines[k].split()[0].isdigit() or lines[k][0].isalpha()) and \
                    not lines[k].upper().startswith(("BEGIN", "PRIM", "CONV", "CRYS")):
                p = lines[k].split()
                elements.append(numbers.get(int(p[0]), "X") if p[0].isdigit() else p[0])
                positions.append([float(x) for x in p[1:4]])
                k += 1
            continue
        if ln.startswith("BEGIN_DATAGRID_3D") or ln.startswith("DATAGRID_3D_"):
            label = lines[k].split("_", 3)[-1] if ln.startswith("DATAGRID_3D_") else lines[k][len("BEGIN_DATAGRID_3D"):].strip("_ ")
            label = label or "data"
            n = [int(x) for x in lines[k + 1].split()]
            origin = np.array([float(x) for x in lines[k + 2].split()])
            span = np.array([[float(x) for x in lines[k + 3 + j].split()] for j in range(3)])
            k += 6
            values = []
            while k < len(lines) and not lines[k].upper().startswith("END_DATAGRID"):
                values += lines[k].split()
                k += 1
            data = np.array(values[: n[0] * n[1] * n[2]], float).reshape(n[2], n[1], n[0]).transpose(2, 1, 0)
            periodic = cell is not None and np.allclose(span, cell, atol=1e-3)
            if periodic:            # general grid: the last plane repeats the first
                data = data[:-1, :-1, :-1]
                steps = span / (np.array(n)[:, None] - 1)
            else:
                steps = span / np.maximum(np.array(n)[:, None] - 1, 1)
            volumes[label] = Volume(np.ascontiguousarray(data), origin, steps, periodic, label, "")
        k += 1
    return VolumetricFile(elements, np.array(positions, float).reshape(-1, 3), cell, volumes, {})


def read_volumetric(path):
    low = path.lower()
    if low.endswith((".cube", ".cub")):
        return read_cube(path)
    if low.endswith(".xsf"):
        return read_xsf(path)
    if is_vasp_volume(path):
        return read_vasp_volume(path)
    raise ValueError(f"Unknown volumetric format: {path}")


def macroscopic_average(x, y, window):
    """Running average over one period `window` (Å) of a planar average (e.g. for work functions and band
    offsets), periodic along x."""
    if window <= 0 or len(x) < 2:
        return np.asarray(y, float)
    dx = x[1] - x[0]
    m = max(1, int(round(window / dx)))
    kernel = np.ones(m) / m
    y = np.asarray(y, float)
    padded = np.concatenate([y[-m:], y, y[:m]])
    return np.convolve(padded, kernel, mode="same")[m:-m]
