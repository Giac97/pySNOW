"""Generation of Quantum ESPRESSO pw.x input files from a frame.

The namelists are described declaratively (`NAMELISTS`) so that the GUI can build one page per block.
A key is written only if it differs from the pw.x default, or if it is essential to the calculation, which
keeps the generated files short and readable. Cells are always written with ibrav = 0 (CELL_PARAMETERS).
"""

import glob
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from snow.gui.core.fields import Field
from snow.misc.constants import mass as ATOMIC_MASS

BOHR = 0.529177210903  # Å

RELAX_CALCS = ("relax", "md", "vc-relax", "vc-md")
VC_CALCS = ("vc-relax", "vc-md")

# ion_dynamics and cell_dynamics accepted by pw.x for each calculation (the first one is the default)
ION_DYNAMICS = {"relax": ("bfgs", "damp", "fire"), "vc-relax": ("bfgs", "damp"),
                "md": ("verlet", "langevin"), "vc-md": ("beeman",)}
CELL_DYNAMICS = {"vc-relax": ("bfgs", "damp-pr", "damp-w", "none"), "vc-md": ("pr", "w", "none")}


def dynamics_corrections(values: dict) -> dict:
    """{(namelist, key): value} replacing ion/cell dynamics that pw.x rejects for the chosen calculation."""
    calc = values["CONTROL"]["calculation"]
    fixes = {}
    for namelist, key, table in (("IONS", "ion_dynamics", ION_DYNAMICS), ("CELL", "cell_dynamics", CELL_DYNAMICS)):
        allowed = table.get(calc)
        if allowed and values.get(namelist, {}).get(key) not in allowed:
            fixes[(namelist, key)] = allowed[0]
    return fixes


QEField = Field  # backwards compatible name


def _smearing(v):
    return v["SYSTEM"].get("occupations") == "smearing"


NAMELISTS = {
    "CONTROL": [
        QEField("calculation", "choice", "scf", "scf", ["scf", "relax", "vc-relax", "md", "vc-md", "nscf", "bands"],
                always=True, tooltip="Type of calculation"),
        QEField("prefix", "str", "snow", "pwscf", always=True, tooltip="Prefix of the output files"),
        QEField("outdir", "str", "./out", "./", always=True, tooltip="Directory of temporary files"),
        QEField("pseudo_dir", "str", "./pseudo", "$ESPRESSO_PSEUDO", always=True,
                tooltip="Directory containing the pseudopotential files"),
        QEField("restart_mode", "choice", "from_scratch", "from_scratch", ["from_scratch", "restart"]),
        QEField("verbosity", "choice", "low", "low", ["low", "high"]),
        QEField("tprnfor", "bool", True, False, tooltip="Compute and print forces"),
        QEField("tstress", "bool", False, False, tooltip="Compute and print the stress tensor"),
        QEField("nstep", "int", 100, 50, when=lambda v: v["CONTROL"]["calculation"] in RELAX_CALCS,
                tooltip="Maximum number of ionic steps", minimum=1, maximum=100000),
        QEField("etot_conv_thr", "float", 1e-5, 1e-4, tooltip="Energy convergence threshold of relaxations (Ry)"),
        QEField("forc_conv_thr", "float", 1e-4, 1e-3, tooltip="Force convergence threshold (Ry/Bohr)"),
        QEField("max_seconds", "float", 0.0, 0.0, tooltip="Stop cleanly after this wall time (0 = no limit)"),
        QEField("disk_io", "choice", "default", "default", ["default", "low", "medium", "high", "nowf", "none"]),
    ],
    "SYSTEM": [
        QEField("ecutwfc", "float", 40.0, None, always=True, tooltip="Plane wave cutoff for wavefunctions (Ry)",
                minimum=1, maximum=1000),
        QEField("ecutrho", "float", 320.0, 0.0, tooltip="Cutoff for the charge density (Ry). 0 = 4 × ecutwfc. "
                "Use 8-12 × ecutwfc with ultrasoft/PAW pseudopotentials.", minimum=0, maximum=10000),
        QEField("occupations", "choice", "smearing", "fixed",
                ["smearing", "fixed", "tetrahedra", "tetrahedra_opt"], always=True),
        QEField("smearing", "choice", "mv", "gaussian", ["mv", "gaussian", "m-p", "fd"], when=_smearing,
                tooltip="mv: Marzari-Vanderbilt cold smearing; m-p: Methfessel-Paxton; fd: Fermi-Dirac"),
        QEField("degauss", "float", 0.01, 0.0, when=_smearing, always=True, tooltip="Smearing width (Ry)"),
        QEField("nspin", "choice", "1", "1", ["1", "2"],
                tooltip="2: spin polarized (set the starting magnetization of the species)"),
        QEField("noncolin", "bool", False, False,
                tooltip="Non-collinear magnetism (spinors; replaces nspin): moments along the angles below"),
        QEField("lspinorb", "bool", False, False, when=lambda v: v["SYSTEM"].get("noncolin"),
                tooltip="Spin-orbit coupling: needs fully relativistic pseudopotentials"),
        QEField("angle1", "float", 0.0, 0.0, when=lambda v: v["SYSTEM"].get("noncolin"),
                tooltip="Polar angle θ (degrees, from z) of the starting moments of every magnetic species"),
        QEField("angle2", "float", 0.0, 0.0, when=lambda v: v["SYSTEM"].get("noncolin"),
                tooltip="Azimuthal angle φ (degrees, in the xy plane) of the starting moments"),
        QEField("tot_charge", "float", 0.0, 0.0, tooltip="Total charge of the system"),
        QEField("nbnd", "int", 0, 0, tooltip="Number of bands (0 = pw.x default)", minimum=0, maximum=100000),
        QEField("input_dft", "str", "", "", tooltip="Override the functional of the pseudopotentials (e.g. PBE)"),
        QEField("vdw_corr", "choice", "none", "none", ["none", "grimme-d2", "grimme-d3", "ts-vdw", "xdm", "mbd_vdw"],
                tooltip="Van der Waals correction"),
        QEField("assume_isolated", "choice", "none", "none", ["none", "makov-payne", "martyna-tuckerman", "esm"],
                tooltip="Corrections for isolated (martyna-tuckerman: needs ≥2× the molecule size) or "
                        "charged systems"),
    ],
    "ELECTRONS": [
        QEField("conv_thr", "float", 1e-8, 1e-6, tooltip="SCF convergence threshold (Ry)"),
        QEField("electron_maxstep", "int", 100, 100, minimum=1, maximum=100000),
        QEField("mixing_beta", "float", 0.3, 0.7, tooltip="Mixing factor (smaller values help metals, surfaces)"),
        QEField("mixing_mode", "choice", "plain", "plain", ["plain", "TF", "local-TF"],
                tooltip="local-TF helps inhomogeneous systems such as surfaces and clusters"),
        QEField("diagonalization", "choice", "david", "david", ["david", "cg", "ppcg", "paro", "rmm-davidson"]),
        QEField("startingpot", "choice", "atomic", "atomic", ["atomic", "file"],
                tooltip="file: start from the charge density in outdir/prefix.save (e.g. of a converged run)"),
        QEField("startingwfc", "choice", "atomic+random", "atomic+random", ["atomic+random", "atomic", "random", "file"],
                tooltip="file: start from the wavefunctions in outdir/prefix.save (same k-points and cutoff)"),
    ],
    "IONS": [
        QEField("ion_dynamics", "choice", "bfgs", None, ["bfgs", "damp", "fire", "verlet", "langevin", "beeman"],
                always=True, tooltip="bfgs/damp/fire for relaxations, verlet/langevin for MD"),
        QEField("ion_temperature", "choice", "not_controlled", "not_controlled",
                ["not_controlled", "rescaling", "berendsen", "andersen", "initial"],
                when=lambda v: v["CONTROL"]["calculation"] in ("md", "vc-md")),
        QEField("tempw", "float", 300.0, 300.0, when=lambda v: v["CONTROL"]["calculation"] in ("md", "vc-md")),
    ],
    "CELL": [
        QEField("cell_dynamics", "choice", "bfgs", None, ["bfgs", "damp-pr", "damp-w", "none", "pr", "w"],
                always=True),
        QEField("press", "float", 0.0, 0.0, tooltip="Target pressure (kbar)"),
        QEField("press_conv_thr", "float", 0.5, 0.5, tooltip="Pressure convergence threshold (kbar)"),
        QEField("cell_dofree", "choice", "all", "all",
                ["all", "ibrav", "x", "y", "z", "xy", "xz", "yz", "xyz", "shape", "volume", "2Dxy", "2Dshape",
                 "epitaxial_ab", "epitaxial_ac", "epitaxial_bc"],
                tooltip="Degrees of freedom of the cell (2Dxy: only in-plane, for slabs)"),
    ],
}


def default_values() -> dict:
    return {nl: {f.name: f.default for f in fields} for nl, fields in NAMELISTS.items()}


def namelist_active(name: str, values: dict) -> bool:
    calc = values["CONTROL"]["calculation"]
    if name == "IONS":
        return calc in RELAX_CALCS
    if name == "CELL":
        return calc in VC_CALCS
    return True


def fortran(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return ".true." if value else ".false."
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        text = f"{value:.10g}"
        if "e" in text:
            mantissa, exponent = text.split("e")
            return f"{mantissa}d{int(exponent)}"
        return text if "." in text else text + ".0"
    return "'" + str(value).replace("'", "") + "'"


# --------------------------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------------------------

@dataclass
class Species:
    element: str
    mass: float
    pseudo: str
    magnetization: float = 0.0   # starting_magnetization (fraction of the valence charge, -1 to 1)
    label: str = ""              # species label (e.g. Fe1), default: the element
    charge: float = 0.0          # starting_charge (e)
    z_valence: float = 0.0       # if set, `magnetization` is a moment in μB, converted with this valence charge

    @property
    def name(self):
        return self.label or self.element


@dataclass
class AtomicInitial:
    """Per-atom initial state of a calculation (e.g. from snow.build.magnetism.initial_guess)."""
    moments: Optional[np.ndarray] = None    # μB
    charges: Optional[np.ndarray] = None    # e (positive = fewer electrons)
    z_valence: dict = field(default_factory=dict)   # {element: valence charge of its pseudopotential}

    def has_moments(self):
        return self.moments is not None and bool(np.any(np.abs(self.moments) > 1e-6))

    def has_charges(self):
        return self.charges is not None and bool(np.any(np.abs(self.charges) > 1e-6))


MAX_TYPES = 10   # ntypx of pw.x


def site_types(elements, species, initial: AtomicInitial, max_types=MAX_TYPES):
    """Split the species by initial moment and charge (rounded more coarsely until at most `max_types` types).

    Returns (types, labels): the list of `Species` (magnetization in μB, label like 'Fe1') and the label of
    every atom. Opposite moments always stay in different types.
    """
    from snow.build.magnetism import nominal_valence
    elements = np.asarray(elements).astype(str)
    by_element = {sp.element: sp for sp in species}
    n = len(elements)
    moments = np.zeros(n) if initial.moments is None else np.asarray(initial.moments, float)
    charges = np.zeros(n) if initial.charges is None else np.asarray(initial.charges, float)
    for step_m, step_q in ((0.25, 0.1), (0.5, 0.25), (1.0, 0.5), (2.0, 1.0), (1e9, 1e9)):
        keys = [(el, int(np.sign(round(m, 6))), int(round(m / step_m)), int(round(q / step_q)))
                for el, m, q in zip(elements, moments, charges)]
        unique = list(dict.fromkeys(keys))
        if len(unique) <= max_types:
            break
    else:
        raise ValueError(f"More than {max_types} species: pw.x allows at most {max_types} atomic types")
    order = list(dict.fromkeys(elements.tolist()))
    unique.sort(key=lambda k: (order.index(k[0]), -k[2], -k[3]))
    counter, types, label_of = {}, [], {}
    per_element = {el: sum(1 for k in unique if k[0] == el) for el in order}
    for key in unique:
        el = key[0]
        members = np.array([k == key for k in keys])
        counter[el] = counter.get(el, 0) + 1
        label = el if per_element[el] == 1 else f"{el}{counter[el]}"
        if len(label) > 3:
            raise ValueError(f"Too many species of {el} (labels are at most 3 characters)")
        sp = by_element[el]
        types.append(Species(el, sp.mass, sp.pseudo, float(moments[members].mean()), label,
                             float(charges[members].mean()), initial.z_valence.get(el) or nominal_valence(el)))
        label_of[key] = label
    return types, [label_of[k] for k in keys]


PSEUDO_TEMPLATES = {
    "pslibrary PAW (PBE)": "{El}.pbe-n-kjpaw_psl.1.0.0.UPF",
    "pslibrary US (PBE)": "{El}.pbe-n-rrkjus_psl.1.0.0.UPF",
    "SG15 ONCV (PBE)": "{El}_ONCV_PBE-1.2.upf",
    "GBRV US (PBE)": "{el}_pbe_v1.uspp.F.UPF",
    "Plain": "{El}.UPF",
}


def species_from_elements(elements, template="{El}.UPF") -> list:
    """One species per element, with atomic masses and pseudopotential names from `template`."""
    return [Species(el, float(ATOMIC_MASS.get(el, 1.0)), template.format(El=el, el=el.lower()))
            for el in sorted(set(np.asarray(elements).tolist()), key=list(np.asarray(elements).tolist()).index)]


def find_pseudo(pseudo_dir: str, element: str) -> Optional[str]:
    """A pseudopotential file in `pseudo_dir` whose name starts with the element symbol (e.g. 'Pd.pbe-...UPF')."""
    if not pseudo_dir or not os.path.isdir(pseudo_dir):
        return None
    pattern = re.compile(rf"^{re.escape(element)}([._\-]|$)", re.IGNORECASE)
    candidates = sorted(f for f in os.listdir(pseudo_dir)
                        if f.lower().endswith(".upf") and pattern.match(f))
    return candidates[0] if candidates else None


@dataclass
class StructureOptions:
    cell_mode: str = "frame"          # 'frame': simulation cell of the frame; 'vacuum': box around the atoms
    vacuum: float = 10.0              # Å of vacuum on each side for 'vacuum'
    positions_units: str = "angstrom"  # 'angstrom', 'crystal' or 'bohr'
    fix_selected: bool = False        # if_pos = 0 0 0 for the selected atoms
    wrap: bool = False                # wrap the atoms into the cell


def build_cell(frame, options: StructureOptions):
    """Cell vectors (rows, Å), atomic positions (Å) and periodic directions of the structure to write."""
    pos = np.asarray(frame.positions, float)
    if options.cell_mode == "frame" and frame.box is not None:
        cell = np.asarray(frame.box, float)
        pos = pos - frame.origin
        periodic = tuple(bool(p) for p in frame.pbc)
    else:
        lengths = np.ptp(pos, axis=0) + 2 * options.vacuum
        cell = np.diag(np.maximum(lengths, 1.0))
        pos = pos - pos.min(axis=0) + options.vacuum
        periodic = (False, False, False)
    if options.wrap:
        frac = pos @ np.linalg.inv(cell)
        frac -= np.floor(frac)
        pos = frac @ cell
    return cell, pos, periodic


# --------------------------------------------------------------------------------------------
# k-points
# --------------------------------------------------------------------------------------------

def reciprocal_lengths(cell) -> np.ndarray:
    """Lengths of the reciprocal lattice vectors including the 2π factor (1/Å)."""
    return np.linalg.norm(2 * np.pi * np.linalg.inv(np.asarray(cell, float)).T, axis=1)


def _finish(n, periodic, even=False):
    n = np.maximum(np.asarray(n, int), 1)
    if even:
        n = np.where(n % 2 == 1, n + 1, n)
    if periodic is not None:
        n = np.where(np.asarray(periodic, bool), n, 1)
    return [int(x) for x in n]


def grid_from_spacing(cell, spacing, periodic=None, two_pi=True, even=False) -> list:
    """Monkhorst-Pack grid with k-point spacing ≤ `spacing` (1/Å): n_i = ceil(|b_i| / spacing).

    With two_pi=True |b_i| includes the 2π factor (VASP KSPACING / ASE kspacing convention), otherwise
    |b_i| = 1/d_i (CASTEP-like convention without 2π).
    """
    b = reciprocal_lengths(cell)
    if not two_pi:
        b = b / (2 * np.pi)
    return _finish(np.ceil(b / spacing - 1e-9), periodic, even)


def grid_from_density(cell, density, periodic=None, even=False) -> list:
    """Monkhorst-Pack grid with `density` k-points per 1/Å (ASE `kpts={'density': d}` convention):
    n_i = ceil(density · |b_i|), with |b_i| including 2π."""
    return _finish(np.ceil(density * reciprocal_lengths(cell) - 1e-9), periodic, even)


def grid_from_kppra(cell, n_atoms, kppra, periodic=None, even=False) -> list:
    """Grid with about `kppra` k-points per reciprocal atom (pymatgen `automatic_density` convention):
    n_i = floor(max(1, (kppra/n_atoms · a·b·c)^(1/3) / a_i)), a_i being the cell lengths."""
    lengths = np.linalg.norm(np.asarray(cell, float), axis=1)
    mult = (kppra / max(n_atoms, 1) * np.prod(lengths)) ** (1 / 3)
    return _finish(np.floor(np.maximum(mult / lengths, 1)), periodic, even)


@dataclass
class KPoints:
    mode: str = "automatic"   # 'gamma', 'automatic', 'spacing', 'density', 'kppra'
    grid: tuple = (4, 4, 4)
    shift: tuple = (0, 0, 0)
    spacing: float = 0.25     # 1/Å (with 2π)
    two_pi: bool = True
    density: float = 3.5      # k-points per 1/Å
    kppra: float = 1000.0
    even: bool = False
    only_periodic: bool = True  # one k-point along non-periodic directions

    def resolve(self, cell, n_atoms, periodic):
        """('gamma', None) or ('automatic', [n1, n2, n3])."""
        mask = periodic if self.only_periodic else None
        if self.mode == "gamma":
            return "gamma", None
        if self.mode == "spacing":
            return "automatic", grid_from_spacing(cell, self.spacing, mask, self.two_pi, self.even)
        if self.mode == "density":
            return "automatic", grid_from_density(cell, self.density, mask, self.even)
        if self.mode == "kppra":
            return "automatic", grid_from_kppra(cell, n_atoms, self.kppra, mask, self.even)
        return "automatic", _finish(self.grid, mask)


# --------------------------------------------------------------------------------------------
# Writer
# --------------------------------------------------------------------------------------------

def _namelist_lines(name, values, all_values, extra_lines="", species=None, n_atoms=0):
    lines = [f"&{name}"]
    if name == "SYSTEM":
        lines += ["  ibrav = 0", f"  nat = {n_atoms}", f"  ntyp = {len(species)}"]
    for f in NAMELISTS[name]:
        value = values.get(f.name, f.default)
        if f.when is not None and not f.when(all_values):
            continue
        if not f.always and (value == f.code_default or (f.kind == "str" and value == "")
                             or (f.name in ("nbnd", "max_seconds", "ecutrho") and not value)):
            continue
        if f.name in ("angle1", "angle2"):
            continue                    # per species, below
        if f.name == "nspin":
            if values.get("noncolin"):
                continue                # implied by noncolin
            value = int(value)
        lines.append(f"  {f.name} = {fortran(value)}")
    magnetic = name == "SYSTEM" and (int(values.get("nspin", 1)) == 2 or values.get("noncolin"))
    if magnetic and values.get("noncolin"):
        for k, sp in enumerate(species, 1):
            if abs(sp.magnetization) > 1e-8:
                lines.append(f"  angle1({k}) = {fortran(float(values.get('angle1', 0.0)))}")
                lines.append(f"  angle2({k}) = {fortran(float(values.get('angle2', 0.0)))}")
    if magnetic:
        for k, sp in enumerate(species, 1):
            zv = sp.z_valence
            if zv:   # moment in μB: fraction of the valence charge
                fraction = float(np.clip(sp.magnetization / zv, -1.0, 1.0))
                if abs(fraction) > 1e-8:
                    lines.append(f"  starting_magnetization({k}) = {fortran(round(fraction, 4))}  "
                                 f"! {sp.name}: {sp.magnetization:+.2f} muB / {zv:g} valence electrons")
            else:
                lines.append(f"  starting_magnetization({k}) = {fortran(float(sp.magnetization))}")
    if name == "SYSTEM":
        for k, sp in enumerate(species, 1):
            if abs(sp.charge) > 1e-8:
                lines.append(f"  starting_charge({k}) = {fortran(round(sp.charge, 4))}")
    for line in (extra_lines or "").splitlines():
        if line.strip():
            lines.append("  " + line.strip().rstrip(","))
    lines.append("/")
    return lines


def pw_input(frame, values: dict, species: list, structure: StructureOptions, kpoints: KPoints,
             extra: dict = None, initial: AtomicInitial = None) -> str:
    """Text of a pw.x input file for `frame`.

    Parameters
    ----------
    frame : Frame
        configuration to write (elements, positions, cell, 'Selection' property for fixed atoms)
    values : dict
        {namelist: {key: value}}, see `default_values()`
    species : list[Species]
        one entry per element present in the frame
    structure : StructureOptions
        cell and positions options
    kpoints : KPoints
        k-point sampling
    extra : dict, optional
        {namelist: free text lines added at the end of the namelist}
    initial : AtomicInitial, optional
        per-atom initial moments (μB) and charges: the species are split by their values (Fe1, Fe2, …)
    """
    extra = extra or {}
    wrong = dynamics_corrections(values)
    if wrong:
        namelist, key = next(iter(wrong))
        calc = values["CONTROL"]["calculation"]
        allowed = (ION_DYNAMICS if namelist == "IONS" else CELL_DYNAMICS)[calc]
        raise ValueError(f"{key} = '{values[namelist][key]}' is not allowed with calculation = '{calc}' "
                         f"(use {', '.join(allowed)})")
    by_element = {sp.element: sp for sp in species}
    missing = sorted(set(frame.elements.tolist()) - set(by_element))
    if missing:
        raise ValueError(f"No species defined for {', '.join(missing)}")
    species = [by_element[el] for el in sorted(set(frame.elements.tolist()), key=frame.elements.tolist().index)]
    labels = frame.elements.tolist()
    if initial is not None and (initial.has_moments() or initial.has_charges()):
        species, labels = site_types(frame.elements, species, initial)
    cell, pos, periodic = build_cell(frame, structure)

    lines = []
    for name in NAMELISTS:
        if namelist_active(name, values):
            lines += _namelist_lines(name, values[name], values, extra.get(name, ""), species, frame.n_atoms)
            lines.append("")

    lines.append("ATOMIC_SPECIES")
    for sp in species:
        lines.append(f"  {sp.name:<3s} {sp.mass:10.4f}  {sp.pseudo}")
    lines += ["", "CELL_PARAMETERS angstrom"]
    for v in cell:
        lines.append("  " + " ".join(f"{x:16.10f}" for x in v))

    units = structure.positions_units
    if units == "crystal":
        coords = pos @ np.linalg.inv(cell)
    elif units == "bohr":
        coords = pos / BOHR
    else:
        coords = pos
    fixed = np.zeros(frame.n_atoms, bool)
    if structure.fix_selected and "Selection" in frame.properties:
        fixed = np.asarray(frame.properties["Selection"]).astype(bool)
    lines += ["", f"ATOMIC_POSITIONS {units}"]
    for el, c, fx in zip(labels, coords, fixed):
        line = f"  {el:<3s} " + " ".join(f"{x:16.10f}" for x in c)
        if fx:
            line += "  0 0 0"
        lines.append(line)

    mode, grid = kpoints.resolve(cell, frame.n_atoms, periodic)
    lines.append("")
    if mode == "gamma":
        lines.append("K_POINTS gamma")
    else:
        lines += ["K_POINTS automatic", "  " + " ".join(str(n) for n in grid) + "  "
                  + " ".join(str(int(s)) for s in kpoints.shift)]
    cards = (extra.get("CARDS") or "").strip()
    if cards:                 # free cards after K_POINTS (e.g. HUBBARD of QE >= 7.1)
        lines += ["", cards]
    return "\n".join(lines) + "\n"


def available_pseudos(pseudo_dir):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(pseudo_dir, "*")) if p.lower().endswith(".upf"))


def set_extra_key(text: str, key: str, value) -> str:
    """Free namelist lines with `key = value` set (replacing an existing line of the key) or removed (value None)."""
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=", re.IGNORECASE)
    lines = [ln for ln in (text or "").splitlines() if not pattern.match(ln)]
    if value is not None:
        lines.append(f"{key} = {fortran(value)}")
    return "\n".join(ln for ln in lines if ln.strip() or len(lines) == 1)


def extra_keys(text: str) -> dict:
    """{key: value text} of free namelist lines."""
    out = {}
    for ln in (text or "").splitlines():
        m = re.match(r"^\s*([A-Za-z_]\w*(?:\([^)]*\))?)\s*=\s*(.+?)\s*,?\s*$", ln.split("!")[0])
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


CARD_NAMES = ("HUBBARD", "OCCUPATIONS", "CONSTRAINTS", "ATOMIC_VELOCITIES", "ATOMIC_FORCES", "ADDITIONAL_K_POINTS",
              "SOLVENTS", "TOTAL_CHARGE")


def replace_card(cards: str, card: str) -> str:
    """Extra cards with `card` (whose first word is the card name) replacing the card of the same name."""
    name = card.split()[0].upper() if card.strip() else ""
    out, skipping = [], False
    for ln in (cards or "").splitlines():
        head = ln.strip().split()[0].upper() if ln.strip() else ""
        if head in CARD_NAMES:
            skipping = head == name
        if not skipping:
            out.append(ln)
    text = "\n".join(out).strip()
    return (text + "\n\n" + card.strip() if text else card.strip()) if card.strip() else text
