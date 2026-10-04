"""Generation of SIESTA (.fdf) input files from a frame.

SIESTA reads the pseudopotential of each species from '<Label>.psml' or '<Label>.psf' in the working
directory, so the chosen files are copied there with those names (see `pseudo_targets`).
"""

import os
from dataclasses import dataclass

import numpy as np

from snow.gui.core.fields import Field
from snow.gui.core.qe import BOHR, KPoints, StructureOptions, build_cell

RELAX = ("CG", "Broyden", "FIRE")
MD = ("Verlet", "Nose", "Anneal")

FUNCTIONALS = {"PBE": ("GGA", "PBE"), "PBEsol": ("GGA", "PBEsol"), "revPBE": ("GGA", "revPBE"),
               "RPBE": ("GGA", "RPBE"), "LDA": ("LDA", "CA")}

UNITS = {"Mesh.Cutoff": "Ry", "PAO.EnergyShift": "Ry", "ElectronicTemperature": "K", "MD.MaxForceTol": "eV/Ang",
         "MD.LengthTimeStep": "fs", "MD.InitialTemperature": "K", "MD.TargetTemperature": "K",
         "MD.TargetPressure": "GPa", "SCF.H.Tolerance": "eV", "MD.MaxStressTol": "GPa"}


def _run(v):
    return v["Run"]["MD.TypeOfRun"]


SECTIONS = {
    "Run": [
        Field("SystemLabel", "str", "snow", always=True, tooltip="Prefix of all output files"),
        Field("SystemName", "str", "", tooltip="Free text description"),
        Field("MD.TypeOfRun", "choice", "none", choices=["none", "CG", "Broyden", "FIRE", "Verlet", "Nose", "Anneal"],
              always=True, label="Type of run",
              tooltip="none: single point. CG/Broyden/FIRE: geometry optimization. Verlet: NVE, Nose: NVT, "
                      "Anneal: MD towards a target temperature"),
        Field("MD.Steps", "int", 100, always=True, when=lambda v: _run(v) != "none", minimum=1, maximum=10**7),
        Field("MD.MaxForceTol", "float", 0.02, 0.04, when=lambda v: _run(v) in RELAX,
              tooltip="Force convergence threshold (eV/Å)"),
        Field("MD.VariableCell", "bool", False, False, when=lambda v: _run(v) in RELAX,
              tooltip="Optimize the cell too"),
        Field("MD.TargetPressure", "float", 0.0, 0.0, when=lambda v: v["Run"]["MD.VariableCell"] and _run(v) in RELAX,
              tooltip="GPa"),
        Field("MD.LengthTimeStep", "float", 1.0, 1.0, when=lambda v: _run(v) in MD, tooltip="fs"),
        Field("MD.InitialTemperature", "float", 300.0, 0.0, when=lambda v: _run(v) in MD, tooltip="K"),
        Field("MD.TargetTemperature", "float", 300.0, 0.0, when=lambda v: _run(v) in ("Nose", "Anneal"),
              tooltip="K"),
        Field("WriteCoorXmol", "bool", True, False, tooltip="Write the final structure as .xyz"),
        Field("WriteMDXmol", "bool", True, False, when=lambda v: _run(v) != "none",
              tooltip="Write the trajectory as .ANI (xyz format)"),
    ],
    "Electronic": [
        Field("XC", "choice", "PBE", choices=list(FUNCTIONALS), always=True, label="Functional",
              tooltip="Written as XC.functional and XC.authors"),
        Field("Mesh.Cutoff", "float", 300.0, None, always=True, tooltip="Real space grid cutoff (Ry)",
              minimum=10, maximum=5000),
        Field("PAO.BasisSize", "choice", "DZP", "DZP", ["SZ", "SZP", "DZ", "DZP", "TZP"], always=True),
        Field("PAO.EnergyShift", "float", 0.01, 0.02, tooltip="Confinement of the orbitals (Ry): smaller = larger"),
        Field("Spin", "choice", "non-polarized", "non-polarized", ["non-polarized", "polarized", "non-collinear"],
              tooltip="Initial moments per species are set on the species page (DM.InitSpin)"),
        Field("ElectronicTemperature", "float", 300.0, 300.0, tooltip="Smearing temperature (K)"),
        Field("OccupationFunction", "choice", "FD", "FD", ["FD", "MP"], tooltip="Fermi-Dirac or Methfessel-Paxton"),
        Field("NetCharge", "float", 0.0, 0.0),
        Field("MaxSCFIterations", "int", 200, 1000, minimum=1, maximum=100000),
        Field("SCF.Mixer.Weight", "float", 0.1, 0.25),
        Field("SCF.Mixer.History", "int", 6, 2, minimum=1, maximum=100),
        Field("SCF.DM.Tolerance", "float", 1e-4, 1e-4),
        Field("SCF.H.Tolerance", "float", 1e-3, 1e-3, tooltip="eV"),
    ],
}


def default_values():
    return {name: {f.name: f.default for f in fields} for name, fields in SECTIONS.items()}


@dataclass
class SiestaSpecies:
    element: str
    pseudo: str = ""           # path of the pseudopotential file to copy ('' = provided by the user)
    magnetization: float = 0.0  # initial moment (μB) of each atom of this species
    label: str = ""

    @property
    def name(self):
        return self.label or self.element


def _fdf_value(value):
    if isinstance(value, (bool, np.bool_)):
        return "T" if value else "F"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def pseudo_targets(species) -> dict:
    """{'<Label>.psml': source path} of the pseudopotential files to place next to the .fdf file."""
    out = {}
    for sp in species:
        if sp.pseudo:
            ext = ".psf" if sp.pseudo.lower().endswith(".psf") else ".psml"
            out[sp.name + ext] = sp.pseudo
    return out


def fdf_input(frame, values, species, structure: StructureOptions, kpoints: KPoints, extra="", initial=None) -> str:
    """Text of a SIESTA .fdf file. `initial` (qe.AtomicInitial) gives per-atom initial moments (DM.InitSpin)
    instead of the moments of the species."""
    by_element = {sp.element: sp for sp in species}
    order = list(dict.fromkeys(frame.elements.tolist()))
    missing = [el for el in order if el not in by_element]
    if missing:
        raise ValueError(f"No species defined for {', '.join(missing)}")
    species = [by_element[el] for el in order]
    index = {sp.element: k + 1 for k, sp in enumerate(species)}
    cell, pos, periodic = build_cell(frame, structure)
    run, elec = values["Run"], values["Electronic"]

    lines = ["# SIESTA input generated by pySNOW", ""]

    def section(title):
        lines.extend(["", f"# --- {title} " + "-" * max(0, 60 - len(title))])

    def keys(fields, vals):
        for f in fields:
            if f.name == "XC":
                functional, authors = FUNCTIONALS[vals["XC"]]
                lines.append(f"{'XC.functional':<24s} {functional}")
                lines.append(f"{'XC.authors':<24s} {authors}")
                continue
            if f.when is not None and not f.when(values):
                continue
            value = vals[f.name]
            if f.name == "MD.TypeOfRun" and value == "none":
                # SIESTA has no 'none' run type: CG with zero steps is a single point
                lines.append(f"{'MD.TypeOfRun':<24s} CG")
                lines.append(f"{'MD.Steps':<24s} 0        # single point")
                continue
            if f.omitted(value) or (f.name == "SystemName" and not value):
                continue
            unit = UNITS.get(f.name, "")
            lines.append(f"{f.name:<24s} {_fdf_value(value)}" + (f" {unit}" if unit else ""))

    section("System")
    keys(SECTIONS["Run"][:2], run)
    lines.append(f"{'NumberOfAtoms':<24s} {frame.n_atoms}")
    lines.append(f"{'NumberOfSpecies':<24s} {len(species)}")
    lines += ["%block ChemicalSpeciesLabel"]
    for sp in species:
        lines.append(f"  {index[sp.element]:3d} {atomic_number(sp.element):3d}  {sp.name}")
    lines.append("%endblock ChemicalSpeciesLabel")

    section("Basis and electronic structure")
    keys(SECTIONS["Electronic"], elec)
    if initial is not None and initial.moments is not None:
        per_atom = np.asarray(initial.moments, float)
    else:
        per_atom = np.array([by_element[el].magnetization for el in frame.elements], float)
    spin_moments = [(k + 1, m) for k, m in enumerate(per_atom)
                    if elec["Spin"] != "non-polarized" and abs(m) > 1e-6]
    if spin_moments:
        lines.append("%block DM.InitSpin")
        lines += [f"  {i:5d}  {m:+.3f}" for i, m in spin_moments]
        lines.append("%endblock DM.InitSpin")

    section("Cell and coordinates")
    lines.append(f"{'LatticeConstant':<24s} 1.0 Ang")
    lines.append("%block LatticeVectors")
    lines += ["  " + " ".join(f"{x:16.10f}" for x in v) for v in cell]
    lines.append("%endblock LatticeVectors")
    units = {"angstrom": "Ang", "crystal": "Fractional", "bohr": "Bohr"}[structure.positions_units]
    coords = pos @ np.linalg.inv(cell) if units == "Fractional" else pos / BOHR if units == "Bohr" else pos
    lines.append(f"{'AtomicCoordinatesFormat':<24s} {units}")
    lines.append("%block AtomicCoordinatesAndAtomicSpecies")
    for k, (el, c) in enumerate(zip(frame.elements, coords), 1):
        lines.append("  " + " ".join(f"{x:16.10f}" for x in c) + f"  {index[el]:3d}  # {k:5d} {el}")
    lines.append("%endblock AtomicCoordinatesAndAtomicSpecies")
    if structure.fix_selected and "Selection" in frame.properties:
        fixed = np.flatnonzero(np.asarray(frame.properties["Selection"]).astype(bool)) + 1
        if len(fixed):
            lines.append("%block Geometry.Constraints")
            lines += ["  atom " + " ".join(str(i) for i in fixed[j:j + 20]) for j in range(0, len(fixed), 20)]
            lines.append("%endblock Geometry.Constraints")

    mode, grid = kpoints.resolve(cell, frame.n_atoms, periodic)
    if mode != "gamma" and grid != [1, 1, 1]:
        section("k-points")
        lines.append("%block kgrid.MonkhorstPack")
        for d in range(3):
            row = [0, 0, 0]
            row[d] = grid[d]
            lines.append("  " + " ".join(f"{n:3d}" for n in row) + f"  {0.5 * kpoints.shift[d]:.1f}")
        lines.append("%endblock kgrid.MonkhorstPack")

    section("Run")
    keys(SECTIONS["Run"][2:], run)
    if extra.strip():
        section("Additional options")
        lines += [ln.rstrip() for ln in extra.splitlines()]
    return "\n".join(lines).lstrip("\n") + "\n"


_Z = ["X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K",
      "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr",
      "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La",
      "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os",
      "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn"]


def atomic_number(symbol: str) -> int:
    try:
        return _Z.index(symbol)
    except ValueError:
        raise ValueError(f"Unknown chemical element '{symbol}'") from None


def find_local(directory, element):
    from snow.gui.core.pseudos import SIESTA_EXTENSIONS, local_files
    return [os.path.join(directory, f) for f in local_files(directory, element, SIESTA_EXTENSIONS)]
