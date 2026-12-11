"""Trajectory sources for the GUI.

XYZ files are indexed once and frames are parsed on demand, so long movies can be browsed
without loading them entirely. LAMMPS files are read with `snow.io`; any other format
is delegated to ASE when it is installed.
"""

import os
import re
from collections import OrderedDict

import numpy as np

from snow.gui.core.frame import Frame
from snow.io.lammps import read_lammps_data

FORMATS = OrderedDict([
    ("auto", "Detect from extension"),
    ("xyz", "XYZ / extended XYZ (single frame or movie)"),
    ("lammps-dump", "LAMMPS dump"),
    ("lammps-data", "LAMMPS data (atomic style)"),
    ("qe-out", "Quantum ESPRESSO pw.x output (relax, md, scf)"),
    ("siesta-out", "SIESTA output (with the .ANI trajectory)"),
    ("gpaw-out", "GPAW text output"),
    ("lammps-log", "LAMMPS log (with its dump trajectory)"),
    ("ase-run", "Trajectory of a pySNOW ASE run (ML potentials)"),
    ("neb-band", "NEB band of a pySNOW run (images and energy profile)"),
    ("ase", "Any format readable by ASE"),
])

FILE_FILTER = ("Structure files (*.xyz *.extxyz *.dump *.lammpstrj *.data *.lmp *.pwo *.out *.log *.cif *.vasp *.pdb "
               "*.cube *.cub *.xsf CHGCAR* LOCPOT* ELFCAR* PARCHG* "
               "*.txt *.lammps *.json POSCAR CONTCAR);;Simulation outputs (*.pwo *.out *.log *.txt *.lammps *.lammpstrj *.dump);;"
               "XYZ (*.xyz *.extxyz);;CIF (*.cif);;Volumetric (*.cube *.cub *.xsf CHGCAR* LOCPOT* ELFCAR* PARCHG*);;LAMMPS dump (*.dump *.lammpstrj);;LAMMPS data (*.data *.lmp);;All files (*)")


def detect_format(path: str) -> str:
    name = os.path.basename(path).lower()
    ext = os.path.splitext(name)[1]
    if ext in (".xyz", ".extxyz"):
        with open(path, "r", errors="replace") as f:
            f.readline()
            comment = f.readline()
        if " image=" in comment and " iteration=" in comment:
            return "neb-band"
        return "ase-run" if " stage=" in comment and " kind=" in comment else "xyz"
    if ext in (".dump", ".lammpstrj") or name.startswith("dump"):
        return "lammps-dump"
    if ext in (".data", ".lmp"):
        return "lammps-data"
    if ext == ".pwo":
        return "qe-out"
    if ext == ".cif":
        return "cif"
    if ext in (".cube", ".cub"):
        return "volume"
    from snow.electronic.volumetric import is_vasp_volume
    if is_vasp_volume(path):
        return "volume"
    if ext == ".xsf":
        with open(path, errors="replace") as f:
            if "DATAGRID_3D" in f.read():
                return "volume"
    with open(path, "r", errors="replace") as f:
        head = [f.readline() for _ in range(60)]
    text = "".join(head)
    if "Program PWSCF" in text:
        return "qe-out"
    if head[0].startswith("LAMMPS ("):
        return "lammps-log"
    if "|_)|_||" in text or "|__ |  _|___|" in text or "___ ___ ___ _ _ _" in text:
        return "gpaw-out"
    if re.search(r"(?im)^(executable\s*:.*siesta|siesta version|\s*welcome to siesta)", text):
        return "siesta-out"
    first = head[0].strip()
    if first.isdigit():
        return "xyz"
    if first.startswith("ITEM:"):
        return "lammps-dump"
    return "ase"


def open_source(path: str, fmt: str = "auto"):
    if fmt == "auto":
        fmt = detect_format(path)
    if fmt in RunOutputSource.READERS:
        return RunOutputSource(path, fmt)
    cls = {"xyz": XYZSource, "lammps-data": LammpsDataSource, "ase": ASESource, "cif": CIFSource,
           "volume": VolumeSource}.get(fmt)
    if cls is None:
        raise ValueError(f"Unknown format '{fmt}'")
    return cls(path)


class Source:
    """A sequence of frames read from a file."""

    fmt = "?"

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self._cache = OrderedDict()

    @property
    def n_frames(self) -> int:
        raise NotImplementedError

    def _read_frame(self, i: int) -> Frame:
        raise NotImplementedError

    def get_frame(self, i: int) -> Frame:
        if not 0 <= i < self.n_frames:
            raise IndexError(f"Frame {i} out of range (0-{self.n_frames - 1})")
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        frame = self._read_frame(i)
        frame.index = i
        frame.attributes.setdefault("Frame", i)
        frame.attributes.setdefault("Number of atoms", frame.n_atoms)
        self._cache[i] = frame
        if len(self._cache) > 16:
            self._cache.popitem(last=False)
        return frame

    def to_dict(self) -> dict:
        return {"path": self.path, "format": self.fmt}

    def script_lines(self) -> list:
        """Python lines loading the file with snow.io into `elements_list`, `coords_list`."""
        return [f"# load {self.path}: not available as a script"]


# --------------------------------------------------------------------------------------------
# XYZ
# --------------------------------------------------------------------------------------------

_KV_RE = re.compile(r'(\w+)\s*=\s*("[^"]*"|\S+)')


def parse_extxyz_comment(line: str) -> dict:
    return {k: v.strip('"') for k, v in _KV_RE.findall(line)}


def _parse_properties(spec: str):
    """Parse an extxyz 'Properties=' spec into a list of (name, type, ncols)."""
    parts = spec.split(":")
    return [(parts[i], parts[i + 1], int(parts[i + 2])) for i in range(0, len(parts) - 2, 3)]


class XYZSource(Source):
    fmt = "xyz"

    def __init__(self, path: str):
        super().__init__(path)
        self._offsets = []
        with open(self.path, "rb") as f:
            offset = 0
            while True:
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    offset += len(line)
                    continue
                n = int(line.split()[0])
                self._offsets.append(offset)
                offset += len(line)
                for _ in range(n + 1):
                    offset += len(f.readline())
        if not self._offsets:
            raise ValueError(f"No frames found in {path}")

    @property
    def n_frames(self):
        return len(self._offsets)

    def _read_frame(self, i):
        with open(self.path, "r") as f:
            f.seek(self._offsets[i])
            n = int(f.readline().split()[0])
            comment = f.readline()
            rows = [f.readline().split() for _ in range(n)]

        info = parse_extxyz_comment(comment)
        elements = np.array([r[0] for r in rows])
        coords = np.array([[float(x) for x in r[1:4]] for r in rows])

        properties = {}
        n_cols = min(len(r) for r in rows) if rows else 0
        if "Properties" in info:
            col = 0
            for name, typ, ncols in _parse_properties(info["Properties"]):
                if name not in ("species", "pos") and typ in "RI" and col + ncols <= n_cols:
                    values = np.array([[float(x) for x in r[col:col + ncols]] for r in rows])
                    properties[name] = values[:, 0] if ncols == 1 else values
                col += ncols
        elif n_cols > 4:
            for c in range(4, n_cols):
                try:
                    properties[f"Column {c}"] = np.array([float(r[c]) for r in rows])
                except ValueError:
                    pass

        box, pbc = None, (False, False, False)
        if "Lattice" in info:
            box = np.array([float(x) for x in info["Lattice"].split()]).reshape(3, 3)
            pbc = (True, True, True)
        if "pbc" in info:
            pbc = tuple(s.upper().startswith("T") for s in info["pbc"].split())
        origin = np.zeros(3)
        if "Origin" in info:
            origin = np.array([float(x) for x in info["Origin"].split()])
        frame = Frame(elements=elements, positions=coords, box=box, origin=origin, pbc=pbc, properties=properties)
        for key, value in info.items():          # numeric comment values (energy, time, temperature, step...)
            if key in ("Lattice", "Properties", "pbc", "Origin"):
                continue
            try:
                frame.attributes[key] = int(value) if re.fullmatch(r"[-+]?\d+", value) else float(value)
            except ValueError:
                if value in ("T", "F", "True", "False"):
                    continue
                frame.attributes[key] = value
        return frame

    def script_lines(self):
        return ["from snow.io import read_xyz_movie",
                f"elements_list, coords_list = read_xyz_movie({self.path!r})"]


# --------------------------------------------------------------------------------------------
# LAMMPS
# --------------------------------------------------------------------------------------------

class LammpsDataSource(Source):
    fmt = "lammps-data"

    def __init__(self, path):
        super().__init__(path)
        elements, coords = read_lammps_data(self.path)
        bounds = np.zeros((3, 2))
        with open(self.path) as f:
            for line in f:
                parts = line.split()
                for k, tag in enumerate(("xlo", "ylo", "zlo")):
                    if len(parts) >= 4 and parts[2] == tag:
                        bounds[k] = float(parts[0]), float(parts[1])
        box, origin = None, np.zeros(3)
        if np.any(bounds[:, 1] > bounds[:, 0]):
            box, origin = np.diag(bounds[:, 1] - bounds[:, 0]), bounds[:, 0].copy()
        self._frame = Frame(elements=np.array(elements), positions=coords, box=box, origin=origin,
                            pbc=(box is not None,) * 3)

    @property
    def n_frames(self):
        return 1

    def _read_frame(self, i):
        return self._frame.copy()

    def script_lines(self):
        return ["from snow.io import read_lammps_data",
                f"_els, _coords = read_lammps_data({self.path!r})",
                "elements_list, coords_list = [[str(t) for t in _els]], [_coords]"]


# --------------------------------------------------------------------------------------------
# Quantum ESPRESSO output
# --------------------------------------------------------------------------------------------

class RunOutputSource(Source):
    """The steps of a simulation output (pw.x, SIESTA, GPAW, LAMMPS); `reload()` re-reads a running job."""

    READERS = {"qe-out": ("snow.gui.core.qe_output", "read_pw_output"),
               "siesta-out": ("snow.gui.core.siesta_output", "read_siesta_output"),
               "gpaw-out": ("snow.gui.core.gpaw_output", "read_gpaw_output"),
               "lammps-dump": ("snow.gui.core.lammps_output", "read_lammps_run"),
               "lammps-log": ("snow.gui.core.lammps_output", "read_lammps_run"),
               "ase-run": ("snow.gui.core.ase_run", "read_ase_run"),
               "neb-band": ("snow.gui.core.ase_tasks", "read_neb"),
               "qe-neb": ("snow.electronic.qe_neb", "read_neb_run")}

    def __init__(self, path, fmt="qe-out"):
        super().__init__(path)
        self.fmt = fmt
        self.reload()

    def _reader(self):
        import importlib
        module, name = self.READERS[self.fmt]
        return getattr(importlib.import_module(module), name)

    def reload(self):
        self.output = self._reader()(self.path)
        if not self.output.steps:
            raise ValueError(f"No structure found in the {self.output.code} output")
        self._cache.clear()

    @property
    def watched_files(self):
        return [self.path] + [p for p in self.output.extra_files if p != self.path]

    @property
    def n_frames(self):
        return len(self.output.steps)

    def _run_arrays(self):
        """(energies, max forces) of all the steps, cached until the run grows (reading every frame of a long run
        would otherwise recompute them for each frame)."""
        steps = self.output.steps
        cache = getattr(self, "_run_cache", None)
        if cache is None or cache[0] != len(steps) or cache[1] is not steps:
            energies = np.array([s.energy if s.energy is not None else np.nan for s in steps])
            forces = [s.max_force() for s in steps] if len(energies) > 1 and np.isfinite(energies).any() else []
            self._run_cache = cache = (len(steps), steps, energies, forces)
        return cache[2], cache[3]

    def _read_frame(self, i):
        from snow.gui.core.frame import DataTable
        out = self.output
        step = out.steps[i]
        first_energy = next((s.energy for s in out.steps if s.energy is not None), None)
        pbc = out.pbc if out.pbc is not None else (step.cell is not None,) * 3
        frame = Frame(elements=np.array(step.elements), positions=step.positions, box=step.cell, pbc=pbc,
                      origin=step.extra.get("origin", np.zeros(3)))
        frame.properties.update(step.extra.get("properties", {}))
        if step.forces is not None and len(step.forces) == frame.n_atoms:
            frame.properties["Force"] = step.forces
            frame.properties["Force magnitude"] = np.linalg.norm(step.forces, axis=1)
        if step.fixed is not None and step.fixed.any():
            frame.properties["Fixed"] = step.fixed.astype(int)
        attrs = frame.attributes
        for name, value in (("Energy (eV)", step.energy),
                            ("Relative energy (eV)", None if step.energy is None or first_energy is None
                             else step.energy - first_energy),
                            ("Max force (eV/Å)", step.max_force()), ("Total force (eV/Å)", step.total_force),
                            ("Pressure (kbar)", step.pressure), ("Total magnetization (μB)", step.magnetization),
                            ("Absolute magnetization (μB)", step.abs_magnetization),
                            ("Fermi energy (eV)", step.fermi), ("SCF iterations", step.n_scf or None),
                            ("SCF converged", None if step.scf_converged is None else int(step.scf_converged)),
                            ("Temperature (K)", step.temperature), ("Ekin + Etot (eV)", step.ekin_etot),
                            ("Time (ps)", step.time),
                            ("Volume (Å³)", None if step.cell is None else abs(float(np.linalg.det(step.cell))))):
            if value is not None:
                attrs[name] = value
        for name, value in step.extra.items():
            if isinstance(value, (int, float, np.number)) and name not in attrs:
                attrs[name] = value
        if step.scf_accuracy:
            frame.tables["SCF convergence"] = DataTable(
                "SCF convergence", np.arange(1, len(step.scf_accuracy) + 1, dtype=float),
                {out.scf_label: np.asarray(step.scf_accuracy)}, "SCF iteration", out.scf_label, log_y=True)
        energies, forces = self._run_arrays()
        if len(energies) > 1 and np.isfinite(energies).any():
            frame.tables["Run: energy"] = DataTable("Run: energy", np.arange(len(energies), dtype=float),
                                                    {"E - E₀ (eV)": energies - first_energy}, "Step", "E - E₀ (eV)")
            if all(f is not None for f in forces) and max(forces) > 0:
                frame.tables["Run: max force"] = DataTable("Run: max force", np.arange(len(forces), dtype=float),
                                                           {"Max force (eV/Å)": np.array(forces)}, "Step",
                                                           "Max force (eV/Å)", log_y=True)
        for name, (x, y) in out.series.items():
            frame.tables[f"Thermo: {name}"] = DataTable(f"Thermo: {name}", np.asarray(x, float),
                                                        {name: np.asarray(y, float)}, "Step", name)
        return frame

    def script_lines(self):
        module, name = self.READERS[self.fmt]
        return [f"from {module} import {name}",
                f"_run = {name}({self.path!r})",
                "elements_list = [s.elements for s in _run.steps]",
                "coords_list = [s.positions for s in _run.steps]"]


QEOutputSource = RunOutputSource  # backwards compatible name


class LiveRunSource(RunOutputSource):
    """The steps of a run in progress: `run` is a LiveLammpsRun or a runners.LiveOutput."""

    def __init__(self, run):
        import threading
        self.run = run
        Source.__init__(self, run.path)
        self.fmt = run.fmt          # format of the file once the run is over
        self.output = run.output
        self._lock = threading.Lock()   # frames are read by the evaluation thread while the run is updated

    def reload(self):
        with self._lock:
            new = self.run.update()
            self._cache.clear()
        return new

    def finish(self, exit_code):
        with self._lock:
            self.run.finish(exit_code)
            self._cache.clear()

    def get_frame(self, i):
        with self._lock:
            return super().get_frame(i)

    @property
    def watched_files(self):
        return []


class MemorySource(Source):
    """Frames built in memory (e.g. the animation of a normal mode); `path` is the file they come from."""

    fmt = "memory"

    def __init__(self, frames, path, label=""):
        super().__init__(path)
        self.frames = list(frames)
        self.label = label

    @property
    def n_frames(self):
        return len(self.frames)

    def _read_frame(self, i):
        return self.frames[i].copy()

    def to_dict(self):
        return {"path": self.path, "format": "auto"}

    def script_lines(self):
        return [f"# {self.label or 'frames built in the GUI'} from {self.path}: not available as a script"]


# --------------------------------------------------------------------------------------------
# CIF (symmetry expanded with snow.porous.cif)
# --------------------------------------------------------------------------------------------

class CIFSource(Source):
    """Crystal from a CIF: symmetry operations applied, duplicates merged, majority disorder kept; partial charges
    become the 'Charge' property, the space group and warnings are attributes. A database record saved next to the
    file (.ref.json, see snow.porous.databases) adds its reference properties."""

    fmt = "cif"

    def __init__(self, path):
        super().__init__(path)
        from snow.porous.cif import read_cif
        self.crystal = read_cif(self.path)

    @property
    def n_frames(self):
        return 1

    def _read_frame(self, i):
        c = self.crystal
        frame = Frame(elements=np.array(c.elements), positions=c.positions, box=c.cell, pbc=(True, True, True))
        if c.charges is not None:
            frame.properties["Charge"] = np.asarray(c.charges, float)
        if c.occupancies is not None and np.any(c.occupancies < 0.999):
            frame.properties["Occupancy"] = np.asarray(c.occupancies, float)
        frame.attributes["Name"] = c.name
        if c.spacegroup:
            frame.attributes["Space group"] = c.spacegroup + (f" ({c.spacegroup_number})" if c.spacegroup_number
                                                              else "")
        frame.attributes["Density (g/cm³)"] = c.density()
        frame.attributes["Cell volume (Å³)"] = c.volume
        for k, w in enumerate(c.warnings):
            frame.attributes[f"CIF warning {k + 1}"] = w
        from snow.porous.databases import reference
        ref = reference(self.path)
        for key, label in (("database", "Reference database"), ("lcd", "Reference LCD (Å)"),
                           ("pld", "Reference PLD (Å)"), ("void_fraction", "Reference void fraction"),
                           ("surface_area_m2g", "Reference ASA (m²/g)"), ("doi", "Reference DOI")):
            if ref and ref.get(key) not in (None, ""):
                frame.attributes[label] = ref[key]
        return frame

    def script_lines(self):
        return ["from snow.porous.cif import read_cif",
                f"_crystal = read_cif({self.path!r})",
                "elements_list = [_crystal.elements]",
                "coords_list = [_crystal.positions]",
                "box = _crystal.cell"]


# --------------------------------------------------------------------------------------------
# Volumetric data (cube, CHGCAR/LOCPOT/ELFCAR, XSF)
# --------------------------------------------------------------------------------------------

class VolumeSource(Source):
    """Atoms and grids of a volumetric file: the grids are in `frame.volumes` (isosurfaces, slices, planar
    averages are modifiers)."""

    fmt = "volume"

    def __init__(self, path):
        super().__init__(path)
        from snow.electronic.volumetric import read_volumetric
        self.data = read_volumetric(self.path)

    @property
    def n_frames(self):
        return 1

    def _read_frame(self, i):
        d = self.data
        cell = d.cell
        if cell is None:
            periodic = [v for v in d.volumes.values() if v.periodic]
            cell = periodic[0].span if periodic else None
        frame = Frame(elements=np.array(d.elements), positions=np.asarray(d.positions, float), box=cell,
                      pbc=(True, True, True) if cell is not None and d.cell is not None else (False, False, False))
        frame.volumes = dict(d.volumes)
        for name, v in d.volumes.items():
            frame.attributes[f"{name}: grid"] = " × ".join(map(str, v.shape))
            frame.attributes[f"{name}: min"] = float(v.data.min())
            frame.attributes[f"{name}: max"] = float(v.data.max())
            frame.attributes[f"{name}: integral"] = v.integral()
        return frame

    def script_lines(self):
        return ["from snow.electronic.volumetric import read_volumetric",
                f"_vol = read_volumetric({self.path!r})",
                "elements_list = [_vol.elements]", "coords_list = [_vol.positions]"]


# --------------------------------------------------------------------------------------------
# ASE fallback
# --------------------------------------------------------------------------------------------

class ASESource(Source):
    fmt = "ase"

    def __init__(self, path):
        super().__init__(path)
        try:
            from ase.io import read
        except ImportError as err:
            raise ImportError("Reading this format requires ASE (pip install ase)") from err
        self._atoms = read(self.path, index=":")

    @property
    def n_frames(self):
        return len(self._atoms)

    def _read_frame(self, i):
        atoms = self._atoms[i]
        cell = np.asarray(atoms.cell)
        has_cell = atoms.cell.rank == 3
        return Frame(elements=np.array(atoms.get_chemical_symbols()), positions=atoms.positions,
                     box=cell if has_cell else None, pbc=tuple(bool(p) for p in atoms.pbc))

    def script_lines(self):
        return ["from ase.io import read",
                f"_traj = read({self.path!r}, index=':')",
                "elements_list = [a.get_chemical_symbols() for a in _traj]",
                "coords_list = [a.positions for a in _traj]"]


# --------------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------------

def write_frame_xyz(path, frame: Frame, properties=None, mode="w"):
    """Write a frame as extended XYZ (OVITO compatible), with selected numeric per-atom properties."""
    if properties is None:
        properties = [k for k, v in frame.properties.items()
                      if np.asarray(v).dtype.kind in "biuf" and k != "Color"]
    cols, spec = [], ["species:S:1", "pos:R:3"]
    for name in properties:
        v = np.asarray(frame.properties[name], dtype=float)
        v = v[:, None] if v.ndim == 1 else v
        cols.append(v)
        spec.append(f"{name.replace(' ', '_').replace(':', '_')}:R:{v.shape[1]}")
    data = np.hstack(cols) if cols else np.zeros((frame.n_atoms, 0))

    header = f'Properties={":".join(spec)}'
    if frame.box is not None:
        header = 'Lattice="' + " ".join(f"{x:.8g}" for x in frame.box.ravel()) + '" ' + header
        header += ' pbc="' + " ".join("T" if p else "F" for p in frame.pbc) + '"'
        if np.any(frame.origin):
            header += ' Origin="' + " ".join(f"{x:.8g}" for x in frame.origin) + '"'
    header += f" Frame={frame.index}"

    with open(path, mode) as f:
        f.write(f"{frame.n_atoms}\n{header}\n")
        for i in range(frame.n_atoms):
            x, y, z = frame.positions[i]
            extra = "".join(f" {v:.8g}" for v in data[i])
            f.write(f"{frame.elements[i]} {x:.8f} {y:.8f} {z:.8f}{extra}\n")


def write_sites_xyz(path, frame: Frame, name: str):
    """Write a set of adsorption sites as phantom 'X' atoms carrying their value."""
    sites = frame.sites[name]
    with open(path, "w") as f:
        f.write(f"{len(sites.positions)}\nProperties=species:S:1:pos:R:3:{sites.value_name.replace(' ', '_')}:R:1\n")
        for p, v in zip(sites.positions, sites.values):
            f.write(f"X {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {v:.8g}\n")


LiveLammpsSource = LiveRunSource


def write_frame_cif(path, frame: Frame):
    """P1 CIF of a periodic frame (with the 'Charge' property as partial charges if present)."""
    from snow.porous.cif import write_cif
    if frame.box is None:
        raise ValueError("A CIF needs a cell")
    charges = frame.properties.get("Charge")
    name = os.path.splitext(os.path.basename(path))[0].replace(" ", "_") or "pysnow"
    write_cif(path, frame.elements, frame.positions - frame.origin, frame.box, charges, name)
