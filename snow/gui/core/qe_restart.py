"""Restart and continuation of pw.x runs: reading a previous run folder (input, output, restart data), the last
geometry of a relaxation (also of a crashed one) and the checks that keep outdir safe.

pw.x can continue a run (restart_mode = 'restart') only after a clean stop (max_seconds, or a '<prefix>.EXIT'
file): the restart files are written in outdir with the same prefix. After a crash the run cannot be continued,
but a new one can start from its last geometry, and from its charge density (startingpot = 'file') or
wavefunctions (startingwfc = 'file') if the save folder was written.
"""

import glob
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from snow.gui.core.qe_help import namelist_entries, parse_value
from snow.gui.core.qe_output import BOHR, _element


# --------------------------------------------------------------------------------------------
# Input files
# --------------------------------------------------------------------------------------------

@dataclass
class PwInput:
    values: dict = field(default_factory=dict)        # {namelist: {key: python value}}
    raw: dict = field(default_factory=dict)           # {namelist: {key: text}}
    species: list = field(default_factory=list)       # [(label, mass, pseudo)]
    labels: list = field(default_factory=list)        # atom labels
    positions: Optional[np.ndarray] = None            # Å
    cell: Optional[np.ndarray] = None                 # Å
    fixed: Optional[np.ndarray] = None                # if_pos = 0 0 0
    kpoints: dict = field(default_factory=dict)       # {'mode': 'gamma'|'automatic'|..., 'grid', 'shift'}
    cards: str = ""                                   # other cards (HUBBARD, OCCUPATIONS, ...) as text


def _block_lines(text, name):
    """(header, lines) of a card: the lines after the header until the next card or the end."""
    lines = text.splitlines()
    for k, line in enumerate(lines):
        s = line.strip()
        if s.upper().startswith(name):
            out = []
            for ln in lines[k + 1:]:
                t = ln.split("!")[0].strip()
                if not t:
                    if out:
                        break
                    continue
                if re.match(r"^[A-Z_]{5,}\b", t) or t.startswith("&"):
                    break
                out.append(t)
            return s, out
    return None, []


element_of = _element      # chemical symbol of a species label ('Fe1' -> 'Fe')


def parse_pw_input(text):
    """PwInput of a pw.x input (ibrav = 0 with CELL_PARAMETERS; other ibrav through ASE if installed)."""
    out = PwInput()
    entries, _cards = namelist_entries(text)
    for (nl, key), value in entries.items():
        out.raw.setdefault(nl, {})[key] = value
        out.values.setdefault(nl, {})[key] = parse_value(value)
    _h, lines = _block_lines(text, "ATOMIC_SPECIES")
    for ln in lines:
        p = ln.split()
        if len(p) >= 3:
            try:
                out.species.append((p[0], float(p[1].replace("d", "e").replace("D", "e")), p[2]))
            except ValueError:
                pass
    system = out.values.get("SYSTEM", {})
    ibrav = int(system.get("ibrav") or 0)
    header, lines = _block_lines(text, "CELL_PARAMETERS")
    alat = None
    if system.get("celldm(1)"):
        alat = float(system["celldm(1)"]) * BOHR
    elif system.get("a"):
        alat = float(system["a"])
    if ibrav == 0 and header:
        rows = np.array([[float(x.replace("d", "e").replace("D", "e")) for x in ln.split()[:3]] for ln in lines[:3]])
        h = header.lower()
        if "bohr" in h:
            rows = rows * BOHR
        elif "alat" in h or ("angstrom" not in h and alat):
            m = re.search(r"alat\s*=\s*([\d.]+)", h)
            rows = rows * (float(m.group(1)) * BOHR if m else alat or 1.0)
        out.cell = rows
    elif ibrav != 0:
        try:
            import io
            from ase.io.espresso import read_espresso_in
            atoms = read_espresso_in(io.StringIO(text))
            out.cell = np.array(atoms.cell[:])
        except Exception:
            out.cell = None
    header, lines = _block_lines(text, "ATOMIC_POSITIONS")
    if header:
        units = header.lower()
        labels, pos, fixed = [], [], []
        for ln in lines:
            p = ln.split()
            if len(p) < 4:
                continue
            try:
                xyz = [float(x.replace("d", "e").replace("D", "e")) for x in p[1:4]]
            except ValueError:
                continue
            labels.append(p[0])
            pos.append(xyz)
            fixed.append(len(p) >= 7 and all(x == "0" for x in p[4:7]))
        pos = np.array(pos, float).reshape(-1, 3)
        if "crystal" in units and out.cell is not None:
            pos = pos @ out.cell
        elif "bohr" in units:
            pos = pos * BOHR
        elif "alat" in units:
            pos = pos * (alat or (np.linalg.norm(out.cell[0]) if out.cell is not None else 1.0))
        out.labels, out.positions, out.fixed = labels, pos, np.array(fixed, bool)
    header, lines = _block_lines(text, "K_POINTS")
    if header:
        mode = header.split()[1].strip("{}()").lower() if len(header.split()) > 1 else "tpiba"
        out.kpoints = {"mode": mode}
        if mode == "automatic" and lines:
            n = [int(x) for x in lines[0].split()[:6]]
            out.kpoints.update(grid=tuple(n[:3]), shift=tuple(n[3:6]) if len(n) >= 6 else (0, 0, 0))
    # other cards after K_POINTS (HUBBARD, OCCUPATIONS, CONSTRAINTS ...): kept as they are
    m = re.search(r"^\s*(HUBBARD|OCCUPATIONS|CONSTRAINTS|ATOMIC_VELOCITIES|ATOMIC_FORCES|ADDITIONAL_K_POINTS|"
                  r"SOLVENTS|TOTAL_CHARGE)\b.*", text, re.M | re.S)
    if m:
        rest = m.group(0)
        stop = re.search(r"^\s*(ATOMIC_SPECIES|ATOMIC_POSITIONS|K_POINTS|CELL_PARAMETERS)\b", rest, re.M)
        out.cards = (rest[:stop.start()] if stop else rest).strip()
    return out


# --------------------------------------------------------------------------------------------
# Previous runs
# --------------------------------------------------------------------------------------------

@dataclass
class RunInfo:
    directory: str
    input_path: str = ""
    output_path: str = ""
    prefix: str = "pwscf"
    outdir: str = "./"                  # as written in the input
    outdir_abs: str = ""
    calculation: str = "scf"
    status: str = "unknown"             # 'complete', 'stopped' (clean stop: restartable), 'crashed', 'error',
    #                                     'running', 'unknown'
    message: str = ""
    n_steps: int = 0
    energy: Optional[float] = None      # eV, last converged
    converged: bool = False
    save_dir: str = ""
    has_density: bool = False
    has_wavefunctions: bool = False
    restartable: bool = False
    input: Optional[PwInput] = None
    last_labels: list = field(default_factory=list)
    last_positions: Optional[np.ndarray] = None
    last_cell: Optional[np.ndarray] = None
    last_fixed: Optional[np.ndarray] = None
    last_source: str = ""               # where the last geometry comes from

    def summary(self):
        status = {"complete": "finished", "stopped": "stopped cleanly (restartable)", "crashed": "interrupted / crashed",
                  "error": "stopped with an error", "running": "running", "unknown": "no output"}[self.status]
        text = f"{self.calculation}, prefix '{self.prefix}': {status}"
        if self.n_steps:
            text += f", {self.n_steps} ionic step{'s' if self.n_steps > 1 else ''}"
        if self.energy is not None:
            text += f", E = {self.energy:.6f} eV"
        if self.message:
            text += f" — {self.message}"
        return text


def find_files(path):
    """(input, output) files of a run folder (or of a given file)."""
    if os.path.isfile(path):
        directory = os.path.dirname(os.path.abspath(path))
        base = os.path.splitext(path)[0]
        if path.endswith((".pwo", ".out")) or "Program PWSCF" in _head(path, 5000):
            out = path
            inp = next((base + ext for ext in (".pwi", ".in") if os.path.isfile(base + ext)), "")
        else:
            inp = path
            out = next((base + ext for ext in (".pwo", ".out") if os.path.isfile(base + ext)), "")
        return inp, out
    inputs = sorted(glob.glob(os.path.join(path, "*.pwi")) + glob.glob(os.path.join(path, "*.in")),
                    key=os.path.getmtime)
    inputs = [p for p in inputs if "&control" in _head(p).lower() or "&system" in _head(p).lower()]
    outputs = sorted(glob.glob(os.path.join(path, "*.pwo")) + glob.glob(os.path.join(path, "*.out")),
                     key=os.path.getmtime)
    outputs = [p for p in outputs if "PWSCF" in _head(p, 3000)]
    for out in reversed(outputs):            # the newest output with its input
        base = os.path.splitext(out)[0]
        for ext in (".pwi", ".in"):
            if os.path.isfile(base + ext):
                return base + ext, out
    return (inputs[-1] if inputs else ""), (outputs[-1] if outputs else "")


def _head(path, n=20000):
    try:
        with open(path, errors="replace") as f:
            return f.read(n)
    except OSError:
        return ""


def last_geometry(output_text, cell=None):
    """(labels, positions Å, cell Å or None, fixed) of the last structure printed by pw.x (final coordinates of
    a relaxation, or the last ATOMIC_POSITIONS of an unfinished one), or None."""
    from snow.electronic.workflow import relaxed_blocks
    cell_block, pos_block = relaxed_blocks(output_text)
    if not pos_block:
        return None
    new_cell = None
    if cell_block:
        rows = [ln.split() for ln in cell_block.strip().splitlines()[1:4]]
        new_cell = np.array([[float(x) for x in r[:3]] for r in rows])
    use_cell = new_cell if new_cell is not None else (None if cell is None else np.asarray(cell, float))
    lines = pos_block.strip().splitlines()
    units = lines[0].lower()
    labels, pos, fixed = [], [], []
    for ln in lines[1:]:
        p = ln.split()
        labels.append(p[0])
        pos.append([float(x) for x in p[1:4]])
        fixed.append(len(p) >= 7 and all(x == "0" for x in p[4:7]))
    pos = np.array(pos, float)
    if "crystal" in units:
        if use_cell is None:
            return None
        pos = pos @ use_cell
    elif "bohr" in units:
        pos = pos * BOHR
    return labels, pos, new_cell, np.array(fixed, bool)


def inspect_run(path, running_seconds=120.0):
    """RunInfo of a run folder or file."""
    import time
    from snow.gui.core.qe_output import read_pw_output
    directory = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    info = RunInfo(directory=directory)
    info.input_path, info.output_path = find_files(path)
    if info.input_path:
        with open(info.input_path, errors="replace") as f:
            info.input = parse_pw_input(f.read())
        control = info.input.values.get("CONTROL", {})
        info.prefix = control.get("prefix") or "pwscf"
        info.outdir = control.get("outdir") or "./"
        info.calculation = control.get("calculation") or "scf"
    info.outdir_abs = os.path.normpath(os.path.join(directory, os.path.expanduser(info.outdir)))
    info.save_dir = os.path.join(info.outdir_abs, f"{info.prefix}.save")
    if os.path.isdir(info.save_dir):
        names = os.listdir(info.save_dir)
        info.has_density = any(n.startswith("charge-density") for n in names)
        info.has_wavefunctions = any(n.startswith("wfc") for n in names)
    text = ""
    if info.output_path:
        with open(info.output_path, errors="replace") as f:
            text = f.read()
    if not text:
        info.status = "unknown"
        if info.input is not None and info.input.positions is not None:
            info.last_labels, info.last_positions = info.input.labels, info.input.positions
            info.last_cell, info.last_fixed, info.last_source = info.input.cell, info.input.fixed, "input"
        return info
    try:
        out = read_pw_output(text)
    except Exception:
        out = None
    steps = [s for s in (out.steps if out else []) if s.scf_converged]
    info.n_steps = len(steps)
    if steps:
        info.energy = steps[-1].energy
    done = "JOB DONE" in text[-5000:]
    clean = bool(re.search(r"Maximum CPU time exceeded|Program stopped by user request|stopped by user", text))
    error = out is not None and out.status == "error"
    if error:
        info.status, info.message = "error", (out.error or "")[:200]
    elif clean:
        info.status, info.message = "stopped", "max_seconds reached or stopped on request"
    elif done:
        info.status = "complete"
    else:
        age = time.time() - os.path.getmtime(info.output_path)
        info.status = "running" if age < running_seconds else "crashed"
        info.message = "still being written" if info.status == "running" else "no 'JOB DONE': killed or crashed"
    if info.calculation in ("relax", "vc-relax"):
        info.converged = bool(re.search(r"bfgs converged|End of BFGS Geometry Optimization", text)) and \
            "The maximum number of steps has been reached" not in text
        if info.status == "complete" and not info.converged:
            info.message = "relaxation not converged (maximum number of steps)"
    else:
        info.converged = "convergence has been achieved" in text and "convergence NOT achieved" not in text
    restart_files = glob.glob(os.path.join(info.outdir_abs, f"{info.prefix}.restart*")) + \
        glob.glob(os.path.join(info.outdir_abs, f"{info.prefix}.bfgs"))
    info.restartable = info.status == "stopped" and os.path.isdir(info.save_dir) and bool(restart_files or
                                                                                            info.has_density)
    cell = info.input.cell if info.input is not None else None
    geo = last_geometry(text, cell)
    if geo is not None:
        info.last_labels, info.last_positions, new_cell, info.last_fixed = geo
        info.last_cell = new_cell if new_cell is not None else cell
        info.last_source = "final coordinates" if "End final coordinates" in text else "last ionic step"
    elif info.input is not None and info.input.positions is not None:
        info.last_labels, info.last_positions = info.input.labels, info.input.positions
        info.last_cell, info.last_fixed, info.last_source = cell, info.input.fixed, "input (no new geometry)"
    return info


def recent_runs(parents, limit=30):
    """Folders with pw.x outputs under the parents (one level, and nested run folders), newest first."""
    found = []
    for parent in parents:
        parent = os.path.expanduser(parent or "")
        if not os.path.isdir(parent):
            continue
        for d in os.listdir(parent):
            full = os.path.join(parent, d)
            if os.path.isdir(full) and (glob.glob(os.path.join(full, "*.pwo")) or
                                        glob.glob(os.path.join(full, "*.pwi"))):
                found.append(full)
    found = sorted(set(found), key=lambda p: -os.path.getmtime(p))
    return found[:limit]


# --------------------------------------------------------------------------------------------
# Safety of outdir
# --------------------------------------------------------------------------------------------

def saved_structure(save_dir):
    """(nat, species names) of the data-file-schema.xml of a save folder, or None."""
    path = os.path.join(save_dir, "data-file-schema.xml")
    if not os.path.isfile(path):
        return None
    text = _head(path, 2_000_000)
    m = re.search(r'<atomic_structure[^>]*nat="(\d+)"', text)
    names = re.findall(r'<atom name="([^"]+)"', text.split("</atomic_positions>")[0])
    return (int(m.group(1)) if m else len(names)), [element_of(n) for n in names]


def outdir_conflict(run_directory, outdir, prefix, elements):
    """A warning if outdir (relative to the run directory) already holds restart data of another prefix or of a
    different structure ('' if safe)."""
    path = os.path.normpath(os.path.join(run_directory, os.path.expanduser(outdir or "./")))
    if not os.path.isdir(path):
        return ""
    saves = [d[:-5] for d in os.listdir(path) if d.endswith(".save")]
    elements = [str(e) for e in elements]
    if prefix in saves:
        saved = saved_structure(os.path.join(path, f"{prefix}.save"))
        if saved and (saved[0] != len(elements) or (saved[1] and saved[1] != elements)):
            return (f"{path}/{prefix}.save belongs to a different structure ({saved[0]} atoms): pw.x would "
                    "overwrite it (or read it with startingpot/startingwfc = 'file' or restart_mode = 'restart')")
        return ""
    others = [s for s in saves if s != prefix]
    if others:
        return (f"{path} already holds the data of prefix {', '.join(repr(s) for s in others[:3])}: a different "
                "prefix there is safe, but keep separate outdirs to avoid confusion")
    return ""


def copy_save(source_save, destination_outdir, prefix, wavefunctions=True):
    """Copy the save folder of a previous run into a new outdir as <prefix>.save (charge density and, if asked,
    wavefunctions), so that startingpot/startingwfc = 'file' read it without touching the old run."""
    import shutil
    dest = os.path.join(destination_outdir, f"{prefix}.save")
    os.makedirs(dest, exist_ok=True)
    for name in os.listdir(source_save):
        src = os.path.join(source_save, name)
        if os.path.isdir(src) or (name.startswith("wfc") and not wavefunctions):
            continue
        shutil.copy2(src, os.path.join(dest, name))
    return dest


def backup(path):
    """Rename an existing file to path.1, path.2, … (keeps the output of the run being continued)."""
    if not os.path.exists(path):
        return ""
    k = 1
    while os.path.exists(f"{path}.{k}"):
        k += 1
    os.replace(path, f"{path}.{k}")
    return f"{path}.{k}"
