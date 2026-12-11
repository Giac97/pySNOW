"""Running LAMMPS from the GUI: discovery of the executables, command line, and a run followed while it writes.

The input is the one of the LAMMPS generator with two extra lines: a `fix halt` that ends the run cleanly
(continuing the script, e.g. write_data) as soon as a file named STOP_FILE appears in the run directory.
The trajectory is read incrementally from the text dump, the thermo output from the log.
"""

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np

from snow.gui.core.lammps_output import DumpFollower, attach_thermo, make_step, read_lammps_log
from snow.gui.core.run_output import RunOutput

STOP_FILE = "STOP_SNOW"
NAMES = ("lmp", "lmp_serial", "lmp_mpi", "lmp_omp", "lammps")


@dataclass
class LammpsExecutable:
    path: str
    version: str = ""
    mpi: bool = False                 # compiled with MPI (not the serial STUBS)
    packages: list = field(default_factory=list)
    pair_styles: set = field(default_factory=set)
    error: str = ""

    @property
    def ok(self):
        return not self.error

    @property
    def openmp(self):
        return "OPENMP" in self.packages

    def label(self):
        if not self.ok:
            return f"{self.path}  (not working)"
        return f"{self.path}  (LAMMPS {self.version}, {'MPI' if self.mpi else 'serial'})"


def _section(text, title):
    """Words of a section of 'lmp -h' (e.g. 'Installed packages:' or '* Pair styles:')."""
    start = text.find(title)
    if start < 0:
        return []
    words = []
    for line in text[start + len(title):].splitlines()[1:]:
        if line.startswith("*") or (line and not line[0].isspace() and line.rstrip().endswith(":")):
            break
        words += line.split()
    return words


def probe(path, timeout=30.0) -> LammpsExecutable:
    """Run 'lmp -h' to check that an executable works and read its version, MPI support, packages and pair
    styles."""
    exe = LammpsExecutable(path)
    try:
        result = subprocess.run([path, "-h"], capture_output=True, text=True, timeout=timeout,
                                stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as err:
        exe.error = f"{type(err).__name__}: {err}"
        return exe
    text = result.stdout + result.stderr
    m = re.search(r"Large-scale Atomic/Molecular Massively Parallel Simulator - (.+)", text)
    if not m:
        exe.error = (text.strip().splitlines() or ["no output"])[-1][:300]
        return exe
    exe.version = m.group(1).strip()
    exe.mpi = "MPI STUBS" not in text
    exe.packages = _section(text, "Installed packages:")
    exe.pair_styles = set(_section(text, "* Pair styles:"))
    return exe


def candidate_paths(extra=()) -> list:
    """Executables named lmp, lmp_serial, … in PATH and in the conda/mamba environments of the user."""
    paths = [p for p in extra if p]
    for name in NAMES:
        found = shutil.which(name)
        if found:
            paths.append(found)
    home = os.path.expanduser("~")
    roots = [os.environ.get("CONDA_PREFIX", "")]
    for base in ("miniconda3", "anaconda3", "miniforge3", "mambaforge", ".conda", ".local/share/mamba", "micromamba"):
        roots += [os.path.join(home, base)] + sorted(glob.glob(os.path.join(home, base, "envs", "*")))
    for root in roots:
        for name in NAMES:
            path = os.path.join(root, "bin", name)
            if root and os.path.isfile(path) and os.access(path, os.X_OK):
                paths.append(path)
    unique = {}
    for p in paths:                      # the same program under several names (e.g. lmp -> lmp_serial)
        unique.setdefault(os.path.realpath(p), p)
    return list(unique.values())


def find_executables(extra=()) -> list:
    """Probed executables, the working ones first."""
    from snow.gui.core.runners import in_own_env
    found = [probe(p) for p in candidate_paths(extra)]
    return sorted(found, key=lambda e: (not e.ok, not in_own_env(e.path)))   # pySNOW's own installation first


def find_mpirun(executable: str):
    """mpirun of the same installation (same bin directory), otherwise the one in PATH."""
    local = os.path.join(os.path.dirname(executable), "mpirun")
    if os.path.isfile(local) and os.access(local, os.X_OK):
        return local
    return shutil.which("mpirun") or shutil.which("mpiexec")


def command(executable: LammpsExecutable, input_name="in.lammps", ranks=1, threads=1, mpirun=None):
    """(argv, environment changes) to run an input file."""
    argv = [executable.path, "-in", input_name, "-log", "log.lammps", "-nocite"]
    env = {"OMP_NUM_THREADS": str(max(1, int(threads)))}
    if threads > 1 and executable.openmp:
        argv += ["-sf", "omp", "-pk", "omp", str(int(threads))]
    if ranks > 1:
        if not executable.mpi:
            raise ValueError("This LAMMPS executable is serial: use 1 MPI process (or an MPI build)")
        mpirun = mpirun or find_mpirun(executable.path)
        if not mpirun:
            raise ValueError("mpirun not found: use 1 MPI process")
        argv = [mpirun, "-np", str(int(ranks))] + argv
    return argv, env


def live_script(script: str, every=10) -> str:
    """Input script with a clean stop when STOP_FILE appears (checked every `every` steps), before the first
    thermo/run command."""
    stop = [f"variable        snow_stop equal is_file({STOP_FILE})",
            f"fix             snow_halt all halt {every} v_snow_stop > 0 error soft",
            ""]
    lines = script.splitlines()
    for k, line in enumerate(lines):
        if re.match(r"^\s*(thermo_style|thermo|run|minimize)\b", line):
            return "\n".join(lines[:k] + ["# pySNOW: stop cleanly when the file " + STOP_FILE + " exists"] + stop
                             + lines[k:]) + "\n"
    return script


class LiveLammpsRun:
    """A run in progress: `update()` appends the new frames of the dump and re-reads the thermo output."""

    fmt = "lammps-dump"

    def __init__(self, directory, dump="trajectory.lammpstrj", log="log.lammps"):
        self.directory = directory
        self.dump_path = os.path.join(directory, dump)
        self.log_path = os.path.join(directory, log)
        self.follower = DumpFollower(self.dump_path)
        self.output = RunOutput(steps=[], code="LAMMPS", scf_label="", status="running")
        self.output.extra_files = [self.dump_path, self.log_path]
        self._missing_thermo = 0
        self._log_size = -1

    def update(self):
        """Read what was written since the last call; returns the number of new frames."""
        frames = self.follower.read_new()
        out = self.output
        for fr in frames:
            out.steps.append(make_step(fr))
        if frames and out.pbc is None:
            out.pbc = frames[0]["pbc"]
        size = os.path.getsize(self.log_path) if os.path.isfile(self.log_path) else -1
        if size != self._log_size or frames:
            self._log_size = size
            if size >= 0:
                info = read_lammps_log(self.log_path)
                thermo = info["thermo"]
                self._missing_thermo = attach_thermo(out.steps, thermo, self._missing_thermo)
                out.version = info["version"]
                out.error = info["error"]
                out.messages = list(info["messages"])
                if info["status"] == "error":
                    out.status = "error"
                out.calculation = "minimize" if info["minimize"] and not info["run"] else "md" if info["run"] \
                    else "dump"
                out.series = {name: (thermo["Step"], values) for name, values in thermo.items()
                              if name != "Step" and "Step" in thermo and len(values) == len(thermo["Step"])}
        return len(frames)

    def finish(self, exit_code):
        """Final read once the process has ended."""
        self.update()
        if self.output.status != "error":
            self.output.status = "done" if exit_code == 0 else "error"
            if exit_code and not self.output.error:
                self.output.error = f"LAMMPS exited with code {exit_code}"

    @property
    def path(self):
        return self.dump_path

    @property
    def last_timestep(self):
        return self.output.steps[-1].extra["Timestep"] if self.output.steps else None

    def last_thermo(self):
        """{column: value} of the last thermo line."""
        return {name: float(y[-1]) for name, (x, y) in self.output.series.items() if len(y)
                and np.isfinite(y[-1])}
