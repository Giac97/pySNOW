"""Readers of LAMMPS outputs: dump trajectories and log files (thermo output), combined into a run.

Opening a dump looks for the log of the same run (log.lammps or *.log in the same directory); opening a log
follows its 'dump' commands to the trajectory. Each dumped frame is a step, with the thermo values of the same
timestep (metal units: energies in eV, pressure converted from bar to kbar).
"""

import glob
import os
import re

import numpy as np

from snow.gui.core.run_output import RunOutput, RunStep


def _box(bounds_line, rows):
    """(cell rows, origin, pbc) from an 'ITEM: BOX BOUNDS' header and its 3 lines (orthogonal or triclinic)."""
    flags = bounds_line.split()[-3:]
    pbc = tuple(f.startswith("p") for f in flags)
    values = [[float(x) for x in r.split()] for r in rows]
    if "xy" in bounds_line:
        (xlo_b, xhi_b, xy), (ylo_b, yhi_b, xz), (zlo, zhi, yz) = values
        xlo = xlo_b - min(0.0, xy, xz, xy + xz)
        xhi = xhi_b - max(0.0, xy, xz, xy + xz)
        ylo = ylo_b - min(0.0, yz)
        yhi = yhi_b - max(0.0, yz)
        cell = np.array([[xhi - xlo, 0, 0], [xy, yhi - ylo, 0], [xz, yz, zhi - zlo]])
        origin = np.array([xlo, ylo, zlo])
    else:
        (xlo, xhi), (ylo, yhi), (zlo, zhi) = [v[:2] for v in values]
        cell = np.diag([xhi - xlo, yhi - ylo, zhi - zlo])
        origin = np.array([xlo, ylo, zlo])
    return cell, origin, pbc


def parse_dump_lines(lines, start=0):
    """Frames of a text dump from `lines[start:]`, stopping before an incomplete frame.

    Returns (frames, consumed): the frames as dicts (step, elements, positions, cell, origin, pbc, forces,
    properties) and the index of the first line not used (the beginning of an incomplete frame, if any).
    """
    frames = []
    i = start
    while i < len(lines):
        if not lines[i].startswith("ITEM: TIMESTEP"):
            i += 1
            continue
        if i + 9 > len(lines):
            break
        try:
            n = int(lines[i + 3].split()[0])
        except (IndexError, ValueError):
            break
        if i + 9 + n > len(lines):
            break                                   # still being written
        frame = _parse_frame(lines, i, n)
        i += 9 + n
        if frame is not None:
            frames.append(frame)
    return frames, i


def _parse_frame(lines, i, n):
    step = int(lines[i + 1].split()[0])
    cell, origin, pbc = _box(lines[i + 4], lines[i + 5:i + 8])
    columns = lines[i + 8].split()[2:]
    rows = [lines[i + 9 + k].split() for k in range(n)]
    if not rows:
        return None
    col = {c: k for k, c in enumerate(columns)}
    order = np.argsort([int(r[col["id"]]) for r in rows]) if "id" in col else np.arange(n)
    rows = [rows[k] for k in order]

    def numeric(name):
        return np.array([float(r[col[name]]) for r in rows])

    if all(c in col for c in ("x", "y", "z")) or all(c in col for c in ("xu", "yu", "zu")):
        names = ("x", "y", "z") if "x" in col else ("xu", "yu", "zu")
        pos = np.column_stack([numeric(c) for c in names])
    elif all(c in col for c in ("xs", "ys", "zs")) or all(c in col for c in ("xsu", "ysu", "zsu")):
        names = ("xs", "ys", "zs") if "xs" in col else ("xsu", "ysu", "zsu")
        pos = origin + np.column_stack([numeric(c) for c in names]) @ cell
    else:
        raise ValueError(f"No positions in the dump columns {columns}")
    if "element" in col:
        elements = [r[col["element"]] for r in rows]
    elif "type" in col:
        elements = [r[col["type"]] for r in rows]
    else:
        elements = ["X"] * n
    forces = np.column_stack([numeric(c) for c in ("fx", "fy", "fz")]) if "fx" in col else None
    # image flags only complete wrapped positions: xu/xsu are already unwrapped
    wrapped = names[0] in ("x", "xs")
    images = np.column_stack([numeric(c) for c in ("ix", "iy", "iz")]).astype(int) \
        if wrapped and all(c in col for c in ("ix", "iy", "iz")) else None
    skip = {"id", "type", "element", "x", "y", "z", "xu", "yu", "zu", "xs", "ys", "zs", "xsu", "ysu", "zsu",
            "fx", "fy", "fz", "ix", "iy", "iz"}
    properties = {}
    for c in columns:
        if c not in skip:
            try:
                properties[c] = numeric(c)
            except ValueError:
                pass
    if images is not None:
        properties["Periodic image"] = images         # unwrapped position = position + image @ cell
    return {"step": step, "elements": elements, "positions": pos, "cell": cell, "origin": origin,
            "pbc": pbc, "forces": forces, "properties": properties}


def read_lammps_dump(path: str) -> list:
    """Frames of a text dump: dicts with step, elements, positions, cell, origin, pbc, forces, properties."""
    with open(path) as f:
        lines = f.read().splitlines()
    return parse_dump_lines(lines)[0]


class DumpFollower:
    """Reads the frames appended to a text dump since the previous call (for runs in progress)."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.pending = ""

    def read_new(self) -> list:
        if not os.path.isfile(self.path):
            return []
        size = os.path.getsize(self.path)
        if size < self.offset:            # the file was rewritten: start again
            self.offset, self.pending = 0, ""
        if size == self.offset:
            return []
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read(size - self.offset)
        self.offset = size
        text = self.pending + data.decode(errors="replace")
        lines = text.split("\n")
        tail = lines.pop()                     # partial last line ('' if the text ends with a newline)
        frames, consumed = parse_dump_lines(lines)
        # keep the incomplete frame and the partial last line for the next call
        self.pending = ("\n".join(lines[consumed:]) + "\n" if consumed < len(lines) else "") + tail
        return frames


def read_lammps_log(path: str) -> dict:
    """Thermo tables, commands and status of a LAMMPS log file."""
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    out = {"version": "", "thermo": {}, "dumps": [], "minimize": False, "run": False, "status": "running",
           "error": "", "messages": [], "timesteps": [], "units": "lj"}
    columns = None
    for line in lines:
        s = line.strip()
        if s.startswith("LAMMPS (") and not out["version"]:
            out["version"] = s[len("LAMMPS ("):].rstrip(")")
        elif re.match(r"^dump\s+\S+\s+\S+\s+(custom|atom|xyz)", s):
            parts = s.split()
            if parts[3] in ("custom", "atom"):
                out["dumps"].append(parts[5])
        elif re.match(r"^timestep\s+[-+.\deE]+\s*(#.*)?$", s):
            out["timesteps"].append(float(s.split()[1]))
        elif re.match(r"^units\s+\w+", s):
            out["units"] = s.split()[1]
        elif re.match(r"^kim[_ ]init\s+\S+\s+\w+", s):
            out["units"] = s.split()[-1] if s.startswith("kim_init") else s.split()[3]
        elif s.startswith("minimize"):
            out["minimize"] = True
        elif re.match(r"^run\s+\d+", s):
            out["run"] = True
        elif s.startswith("Step ") or s == "Step":
            columns = s.split()
            for c in columns:
                out["thermo"].setdefault(c, [])
        elif s.startswith("Loop time of") or s.startswith("ERROR") or s.startswith("WARNING: Lost atoms"):
            columns = None
            if s.startswith("ERROR"):
                out["status"], out["error"] = "error", s
        elif s.startswith("Stopping criterion"):
            out["messages"].append(s)
        elif s.startswith("Total wall time"):
            out["status"] = "done" if out["status"] != "error" else "error"
        elif columns is not None:
            parts = s.split()
            if len(parts) == len(columns):
                try:
                    values = [float(p) for p in parts]
                except ValueError:
                    columns = None
                    continue
                for c, v in zip(columns, values):
                    out["thermo"][c].append(v)
                n = len(out["thermo"]["Step"])
                for c in out["thermo"]:
                    if len(out["thermo"][c]) < n:  # columns missing in this block
                        out["thermo"][c].append(np.nan)
    out["thermo"] = {c: np.array(v) for c, v in out["thermo"].items()}
    return out


def _find_log(dump_path):
    d = os.path.dirname(os.path.abspath(dump_path))
    name = os.path.basename(dump_path)
    candidates = [os.path.join(d, "log.lammps")] + sorted(glob.glob(os.path.join(d, "*.log"))) + \
        sorted(glob.glob(os.path.join(d, "log.*")))
    for c in dict.fromkeys(candidates):
        if os.path.isfile(c):
            with open(c, errors="replace") as f:
                if name in f.read():
                    return c
    return os.path.join(d, "log.lammps") if os.path.isfile(os.path.join(d, "log.lammps")) else None


def make_step(frame) -> RunStep:
    step = RunStep(frame["elements"], frame["positions"], frame["cell"], forces=frame["forces"])
    step.extra["Timestep"] = frame["step"]
    step.extra["origin"] = frame["origin"]
    step.extra["properties"] = frame["properties"]
    return step


def attach_thermo(steps, thermo, start=0):
    """Energy, temperature, pressure and thermo columns of the steps (matched by timestep) from `start` on.

    Returns the index of the first step without thermo values (thermo may be printed after the dump)."""
    index = {}
    if "Step" in thermo:
        for k, st in enumerate(thermo["Step"]):
            index[int(st)] = k   # later rows (e.g. a following run) override
    first_missing = len(steps)
    for n, step in enumerate(steps[start:], start):
        k = index.get(step.extra["Timestep"])
        if k is None:
            first_missing = min(first_missing, n)
            continue

        def col(*names):
            for name in names:
                if name in thermo and np.isfinite(thermo[name][k]):
                    return float(thermo[name][k])
            return None
        step.energy = col("PotEng", "c_pe", "pe")
        step.temperature = col("Temp", "temp")
        press = col("Press", "press")
        step.pressure = press / 1000.0 if press is not None else None   # bar -> kbar (metal units)
        for name, values in thermo.items():
            if name not in ("Step",) and np.isfinite(values[k]):
                step.extra[name] = float(values[k])
    return first_missing


# time unit of the 'timestep' command in ps
_TIME_UNITS = {"metal": 1.0, "real": 1e-3, "electron": 1e-3 * 2.418884e-2, "si": 1e12, "cgs": 1e12, "micro": 1e6,
               "nano": 1e3}


def attach_time(steps, info):
    """Time (ps) of the steps = timestep number × the time step of the log (when a single one is used: with
    several 'timestep' commands the time is ambiguous and left out); a thermo 'Time' column takes precedence."""
    dts = set(info.get("timesteps", []))
    factor = _TIME_UNITS.get(info.get("units", "lj"))
    for step in steps:
        t = step.extra.get("Time")
        if t is not None and factor is not None:
            step.time = float(t) * factor
        elif len(dts) == 1 and factor is not None:
            step.time = step.extra["Timestep"] * next(iter(dts)) * factor
    if len(dts) == 1 and factor is not None:
        for step in steps:
            step.extra["Time step (ps)"] = next(iter(dts)) * factor


def read_lammps_run(path: str) -> RunOutput:
    """A run from a dump file (with its log, if found) or from a log file (with the dumps it wrote)."""
    with open(path, errors="replace") as f:
        first = f.readline()
    if first.startswith("ITEM:"):
        dump, log = path, _find_log(path)
    else:
        log = path
        info = read_lammps_log(path)
        d = os.path.dirname(os.path.abspath(path))
        dumps = [os.path.join(d, x) for x in info["dumps"] if os.path.isfile(os.path.join(d, x))]
        if not dumps:
            raise ValueError("The log does not reference a text dump with the atomic positions "
                             "(dump custom/atom): open the trajectory file instead")
        dump = dumps[0]
    frames = read_lammps_dump(dump)
    info = read_lammps_log(log) if log else {"thermo": {}, "status": "done", "version": "", "messages": [],
                                               "error": "", "minimize": False, "run": False}
    thermo = info["thermo"]
    out = RunOutput(steps=[], code="LAMMPS", scf_label="", version=info["version"], status=info["status"],
                    error=info["error"], messages=list(info["messages"]))
    out.calculation = "minimize" if info["minimize"] and not info["run"] else "md" if info["run"] else "dump"
    out.steps = [make_step(fr) for fr in frames]
    attach_thermo(out.steps, thermo)
    attach_time(out.steps, info)
    out.pbc = frames[0]["pbc"] if frames else None
    out.series = {name: (thermo["Step"], values) for name, values in thermo.items()
                  if name != "Step" and "Step" in thermo and len(values) == len(thermo["Step"])}
    out.extra_files = [p for p in (dump, log) if p]
    return out
