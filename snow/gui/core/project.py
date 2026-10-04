"""Project folders: the structures, runs, results, sessions and pipelines of a directory tree, with the code and
status of every run detected from its files, and user tags and notes kept in `.pysnow_project.json`."""

import glob
import json
import os
import re
import time
from dataclasses import dataclass, field

STRUCTURE_EXT = (".xyz", ".extxyz", ".cif", ".vasp", ".pdb", ".data", ".lmp", ".dump", ".lammpstrj", ".cube",
                 ".xsf", ".traj")
NOTES_FILE = ".pysnow_project.json"
SKIP_DIRS = {"out", "__pycache__", ".git", ".ipynb_checkpoints"}
RESULT_KINDS = ("workflow.json", "convergence.json", "gcmc.json", "eos.json", "vib.json", "phonons.json",
                "neb.json", "adsorption.json")


@dataclass
class Item:
    kind: str                     # 'run', 'structure', 'session', 'pipeline', 'results'
    path: str
    name: str
    code: str = ""
    status: str = ""              # runs: finished, failed, stopped, running?, incomplete
    modified: float = 0.0
    main: str = ""                # file to open (output, trajectory)
    results: str = ""             # results JSON of a run, if any
    info: str = ""
    tags: list = field(default_factory=list)
    note: str = ""


def _read_tail(path, size=20000):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            n = f.tell()
            f.seek(max(0, n - size))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _newest(paths):
    paths = [p for p in paths if os.path.isfile(p)]
    return max(paths, key=os.path.getmtime) if paths else ""


def run_info(folder):
    """(code, status, main file, results file, info) of a run folder, or None if it is not a run."""
    f = lambda pattern: sorted(glob.glob(os.path.join(glob.escape(folder), pattern)))      # noqa: E731
    results = next((os.path.join(folder, r) for r in RESULT_KINDS if os.path.isfile(os.path.join(folder, r))), "")
    files = os.listdir(folder)
    newest_time = max((os.path.getmtime(os.path.join(folder, x)) for x in files), default=0)
    recent = time.time() - newest_time < 120
    code, main, text = "", "", ""
    if f("*.pwo") or f("*.pwi"):
        code = "Quantum ESPRESSO"
        outs = f("*.pwo") + f("*.out")
        main = _newest(outs) or (f("*.pwi") or [""])[0]
        text = _read_tail(main) if main else ""
        done = "JOB DONE" in text
        failed = os.path.isfile(os.path.join(folder, "CRASH")) or "%%%%%%%%" in text
        if os.path.isfile(os.path.join(folder, "workflow.py")):
            code = "QE workflow"
        elif os.path.isfile(os.path.join(folder, "scan.py")):
            code = "QE convergence"
    elif os.path.isfile(os.path.join(folder, "in.lammps")):
        code = "LAMMPS"
        main = _newest(f("*.lammpstrj") + f("*.dump")) or os.path.join(folder, "log.lammps")
        text = _read_tail(os.path.join(folder, "log.lammps"))
        done = "Total wall time" in text
        failed = "ERROR" in text
    elif f("*.fdf"):
        code = "SIESTA"
        main = _newest(f("*.out")) or f("*.fdf")[0]
        text = _read_tail(main)
        done = "Job completed" in text or os.path.isfile(os.path.join(folder, "0_NORMAL_EXIT"))
        failed = "Stopping Program" in text and not done
    elif f("*.py") and (f("*.extxyz") or f("*.log") or f("*.txt") or results):
        scripts = [os.path.basename(p) for p in f("*.py")]
        code = "GPAW" if any("gpaw" in s for s in scripts) else "ML / ASE" if not results.endswith(
            ("gcmc.json", "workflow.json", "convergence.json")) else ""
        if results.endswith("gcmc.json") or "gcmc.py" in scripts:
            code = "GCMC"
        elif "workflow.py" in scripts:
            code = "QE workflow"
        elif "scan.py" in scripts:
            code = "QE convergence"
        logs = f("*.log") + f("*.txt")
        log = _newest(logs)
        text = _read_tail(log) if log else ""
        main = _newest(f("*.extxyz")) or log
        done = bool(results) and ("finished" in text.lower() or "Final energy" in text or not log) or \
            "Final energy" in text or "Workflow finished" in text or "Scan finished" in text
        failed = "Traceback" in text or ("Error" in text and not done)
        if code == "GPAW":
            gpaw_txt = _read_tail(os.path.join(folder, "gpaw.txt"))
            done = done or "Total:" in gpaw_txt or os.path.isfile(os.path.join(folder, "relaxed.xyz"))
            main = _newest(f("*.traj") + f("relaxed.xyz")) or main
    else:
        return None
    if "Stopped on request" in text:
        status = "stopped"
    elif done and not failed:
        status = "finished"
    elif failed:
        status = "failed"
    elif recent:
        status = "running?"
    else:
        status = "incomplete"
    info = ""
    m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+) Ry", text)
    if m:
        info = f"E = {float(m[-1]) * 13.605693122994:.4f} eV"
    m = re.findall(r"Final energy:\s*([-\d.]+) eV", text)
    if m and not info:
        info = f"E = {float(m[-1]):.4f} eV"
    return code, status, main, results, info


def scan(root, max_depth=4):
    """Items of a project folder (runs are not descended into)."""
    root = os.path.abspath(os.path.expanduser(root))
    notes = load_notes(root)
    items = []

    def add(item):
        rel = os.path.relpath(item.path, root)
        meta = notes.get(rel, {})
        item.tags, item.note = list(meta.get("tags", [])), meta.get("note", "")
        items.append(item)

    def walk(folder, depth):
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name)
        except OSError:
            return
        for e in entries:
            if e.name.startswith(".") or e.name in SKIP_DIRS:
                continue
            if e.is_dir():
                info = run_info(e.path)
                if info is not None:
                    code, status, main, results, text = info
                    add(Item("run", e.path, e.name, code, status, os.path.getmtime(e.path), main, results, text))
                elif depth < max_depth:
                    walk(e.path, depth + 1)
                continue
            low = e.name.lower()
            mtime = e.stat().st_mtime
            if low.endswith(".snow"):
                add(Item("session", e.path, e.name, modified=mtime, main=e.path))
            elif low.endswith(".json") and not low.endswith(".ref.json") and low != NOTES_FILE:
                kind = _json_kind(e.path)
                if kind:
                    add(Item(kind, e.path, e.name, modified=mtime, main=e.path))
            elif low.endswith(STRUCTURE_EXT) or e.name in ("POSCAR", "CONTCAR") or e.name.startswith(("CHGCAR",
                                                                                                         "LOCPOT")):
                add(Item("structure", e.path, e.name, modified=mtime, main=e.path))
    walk(root, 0)
    return items


def _json_kind(path):
    try:
        if os.path.getsize(path) > 50e6:
            return ""
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    if "pysnow_results" in data:
        return "results"
    if "snow_gui_pipeline" in data:
        return "pipeline"
    if "pipeline" in data and "camera" in data:
        return "session"
    return ""


def load_notes(root):
    try:
        with open(os.path.join(root, NOTES_FILE)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_note(root, path, tags=None, note=None):
    """Store tags and/or a note of an item (path relative to the project root in the notes file)."""
    notes = load_notes(root)
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    entry = notes.setdefault(rel, {})
    if tags is not None:
        entry["tags"] = sorted({t.strip() for t in tags if t.strip()})
    if note is not None:
        entry["note"] = note
    if not entry.get("tags") and not entry.get("note"):
        notes.pop(rel, None)
    with open(os.path.join(root, NOTES_FILE), "w") as f:
        json.dump(notes, f, indent=1)


CODE_ALIASES = {"Quantum ESPRESSO": "qe pw", "QE workflow": "qe workflow", "QE convergence": "qe convergence",
                "ML / ASE": "ml ase mace", "LAMMPS": "lammps lmp", "SIESTA": "siesta", "GPAW": "gpaw",
                "GCMC": "gcmc"}


def matches(item, text):
    """Search: every word in the name, code, status, kind, tags or note (tag:x, status:x, code:x filters; codes
    also by short names: qe, ml, lmp...)."""
    code = f"{item.code} {CODE_ALIASES.get(item.code, '')}"
    hay = " ".join([item.name, code, item.status, item.kind, item.info, item.note] + item.tags).lower()
    for word in text.lower().split():
        if ":" in word:
            key, value = word.split(":", 1)
            field_value = {"tag": " ".join(item.tags), "status": item.status, "code": code,
                           "kind": item.kind}.get(key, hay).lower()
            if value not in field_value:
                return False
        elif word not in hay:
            return False
    return True
