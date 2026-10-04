"""Reader of GPAW text outputs (the `txt` file), in the tabular format of GPAW ≥ 24 and the classic one.

Every SCF cycle is a step with the geometry printed before it, its energy ('Extrapolated', i.e. ASE's potential
energy, relative to the reference atoms as GPAW reports it), forces, stress, magnetic moment and the history of
the SCF iterations (log10 of the density change).
"""

import re

import numpy as np

from snow.gui.core.run_output import RunOutput, RunStep

_FLOAT = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
EV_A3_TO_KBAR = 1602.1766208


def _floats(text):
    return [float(x) for x in re.findall(_FLOAT, text)]


def _table_rows(lines, i):
    """Rows of a markdown-like table starting after line i: lists of cell strings."""
    rows = []
    j = i + 1
    while j < len(lines) and not lines[j].lstrip().startswith("|"):
        j += 1
        if j - i > 3:
            return rows, i
    while j < len(lines) and lines[j].lstrip().startswith("|"):
        cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
        if not all(set(c) <= set("-:") for c in cells):
            rows.append(cells)
        j += 1
    return rows[1:] if rows else rows, j   # first row is the header


def read_gpaw_output(path: str) -> RunOutput:
    with open(path, "r", errors="replace") as f:
        lines = f.read().splitlines()
    out = RunOutput(steps=[], code="GPAW", scf_label="Density change (10^log10 dens)")
    elements, positions, cell, pbc = [], None, None, None
    pending_e, pending_acc, pending = [], [], {}
    converged = None
    after_energy = False   # magnetic moment and Fermi level are printed after the energy of their step

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        m = re.search(r"\|/\\\|\s*-\s*([\d.]+\w*)", line) or re.search(r"^\s*\|.*\|\s*-\s*(\d+\.\d+\.\d+)", line)
        if m and not out.version:
            out.version = m.group(1)
        # --- new tabular format ---------------------------------------------------------------------
        if s.startswith("Unit cell") and "#" in s:
            rows, j = _table_rows(lines, i)
            if len(rows) >= 3:
                pbc = tuple(r[0].lower().startswith("y") for r in rows[:3])
                cell = np.array([[float(x) for x in r[1:4]] for r in rows[:3]])
            i = j
            continue
        if s.startswith("Atoms") and "#" in s:
            rows, j = _table_rows(lines, i)
            if rows:
                elements = [r[1] for r in rows]
                positions = np.array([[float(x) for x in r[2:5]] for r in rows])
            i = j
            continue
        if s.startswith("|iter:") or s.startswith("iter:"):
            after_energy = False
        if s.startswith("|iter:"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            try:
                pending_e.append(float(cells[2].rstrip("c")))
                dens = cells[4].rstrip("c") if len(cells) > 4 else ""
                eig = cells[3].rstrip("c")
                pending_acc.append(10 ** float(dens or eig))
            except (ValueError, IndexError):
                pass
        elif s.startswith("Forces") and "#" in s and out.steps:
            rows, j = _table_rows(lines, i)
            if rows:
                out.steps[-1].forces = np.array([[float(x.split("#")[0]) for x in r[:3]] for r in rows])
            i = j
            continue
        elif s.startswith("Stress tensor") and "#" in s and out.steps:
            rows, j = _table_rows(lines, i)
            if len(rows) >= 3:
                stress = np.array([[float(x) for x in r[:3]] for r in rows[:3]]) * EV_A3_TO_KBAR
                out.steps[-1].stress = stress
                out.steps[-1].pressure = float(-np.trace(stress) / 3)
            i = j
            continue
        # --- classic format -------------------------------------------------------------------------
        elif s.startswith("Positions:"):
            elements, pos = [], []
            for ln in lines[i + 1:]:
                parts = ln.split()
                if len(parts) < 5 or not parts[0].isdigit():
                    break
                elements.append(parts[1])
                pos.append([float(x) for x in parts[2:5]])
            positions = np.array(pos)
        elif s.startswith("Unit cell:"):
            vec, flags = [], []
            for ln in lines[i + 1:i + 6]:
                if "axis:" in ln:
                    parts = ln.split(":")[1].split()
                    flags.append(parts[0].lower().startswith("y"))
                    vec.append([float(x) for x in parts[1:4]])
            if len(vec) == 3:
                cell, pbc = np.array(vec), tuple(flags)
        elif s.startswith("iter:"):
            parts = s.split()
            try:
                pending_e.append(float(parts[3].rstrip("c")))
                logs = [p.rstrip("c") for p in parts[4:6]]
                pending_acc.append(10 ** float(logs[1] if len(logs) > 1 else logs[0]))
            except (ValueError, IndexError):
                pass
        elif s.startswith("Forces in eV/Ang:") and out.steps:
            forces = []
            for ln in lines[i + 1:]:
                parts = ln.split()
                if len(parts) < 5 or not parts[0].isdigit():
                    break
                forces.append([float(x) for x in parts[2:5]])
            if forces:
                out.steps[-1].forces = np.array(forces)
        # --- common lines ---------------------------------------------------------------------------
        elif s.startswith("Converged after") or s.startswith("Converged in"):
            converged = True
        elif s.startswith("Did not converge") or "did not converge" in s.lower():
            converged = False
            out.messages.append(s)
        elif s.startswith("Fermi level") or s.startswith("Total magnetic moment"):
            values = _floats(s.split(":", 1)[1])
            key = "fermi" if s.startswith("Fermi") else "magnetization"
            value = float(np.mean(values)) if key == "fermi" and values else (values[-1] if values else None)
            if value is not None:
                if after_energy and out.steps:
                    setattr(out.steps[-1], key, value)
                else:
                    pending[key] = value
        elif s.startswith("Extrapolated:"):
            energy = _floats(s)[0]
            step = RunStep(list(elements), None if positions is None else positions.copy(),
                           None if cell is None else cell.copy(), energy=energy,
                           scf_energies=list(pending_e), scf_accuracy=list(pending_acc),
                           scf_converged=converged if converged is not None else True, **pending)
            free = next((_floats(lines[k])[0] for k in range(i - 1, max(i - 4, 0), -1)
                         if lines[k].strip().startswith("Free energy:")), None)
            if free is not None:
                step.extra["Free energy (eV)"] = free
            out.steps.append(step)
            pending_e, pending_acc, pending, converged = [], [], {}, None
            after_energy = True
        i += 1

    # the txt file does not say whether ASE ran an optimization or MD
    out.calculation = "multi-step" if len(out.steps) > 1 else "scf"
    finished = any(ln.strip().lower().startswith(("timing:", "memory usage")) for ln in lines[-80:])
    out.status = "done" if out.steps and finished else "running"
    if pending_e:
        out.pending_scf = list(zip(pending_e, pending_acc))
    out.pbc = pbc
    out.steps = [st for st in out.steps if st.positions is not None]
    return out
