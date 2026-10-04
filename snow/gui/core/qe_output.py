"""Reader of Quantum ESPRESSO pw.x output files (scf, relax, vc-relax, md, also while they are running).

Every ionic step (each converged SCF, marked by '!' in the output) becomes a `QEStep` with the geometry it
was computed for, its energy, forces, stress, magnetization and the history of the SCF iterations.
Units: energies in eV, forces in eV/Å, positions and cells in Å, stress in kbar.
"""

import re

import numpy as np

from snow.gui.core.run_output import RunOutput, RunStep

# CODATA 2018 values, as used by Quantum ESPRESSO 7.x (ASE's reader uses CODATA 2006: ~1e-7 relative difference)
BOHR = 0.529177210903          # Å
RY = 13.605693122994           # eV
RY_BOHR = RY / BOHR            # eV/Å

_FLOAT = r"[-+]?\d*\.?\d+(?:[eEdD][-+]?\d+)?"


QEStep = RunStep    # backwards compatible names
QEOutput = RunOutput


def _floats(text):
    return [float(x.replace("d", "e").replace("D", "e")) for x in re.findall(_FLOAT, text)]


def _element(label):
    """Chemical symbol from a QE species label (e.g. 'Fe1' -> 'Fe', 'O_up' -> 'O')."""
    match = re.match(r"([A-Za-z]{1,2})", label)
    if not match:
        return label
    sym = match.group(1)
    return sym[0].upper() + (sym[1:].lower() if len(sym) > 1 and sym[1].islower() else "")


def read_pw_output(source) -> QEOutput:
    """Parse a pw.x output given as a file path or as its text."""
    if "\n" not in source and len(source) < 4096:
        with open(source, "r", errors="replace") as f:
            text = f.read()
    else:
        text = source
    lines = text.splitlines()
    out = QEOutput(steps=[])

    alat = None             # bohr
    cell = None             # Å
    elements, positions, fixed = [], None, None
    pending_energy, pending_acc = [], []
    pending = {}            # fermi, magnetization seen during the current SCF
    after_bang = False
    seen_md = seen_bfgs = seen_cell = False

    def new_step(energy_ry, converged):
        step = QEStep(list(elements), None if positions is None else positions.copy(),
                      None if cell is None else cell.copy(), None if fixed is None else fixed.copy(),
                      energy=energy_ry * RY, scf_energies=list(pending_energy), scf_accuracy=list(pending_acc),
                      scf_converged=converged, **pending)
        out.steps.append(step)
        pending_energy.clear()
        pending_acc.clear()
        pending.clear()
        return step

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()

        if s.startswith("Program PWSCF"):
            m = re.search(r"v\.([\w.]+)", s)
            out.version = m.group(1) if m else ""
        elif s.startswith("lattice parameter (alat)"):
            alat = _floats(s)[0]
        elif s.startswith("crystal axes: (cart. coord. in units of alat)") and alat:
            cell = np.array([_floats(lines[i + k].split("=")[1])[:3] for k in (1, 2, 3)]) * alat * BOHR
            i += 3
        elif "positions (alat units)" in s and alat:
            labels, pos = [], []
            j = i + 1
            while j < n and "tau(" in lines[j]:
                parts = lines[j].split()
                labels.append(parts[1])
                pos.append(_floats(lines[j].split("=")[1])[:3])
                j += 1
            elements = [_element(lb) for lb in labels]
            positions = np.array(pos) * alat * BOHR
            fixed = None
            i = j - 1
        elif s.startswith("CELL_PARAMETERS"):
            m = re.search(r"alat\s*=\s*(" + _FLOAT + ")", s)
            vectors = np.array([_floats(lines[i + k])[:3] for k in (1, 2, 3)])
            if m:
                alat = float(m.group(1))
                cell = vectors * alat * BOHR
            elif "bohr" in s.lower():
                cell = vectors * BOHR
            else:
                cell = vectors
            seen_cell = True
            i += 3
        elif s.startswith("ATOMIC_POSITIONS"):
            units = s.lower()
            labels, pos, fix = [], [], []
            j = i + 1
            while j < n:
                parts = lines[j].split()
                if len(parts) < 4 or not re.match(r"^[A-Za-z]", parts[0]) or parts[0] == "End":
                    break
                try:
                    xyz = [float(v) for v in parts[1:4]]
                except ValueError:
                    break
                labels.append(parts[0])
                pos.append(xyz)
                fix.append(len(parts) >= 7 and all(v == "0" for v in parts[4:7]))
                j += 1
            pos = np.array(pos, float)
            if "crystal" in units and cell is not None:
                pos = pos @ cell
            elif "bohr" in units:
                pos = pos * BOHR
            elif "alat" in units and alat:
                pos = pos * alat * BOHR
            elements = [_element(lb) for lb in labels]
            positions = pos
            fixed = np.array(fix, bool)
            i = j - 1
        elif s.startswith("iteration #"):
            after_bang = False
        elif s.startswith("total energy") and "=" in s and not s.startswith("total energy is"):
            pending_energy.append(_floats(s.split("=")[1])[0] * RY)
        elif s.startswith("estimated scf accuracy"):
            value = _floats(s.split("<")[1])[0] * RY
            if after_bang and out.steps:
                out.steps[-1].scf_accuracy.append(value)  # last iteration, printed after the '!' energy
            else:
                pending_acc.append(value)
        elif s.startswith("the Fermi energy is"):
            pending["fermi"] = _floats(s)[0]
        elif s.startswith("the spin up/dw Fermi energies are"):
            pending["fermi"] = float(np.mean(_floats(s)[:2]))
        elif s.startswith("total magnetization"):
            value = _floats(s.split("=")[1])[0]
            if after_bang and out.steps:
                out.steps[-1].magnetization = value
            else:
                pending["magnetization"] = value
        elif s.startswith("absolute magnetization"):
            value = _floats(s.split("=")[1])[0]
            if after_bang and out.steps:
                out.steps[-1].abs_magnetization = value
            else:
                pending["abs_magnetization"] = value
        elif line.startswith("!") and "total energy" in line:
            energy = _floats(line.split("=")[1])[0]
            new_step(energy, True).scf_energies.append(energy * RY)
            after_bang = True
        elif s.startswith("convergence has been achieved") and out.steps:
            out.steps[-1].scf_converged = True
        elif s.startswith("convergence NOT achieved"):
            if pending_energy:
                new_step(pending_energy[-1] / RY, False)
            elif out.steps:
                out.steps[-1].scf_converged = False
            out.messages.append(s)
        elif s.startswith("Forces acting on atoms") and out.steps:
            forces = []
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            while j < n and re.match(r"\s*atom\s+\d+\s+type\s+\d+\s+force\s*=", lines[j]):
                forces.append(_floats(lines[j].split("=")[1])[:3])
                j += 1
            if forces:
                out.steps[-1].forces = np.array(forces) * RY_BOHR
            i = j - 1
        elif s.startswith("Total force =") and out.steps:
            out.steps[-1].total_force = _floats(s.split("=")[1])[0] * RY_BOHR
        elif "total   stress" in s and out.steps:
            m = re.search(r"P=\s*(" + _FLOAT + ")", s)
            out.steps[-1].pressure = float(m.group(1)) if m else None
            out.steps[-1].stress = np.array([_floats(lines[i + k])[3:6] for k in (1, 2, 3)])
            i += 3
        elif s.startswith("Molecular Dynamics Calculation"):
            seen_md = True
        elif s.startswith("BFGS Geometry Optimization"):
            seen_bfgs = True
        elif s.startswith("time      =") and out.steps:
            out.steps[-1].time = _floats(s)[0]
        elif s.startswith("temperature") and "=" in s and out.steps:
            out.steps[-1].temperature = _floats(s.split("=")[1])[0]
        elif s.startswith("Ekin + Etot (const)") and out.steps:
            out.steps[-1].ekin_etot = _floats(s.split("=")[1])[0] * RY
        elif (s.startswith("bfgs converged") or s.startswith("The maximum number of steps")
              or s.startswith("End of BFGS") or s.startswith("End of molecular dynamics")
              or s.startswith("The maximum number of steps has been reached")):
            out.messages.append(s)
        elif s.startswith("%%%%%%%%"):
            j = i + 1
            msg = []
            while j < n and not lines[j].strip().startswith("%%%%%%%%"):
                if lines[j].strip():
                    msg.append(lines[j].strip())
                j += 1
            out.error = " ".join(msg)
            out.status = "error"
            i = j
        elif s.startswith("PWSCF") and "WALL" in s:
            out.wall_time = s.split(":", 1)[1].split("CPU")[-1].replace("WALL", "").strip()
        elif s.startswith("JOB DONE"):
            if out.status != "error":
                out.status = "done"
        i += 1

    out.calculation = ("vc-md" if seen_md and seen_cell else "md" if seen_md else
                       "vc-relax" if seen_bfgs and seen_cell else "relax" if seen_bfgs else "scf")
    out.pending_scf = list(zip(pending_energy, pending_acc))
    if not out.steps and positions is not None:
        # nothing converged yet (or nscf/bands): show the initial structure with the SCF in progress
        step = QEStep(list(elements), positions.copy(), None if cell is None else cell.copy(),
                      scf_energies=list(pending_energy), scf_accuracy=list(pending_acc), scf_converged=False)
        out.steps.append(step)
    return out
