"""Conformer- and snapshot-averaged UV/Vis and ECD spectra.

* weights: Boltzmann factors of the conformer energies at a temperature (relaxed conformers) or equal weights (MD
  snapshots, which are already Boltzmann distributed);
* averaging of 'uvvis' blocks (snow.gui.core.xtb_tasks): stick spectra are merged with the oscillator and rotatory
  strengths scaled by the weights (exact, as the broadening is linear), continuous spectra (real-time TDDFT) are
  summed on a common energy grid;
* a script computing the xTB energy (optionally after a relaxation) and the sTDA-xTB spectrum of every conformer
  -> conformers.json, and the combination of existing result files (props.json, uvvis.json) into one.
"""

import json
import os
import re

import numpy as np

from snow.gui.core.fields import Field

KB_EV = 8.617333262e-5          # Boltzmann constant (eV/K)
KJ_MOL_PER_EV = 96.4853321
WEIGHTINGS = ["Boltzmann (relaxed conformers)", "equal (MD snapshots)"]


def weights(energies_ev, temperature=298.15, mode="Boltzmann", include=None):
    """Normalized weights of the conformers (excluded ones: 0)."""
    e = np.asarray(energies_ev, float)
    include = np.ones(len(e), bool) if include is None else np.asarray(include, bool)
    w = np.zeros(len(e))
    if not include.any():
        return w
    if mode.lower().startswith("equal") or temperature <= 0:
        w[include] = 1.0
    else:
        rel = e - e[include].min()
        w[include] = np.exp(-rel[include] / (KB_EV * temperature))
    return w / w.sum()


def average_uvvis(blocks, w):
    """One 'uvvis' block averaging the blocks with weights w (sticks merged, or continuous spectra summed)."""
    used = [(b, x) for b, x in zip(blocks, w) if x > 0 and b]
    if not used:
        raise ValueError("No conformer with a spectrum and a non-zero weight")
    continuous = [bool(b.get("continuous")) for b, _ in used]
    if any(continuous) and not all(continuous):
        raise ValueError("Cannot average stick spectra (sTDA, LR-TDDFT) with real-time TDDFT spectra")
    if all(continuous):
        grid = np.asarray(used[0][0]["energies_eV"], float)
        s = sum(x * np.interp(grid, b["energies_eV"], b["S_per_eV"]) for b, x in used)
        has_r = all(b.get("R_per_eV") is not None for b, _ in used)
        r = sum(x * np.interp(grid, b["energies_eV"], b["R_per_eV"]) for b, x in used) if has_r else None
        return {"continuous": True, "energies_eV": grid.tolist(), "S_per_eV": np.asarray(s).tolist(),
                "R_per_eV": None if r is None else np.asarray(r).tolist(),
                "sigma_eV": max(float(b.get("sigma_eV", 0)) for b, _ in used),
                "directions": used[0][0].get("directions", ["x", "y", "z"])}
    energies, f, rot = [], [], []
    has_r = all(b.get("rotatory_strengths") for b, _ in used)
    for b, x in used:
        energies += list(b["energies_eV"])
        f += [x * v for v in b["f_osc"]]
        if has_r:
            rot += [x * v for v in b["rotatory_strengths"]]
    order = np.argsort(energies)
    energies = np.asarray(energies)[order]
    out = {"energies_eV": energies.tolist(), "wavelengths_nm": (1239.84198 / energies).tolist(),
           "f_osc": np.asarray(f)[order].tolist()}
    if has_r:
        out["rotatory_strengths"] = np.asarray(rot)[order].tolist()
    return out


def conformer_entry(data, label=""):
    """{label, energy_eV, uvvis, elements, positions} of a result file's data (props.json of the xTB properties,
    uvvis.json of LR/RT-TDDFT), or None if it has no spectrum."""
    uv = data.get("uvvis")
    if not uv:
        return None
    energy = data.get("energy_eV", data.get("ground_energy_eV"))
    return {"label": label, "energy_eV": None if energy is None else float(energy), "uvvis": uv,
            "elements": data.get("elements"), "positions": data.get("positions"),
            "method": data.get("method", "")}


def combine_files(paths):
    """conformers.json data from existing result files (one conformer each)."""
    entries, methods = [], set()
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        entry = conformer_entry(data, os.path.basename(os.path.dirname(os.path.abspath(path))) or path)
        if entry is None:
            raise ValueError(f"{path} has no UV/Vis spectrum")
        entries.append(entry)
        methods.add(entry["method"])
    if len(methods) > 1:
        raise ValueError("The files come from different methods: " + ", ".join(sorted(methods)))
    missing = [e["label"] for e in entries if e["energy_eV"] is None]
    return {"pysnow_results": "conformers", "method": methods.pop() if methods else "", "temperature": 298.15,
            "weighting": WEIGHTINGS[0] if not missing else WEIGHTINGS[1], "conformers": entries,
            "sources": list(paths)}


# ============================================================================================
# Script: xTB energies and sTDA-xTB spectra of the conformers
# ============================================================================================

def conformer_fields():
    return [
        Field("relax", "bool", True, label="Relax every conformer (GFN2-xTB)",
              tooltip="On: Boltzmann weights of relaxed conformers. Off: single points (MD snapshots: use equal "
                      "weights)"),
        Field("fmax", "float", 0.03, label="Relaxation force threshold (eV/Å)", minimum=0.001, maximum=1.0,
              when=lambda v: v["relax"]),
        Field("charge", "int", 0, label="Total charge", minimum=-10, maximum=10),
        Field("uhf", "int", 0, label="Unpaired electrons", minimum=0, maximum=20),
        Field("solvent", "choice", "none", choices=["none", "water", "methanol", "acetonitrile", "acetone", "dmso",
                                                    "thf", "toluene", "benzene", "ch2cl2", "chcl3", "ether"],
              label="Implicit solvent (ALPB for xTB, GBSA for sTDA)"),
        Field("emax", "float", 8.0, label="Excitations up to (eV)", minimum=1.0, maximum=20.0),
        Field("temperature", "float", 298.15, label="Temperature for the weights (K)", minimum=1.0,
              maximum=5000.0),
        Field("weighting", "choice", WEIGHTINGS[0], choices=WEIGHTINGS, label="Weights",
              tooltip="Changeable later in the results panel"),
        Field("energy_window", "float", 25.0, label="Skip conformers above (kJ/mol)", minimum=0.0, maximum=1000.0,
              tooltip="Conformers this much above the lowest one get no spectrum (negligible weight); 0: all"),
    ]


CONFORMER_SCRIPT = '''"""Conformer-averaged UV/Vis and ECD spectra with sTDA-xTB, generated by pySNOW."""

import json
import os
import re
import shutil
import subprocess

import numpy as np
from ase.io import read, write
from ase.optimize import BFGS
from tblite.ase import TBLite

STOP_FILE = {stop_file!r}
TRAJECTORY = 'conformers.extxyz'
CHARGE, UHF, SOLVENT = {charge}, {uhf}, {solvent!r}
RELAX, FMAX, UV_EMAX = {relax}, {fmax:g}, {emax:g}
ENERGY_WINDOW = {energy_window:g}            # kJ/mol (0: every conformer)
STDA_HOME = {stda_home!r}
STDA_SOLVENTS = {stda_solvents!r}


def record(atoms, step, energy, kind):
    lines = [str(len(atoms)), f'Properties=species:S:1:pos:R:3 energy={{energy:.8f}} fmax=0.0 stage=1 kind={{kind}} '
             f'step={{step}} pbc="F F F"']
    lines += [f'{{s}} {{p[0]:.8f}} {{p[1]:.8f}} {{p[2]:.8f}}' for s, p in zip(atoms.get_chemical_symbols(), atoms.positions)]
    with open(TRAJECTORY, 'a') as out:
        out.write('\\n'.join(lines) + '\\n')

'''

# the sTDA-xTB runner of the xTB properties script (xtb_tasks._STDA_HELPER) goes between the two parts

_CONFORMER_BODY = '''

def stda(atoms, folder):
    """sTDA-xTB excitations of the structure in `folder`."""
    xtb4stda = shutil.which('xtb4stda') or os.path.join(STDA_HOME, 'xtb4stda')
    stda_exe = shutil.which('stda') or os.path.join(STDA_HOME, 'stda')
    if not (os.path.isfile(xtb4stda) and os.path.isfile(stda_exe)):
        raise SystemExit('sTDA-xTB (xtb4stda, stda) not found: install it from Tools → Install simulation codes')
    return stda_excitations(atoms, folder, CHARGE, UHF, STDA_SOLVENTS.get(SOLVENT) if SOLVENT else None, xtb4stda,
                            stda_exe)


if os.path.exists(TRAJECTORY):
    os.remove(TRAJECTORY)
structures = read('conformers_in.xyz', index=':')
labels = {labels!r}
n = len(structures)
print(f'pySNOW run: conformer-averaged spectra (sTDA-xTB), {{n}} conformers', flush=True)
results = {{'pysnow_results': 'conformers', 'method': 'sTDA-xTB', 'temperature': {temperature:g},
           'weighting': {weighting!r}, 'relaxed': RELAX, 'conformers': []}}
energies = []
for k, atoms in enumerate(structures, 1):
    if STOP_FILE and os.path.exists(STOP_FILE):
        print('Stopped on request', flush=True)
        break
    print(f'[conformer {{k}}/{{n}}] {{"relaxing" if RELAX else "single point"}}', flush=True)
    atoms.calc = TBLite(method='GFN2-xTB', charge=CHARGE, multiplicity=UHF + 1, verbosity=0,
                        **({{'solvation': ('alpb', SOLVENT)}} if SOLVENT else {{}}))
    if RELAX:
        BFGS(atoms, logfile=f'relax_{{k}}.log').run(fmax=FMAX, steps=500)
    energy = float(atoms.get_potential_energy())
    energies.append(energy)
    record(atoms, k, energy, 'conformer')
    results['conformers'].append({{'label': labels[k - 1], 'energy_eV': energy, 'uvvis': None,
                                  'elements': atoms.get_chemical_symbols(), 'positions': atoms.positions.tolist()}})
    print(f'conformer {{k}}: E = {{energy:.6f}} eV', flush=True)
lowest = min(energies) if energies else 0.0
for k, (atoms, entry) in enumerate(zip(structures, results['conformers']), 1):
    if STOP_FILE and os.path.exists(STOP_FILE):
        print('Stopped on request', flush=True)
        break
    rel = (entry['energy_eV'] - lowest) * 96.4853321
    if ENERGY_WINDOW and rel > ENERGY_WINDOW:
        print(f'[spectrum {{k}}/{{n}}] skipped: {{rel:.1f}} kJ/mol above the lowest', flush=True)
        continue
    print(f'[spectrum {{k}}/{{n}}] sTDA-xTB', flush=True)
    entry['uvvis'] = stda(atoms, f'stda_{{k}}')
    with open('conformers.json', 'w') as out:
        json.dump(results, out)
with open('conformers.json', 'w') as out:
    json.dump(results, out)
print(f'Conformers: {{sum(e["uvvis"] is not None for e in results["conformers"])}} spectra written to '
      'conformers.json', flush=True)
'''


def conformer_files(frames, labels, settings, stop_file=""):
    """{file: text} of a conformer run: the structures (one per conformer) and the script."""
    from snow.gui.core.components import tools_dir
    from snow.gui.core.xtb_tasks import _STDA_HELPER, STDA_SOLVENTS
    if not frames:
        raise ValueError("No conformers: choose the frames")
    for f in frames:
        if f.box is not None and any(f.pbc):
            raise ValueError("Conformer spectra are for molecules: remove the periodic boundaries")
    lines = []
    for f, label in zip(frames, labels):
        lines += [str(f.n_atoms), f"conformer {label}"]
        lines += [f"{e} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for e, p in zip(f.elements, f.positions)]
    values = dict(settings)
    values["solvent"] = None if values["solvent"] == "none" else values["solvent"]
    values.update(stop_file=stop_file, labels=list(labels), stda_home=tools_dir("stda"), stda_solvents=STDA_SOLVENTS)
    script = CONFORMER_SCRIPT.format(**values) + _STDA_HELPER + _CONFORMER_BODY.format(**values)
    return {"conformers.py": script, "conformers_in.xyz": "\n".join(lines) + "\n"}


def conformer_progress(directory):
    """Live state of a conformer run: energies (k/N) › spectra (k/N) › average."""
    try:
        with open(os.path.join(directory, "run.log"), errors="replace") as f:
            log = f.read()
    except OSError:
        log = ""
    m = re.search(r"spectra \(sTDA-xTB\), (\d+) conformers", log)
    total = int(m.group(1)) if m else None
    energies = re.findall(r"^\[conformer (\d+)/(\d+)\]", log, re.M)
    spectra = re.findall(r"^\[spectrum (\d+)/(\d+)\]", log, re.M)
    finished = "written to conformers.json" in log
    failed = "Traceback" in log
    phase = 0 if not spectra else 1
    if finished:
        phase = 3
    e_done = len(re.findall(r"^conformer \d+: E = ", log, re.M))
    s_done = max(0, len(spectra) - (0 if finished else 1))
    stages = []
    details = [f"{e_done}/{total or '?'} conformers", f"{s_done}/{total or '?'} spectra", ""]
    for k, name in enumerate(("Energies" + (" (relaxing)" if "relaxing" in log else ""), "Spectra", "Average")):
        state = "done" if k < phase else "active" if k == phase else "pending"
        stages.append((name, "error" if failed and state == "active" else state, details[k]))
    fraction = None
    if total and not finished:
        fraction = min(0.99, (e_done if phase == 0 else s_done) / total)
    plot = None
    values = [float(x) for x in re.findall(r"^conformer \d+: E = ([-\d.]+)", log, re.M)]
    if len(values) >= 2:
        rel = (np.array(values) - min(values)) * KJ_MOL_PER_EV
        plot = {"title": "Conformer energies", "x": list(range(1, len(values) + 1)), "y": rel.tolist(),
                "ylabel": "E − E_min (kJ/mol)", "target": None, "xlabel": "conformer"}
    files = [os.path.join(directory, n) for n in ("run.log", "conformers.extxyz")]
    return {"stages": stages, "plot": plot, "fraction": fraction, "eta": "", "finished": finished, "files": files}


__all__ = ["weights", "average_uvvis", "combine_files", "conformer_entry", "conformer_fields", "conformer_files",
           "conformer_progress", "WEIGHTINGS", "KB_EV", "KJ_MOL_PER_EV"]
