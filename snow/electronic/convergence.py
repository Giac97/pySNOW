"""Convergence tests with Quantum ESPRESSO: total energy (per atom), forces and pressure as a function of the
plane-wave cutoff, of the k-point sampling or of the smearing, with the smallest converged value suggested.

Every value of the scan is an independent scf run (its own outdir); `run_scan` runs them one after the other,
follows them, stops cleanly on request and writes `convergence.json` after every run (read by the GUI).
"""

import copy
import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np

RY = 13.605693122994


@dataclass
class ScanSettings:
    parameter: str = "ecutwfc"        # 'ecutwfc', 'kpoints' or 'degauss'
    values: list = field(default_factory=lambda: [25, 30, 35, 40, 45, 50, 60])
    dual: float = 8.0                 # ecutrho = dual × ecutwfc (8 for ultrasoft/PAW, 4 for norm-conserving)
    energy_tol: float = 1.0           # meV/atom
    force_tol: float = 10.0           # meV/Å (0 = not checked)
    pressure_tol: float = 1.0         # kbar (0 = not checked)


def parse_values(text, parameter):
    """'25:60:5' (start:stop:step), '25 30 40' or '0.4 0.3 0.2' (k spacings in 1/Å) -> sorted list."""
    text = text.strip()
    if ":" in text:
        a, b, c = (float(x) for x in text.split(":"))
        values = list(np.arange(a, b + 1e-9 * abs(c), c))
    else:
        values = [float(x) for x in text.replace(",", " ").split()]
    if not values:
        raise ValueError("Give the values of the scan")
    if parameter == "kpoints":                        # spacings: from coarse to fine
        return sorted(set(values), reverse=True)
    if parameter == "degauss":                        # smearing: from large to small
        return sorted(set(values), reverse=True)
    return sorted(set(values))


def scan_inputs(frame, values, species, structure, kpoints, extra=None, initial=None, scan: ScanSettings = None):
    """{file: text}, steps [{'value', 'label', 'input', 'output'}] of a scan (values: as pw_input)."""
    from snow.gui.core import qe
    scan = scan or ScanSettings()
    prefix = values["CONTROL"].get("prefix") or "pwscf"
    cell, _pos, periodic = qe.build_cell(frame, structure)
    files, steps, seen = {}, [], set()
    for k, value in enumerate(scan.values):
        v = copy.deepcopy(values)
        v["CONTROL"]["calculation"] = "scf"
        v["CONTROL"]["tprnfor"] = True
        v["CONTROL"]["tstress"] = bool(any(periodic))
        kp = kpoints
        if scan.parameter == "ecutwfc":
            v["SYSTEM"]["ecutwfc"] = float(value)
            v["SYSTEM"]["ecutrho"] = float(value) * scan.dual
            label = f"{value:g} Ry"
        elif scan.parameter == "kpoints":
            kp = replace(kpoints, mode="spacing", spacing=float(value))
            _mode, grid = kp.resolve(cell, frame.n_atoms, periodic)
            key = tuple(grid or (1, 1, 1))
            if key in seen:                       # two spacings giving the same grid: computed once
                continue
            seen.add(key)
            label = "×".join(map(str, key))
        elif scan.parameter == "degauss":
            v["SYSTEM"]["occupations"] = "smearing"
            v["SYSTEM"]["degauss"] = float(value)
            label = f"{value:g} Ry"
        else:
            raise ValueError(f"Unknown parameter {scan.parameter}")
        tag = f"{len(steps):02d}"
        v["CONTROL"]["outdir"] = f"./out_{tag}"
        name = f"{prefix}.scan{tag}"
        files[name + ".pwi"] = qe.pw_input(frame, v, species, structure, kp, extra, initial)
        steps.append({"value": float(value), "label": label, "input": name + ".pwi", "output": name + ".pwo"})
    if len(steps) < 2:
        raise ValueError("The scan needs at least two different values")
    return files, steps


def parse_scf(text):
    """Energy (eV), number of atoms, max force (eV/Å), pressure (kbar), Fermi level (eV), wall time (s)."""
    out = {}
    e = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", text)
    if e:
        out["energy"] = float(e[-1]) * RY
    n = re.search(r"number of atoms/cell\s*=\s*(\d+)", text)
    if n:
        out["n_atoms"] = int(n.group(1))
    forces = re.findall(r"atom\s+\d+\s+type\s+\d+\s+force\s+=\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", text)
    if forces:
        f = np.array(forces[-out.get("n_atoms", len(forces)):], float) * RY / 0.529177210903
        out["max_force"] = float(np.max(np.linalg.norm(f, axis=1)))
    p = re.findall(r"P=\s*([-\d.]+)", text)
    if p:
        out["pressure"] = float(p[-1])
    fermi = re.findall(r"the Fermi energy is\s+([-\d.]+)", text) or \
        re.findall(r"highest occupied(?:, lowest unoccupied)? level \(ev\):\s+([-\d.]+)", text)
    if fermi:
        out["fermi"] = float(fermi[-1])
    w = re.findall(r"PWSCF\s+:.*?([\d.]+)s WALL", text)
    if w:
        out["wall"] = float(w[-1])
    return out


def analyse(points, scan: ScanSettings):
    """Differences to the most converged value and the suggested value (smallest one within all tolerances,
    staying within them for all the following values)."""
    pts = [p for p in points if "energy" in p]
    if len(pts) < 2:
        return {"suggested": None}
    ref = pts[-1]
    rows = []
    for p in pts:
        row = {"value": p["value"], "label": p["label"],
               "dE_meV_atom": abs(p["energy"] - ref["energy"]) / max(p.get("n_atoms", 1), 1) * 1000}
        if "max_force" in p and "max_force" in ref:
            row["dF_meV_A"] = abs(p["max_force"] - ref["max_force"]) * 1000
        if "pressure" in p and "pressure" in ref:
            row["dP_kbar"] = abs(p["pressure"] - ref["pressure"])
        ok = row["dE_meV_atom"] <= scan.energy_tol
        if scan.force_tol and "dF_meV_A" in row:
            ok &= row["dF_meV_A"] <= scan.force_tol
        if scan.pressure_tol and "dP_kbar" in row:
            ok &= row["dP_kbar"] <= scan.pressure_tol
        row["converged"] = bool(ok)
        rows.append(row)
    suggested = None
    for k in range(len(rows) - 1):            # the last one is the reference: not a meaningful suggestion
        if all(r["converged"] for r in rows[k:]):
            suggested = rows[k]
            break
    return {"rows": rows, "suggested": suggested, "reference": ref["label"]}


def run_scan(config_path, log=print):
    directory = os.path.dirname(os.path.abspath(config_path))
    with open(config_path) as f:
        cfg = json.load(f)
    os.chdir(directory)
    scan = ScanSettings(**cfg["scan"])
    stop_file = cfg.get("stop_file", "STOP_SNOW")
    results = {"pysnow_results": "convergence", "parameter": scan.parameter, "settings": asdict(scan),
               "points": [], "directory": directory}
    t0 = time.time()
    for k, step in enumerate(cfg["steps"]):
        if os.path.exists(stop_file):
            log("Stopped on request")
            break
        argv = [a.replace("{input}", step["input"]) for a in cfg["command"]]
        log(f"=== {k + 1}/{len(cfg['steps'])}: {scan.parameter} = {step['label']}")
        with open(step["output"], "w") as fout:
            proc = subprocess.Popen(argv, stdout=fout, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                time.sleep(0.5)
                if os.path.exists(stop_file):
                    open(f"{cfg['prefix']}.EXIT", "w").close()
        with open(step["output"], errors="replace") as f:
            text = f.read()
        point = dict(step, **parse_scf(text), ok=proc.returncode == 0 and "JOB DONE" in text)
        results["points"].append(point)
        if "energy" in point:
            log(f"  E = {point['energy']:.6f} eV" + (f", Fmax = {point['max_force']:.4f} eV/Å"
                                                    if "max_force" in point else "")
                + (f", P = {point['pressure']:.2f} kbar" if "pressure" in point else "")
                + (f" ({point['wall']:.1f} s)" if "wall" in point else ""))
        else:
            log(f"  failed: see {step['output']}")
        results["analysis"] = analyse(results["points"], scan)
        with open("convergence.json", "w") as f:
            json.dump(results, f, indent=1)
    sug = results.get("analysis", {}).get("suggested")
    log(f"Scan finished in {time.time() - t0:.0f} s" + (f"; suggested {scan.parameter}: {sug['label']}" if sug
                                                       else "; not converged within the tolerances"))
    return results


def driver_script():
    return ('"""pySNOW convergence test (Quantum ESPRESSO): runs the scf calculations of scan_config.json."""\n'
            "from snow.electronic.convergence import run_scan\n\n"
            "run_scan('scan_config.json', log=lambda m: print(m, flush=True))\n")
