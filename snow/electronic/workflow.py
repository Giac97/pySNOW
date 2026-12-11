"""Electronic structure workflow with Quantum ESPRESSO, from the structure on screen to the DOS and the bands:

    (relax | vc-relax) → scf → nscf on a denser k-grid → projwfc.x (total and projected DOS)
                             → bands along a high-symmetry path

The inputs are written by `workflow_inputs` (from the same settings as a pw.x input); `run_workflow` runs the steps
one after the other: it carries the relaxed cell and positions to the following inputs, sizes the number of bands
from the scf run (occupied bands × factor), follows every output, stops cleanly on request and writes
`workflow.json` (read by the GUI to show the DOS and the band structure).
"""

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

BOHR = 0.529177210903
RY = 13.605693122994


@dataclass
class WorkflowSettings:
    relax: str = "none"              # 'none', 'relax' or 'vc-relax'
    dos: bool = True
    bands: bool = True
    nscf_spacing: float = 0.12       # 1/Å (with 2π) of the nscf k-grid, denser than the scf one
    band_factor: float = 1.3         # bands of nscf/bands runs: occupied × factor (+4)
    dos_step: float = 0.02           # eV
    dos_broadening: float = 0.1      # eV (Gaussian, projwfc.x degauss)
    path: str = ""                   # band path, e.g. 'GXWKGLUWLK,UX' ('' = standard path of the lattice)
    band_density: float = 40.0       # k-points per 1/Å along the path


# --------------------------------------------------------------------------------------------
# Band path
# --------------------------------------------------------------------------------------------

_GENERIC = {"G": (0, 0, 0), "X": (0.5, 0, 0), "Y": (0, 0.5, 0), "Z": (0, 0, 0.5), "M": (0.5, 0.5, 0),
            "R": (0.5, 0.5, 0.5)}


def band_path(cell, periodic=(True, True, True), path="", density=40.0):
    """Fractional k-points along a band path, the labels of their special points and the path description.

    Uses ASE's standard paths (Setyawan-Curtarolo, 2D lattices for slabs) when available, else a generic path of
    the cell (G-X-M-G-Z for slabs, G-X-M-G-R-X|M-R otherwise).
    Returns (kpts (n, 3), {index: label}, path string, lattice name)."""
    cell = np.asarray(cell, float)
    pbc = tuple(bool(p) for p in periodic)
    try:
        from ase.cell import Cell
        bp = Cell(cell).bandpath(path or None, density=density, pbc=pbc)
        x, special_x, labels = bp.get_linear_kpoint_axis()
        kpts = np.asarray(bp.kpts)
        marks = {}
        prev = None
        for sx, lab in zip(special_x, labels):
            idx = int(np.argmin(np.abs(x - sx)))
            if prev is not None and abs(sx - prev[0]) < 1e-9:     # a jump K|U: the next k-point, same x
                idx = prev[1] + 1
            marks[idx] = "Γ" if lab == "G" else lab
            prev = (sx, idx)
        lattice = bp.special_points and type(Cell(cell).get_bravais_lattice(pbc=pbc)).__name__
        return kpts, marks, bp.path, lattice
    except Exception:
        pass
    names = path or ("GXMGY" if not pbc[2] else "GXMGRX,MR")
    rec = 2 * np.pi * np.linalg.inv(cell).T
    kpts, marks = [], {}
    for segment in names.split(","):
        pts = [np.array(_GENERIC.get(c, (0, 0, 0)), float) for c in segment]
        for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            n = max(2, int(np.linalg.norm((b - a) @ rec) * density))
            if k == 0:
                marks[len(kpts)] = segment[0].replace("G", "Γ")
            for t in np.linspace(0, 1, n + 1)[(0 if k == 0 else 1):]:
                kpts.append(a + t * (b - a))
            marks[len(kpts) - 1] = segment[k + 1].replace("G", "Γ")
    return np.array(kpts), marks, names, "generic"


def kpoints_block(kpts):
    lines = ["K_POINTS crystal", f"  {len(kpts)}"]
    lines += [f"  {k[0]:14.10f} {k[1]:14.10f} {k[2]:14.10f}  1.0" for k in kpts]
    return "\n".join(lines) + "\n"


def _replace_kpoints(text, block):
    return re.sub(r"K_POINTS.*\Z", block, text, flags=re.S)


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------

def workflow_inputs(frame, values, species, structure, kpoints, extra=None, initial=None,
                    settings: WorkflowSettings = None):
    """{file name: text} of every step, the list of steps [{'name', 'program', 'input', 'output'}] and the band
    path labels. `values` etc. are the arguments of snow.gui.core.qe.pw_input (pseudo_dir absolute)."""
    import copy
    from snow.gui.core import qe
    s = settings or WorkflowSettings()
    prefix = values["CONTROL"].get("prefix") or "pwscf"
    outdir = values["CONTROL"].get("outdir") or "./out"
    cell, _pos, periodic = qe.build_cell(frame, structure)

    def pw(calculation, kp=kpoints, sys_changes=None):
        v = copy.deepcopy(values)
        v["CONTROL"]["calculation"] = calculation
        v["CONTROL"]["prefix"] = prefix
        v["CONTROL"]["outdir"] = outdir
        if calculation in ("relax", "vc-relax"):
            v["CONTROL"]["tprnfor"] = True
        if calculation in ("bands", "nscf"):
            v["CONTROL"]["verbosity"] = "high"      # pw.x prints the eigenvalues only up to 100 k-points
        for key, val in (sys_changes or {}).items():
            v["SYSTEM"][key] = val
        fixes = qe.dynamics_corrections(v)
        for (nl, key), val in fixes.items():
            v[nl][key] = val
        return qe.pw_input(frame, v, species, structure, kp, extra, initial)

    files, steps = {}, []
    if s.relax in ("relax", "vc-relax"):
        files[f"{prefix}.{s.relax}.pwi"] = pw(s.relax)
        steps.append({"name": s.relax, "program": "pw.x", "input": f"{prefix}.{s.relax}.pwi",
                      "output": f"{prefix}.{s.relax}.pwo"})
    files[f"{prefix}.scf.pwi"] = pw("scf")
    steps.append({"name": "scf", "program": "pw.x", "input": f"{prefix}.scf.pwi", "output": f"{prefix}.scf.pwo"})
    labels, path_text, lattice = {}, "", ""
    if s.dos:
        # same occupations as the scf run: projwfc.x broadens the levels itself (degauss); with tetrahedra in the
        # nscf run projwfc.x of some QE versions writes an empty DOS
        nscf_kp = replace(kpoints, mode="spacing", spacing=s.nscf_spacing, shift=(0, 0, 0))
        files[f"{prefix}.nscf.pwi"] = pw("nscf", nscf_kp)
        steps.append({"name": "nscf", "program": "pw.x", "input": f"{prefix}.nscf.pwi",
                      "output": f"{prefix}.nscf.pwo", "nbnd": True})
        de_ry = s.dos_broadening / RY
        files[f"{prefix}.projwfc.in"] = (f"&PROJWFC\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                                         f"  filpdos = '{prefix}'\n  DeltaE = {s.dos_step:g}\n"
                                         f"  degauss = {de_ry:.6f}\n/\n")
        steps.append({"name": "projwfc", "program": "projwfc.x", "input": f"{prefix}.projwfc.in",
                      "output": f"{prefix}.projwfc.out"})
    if s.bands and any(periodic):
        kpts, labels, path_text, lattice = band_path(cell, periodic, s.path, s.band_density)
        files[f"{prefix}.bands.pwi"] = _replace_kpoints(pw("bands"), kpoints_block(kpts))
        steps.append({"name": "bands", "program": "pw.x", "input": f"{prefix}.bands.pwi",
                      "output": f"{prefix}.bands.pwo", "nbnd": True})
    info = {"prefix": prefix, "labels": {str(k): v for k, v in labels.items()}, "path": path_text,
            "lattice": lattice, "settings": asdict(s)}
    return files, steps, info


# --------------------------------------------------------------------------------------------
# Carrying results between steps
# --------------------------------------------------------------------------------------------

def relaxed_blocks(output_text):
    """(CELL_PARAMETERS block or None, ATOMIC_POSITIONS block) of the final (or last) structure of a relaxation,
    converted to Å for alat units."""
    m = re.search(r"Begin final coordinates(.*?)End final coordinates", output_text, re.S)
    body = m.group(1) if m else output_text
    cells = list(re.finditer(r"CELL_PARAMETERS\s*\(?\s*(alat\s*=\s*([\d.]+)|angstrom|bohr)\s*\)?\s*\n((?:\s*[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*\n){3})",
                             body))
    poss = list(re.finditer(r"ATOMIC_POSITIONS\s*\(?\s*(\w+)\s*\)?\s*\n((?:\s*[A-Za-z][A-Za-z0-9_]*\s+[-\d.eE+]+\s+[-\d.eE+]+\s+[-\d.eE+]+[^\n]*\n)+)",
                            body))
    if not poss:
        return None, None
    alat = re.search(r"lattice parameter \(alat\)\s*=\s*([\d.]+)", output_text)
    alat_a = float(alat.group(1)) * BOHR if alat else None
    cell_block = None
    if cells:
        c = cells[-1]
        rows = np.array([[float(x) for x in ln.split()] for ln in c.group(3).strip().splitlines()])
        if c.group(1).startswith("alat"):
            rows = rows * float(c.group(2)) * BOHR
        elif c.group(1) == "bohr":
            rows = rows * BOHR
        cell_block = "CELL_PARAMETERS angstrom\n" + "\n".join("  " + " ".join(f"{x:16.10f}" for x in r)
                                                              for r in rows) + "\n"
    p = poss[-1]
    units, lines = p.group(1), p.group(2).rstrip("\n").splitlines()
    if units == "alat" and alat_a:
        out = []
        for ln in lines:
            parts = ln.split()
            xyz = [float(x) * alat_a for x in parts[1:4]]
            out.append(f"  {parts[0]:<3s} " + " ".join(f"{x:16.10f}" for x in xyz) + ("  " + " ".join(parts[4:])
                                                                                        if len(parts) > 4 else ""))
        lines, units = out, "angstrom"
    return cell_block, f"ATOMIC_POSITIONS {units}\n" + "\n".join(lines) + "\n"


def apply_structure(input_text, cell_block, positions_block):
    if cell_block:
        input_text = re.sub(r"CELL_PARAMETERS[^\n]*\n(?:[^\n]*\n){3}", lambda _m: cell_block, input_text, count=1)
    if positions_block:     # only the atom lines (label and three numbers), not the blank line and K_POINTS after
        atom = r"[ \t]*[A-Za-z][A-Za-z0-9_]*(?:[ \t]+[-+\d.eE]+){3}[^\n]*\n"
        input_text = re.sub(rf"ATOMIC_POSITIONS[^\n]*\n(?:{atom})+", lambda _m: positions_block, input_text,
                            count=1)
    return input_text


def set_nbnd(input_text, nbnd):
    text = re.sub(r"\n\s*nbnd\s*=\s*\d+", "", input_text)
    return re.sub(r"(&SYSTEM[^\n]*\n)", rf"\1  nbnd = {int(nbnd)}\n", text, count=1, flags=re.I)


def bands_needed(scf_output, factor=1.3):
    """Number of bands for nscf/bands runs: max(scf bands, occupied × factor + 4)."""
    ks = re.findall(r"number of Kohn-Sham states\s*=\s*(\d+)", scf_output)
    ne = re.findall(r"number of electrons\s*=\s*([\d.]+)", scf_output)
    n_ks = int(ks[-1]) if ks else 0
    occupied = float(ne[-1]) / 2 if ne else n_ks
    return max(n_ks, int(np.ceil(occupied * factor)) + 4)


def fermi_of(output_text):
    for pat in (r"the Fermi energy is\s+([-\d.]+)", r"highest occupied, lowest unoccupied level \(ev\):\s+([-\d.]+)",
                r"highest occupied level \(ev\):\s+([-\d.]+)"):
        m = re.findall(pat, output_text)
        if m:
            return float(m[-1])
    return None


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------

PROGRESS = re.compile(r"(total energy\s+=|estimated scf accuracy|convergence has been achieved|Computing kpt #|"
                      r"bfgs converged|number of scf cycles|End of|Fermi energ|highest occupied|JOB DONE|Error|"
                      r"%%%%)")


def read_text(path):
    """Contents of a text file ("" if it cannot be read), undecodable bytes replaced."""
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


_read = read_text


def run_workflow(config_path, log=print):
    """Run the steps of a workflow.json config written by the GUI (in its directory)."""
    directory = os.path.dirname(os.path.abspath(config_path))
    with open(config_path) as f:
        cfg = json.load(f)
    os.chdir(directory)
    prefix, stop_file = cfg["prefix"], cfg.get("stop_file", "STOP_SNOW")
    results = {"pysnow_results": "electronic", "prefix": prefix, "labels": cfg.get("labels", {}),
               "task": cfg.get("task"), "settings": cfg.get("settings", {}),
               "path": cfg.get("path", ""), "lattice": cfg.get("lattice", ""), "steps": [], "directory": directory}
    structure = (None, None)
    scf_text = ""
    t_start = time.time()
    for k, step in enumerate(cfg["steps"]):
        if os.path.exists(stop_file):
            log("Stopped on request")
            break
        name, inp, out = step["name"], step["input"], step["output"]
        text = _read(inp)
        if structure[1]:
            text = apply_structure(text, *structure)
        if step.get("nbnd") and scf_text:
            text = set_nbnd(text, bands_needed(scf_text, step.get("band_factor", cfg.get("band_factor", 1.3))))
        if step["program"] == "pw.x" or not step.get("args"):
            with open(inp, "w") as f:
                f.write(text)
        program = cfg["commands"].get(step["program"]) or [step["program"], "-in", "{input}"]
        if step.get("args"):              # e.g. wannier90.x -pp seed: the program without its MPI launcher
            exe = program[program.index("-in") - 1] if "-in" in program else program[0]
            argv = [a.replace("{program}", exe).replace("{input}", inp) for a in step["args"]]
        elif step.get("stdin"):           # programs reading their input from the standard input
            argv = [a for a in program if a not in ("-in", "{input}")]
        else:
            argv = [a.replace("{input}", inp) for a in program]
        log(f"=== Step {k + 1}/{len(cfg['steps'])}: {name} ({' '.join(argv)}) ===")
        t0 = time.time()
        stdin = open(inp) if step.get("stdin") else subprocess.DEVNULL
        with open(out, "w") as fout:
            proc = subprocess.Popen(argv, stdout=fout, stderr=subprocess.STDOUT, cwd=directory, stdin=stdin)
            seen = 0
            while proc.poll() is None:
                time.sleep(1.0)
                body = _read(out)
                for line in body[seen:].splitlines():
                    if PROGRESS.search(line):
                        log(f"  {name}: {line.strip()}")
                seen = len(body)
                if os.path.exists(stop_file):
                    if step["program"] == "pw.x":
                        open(f"{prefix}.EXIT", "w").close()      # pw.x stops cleanly
                    else:
                        proc.terminate()
            body = _read(out)
            for line in body[seen:].splitlines():
                if PROGRESS.search(line):
                    log(f"  {name}: {line.strip()}")
        if stdin is not subprocess.DEVNULL:
            stdin.close()
        marker = step.get("marker", "JOB DONE")
        ok = proc.returncode == 0 and (marker is None or marker in body)
        if ok and step.get("product") and not os.path.isfile(step["product"]):
            ok = False
        results["steps"].append({"name": name, "output": out, "ok": ok, "seconds": time.time() - t0})
        if ok and step.get("collect"):
            from snow.electronic.qe_tasks import collect
            try:
                collect(step, body, results, cfg, directory)
            except Exception as err:          # the run goes on; the panel shows what was read
                log(f"Could not read the results of {name}: {type(err).__name__}: {err}")
        if not ok:
            log(f"Step {name} failed (exit code {proc.returncode}); see {out}")
            break
        if name in ("relax", "vc-relax"):
            structure = relaxed_blocks(body)
            if structure[1] is None:
                log("No relaxed structure in the output: the next steps use the initial one")
            else:
                results["relaxed_output"] = out
        if name == "scf":
            scf_text = body
            results["fermi_scf"] = fermi_of(body)
        if name == "nscf":
            results["fermi"] = fermi_of(body)
        if name == "projwfc" and os.path.exists(f"{prefix}.pdos_tot"):
            results["pdos"] = os.path.join(directory, f"{prefix}.pdos_tot")
        if name == "bands":
            results["bands"] = os.path.join(directory, out)
        with open("workflow.json", "w") as f:
            json.dump(results, f, indent=1)
    if "fermi" not in results:
        results["fermi"] = results.get("fermi_scf")
    results["seconds"] = time.time() - t_start
    kind = cfg.get("results_kind")
    if kind:                     # QE tasks (snow.electronic.qe_tasks): the kind of their main results
        results = dict(results, pysnow_results=results.get("pysnow_results") if kind == "electronic" else kind)
        for key in ("elements", "positions", "cell", "periodic", "masses", "configs"):
            if key in cfg and key not in results:
                results[key] = cfg[key]
        if kind == "uvvis":
            results.setdefault("method", f"TDDFPT (Quantum ESPRESSO, {cfg['settings'].get('method')})")
    with open("workflow.json", "w") as f:
        json.dump(results, f, indent=1)
    log(f"Workflow finished in {results['seconds']:.0f} s")
    return results


def driver_script():
    return ('"""pySNOW electronic structure workflow (Quantum ESPRESSO): runs the steps of workflow_config.json."""\n'
            "from snow.electronic.workflow import run_workflow\n\n"
            "run_workflow('workflow_config.json', log=lambda m: print(m, flush=True))\n")


if __name__ == "__main__":           # python -m snow.electronic.workflow workflow_config.json
    run_workflow(sys.argv[1] if len(sys.argv) > 1 else "workflow_config.json")
