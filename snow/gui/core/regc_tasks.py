"""Settings, files and live progress of a REGC run (snow.regc.driver): surface phase diagrams of a gas adsorbed on
the slab or nanoparticle on screen by replica-exchange grand canonical Monte Carlo (Zhou, Scheffler & Ghiringhelli, PRB 100,
174106 (2019); the gcmc_re package integrated as snow.regc)."""

import copy
import json
import os
import re

import numpy as np

from snow.gui.core.fields import Field

LAMMPS_SOURCES = ["pair style + potential file (page)", "manual pair_style / pair_coeff"]
CALCULATORS = ["EMT (ASE, demo)", "EAM file (ASE)", "LAMMPS pair style (fast)", "pySNOW ASE calculator"]
DIFFUSION = ["md", "hmc", "mc", "mc_moves"]


FINE_RANGES = ["the sampled ladder", "custom"]
GEOMETRIES = ["auto (from the periodicity)", "slab (periodic in x, y)", "nanoparticle (no periodicity)"]
NP_INSERTION = ["whole gas sphere", "window around the cluster atoms", "spherical shell"]


def detect_geometry(frame):
    """'slab' (periodic in x and y) or 'nanoparticle' (no periodicity, or no cell)."""
    if frame.box is not None and frame.pbc[0] and frame.pbc[1]:
        return "slab"
    return "nanoparticle"


def is_nanoparticle(v, auto=False):
    """Whether the settings `v` describe a nanoparticle run (auto: what the structure's periodicity says)."""
    kind = v.get("geometry_kind", GEOMETRIES[0])
    return kind.startswith("nano") or (kind.startswith("auto") and bool(auto))


def _custom_fine(v):
    return v.get("fine_range", "").startswith("custom")


def _diatomic(v):
    return v["reservoir"].startswith("diatomic")


def regc_fields(n_cpu=1, auto_nanoparticle=False):
    """Fields of the REGC dialog; auto_nanoparticle: the structure has no periodicity (the 'auto' geometry is then
    a nanoparticle)."""
    lammps = lambda v: v["calculator"].startswith("LAMMPS")          # noqa: E731
    np_ = lambda v: is_nanoparticle(v, auto_nanoparticle)           # noqa: E731
    slab = lambda v: not np_(v)                                      # noqa: E731
    return [
        Field("mode", "choice", "run and analyze", choices=["run and analyze", "check only"], label="Mode",
              tooltip="check only: the slab layers, the potential's gas molecule (D0, e_atom), the chemical "
                      "potential grid and a timing estimate, in a minute"),
        # geometry
        Field("geometry_kind", "choice", GEOMETRIES[0], choices=GEOMETRIES, label="Geometry",
              tooltip="slab: periodic in x, y, gas above the surface; nanoparticle: no periodicity, the cluster "
                      "centred in a gas sphere with a hard wall. auto: slab if the structure is periodic in x and "
                      f"y (this one: {'nanoparticle' if auto_nanoparticle else 'slab'})"),
        Field("frozen_layers", "int", 2, label="Frozen layers (from the bottom)", minimum=1, maximum=100, when=slab),
        Field("relax_shells", "int", 1, label="Relaxing outer shells (from the surface)", minimum=0, maximum=50,
              when=np_, tooltip="Atomic shells counted from the surface through the neighbour graph (1: the "
                                "surface atoms relax, the core is frozen); at least the centre stays frozen"),
        Field("relax_substrate", "bool", True, label="The non-frozen layers / shells can relax (reconstruction)"),
        Field("surface_cn", "int", 10, label="Surface atoms: coordination at most", minimum=3, maximum=12,
              when=np_, tooltip="Neighbours within 1.2× the nearest-neighbour distance (bulk fcc: 12). Regions: "
                                "vertex / edge / (111) / (100) facet from the facets of the convex hull"),
        Field("headroom", "float", 5.0, label="Gas space above the surface (Å)", minimum=1.0, maximum=50.0,
              when=slab),
        Field("window", "bool", False, label="Insert the gas only in a window above the surface", when=slab),
        Field("window_lo", "float", 0.5, label="Window from (Å above the top layer)", minimum=-5.0, maximum=20.0,
              when=lambda v: slab(v) and v["window"]),
        Field("window_hi", "float", 3.0, label="Window to (Å above the top layer)", minimum=0.0, maximum=50.0,
              when=lambda v: slab(v) and v["window"]),
        Field("np_gas_space", "float", 5.0, label="Gas space around the cluster (Å)", minimum=1.0, maximum=50.0,
              when=np_, tooltip="Radius of the gas sphere (hard reflecting wall) beyond the outermost atom"),
        Field("np_insertion", "choice", NP_INSERTION[1], choices=NP_INSERTION, label="Insert the gas in",
              when=np_, tooltip="The region insertions are drawn from (its volume enters the acceptance; deletions "
                                "only inside it: exact). window: distances to the nearest cluster atom (follows "
                                "facets, edges and vertices; volume by Monte Carlo); shell: radii from the centre "
                                "relative to the cluster radius"),
        Field("np_window_lo", "float", 1.0, label="Window from (Å from the nearest atom)", minimum=0.0, maximum=20.0,
              when=lambda v: np_(v) and v["np_insertion"].startswith("window")),
        Field("np_window_hi", "float", 3.0, label="Window to (Å from the nearest atom)", minimum=0.1, maximum=50.0,
              when=lambda v: np_(v) and v["np_insertion"].startswith("window")),
        Field("np_shell_lo", "float", -1.0, label="Shell from (Å beyond the cluster radius)", minimum=-50.0,
              maximum=50.0, when=lambda v: np_(v) and v["np_insertion"].startswith("spherical")),
        Field("np_shell_hi", "float", 3.0, label="Shell to (Å beyond the cluster radius)", minimum=-50.0,
              maximum=50.0, when=lambda v: np_(v) and v["np_insertion"].startswith("spherical")),
        Field("classify", "bool", True, label="Record adsorbed / subsurface / gas atoms with every sample",
              tooltip="After the diffusion moves of each sampled step the gas atoms are classified: gas (no slab "
                      "atom within the bond cutoff), subsurface (bound, below the top layer / the local cluster "
                      "surface), adsorbed (the others; by site, and for clusters by vertex / edge / facet). MBAR "
                      "reweights them like N: phase diagrams of the adsorbed coverage only"),
        Field("r_bond", "float", 0.0, label="Bond cutoff to the slab (Å, 0 = by element)", minimum=0.0,
              maximum=6.0, when=lambda v: v["classify"],
              tooltip="Gas atom - slab atom distance below which the atom is bound (0: H 2.2, O 2.6, N 2.5, C 2.6, "
                      "F 2.5, Cl 3.0, S 3.0, otherwise 3.0 Å)"),
        Field("subsurface_tol", "float", 0.5, label="Subsurface: deeper than (Å below the surface)",
              minimum=0.0, maximum=5.0, when=lambda v: v["classify"]),
        # gas and reservoir
        Field("gas", "str", "H", label="Gas species (atom)"),
        Field("mass", "float", 0.0, label="Mass (amu, 0 = standard)", minimum=0.0, maximum=500.0),
        Field("reservoir", "choice", "diatomic gas (pressure ladder)",
              choices=["diatomic gas (pressure ladder)", "chemical potential (μ ladder)"], label="Reservoir",
              tooltip="diatomic: μ_atom = ½ μ_X2(T, p) referenced with the potential's own D0 and isolated-atom "
                      "energy; μ ladder: give the chemical potentials directly (eV, on the calculator's scale)"),
        Field("d0", "choice", "self", choices=["self", "experimental"], label="D0 of the molecule",
              when=_diatomic, tooltip="self: from the potential (consistent); experimental: when the potential's "
                                      "molecule is poor (the check reports it)"),
        Field("bond_length", "float", 0.0, label="Bond length (Å, 0 = tabulated)", minimum=0.0, maximum=5.0,
              when=_diatomic),
        Field("wavenumber", "float", 0.0, label="Vibration (cm⁻¹, 0 = tabulated)", minimum=0.0, maximum=10000.0,
              when=_diatomic),
        Field("temperatures", "str", "300 400 500 600 700 800", label="Temperatures (K)"),
        Field("p_min", "float", 1e-8, label="Lowest pressure (bar)", minimum=1e-40, maximum=1e10, when=_diatomic),
        Field("p_max", "float", 1e4, label="Highest pressure (bar)", minimum=1e-40, maximum=1e12, when=_diatomic),
        Field("n_p", "int", 7, label="Pressures", minimum=2, maximum=100, when=_diatomic),
        Field("mu_min", "float", -1.0, label="Lowest μ (eV)", minimum=-100, maximum=100,
              when=lambda v: not _diatomic(v)),
        Field("mu_max", "float", 0.5, label="Highest μ (eV)", minimum=-100, maximum=100,
              when=lambda v: not _diatomic(v)),
        Field("n_mu", "int", 7, label="μ values", minimum=2, maximum=100, when=lambda v: not _diatomic(v)),
        # calculator
        Field("calculator", "choice", CALCULATORS[2], choices=CALCULATORS, label="Potential",
              tooltip="LAMMPS: EAM, GRACE-FS, ACE... in LAMMPS (≈1000× faster than ASE's EAM); pySNOW ASE "
                      "calculator: the one chosen in 'ML potentials / ASE' (MACE, UMA, xTB...)"),
        Field("potential", "str", "", label="Potential file (EAM .eam.fs/.eam.alloy)",
              when=lambda v: v["calculator"].startswith("EAM")),
        Field("lammps_source", "choice", LAMMPS_SOURCES[0], choices=LAMMPS_SOURCES, label="LAMMPS potential",
              when=lammps, tooltip="pair style + file: chosen (searched, downloaded) in the 'Interatomic potential' "
                                   "page for the slab elements and the gas; manual: any pair_style (grace/fs, "
                                   "mliap...)"),
        Field("auto_fetch", "bool", True, label="Fetch a missing potential file automatically",
              when=lambda v: lammps(v) and not _manual(v),
              tooltip="At run time, if no file is chosen: the first local file of the pair style with all the "
                      "elements, otherwise the first one in the potentials folder of the LAMMPS repository"),
        Field("pair_style", "str", "", label="pair_style", when=lambda v: lammps(v) and _manual(v),
              tooltip="e.g. grace/fs, pace; with pair_coeff below"),
        Field("pair_coeff", "str", "", label="pair_coeff", when=lambda v: lammps(v) and _manual(v),
              tooltip="e.g. * * model.yaml Fe H"),
        Field("species", "str", "", label="Element order of the potential (LAMMPS types)",
              when=lambda v: lammps(v) and _manual(v),
              tooltip="e.g. Fe H (default: the slab elements, then the gas)"),
        Field("min_distance", "float", 0.0, label="Hard core for insertions (Å, ML potentials)", minimum=0.0,
              maximum=3.0, when=lammps),
        # protocol
        Field("x0", "float", 0.9, label="Probability of an insertion/removal step (x0)", minimum=0.0, maximum=1.0),
        Field("diffusion", "choice", "md", choices=DIFFUSION, label="Diffusion moves",
              tooltip="md: Bussi NVT MD (in LAMMPS natively); hmc: exact hybrid MC; mc: MC cycles; mc_moves: single "
                      "MC moves (the paper's LJ surface)"),
        Field("diffusion_steps", "int", 40, label="Diffusion steps per REGC step", minimum=1, maximum=10000),
        Field("timestep_fs", "float", 0.5, label="MD/HMC time step (fs)", minimum=0.05, maximum=5.0,
              when=lambda v: v["diffusion"] in ("md", "hmc")),
        Field("n_steps", "int", 20000, label="REGC steps (at most)", minimum=10, maximum=100000000),
        Field("chunk", "int", 1000, label="Checkpoint every (steps)", minimum=10, maximum=1000000),
        Field("record_every", "int", 10, label="Record a sample every (steps)", minimum=1, maximum=100000),
        Field("convergence_every", "int", 2000, label="Convergence check every (steps, 0 = none)", minimum=0,
              maximum=10000000),
        Field("convergence_tol", "float", 0.05, label="Converged when ρ(u) changes less than", minimum=0.001,
              maximum=1.0),
        Field("trajectory_every", "int", 500, label="Save replica configurations every (steps, 0 = never)",
              minimum=0, maximum=10000000),
        Field("workers", "int", max(1, n_cpu), label="Parallel worker processes", minimum=1, maximum=1024),
        Field("seed", "int", 0, label="Random seed", minimum=0, maximum=2 ** 31 - 1),
        Field("discard", "float", 0.2, label="Discard the first fraction of the samples", minimum=0.0,
              maximum=0.9),
        # fine (T, p) grid of the final phase diagram (MBAR reweighting)
        Field("fine_n_T", "int", 26, label="Phase diagram: temperatures", minimum=2, maximum=1000,
              tooltip="Points of the fine temperature grid the samples are reweighted on (MBAR)"),
        Field("fine_n_y", "int", 49, label="Phase diagram: pressures / μ values", minimum=2, maximum=2000,
              tooltip="Points of the fine pressure grid (log-spaced) or chemical-potential grid"),
        Field("fine_range", "choice", FINE_RANGES[0], choices=FINE_RANGES, label="Phase diagram: range",
              tooltip="MBAR is reliable inside the sampled (T, p) ladder; beyond it the reweighting extrapolates "
                      "(flagged in the log and the results)"),
        Field("fine_T_min", "float", 300.0, label="Phase diagram: lowest T (K)", minimum=1.0, maximum=1e5,
              when=_custom_fine),
        Field("fine_T_max", "float", 800.0, label="Phase diagram: highest T (K)", minimum=1.0, maximum=1e5,
              when=_custom_fine),
        Field("fine_p_min", "float", 1e-8, label="Phase diagram: lowest p (bar)", minimum=1e-40, maximum=1e12,
              when=lambda v: _custom_fine(v) and _diatomic(v)),
        Field("fine_p_max", "float", 1e4, label="Phase diagram: highest p (bar)", minimum=1e-40, maximum=1e12,
              when=lambda v: _custom_fine(v) and _diatomic(v)),
        Field("fine_mu_min", "float", -1.0, label="Phase diagram: lowest μ (eV)", minimum=-100, maximum=100,
              when=lambda v: _custom_fine(v) and not _diatomic(v)),
        Field("fine_mu_max", "float", 0.5, label="Phase diagram: highest μ (eV)", minimum=-100, maximum=100,
              when=lambda v: _custom_fine(v) and not _diatomic(v)),
    ]


def _numbers(text):
    return [float(x) for x in re.split(r"[,;\s]+", str(text).strip()) if x]


def _manual(v):
    return v.get("lammps_source", "").startswith("manual")


def regc_elements(frame, gas):
    """Element order of the run (LAMMPS types): the slab elements, then the gas."""
    return list(dict.fromkeys([str(e) for e in frame.elements] + ([gas.strip()] if gas.strip() else [])))


def lammps_commands(potential, elements):
    """(pair commands with absolute file paths, generated files {name: text}) of a LammpsPotential."""
    from snow.gui.core.lammps_input import pair_lines, rgl_table_name
    if potential.style == "kim":
        raise ValueError("OpenKIM models are not supported in REGC: use the manual pair_style")
    for path in potential.files:
        if not os.path.isfile(path):
            raise ValueError(f"The potential file {path} does not exist")
    lines = pair_lines(potential, elements)
    if potential.files and potential.style != "pace":
        from snow.gui.core.potentials import file_elements
        known = file_elements(potential.files[0], potential.style)
        missing = [e for e in elements if e not in known]
        if known and missing:
            raise ValueError(f"{os.path.basename(potential.files[0])} has no {', '.join(missing)} (elements: "
                             f"{', '.join(known)}): choose another potential")
    paths = {os.path.basename(f): os.path.abspath(f) for f in potential.files if f}

    def quoted(word):
        path = paths.get(word, word)
        return f'"{path}"' if " " in path else path
    cmds = [" ".join(quoted(w) for w in ln.split("#")[0].split()) for ln in lines]
    generated = {}
    if potential.style == "rgl":
        from snow.gui.core.potentials import rgl_eam_fs
        generated[rgl_table_name(elements)] = rgl_eam_fs(potential.rgl_file, elements)
    return cmds, generated


def _analysis(s):
    """Analysis settings: discarded fraction and the fine grid of the phase diagram (None: the sampled ladder)."""
    out = {"discard": s["discard"], "n_T": s["fine_n_T"], "n_p": s["fine_n_y"]}
    if _custom_fine(s):
        lo, hi = (("fine_p_min", "fine_p_max") if _diatomic(s) else ("fine_mu_min", "fine_mu_max"))
        if s["fine_T_min"] >= s["fine_T_max"] or s[lo] >= s[hi]:
            raise ValueError("Phase diagram range: the lowest values must be below the highest ones")
        out.update(T_min=s["fine_T_min"], T_max=s["fine_T_max"], y_min=s[lo], y_max=s[hi])
    return out


def _geometry(s, cluster):
    classify = ({"r_bond": s["r_bond"] or None, "subsurface_tol": s["subsurface_tol"]} if s["classify"] else None)
    if cluster:
        mode = {"who": "sphere", "win": "window", "sph": "shell"}[s["np_insertion"][:3]]
        return {"kind": "cluster", "relax_shells": s["relax_shells"], "relax_substrate": s["relax_substrate"],
                "surface_cn": s["surface_cn"], "gas_space": s["np_gas_space"], "insertion": mode,
                "insertion_window": [s["np_window_lo"], s["np_window_hi"]] if mode == "window" else None,
                "insertion_shell": [s["np_shell_lo"], s["np_shell_hi"]] if mode == "shell" else None,
                "classify": classify}
    return {"kind": "slab", "frozen_layers": s["frozen_layers"], "relax_substrate": s["relax_substrate"],
            "headroom": s["headroom"], "insertion_window": [s["window_lo"], s["window_hi"]] if s["window"] else None,
            "classify": classify}


def regc_files(frame, settings, stop_file="", ase_calc=None, lammps_potential=None):
    """{file: text}: regc_config.json, run_regc.py (and regc_calculator.py for a pySNOW calculator).
    ase_calc: (imports, lines defining `calc`) of the ASE dialog's calculator, for 'pySNOW ASE calculator'."""
    from snow.regc.driver import DIATOMICS
    s = settings
    cluster = is_nanoparticle(s, detect_geometry(frame) == "nanoparticle")
    if cluster:
        if len(frame.positions) < 4:
            raise ValueError("A nanoparticle REGC run needs a cluster of at least 4 atoms")
        if s["np_insertion"].startswith("window") and s["np_window_lo"] >= s["np_window_hi"]:
            raise ValueError("Insertion window: 'from' must be below 'to'")
        if s["np_insertion"].startswith("spherical") and s["np_shell_lo"] >= s["np_shell_hi"]:
            raise ValueError("Insertion shell: 'from' must be below 'to'")
    else:
        if frame.box is None or not frame.pbc[0] or not frame.pbc[1]:
            raise ValueError("A slab REGC run needs a structure periodic in x and y (Build → Surface slab), or "
                             "choose the nanoparticle geometry")
        cell = np.asarray(frame.box, float)
        if not np.allclose(cell - np.diag(np.diag(cell)), 0.0, atol=1e-6):
            raise ValueError("REGC needs an orthogonal cell: build the slab with 'orthogonal'")
    gas = s["gas"].strip()
    temps = _numbers(s["temperatures"])
    if len(temps) < 1:
        raise ValueError("Give the temperatures")
    from snow.misc.constants import mass
    m = s["mass"] or float(mass.get(gas, 0.0))
    if not m:
        raise ValueError(f"Give the mass of {gas}")
    calc_name = s["calculator"]
    calc = {"type": {"EMT": "EMT", "EAM": "EAM", "LAM": "LAMMPS", "pyS": "ASE"}[calc_name[:3]]}
    files = {}
    elements = regc_elements(frame, gas)
    if calc["type"] == "EAM":
        potential = os.path.expanduser(s["potential"].strip())
        if not potential or not os.path.isfile(potential):
            raise ValueError("Choose the EAM potential file")
        calc["potential"] = os.path.abspath(potential)
    if calc["type"] == "LAMMPS":
        if _manual(s):
            if not s["pair_style"].strip():
                raise ValueError("Give pair_style and pair_coeff (or use the 'Interatomic potential' page)")
            species = s["species"].split() or elements
            cmds = [f"pair_style {s['pair_style'].strip()}", f"pair_coeff {s['pair_coeff'].strip()}"]
        else:
            if lammps_potential is None:
                raise ValueError("Choose the potential in the 'Interatomic potential' page")
            species = elements
            cmds, generated = lammps_commands(lammps_potential, elements)
            files.update(generated)
        missing = set(elements) - set(species)
        if missing:
            raise ValueError(f"The potential's elements do not include {', '.join(sorted(missing))}")
        calc.update(pair_commands=cmds, species=species, min_distance=s["min_distance"] or None)
    if calc["type"] == "ASE":
        if ase_calc is None:
            raise ValueError("Choose the calculator in 'ML potentials / ASE' first")
        imports, lines = ase_calc
        files["regc_calculator.py"] = ("\"\"\"Calculator of the REGC run (from pySNOW's ASE dialog).\"\"\"\n\n"
                                       + "\n".join(imports) + "\n\n\ndef make_calc():\n"
                                       + "\n".join("    " + ln for ln in lines) + "\n    return calc\n")
    if _diatomic(s):
        tab = DIATOMICS.get(gas)
        bond = s["bond_length"] or (tab[0] if tab else 0.0)
        wav = s["wavenumber"] or (tab[1] if tab else 0.0)
        if not bond or not wav:
            raise ValueError(f"No tabulated {gas}2 constants: give the bond length and the vibration")
        reservoir = {"type": "diatomic", "d0": s["d0"], "bond_length": bond, "wavenumber": wav,
                     "symmetry": tab[2] if tab else 2}
        ladder = {"temperatures_K": temps,
                  "pressures_bar": list(np.geomspace(s["p_min"], s["p_max"], int(s["n_p"])))}
    else:
        reservoir = {"type": "mu"}
        ladder = {"temperatures_K": temps, "mu_eV": list(np.linspace(s["mu_min"], s["mu_max"], int(s["n_mu"])))}
    config = {
        "mode": "check" if s["mode"].startswith("check") else "run", "structure_file": "structure.xyz",
        "stop_file": stop_file or "STOP_SNOW",
        "geometry": _geometry(s, cluster),
        "gas": {"species": gas, "mass_amu": m}, "calculator": calc, "reservoir": reservoir, "ladder": ladder,
        "protocol": {"x0": s["x0"], "diffusion": s["diffusion"], "diffusion_steps": s["diffusion_steps"],
                     "timestep_fs": s["timestep_fs"], "hmc_dt_fs": s["timestep_fs"], "taut_fs": 20.0,
                     "n_steps": s["n_steps"], "chunk": s["chunk"], "record_every": s["record_every"],
                     "convergence_every": s["convergence_every"], "convergence_tol": s["convergence_tol"],
                     "trajectory_every": s["trajectory_every"], "workers": s["workers"], "seed": s["seed"]},
        "analysis": _analysis(s),
    }
    files["regc_config.json"] = json.dumps(config, indent=1)
    files["run_regc.py"] = ('"""REGC surface phase diagram, generated by pySNOW (snow.regc.driver)."""\n'
                            "from snow.regc.driver import main\n\nmain('regc_config.json')\n")
    return files


_PROGRESS_CACHE = {}


def regc_progress(directory):
    """Stages of a REGC run: setup › REGC steps (k/N, mean N, ρ(u) convergence) › MBAR › phase diagram."""
    path = os.path.join(directory, "run.log")
    try:
        stat = os.stat(path)
        key = (os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    except OSError:
        key = None
    if key is not None and key in _PROGRESS_CACHE:      # the live panel asks every tick: parse run.log on changes
        return copy.deepcopy(_PROGRESS_CACHE[key])
    try:
        with open(path, errors="replace") as f:
            log = f.read()
    except OSError:
        log = ""
    progress = _regc_progress(directory, log)
    if key is not None:
        if len(_PROGRESS_CACHE) > 32:
            _PROGRESS_CACHE.clear()
        _PROGRESS_CACHE[key] = copy.deepcopy(progress)
    return progress


def _regc_progress(directory, log):
    reached = [int(m) for m in re.findall(r"^\[stage (\d)/4\]", log, re.M)]
    current = max(reached) if reached else 1
    finished = "phase diagram written to regc.json" in log or "Check only" in log
    failed = "Traceback" in log and not finished
    steps = re.findall(r"^REGC (\d+)/(\d+) steps\s+(\d+) s\s+mean N = ([-\d.]+)(?:.*rho\(u\) change ([\d.]+))?", log,
                       re.M)
    names = ["Setup and checks", "REGC sampling", "MBAR analysis", "Phase diagram"]
    details = {}
    timing = re.search(r"timing: ([\d.]+) ms per REGC step per replica.*?= ([\d.]+) CPU-hours, ~(\d+) min", log)
    if timing:
        details[1] = f"{timing.group(1)} ms/step/replica, ≈ {timing.group(3)} min"
    fraction, eta, plot = None, "", None
    if steps:
        done, total, sec, mean_n, rho = steps[-1]
        done, total, sec = int(done), int(total), float(sec)
        details[2] = f"{done}/{total} steps, mean N = {mean_n}" + (f", ρ(u) change {rho}" if rho else "")
        if current == 2 and not finished:
            fraction = min(0.99, done / total)
            if done and sec:
                left = sec * (total - done) / done
                eta = f"{left / 3600:.1f} h" if left > 5400 else f"{left / 60:.0f} min" if left > 90 else \
                    f"{left:.0f} s"
        if len(steps) >= 2:
            plot = {"title": "Mean number of adsorbed atoms (all replicas)", "x": [int(x[0]) for x in steps],
                    "y": [float(x[3]) for x in steps], "ylabel": "⟨N⟩", "target": None, "xlabel": "REGC step"}
    stages = []
    for k, name in enumerate(names, 1):
        state = "done" if k < current or finished else "active" if k == current else "pending"
        if "Check only" in log and k > 1:
            state = "pending"
        stages.append((name, "error" if failed and state == "active" else state, details.get(k, "")))
    files = [os.path.join(directory, n) for n in ("run.log", "samples.npz", "progress.json")]
    return {"stages": stages, "plot": plot, "fraction": fraction, "eta": eta, "finished": finished, "files": files}


def regc_trajectory(directory):
    """Trajectory of a middle replica (followed live in the viewport), or the structure."""
    import glob
    paths = sorted(glob.glob(os.path.join(directory, "trajectories", "*.xyz")))
    return paths[len(paths) // 2] if paths else None


__all__ = ["regc_fields", "regc_files", "regc_progress", "regc_trajectory", "regc_elements", "lammps_commands",
           "detect_geometry", "is_nanoparticle", "CALCULATORS", "LAMMPS_SOURCES", "GEOMETRIES", "NP_INSERTION"]
