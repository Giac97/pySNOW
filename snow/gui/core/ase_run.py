"""Python scripts running a protocol of stages (minimization, MD with temperature ramps, basin hopping) with any
ASE calculator: machine-learning potentials (MACE, fairchem/UMA, GRACE), xTB, EMT or user code.

The script writes, every `every` steps, a frame of an extended XYZ trajectory with the energy, the forces and
the stage/step/temperature/time in the comment line; pySNOW reads it while it is written (`read_ase_run`).
Stages run one after the other on the same atoms (the velocities of an MD stage are kept by the next one):

* minimize      ASE optimizer until fmax (or max steps), optionally with the cell (FrechetCellFilter)
* md            NVE (velocity Verlet), NVT Langevin or Bussi at a constant temperature or along a linear ramp
                T start -> T end (heating, annealing, quenching: the target is updated at every step)
* basin hopping Monte Carlo between local minima: random displacements of the atoms and, for alloys, exchanges
                of two atoms of different elements (chemical ordering), accepted with the Metropolis criterion at
                temperature T; accepted minima are written, the lowest one also to best.xyz

A clean stop (STOP_FILE) ends the current stage and skips the following ones; final.xyz is always written.
"""

import os
from dataclasses import asdict, dataclass

import numpy as np

from snow.gui.core.fields import Field
from snow.gui.core.run_output import RunOutput, RunStep


@dataclass(frozen=True)
class Calculator:
    package: str            # Python package the interpreter needs
    imports: tuple
    code: str               # expression building the calculator, formatted with the calculator values
    note: str = ""


CALCULATORS = {
    "MACE-MP (foundation model)": Calculator(
        "mace", ("from mace.calculators import mace_mp",),
        "mace_mp(model={mace_model!r}, device={device!r}, default_dtype={dtype!r}{dispersion})",
        "Universal MACE models trained on Materials Project / OMat data (downloaded on first use)."),
    "MACE (model file)": Calculator(
        "mace", ("from mace.calculators import MACECalculator",),
        "MACECalculator(model_paths={model_file!r}, device={device!r}, default_dtype={dtype!r})",
        "A MACE model trained by you (.model file)."),
    "fairchem UMA": Calculator(
        "fairchem", ("from fairchem.core import FAIRChemCalculator, pretrained_mlip",),
        "FAIRChemCalculator(pretrained_mlip.get_predict_unit({fairchem_model!r}, device={device!r}), "
        "task_name={fairchem_task!r})",
        "Meta's UMA models (Hugging Face access to facebook/UMA needed). Task: omat inorganic materials, omol "
        "molecules, oc20 catalysis (adsorbates on surfaces), odac MOFs, omc molecular crystals."),
    "GRACE (foundation model)": Calculator(
        "tensorpotential", ("from tensorpotential.calculator.foundation_models import grace_fm",),
        "grace_fm({grace_model!r})",
        "Graph ACE foundation models (downloaded on first use to ~/.cache/grace)."),
    "xTB (tblite)": Calculator(
        "tblite", ("from tblite.ase import TBLite",),
        "tblite_calculator(method={xtb_method!r}, verbosity=0{xtb_options})",
        "Semi-empirical tight binding (molecules, small clusters), with charge, spin and implicit solvent."),
    "EMT (ASE)": Calculator(
        "ase", ("from ase.calculators.emt import EMT",), "EMT()",
        "Effective medium theory for Al, Cu, Ag, Au, Ni, Pd, Pt (and H, C, N, O for tests): fast, for checks."),
    "Custom (Python code)": Calculator(
        "ase", (), "",
        "Write the Python lines that define `calc` (imports included) in the box below."),
}


def _calc(v):
    return v["calculator"]


XTB_SOLVENTS = ["water", "methanol", "ethanol", "acetonitrile", "acetone", "dmso", "dmf", "thf", "toluene", "benzene",
                "ch2cl2", "chcl3", "cs2", "ether", "hexane", "octanol", "woctanol", "ethylacetate", "aniline", "phenol",
                "nitromethane", "dioxane", "furane", "hexadecane", "benzaldehyde"]
GBSA_SOLVENTS = ["water", "methanol", "acetonitrile", "acetone", "dmso", "dmf", "thf", "toluene", "benzene", "ch2cl2",
                 "chcl3", "cs2", "ether", "hexane"]

# defines tblite_calculator(): only the options that the installed tblite knows are passed (old versions such as
# 0.3 have no charge/multiplicity/solvation keywords: a clear message instead of a TypeError deep in ASE)
_TBLITE_HELPER = '''def tblite_calculator(**options):
    supported = set(TBLite.default_parameters) | {"verbosity", "method"}
    unknown = sorted(set(options) - supported)
    if unknown:
        import sys
        raise SystemExit("The tblite of " + sys.executable + " does not support " + ", ".join(unknown) + ": run "
                         "with pySNOW's environment (Tools -> Install simulation codes and tools -> xTB, then choose "
                         "it on the Run page) or update tblite in this one (conda install -c conda-forge "
                         "'tblite-python>=0.7'; other packages may pin an older version)")
    return TBLite(**options)'''


def xtb_options(values) -> dict:
    """Non-default TBLite keywords of the calculator values (charge, multiplicity, solvation, ...)."""
    out = {}
    if int(values.get("xtb_charge", 0)):
        out["charge"] = int(values["xtb_charge"])
    if int(values.get("xtb_uhf", 0)):
        out["multiplicity"] = int(values["xtb_uhf"]) + 1
    if values.get("xtb_solvation", "none") != "none":
        model = values["xtb_solvation"].lower()
        if model == "gbsa" and values.get("xtb_solvent") not in GBSA_SOLVENTS:
            raise ValueError(f"GBSA has no parameters for {values.get('xtb_solvent')}: use ALPB")
        out["solvation"] = (model, values.get("xtb_solvent", "water"))
    if float(values.get("xtb_etemp", 300.0)) != 300.0:
        out["electronic_temperature"] = float(values["xtb_etemp"])
    if float(values.get("xtb_accuracy", 1.0)) != 1.0:
        out["accuracy"] = float(values["xtb_accuracy"])
    return out


CALC_FIELDS = [
    Field("calculator", "choice", "MACE-MP (foundation model)", choices=list(CALCULATORS), label="Calculator"),
    Field("mace_model", "choice", "medium", choices=["small", "medium", "large", "medium-mpa-0", "medium-omat-0",
                                                     "medium-0b3", "small-0b2"],
          when=lambda v: _calc(v) == "MACE-MP (foundation model)", label="Model",
          tooltip="medium-mpa-0: MPtrj + sAlex, the most accurate general model for materials"),
    Field("dispersion", "bool", False, when=lambda v: _calc(v) == "MACE-MP (foundation model)",
          label="D3 dispersion correction (needs torch-dftd)"),
    Field("model_file", "str", "", when=lambda v: _calc(v) == "MACE (model file)", label="Model file"),
    Field("fairchem_model", "choice", "uma-s-1p1", choices=["uma-s-1p1", "uma-s-1p2", "uma-m-1p1"],
          when=lambda v: _calc(v) == "fairchem UMA", label="Model"),
    Field("fairchem_task", "choice", "omat", choices=["omat", "omol", "oc20", "odac", "omc"],
          when=lambda v: _calc(v) == "fairchem UMA", label="Task"),
    Field("grace_model", "choice", "GRACE-2L-OAM", choices=["GRACE-1L-OAM", "GRACE-2L-OAM", "GRACE-1L-OMAT",
                                                             "GRACE-2L-OMAT", "GRACE-FS-OAM"],
          when=lambda v: _calc(v) == "GRACE (foundation model)", label="Model"),
    Field("xtb_method", "choice", "GFN2-xTB", choices=["GFN2-xTB", "GFN1-xTB", "IPEA1-xTB"],
          when=lambda v: _calc(v) == "xTB (tblite)", label="Method"),
    Field("xtb_charge", "int", 0, minimum=-50, maximum=50, when=lambda v: _calc(v) == "xTB (tblite)",
          label="Total charge (e)"),
    Field("xtb_uhf", "int", 0, minimum=0, maximum=50, when=lambda v: _calc(v) == "xTB (tblite)",
          label="Unpaired electrons", tooltip="0: closed shell (singlet); 1: doublet; 2: triplet..."),
    Field("xtb_solvation", "choice", "none", choices=["none", "ALPB", "GBSA"],
          when=lambda v: _calc(v) == "xTB (tblite)", label="Implicit solvent",
          tooltip="ALPB: analytical linearized Poisson-Boltzmann (recommended); GBSA: generalized Born (fewer "
                  "solvents). Needs tblite ≥ 0.4"),
    Field("xtb_solvent", "choice", "water", choices=XTB_SOLVENTS,
          when=lambda v: _calc(v) == "xTB (tblite)" and v.get("xtb_solvation", "none") != "none", label="Solvent",
          tooltip="GBSA is parametrized for: " + ", ".join(GBSA_SOLVENTS)),
    Field("xtb_etemp", "float", 300.0, minimum=0.0, maximum=50000.0,
          when=lambda v: _calc(v) == "xTB (tblite)", label="Electronic temperature (K)",
          tooltip="Fermi smearing of the occupations: raise it (e.g. 1000-5000 K) for metal clusters and small-gap "
                  "systems that do not converge"),
    Field("xtb_accuracy", "float", 1.0, minimum=1e-4, maximum=1000.0,
          when=lambda v: _calc(v) == "xTB (tblite)", label="Accuracy", tooltip="Smaller is tighter (default 1)"),
    Field("device", "choice", "cpu", choices=["cpu", "cuda"],
          when=lambda v: _calc(v) in ("MACE-MP (foundation model)", "MACE (model file)", "fairchem UMA"),
          label="Device"),
    Field("dtype", "choice", "float64", choices=["float64", "float32"],
          when=lambda v: _calc(v) in ("MACE-MP (foundation model)", "MACE (model file)"), label="Precision",
          tooltip="float64 for relaxations and phonons, float32 is faster for MD"),
]

RUN_FIELDS = [
    Field("every", "int", 10, label="Write a frame every (steps)", minimum=1, maximum=10**7,
          tooltip="Minimization steps, MD steps or accepted basin-hopping moves"),
    Field("seed", "int", 12345, label="Random seed", minimum=0, maximum=2**31 - 1),
    Field("trajectory", "str", "run.extxyz", label="Trajectory file"),
    Field("structure_file", "str", "structure.xyz", label="Structure file name"),
    Field("script_file", "str", "ase_run.py", label="Script file name"),
]

STAGE_KINDS = ["minimize", "md", "basin hopping"]
OPTIMIZERS = ["FIRE", "BFGS", "LBFGS", "BFGSLineSearch"]
THERMOSTATS = ["langevin", "bussi", "nve"]


@dataclass
class Stage:
    kind: str = "minimize"
    steps: int = 500                # max optimizer steps, MD steps or basin-hopping trials
    fmax: float = 0.05              # eV/Å (minimize and local relaxations of basin hopping)
    optimizer: str = "FIRE"
    cell: bool = False              # minimize also the cell
    thermostat: str = "langevin"
    t_start: float = 300.0          # K (md, basin hopping)
    t_end: float = 300.0            # K (md ramp)
    timestep: float = 2.0           # fs
    friction: float = 0.01          # 1/fs (langevin)
    taut: float = 100.0             # fs (bussi)
    dr: float = 0.3                 # Å, maximum random displacement (basin hopping)
    swap: float = 0.0               # probability of an exchange move (basin hopping, alloys)

    def describe(self) -> str:
        if self.kind == "minimize":
            return (f"minimize ({self.optimizer}{', cell' if self.cell else ''}) to {self.fmax:g} eV/Å, "
                    f"≤ {self.steps} steps")
        if self.kind == "md":
            ps = self.steps * self.timestep / 1000
            if self.thermostat == "nve":
                return f"MD NVE, {self.steps} steps × {self.timestep:g} fs ({ps:g} ps)"
            temp = (f"{self.t_start:g} K" if self.t_start == self.t_end
                    else f"{self.t_start:g} → {self.t_end:g} K")
            return f"MD NVT {self.thermostat} {temp}, {self.steps} steps × {self.timestep:g} fs ({ps:g} ps)"
        moves = f", {self.swap:.0%} exchanges" if self.swap > 0 else ""
        return f"basin hopping, {self.steps} trials at {self.t_start:g} K, Δr ≤ {self.dr:g} Å{moves}"


PRESETS = {
    "Relax": [Stage("minimize", 1000)],
    "Relax atoms + cell": [Stage("minimize", 1000, cell=True)],
    "MD NVT": [Stage("md", 10000, thermostat="langevin", t_start=300, t_end=300)],
    "Anneal": [Stage("minimize", 500), Stage("md", 5000, t_start=10, t_end=600),
               Stage("md", 10000, t_start=600, t_end=600), Stage("md", 20000, t_start=600, t_end=10),
               Stage("minimize", 1000)],
    "Melting ramp": [Stage("minimize", 500), Stage("md", 50000, t_start=300, t_end=1500)],
    "Global optimization": [Stage("minimize", 500), Stage("basin hopping", 200, fmax=0.05, t_start=1000,
                                                          dr=0.4, swap=0.0)],
    "Chemical ordering": [Stage("minimize", 500), Stage("basin hopping", 500, fmax=0.05, t_start=500,
                                                        dr=0.1, swap=0.9)],
}


def default_values():
    return {"Calculator": {f.name: f.default for f in CALC_FIELDS}, "Run": {f.name: f.default for f in RUN_FIELDS}}


def stages_from_state(items) -> list:
    names = Stage.__dataclass_fields__
    return [Stage(**{k: v for k, v in item.items() if k in names}) for item in items]


def stages_state(stages) -> list:
    return [asdict(s) for s in stages]


# --------------------------------------------------------------------------------------------
# Script
# --------------------------------------------------------------------------------------------

_HELPERS = '''

class StopRequested(Exception):
    pass


def check_stop():
    """Clean stop requested by pySNOW (file STOP_FILE in the run directory)."""
    if STOP_FILE and os.path.exists(STOP_FILE):
        raise StopRequested


def record(atoms, stage, kind, step, **info):
    """Append the configuration (energy, forces) to TRAJECTORY and print a line of the log."""
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    fmax = float(np.sqrt((forces ** 2).sum(axis=1).max())) if len(atoms) else 0.0
    head = []
    if atoms.cell.rank == 3:
        head.append('Lattice="' + ' '.join(f'{x:.8f}' for x in atoms.cell.array.ravel()) + '"')
    head.append('Properties=species:S:1:pos:R:3:forces:R:3')
    head.append(f'energy={energy:.8f} fmax={fmax:.6f} stage={stage} kind={kind.replace(" ", "_")} step={step}')
    head += [f'{k}={v:.6f}' for k, v in info.items()]
    head.append('pbc="' + ' '.join('T' if p else 'F' for p in atoms.pbc) + '"')
    lines = [str(len(atoms)), ' '.join(head)]
    for s, p, f in zip(atoms.get_chemical_symbols(), atoms.positions, forces):
        lines.append(f'{s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}')
    with open(TRAJECTORY, 'a') as out:
        out.write('\\n'.join(lines) + '\\n')
    extra = ''.join(f'  {k} = {v:.6g}' for k, v in info.items())
    print(f'stage {stage} {kind:<13} step {step:>8}  E = {energy:.6f} eV  fmax = {fmax:.4f} eV/Å{extra}',
          flush=True)
'''

_MD_HELPERS = '''

def set_target_temperature(dyn, temperature):
    if hasattr(dyn, 'set_temperature'):          # Langevin
        dyn.set_temperature(temperature_K=temperature)
    elif hasattr(dyn, 'target_kinetic_energy'):  # Bussi
        dyn.temp = units.kB * temperature
        dyn.target_kinetic_energy = 0.5 * dyn.temp * dyn.ndof


def run_md(dyn, stage, steps, t_start, t_end, timestep, time_start):
    """Run `steps` MD steps with the target temperature going linearly from t_start to t_end."""
    def observe():
        check_stop()
        if t_start != t_end:
            set_target_temperature(dyn, t_start + (t_end - t_start) * min(dyn.nsteps / steps, 1.0))
        if dyn.nsteps % EVERY == 0 or dyn.nsteps == steps:
            record(atoms, stage, 'md', dyn.nsteps, temperature=atoms.get_temperature(),
                   time=(time_start + dyn.nsteps * timestep) / 1000.0, target=t_start + (t_end - t_start)
                   * min(dyn.nsteps / steps, 1.0))
    dyn.attach(observe)
    dyn.run(steps)
    return time_start + dyn.nsteps * timestep
'''

_MIN_HELPERS = '''

def minimize(optimizer, stage, fmax, steps, target=None):
    """Run an optimizer on the atoms (or on a cell filter `target`) until fmax or `steps` steps."""
    opt = optimizer(target if target is not None else atoms, logfile=None)

    def observe():
        check_stop()
        if opt.nsteps % EVERY == 0:
            record(atoms, stage, 'minimize', opt.nsteps)
    opt.attach(observe)
    converged = opt.run(fmax=fmax, steps=steps)
    if opt.nsteps % EVERY:
        record(atoms, stage, 'minimize', opt.nsteps)
    print(f'stage {stage} minimize: {"converged" if converged else "not converged"} after {opt.nsteps} steps',
          flush=True)
'''

_BH_HELPERS = '''

def basin_hopping(stage, trials, temperature, dr, swap, fmax, steps, optimizer):
    """Monte Carlo between local minima: displacements of the free atoms or exchanges of two atoms of different
    elements, local relaxation, Metropolis acceptance at `temperature`. The atoms end in the best minimum."""
    global atoms
    free = np.ones(len(atoms), bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            free[constraint.get_indices()] = False

    def relax(a):
        opt = optimizer(a, logfile=None)
        opt.attach(check_stop)
        opt.run(fmax=fmax, steps=steps)
        return a.get_potential_energy()

    energy = relax(atoms)
    best_energy, best = energy, atoms.copy()
    write('best.xyz', best)
    record(atoms, stage, 'basin hopping', 0, best=best_energy)
    kT = units.kB * temperature
    accepted = 0
    for trial in range(1, trials + 1):
        check_stop()
        new = atoms.copy()
        new.calc = atoms.calc
        numbers = new.get_atomic_numbers()
        idx = np.flatnonzero(free)
        move = 'displace'
        if swap > 0 and len(set(numbers[idx])) > 1 and rng.random() < swap:
            i = rng.choice(idx)
            j = rng.choice(idx[numbers[idx] != numbers[i]])
            numbers[i], numbers[j] = numbers[j], numbers[i]
            new.set_atomic_numbers(numbers)
            move = 'exchange'
        else:
            new.positions[idx] += rng.uniform(-dr, dr, (len(idx), 3))
        new_energy = relax(new)
        accept = new_energy < energy or rng.random() < np.exp(-(new_energy - energy) / kT)
        if new_energy < best_energy - 1e-6:
            best_energy, best = new_energy, new.copy()
            write('best.xyz', best)
        print(f'stage {stage} trial {trial:>5} {move:<8} E = {new_energy:.6f} eV  '
              f'{"accepted" if accept else "rejected"}  best = {best_energy:.6f} eV', flush=True)
        if accept:
            atoms, energy = new, new_energy
            accepted += 1
            if accepted % EVERY == 0:
                record(atoms, stage, 'basin hopping', trial, best=best_energy)
    atoms = best
    atoms.calc = calc
    record(atoms, stage, 'basin hopping', trials, best=best_energy)
    print(f'stage {stage} basin hopping: {accepted}/{trials} accepted, best E = {best_energy:.6f} eV', flush=True)
'''


def calculator_lines(values: dict, custom_code: str):
    """(imports, lines defining `calc`)."""
    name = values["calculator"]
    spec = CALCULATORS[name]
    if name == "Custom (Python code)":
        code = custom_code.strip()
        if "calc" not in code:
            raise ValueError("The custom code must define `calc` (e.g. calc = EMT())")
        return [], code.splitlines()
    if name == "MACE (model file)" and not values.get("model_file"):
        raise ValueError("Choose the MACE model file")
    v = dict(values)
    v["dispersion"] = ", dispersion=True" if values.get("dispersion") else ""
    for f in CALC_FIELDS:                                   # states saved before a field existed
        v.setdefault(f.name, f.default)
    lines = []
    if name == "xTB (tblite)":
        v["xtb_options"] = "".join(f", {k}={val!r}" for k, val in xtb_options(v).items())
        lines = _TBLITE_HELPER.splitlines() + [""]
    return list(spec.imports), lines + [f"calc = {spec.code.format(**v)}"]


def check_stages(stages, frame):
    if not stages:
        raise ValueError("Add at least one stage")
    for k, s in enumerate(stages, 1):
        if s.steps < 1:
            raise ValueError(f"Stage {k}: the number of steps must be positive")
        if s.kind == "md" and s.timestep <= 0:
            raise ValueError(f"Stage {k}: the time step must be positive")
        if s.kind == "md" and s.thermostat != "nve" and min(s.t_start, s.t_end) < 0:
            raise ValueError(f"Stage {k}: negative temperature")
        if s.kind == "basin hopping":
            if s.t_start <= 0:
                raise ValueError(f"Stage {k}: basin hopping needs a temperature > 0")
            if s.swap > 0 and len(set(frame.elements.tolist())) < 2:
                raise ValueError(f"Stage {k}: exchange moves need at least two elements")
            if not 0 <= s.swap <= 1:
                raise ValueError(f"Stage {k}: the exchange probability must be between 0 and 1")


_EXECSTACK_PREAMBLE = """
# glibc >= 2.41 refuses libraries that ask for an executable stack (conda-forge mctc-lib, used by tblite): restart
# with the tunable that allows it (pySNOW sets it when it runs the script; this is for runs started by hand)
if sys.platform.startswith("linux") and "glibc.rtld.execstack" not in os.environ.get("GLIBC_TUNABLES", ""):
    os.environ["GLIBC_TUNABLES"] = ":".join(filter(None, [os.environ.get("GLIBC_TUNABLES"), "glibc.rtld.execstack=2"]))
    os.execv(sys.executable, getattr(sys, "orig_argv", [sys.executable] + sys.argv))
"""


def script_header(title, description, imports, trajectory, stop_file, every, seed) -> list:
    """Docstring, imports (a dict used as an ordered set), constants and the record/stop helpers of a script."""
    imports = dict(imports)
    for line in ("import os", "import numpy as np", "from ase.io import read, write"):
        imports.setdefault(line, True)
    tblite = any("tblite" in i for i in imports)
    if tblite:
        imports.setdefault("import sys", True)
    std = sorted(i for i in imports if i.startswith("import ") and i != "import numpy as np")
    third = ["import numpy as np"] + sorted(i for i in imports if i.startswith("from "))
    head = [f'"""{title} run generated by pySNOW.', "", *description, '"""', ""]
    head += std + (_EXECSTACK_PREAMBLE.splitlines() if tblite else [])
    head += [""] + third + ["", f"TRAJECTORY = {trajectory!r}", f"STOP_FILE = {stop_file!r}",
                            f"EVERY = {int(every)}", f"rng = np.random.default_rng({int(seed)})"]
    return head + _HELPERS.splitlines()


def script(frame, values: dict, stages: list, custom_code: str = "", fixed=(), stop_file: str = "",
           engine_label: str = "") -> str:
    """Text of the Python script running `stages` on the structure file with the calculator of `values`.

    values: {"Calculator": {...}, "Run": {...}} (see default_values); fixed: indices of fixed atoms (FixAtoms).
    """
    calc, run = values["Calculator"], values["Run"]
    check_stages(stages, frame)
    calc_imports, calc_lines = calculator_lines(calc, custom_code)
    kinds = {s.kind for s in stages}
    md = [s for s in stages if s.kind == "md"]
    imports = {"import os": True, "import numpy as np": True, "from ase.io import read, write": True}
    if md or "basin hopping" in kinds:
        imports["from ase import units"] = True
    optimizers = sorted({s.optimizer for s in stages if s.kind in ("minimize", "basin hopping")})
    if optimizers:
        imports[f"from ase.optimize import {', '.join(optimizers)}"] = True
    if any(s.kind == "minimize" and s.cell for s in stages):
        imports["from ase.filters import FrechetCellFilter"] = True
    if fixed or "basin hopping" in kinds:
        imports["from ase.constraints import FixAtoms"] = True
    if md:
        imports["from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation"] \
            = True
    for s in md:
        imports[{"nve": "from ase.md.verlet import VelocityVerlet", "langevin": "from ase.md.langevin import Langevin",
                 "bussi": "from ase.md.bussi import Bussi"}[s.thermostat]] = True
    for line in calc_imports:
        imports[line] = True

    title = engine_label or calc["calculator"]
    head = script_header(title, [f"Stage {k}: {s.describe()}" for k, s in enumerate(stages, 1)], imports,
                         run["trajectory"], stop_file, run["every"], run["seed"])
    if any(s.kind == "minimize" for s in stages):
        head += _MIN_HELPERS.splitlines()
    if md:
        head += _MD_HELPERS.splitlines()
    if "basin hopping" in kinds:
        head += _BH_HELPERS.splitlines()

    body = ["", "", f"print({'pySNOW run: ' + title!r}, flush=True)", f"atoms = read({run['structure_file']!r})"]
    if fixed:
        body.append(f"atoms.set_constraint(FixAtoms(indices={list(map(int, fixed))}))")
    body += calc_lines + ["atoms.calc = calc", "if os.path.exists(TRAJECTORY):", "    os.remove(TRAJECTORY)",
                          "time_fs = 0.0", "", "try:"]
    periodic = bool(any(frame.pbc)) and frame.box is not None
    velocities_set = False
    for k, s in enumerate(stages, 1):
        body.append(f"    # --- stage {k}: {s.describe()}")
        if s.kind == "minimize":
            target = ", target=FrechetCellFilter(atoms)" if s.cell else ""
            body.append(f"    minimize({s.optimizer}, {k}, fmax={s.fmax:g}, steps={s.steps}{target})")
            velocities_set = False      # the optimizer leaves the atoms at rest
        elif s.kind == "md":
            if not velocities_set:
                body.append(f"    MaxwellBoltzmannDistribution(atoms, temperature_K={s.t_start:g}, rng=rng)")
                body.append("    Stationary(atoms)")
                if not periodic:
                    body.append("    ZeroRotation(atoms)")
                velocities_set = True
            dt = f"{s.timestep:g} * units.fs"
            t_end = s.t_start if s.thermostat == "nve" else s.t_end      # NVE: no target temperature
            if s.thermostat == "nve":
                body.append(f"    dyn = VelocityVerlet(atoms, timestep={dt}, logfile=None)")
            elif s.thermostat == "langevin":
                body.append(f"    dyn = Langevin(atoms, timestep={dt}, temperature_K={s.t_start:g}, "
                            f"friction={s.friction:g} / units.fs, logfile=None, rng=rng)")
            else:
                body.append(f"    dyn = Bussi(atoms, timestep={dt}, temperature_K={s.t_start:g}, "
                            f"taut={s.taut:g} * units.fs, logfile=None, rng=rng)")
            body.append(f"    time_fs = run_md(dyn, {k}, {s.steps}, {s.t_start:g}, {t_end:g}, {s.timestep:g}, "
                        "time_fs)")
        else:
            body.append(f"    basin_hopping({k}, trials={s.steps}, temperature={s.t_start:g}, dr={s.dr:g}, "
                        f"swap={s.swap:g}, fmax={s.fmax:g}, steps=500, optimizer={s.optimizer})")
            velocities_set = False
    body += ["except StopRequested:", "    print('Stopped on request', flush=True)", "",
             "write('final.xyz', atoms)", "print(f'Final energy: {atoms.get_potential_energy():.6f} eV', flush=True)"]
    return "\n".join(head + body) + "\n"


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------

def log_file(trajectory: str) -> str:
    """Standard output of the script: run.extxyz -> run.log."""
    return os.path.splitext(trajectory)[0] + ".log"


def read_ase_run(path: str, log_path: str = None) -> RunOutput:
    """Steps of a trajectory written by a pySNOW ASE script, and the end of the run from its log (by default the
    .log file next to the trajectory, if any)."""
    if log_path is None and os.path.isfile(log_file(path)):
        log_path = log_file(path)
    out = RunOutput(steps=[], code="ASE", calculation="protocol", scf_label="")
    for info, step, pbc in iter_steps(path):
        if pbc is not None:
            out.pbc = pbc
        if "temperature" in info:
            step.temperature = float(info["temperature"])
        if "time" in info:
            step.time = float(info["time"])
        for key in ("stage", "step"):
            if key in info:
                step.extra[key] = int(info[key])
        if "kind" in info:
            step.extra["kind"] = info["kind"].replace("_", " ")
        for key in ("target", "best"):
            if key in info:
                step.extra[key] = float(info[key])
        out.steps.append(step)
    md = [k for k, st in enumerate(out.steps) if st.temperature is not None]
    if md:
        out.series["Temperature (K)"] = (md, [out.steps[k].temperature for k in md])
        out.series["Target temperature (K)"] = (md, [out.steps[k].extra.get("target", np.nan) for k in md])
    if log_path:
        read_log(out, log_path, (" converged after ", "basin hopping:"))
    return out


def iter_steps(path):
    """(comment info, RunStep, pbc or None) of every complete frame of an extended XYZ written by pySNOW scripts."""
    from snow.gui.core.io import parse_extxyz_comment
    with open(path, "r", errors="replace") as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        if i + 2 + n > len(lines):
            return                      # frame still being written
        info = parse_extxyz_comment(lines[i + 1])
        rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
        i += 2 + n
        try:
            elements = [r[0] for r in rows]
            positions = np.array([[float(x) for x in r[1:4]] for r in rows])
            forces = np.array([[float(x) for x in r[4:7]] for r in rows]) if rows and len(rows[0]) >= 7 else None
        except (ValueError, IndexError):
            return
        cell = (np.array([float(x) for x in info["Lattice"].split()]).reshape(3, 3) if "Lattice" in info else None)
        pbc = tuple(s.upper().startswith("T") for s in info["pbc"].split()) if "pbc" in info else None
        step = RunStep(elements=elements, positions=positions, cell=cell, forces=forces,
                       energy=float(info["energy"]) if "energy" in info else None)
        yield info, step, pbc


def read_log(out, log_path, keywords=()):
    """Version, messages (lines starting with 'Stopped on request'/'Final energy' or containing `keywords`), and
    status (done after 'Final energy', error after a traceback) from the standard output of a pySNOW script."""
    out.extra_files.append(log_path)
    try:
        with open(log_path, "r", errors="replace") as f:
            log = f.read()
    except OSError:
        return ""
    for line in log.splitlines():
        s = line.strip()
        if s.startswith("pySNOW run: ") and not out.version:
            out.version = s[len("pySNOW run: "):]
        if s.startswith("Stopped on request") or s.startswith("Final energy") or any(k in s for k in keywords):
            out.messages.append(s)
        if s.startswith("Traceback"):
            out.status = "error"
    if out.status == "error":
        out.error = log.strip().splitlines()[-1][:300]
    elif any(m.startswith("Final energy") for m in out.messages):
        out.status = "done"
    return log


__all__ = ["CALCULATORS", "CALC_FIELDS", "RUN_FIELDS", "Stage", "PRESETS", "script", "read_ase_run"]
