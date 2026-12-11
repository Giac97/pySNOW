"""Generation of LAMMPS input scripts and data files from a frame (units metal, atom_style atomic)."""

import os
from dataclasses import dataclass, field

import numpy as np

from snow.gui.core.fields import Field
from snow.gui.core.potentials import PAIR_STYLES, SMATBPair
from snow.gui.core.qe import StructureOptions, build_cell
from snow.misc.constants import mass as ATOMIC_MASS

TASKS = ["single point", "minimize", "minimize (atoms + box)", "md nve", "md nvt", "md npt", "md langevin",
         "protocol (stages)", "thermal conductivity (Green-Kubo)"]
PROTOCOL = "protocol (stages)"
GREEN_KUBO = "thermal conductivity (Green-Kubo)"
GK_INFO = "green_kubo.json"               # settings of a Green-Kubo run, read by the analysis
STAGE_KINDS = ("minimize", "md")          # basin hopping is only available with the ASE engine


def _task(v):
    return v["Run"]["task"]


def _md(v):
    return _task(v).startswith("md")


def _gk(v):
    return _task(v) == GREEN_KUBO


def _dynamics(v):
    return _md(v) or _task(v) in (PROTOCOL, GREEN_KUBO)


RUN_FIELDS = [
    Field("task", "choice", "minimize", choices=TASKS, always=True, label="Task",
          tooltip="minimize (atoms + box) relaxes the cell with fix box/relax; npt needs periodic directions"),
    Field("min_style", "choice", "cg", choices=["cg", "fire", "sd", "quickmin", "hftn"],
          when=lambda v: _task(v).startswith("minimize"), label="Minimizer"),
    Field("etol", "float", 0.0, when=lambda v: _task(v).startswith("minimize"), label="Energy tolerance",
          tooltip="Relative energy change (0 = only the force criterion)"),
    Field("ftol", "float", 1e-6, when=lambda v: _task(v).startswith("minimize"), label="Force tolerance (eV/Å)"),
    Field("maxiter", "int", 10000, when=lambda v: _task(v).startswith("minimize"), label="Max iterations",
          minimum=1, maximum=10**8),
    Field("timestep", "float", 0.002, when=lambda v: _md(v) or _gk(v), label="Time step (ps)",
          tooltip="metal units: 0.001 ps = 1 fs"),
    Field("steps", "int", 50000, when=_md, label="Steps", minimum=1, maximum=10**10),
    Field("temperature", "float", 300.0, when=lambda v: _md(v) or _gk(v), label="Temperature (K)"),
    Field("tdamp", "float", 0.1, when=lambda v: _task(v) in ("md nvt", "md npt", "md langevin", GREEN_KUBO),
          label="Temperature damping (ps)"),
    Field("gk_equil", "int", 20000, when=_gk, label="NVT equilibration steps", minimum=0, maximum=10**10,
          tooltip="Nosé-Hoover equilibration at the temperature before each NVE production run"),
    Field("gk_steps", "int", 200000, when=_gk, label="NVE production steps (per run)", minimum=1,
          maximum=10**10, tooltip="Rounded up to a multiple of sample interval × correlation length"),
    Field("gk_sample", "int", 5, when=_gk, label="Sample the heat flux every (steps)", minimum=1, maximum=10**6,
          tooltip="Interval s of the heat flux samples (a few fs: shorter than the fastest vibrations)"),
    Field("gk_corr", "int", 400, when=_gk, label="Correlation length (samples)", minimum=2, maximum=10**6,
          tooltip="Number p of correlation times of fix ave/correlate: the HCACF is computed up to "
                  "s × p × time step (it must decay to zero well before)"),
    Field("gk_runs", "int", 1, when=_gk, label="Independent runs", minimum=1, maximum=1000,
          tooltip="Runs with new random velocities (re-equilibrated): κ is averaged over them, their spread "
                  "gives the error bar"),
    Field("gk_stress", "choice", "centroid/stress/atom", choices=["centroid/stress/atom", "stress/atom"],
          when=_gk, label="Per-atom stress",
          tooltip="centroid/stress/atom is correct for many-body potentials (EAM, Tersoff, ...); stress/atom "
                  "only for pair potentials"),
    Field("pressure", "float", 0.0, when=lambda v: _task(v) in ("md npt", "minimize (atoms + box)"),
          label="Pressure (bar)"),
    Field("pdamp", "float", 1.0, when=lambda v: _task(v) == "md npt", label="Pressure damping (ps)"),
    Field("seed", "int", 12345, when=_dynamics, label="Random seed", minimum=1, maximum=2**31 - 1),
    Field("thermo", "int", 100, label="Thermo output every", minimum=1, maximum=10**9),
    Field("dump", "int", 100, label="Dump trajectory every (0 = no)", minimum=0, maximum=10**9),
    Field("dump_velocities", "bool", False, when=_dynamics, label="Dump velocities and image flags",
          tooltip="vx vy vz ix iy iz in the trajectory: exact VACF / vibrational DOS and unwrapped "
                  "diffusion (Analysis ▸ Diffusion)"),
    Field("skin", "float", 2.0, label="Neighbor skin (Å)"),
    Field("data_file", "str", "structure.data", label="Data file name"),
]


def default_values():
    return {"Run": {f.name: f.default for f in RUN_FIELDS}}


@dataclass
class LammpsPotential:
    style: str = "eam/alloy"
    files: list = field(default_factory=list)       # local paths: [potential] or [library, parameters] for meam
    smatb: dict = field(default_factory=dict)       # {(el_a, el_b): SMATBPair}
    lj: dict = field(default_factory=dict)          # {element: (epsilon eV, sigma Å)}
    lj_cutoff: float = 10.0
    kim_model: str = ""
    rgl_file: str = ""                              # RGL parameter file for the 'rgl' style


# --------------------------------------------------------------------------------------------
# Data file
# --------------------------------------------------------------------------------------------

def lammps_box(cell):
    """Restricted triclinic box of LAMMPS for a general cell (rows = vectors).

    Returns (lx, ly, lz, xy, xz, yz, new_cell) with new_cell = [[lx,0,0],[xy,ly,0],[xz,yz,lz]].
    """
    a, b, c = np.asarray(cell, float)
    if np.linalg.det(cell) < 0:
        raise ValueError("Left-handed cell: swap two cell vectors before writing a LAMMPS data file")
    lx = np.linalg.norm(a)
    xy = b @ a / lx
    ly = np.sqrt(b @ b - xy ** 2)
    xz = c @ a / lx
    yz = (b @ c - xy * xz) / ly
    lz = np.sqrt(c @ c - xz ** 2 - yz ** 2)
    new = np.array([[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]])
    return lx, ly, lz, xy, xz, yz, new


def type_order(frame):
    return list(dict.fromkeys(frame.elements.tolist()))


def data_file(frame, structure: StructureOptions) -> str:
    cell, pos, periodic = build_cell(frame, structure)
    lx, ly, lz, xy, xz, yz, new = lammps_box(cell)
    pos = pos @ np.linalg.inv(cell) @ new          # rotate into the LAMMPS orientation
    types = type_order(frame)
    lines = ["LAMMPS data file generated by pySNOW", "", f"{frame.n_atoms} atoms", f"{len(types)} atom types", "",
             f"0.0 {lx:.10f} xlo xhi", f"0.0 {ly:.10f} ylo yhi", f"0.0 {lz:.10f} zlo zhi"]
    if max(abs(xy), abs(xz), abs(yz)) > 1e-8:
        lines.append(f"{xy:.10f} {xz:.10f} {yz:.10f} xy xz yz")
    lines += ["", "Masses", ""]
    lines += [f"{k} {ATOMIC_MASS.get(el, 1.0):.4f}  # {el}" for k, el in enumerate(types, 1)]
    lines += ["", "Atoms  # atomic", ""]
    index = {el: k for k, el in enumerate(types, 1)}
    for i, (el, p) in enumerate(zip(frame.elements, pos), 1):
        lines.append(f"{i} {index[el]} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# Input script
# --------------------------------------------------------------------------------------------

def pair_lines(potential: LammpsPotential, types) -> list:
    style = potential.style
    names = [os.path.basename(f) for f in potential.files]
    els = " ".join(types)
    if style in ("eam/alloy", "eam/fs", "adp", "eam/cd", "eam/he", "meam/spline", "pace", "tersoff", "sw"):
        if not names:
            raise ValueError(f"Choose a potential file for pair_style {style}")
        return [f"pair_style      {style}", f"pair_coeff      * * {names[0]} {els}"]
    if style == "eam":
        if not names:
            raise ValueError("Choose a potential file for pair_style eam")
        if len(set(types)) > 1:
            raise ValueError("pair_style eam (funcfl) describes a single element: use eam/alloy for alloys")
        return ["pair_style      eam", f"pair_coeff      * * {names[0]}"]
    if style == "meam":
        if len(names) < 2:
            raise ValueError("MEAM needs a library file and a parameter file")
        return ["pair_style      meam", f"pair_coeff      * * {names[0]} {els} {names[1]} {els}"]
    if style == "rgl":
        if not potential.rgl_file:
            raise ValueError("Choose an RGL parameter file")
        return ["pair_style      eam/fs", f"pair_coeff      * * {rgl_table_name(types)} {els}"]
    if style == "smatb":
        lines = ["pair_style      smatb"]
        for i, a in enumerate(types, 1):
            for j, b in enumerate(types, 1):
                if j < i:
                    continue
                pair = potential.smatb.get((a, b)) or potential.smatb.get((b, a))
                if pair is None:
                    raise ValueError(f"Missing SMATB/RGL parameters for the pair {a}-{b}")
                lines.append(f"pair_coeff      {i} {j} {pair.r0:.6f} {pair.p:.6f} {pair.q:.6f} {pair.A:.6f} "
                             f"{pair.xi:.6f} {pair.rc1:.6f} {pair.rc2:.6f}  # {a}-{b}")
        return lines
    if style == "lj/cut":
        lines = [f"pair_style      lj/cut {potential.lj_cutoff:g}"]
        for i, el in enumerate(types, 1):
            if el not in potential.lj:
                raise ValueError(f"Missing Lennard-Jones parameters for {el}")
            eps, sigma = potential.lj[el]
            lines.append(f"pair_coeff      {i} {i} {eps:g} {sigma:g}  # {el}")
        lines.append("pair_modify     mix arithmetic")
        return lines
    if style == "kim":
        return [f"kim interactions {els}"]
    raise ValueError(f"Unknown pair style {style}")


def protocol_lines(stages, periodic, mobile, seed) -> list:
    """LAMMPS commands running the stages (snow.gui.core.ase_run.Stage) one after the other.

    Temperature ramps use the start/stop temperatures of the thermostats; velocities are created at the first MD
    stage after a minimization (or at the start) and kept between MD stages."""
    if not stages:
        raise ValueError("Add at least one stage (Protocol page)")
    lines = []
    velocities = False
    for k, s in enumerate(stages, 1):
        if s.kind not in STAGE_KINDS:
            raise ValueError(f"Stage {k}: {s.kind} is only available with the ASE engine (ML potentials dialog)")
        lines.append(f"# --- stage {k}: {s.describe()}")
        if s.kind == "minimize":
            if s.cell:
                if not any(periodic):
                    raise ValueError(f"Stage {k}: the box can only be relaxed for periodic systems")
                dims = "iso 0.0" if all(periodic) else " ".join(f"{a} 0.0" for a, q in zip("xyz", periodic) if q)
                lines.append(f"fix             relaxbox all box/relax {dims} vmax 0.001")
            lines += [f"min_style       {'fire' if s.optimizer == 'FIRE' else 'cg'}",
                      f"minimize        0.0 {s.fmax:g} {s.steps} {10 * s.steps}"]
            if s.cell:
                lines.append("unfix           relaxbox")
            velocities = False
        else:
            if s.thermostat != "nve" and min(s.t_start, s.t_end) <= 0:
                raise ValueError(f"Stage {k}: LAMMPS thermostats need temperatures > 0 K")
            lines.append(f"timestep        {s.timestep / 1000:g}")
            if not velocities:
                lines.append(f"velocity        {mobile} create {max(s.t_start, 1e-3):g} {seed + k} mom yes rot yes "
                             "dist gaussian")
                velocities = True
            lines.append(f"fix             integrate {mobile} nve")
            if s.thermostat == "langevin":
                damp = 1.0 / s.friction / 1000      # friction 1/fs -> damping time in ps
                lines.append(f"fix             thermostat {mobile} langevin {s.t_start:g} {s.t_end:g} {damp:g} "
                             f"{seed + k}")
            elif s.thermostat == "bussi":
                lines.append(f"fix             thermostat {mobile} temp/csvr {s.t_start:g} {s.t_end:g} "
                             f"{s.taut / 1000:g} {seed + k}")
            lines.append(f"run             {s.steps}")
            lines.append("unfix           integrate")
            if s.thermostat != "nve":
                lines.append("unfix           thermostat")
        lines.append("")
    return lines


def input_script(frame, values, potential: LammpsPotential, structure: StructureOptions, stages=None) -> str:
    run = values["Run"]
    task = run["task"]
    types = type_order(frame)
    _, _, periodic = build_cell(frame, structure)
    boundary = " ".join("p" if p else "s" for p in periodic)
    if task == "md npt" and not all(periodic):
        raise ValueError("NPT needs a periodic cell in all directions")
    if task == "minimize (atoms + box)" and not any(periodic):
        raise ValueError("The box can only be relaxed for periodic systems")
    fixed = []
    if structure.fix_selected and "Selection" in frame.properties:
        fixed = (np.flatnonzero(np.asarray(frame.properties["Selection"]).astype(bool)) + 1).tolist()

    lines = ["# LAMMPS input generated by pySNOW", ""]
    if potential.style == "kim":
        if not potential.kim_model:
            raise ValueError("Write the OpenKIM model identifier")
        lines.append(f"kim init        {potential.kim_model} metal")
    else:
        lines.append("units           metal")
    lines += ["atom_style      atomic", f"boundary        {boundary}", f"read_data       {run['data_file']}", ""]
    lines += pair_lines(potential, types)
    lines += ["", f"neighbor        {run['skin']:g} bin", "neigh_modify    every 1 delay 0 check yes", ""]

    mobile = "all"
    if fixed:
        lines.append("group           fixed id " + " ".join(str(i) for i in fixed))
        lines.append("group           mobile subtract all fixed")
        lines.append("fix             freeze fixed setforce 0.0 0.0 0.0")
        mobile = "mobile"
        lines.append("")

    lines += ["thermo_style    custom step temp pe ke etotal press vol", f"thermo          {run['thermo']}",
              "thermo_modify   flush yes"]
    if run["dump"] > 0 and task != "single point":
        extra = " vx vy vz ix iy iz" if run.get("dump_velocities") else ""
        lines += [f"dump            traj all custom {run['dump']} trajectory.lammpstrj id type element x y z fx fy fz"
                  + extra,
                  f"dump_modify     traj element {' '.join(types)} sort id"]
    lines.append("")

    if task == PROTOCOL:
        lines += protocol_lines(stages or [], periodic, mobile, run["seed"])
    elif task == GREEN_KUBO:
        if not all(periodic):
            raise ValueError("Green-Kubo thermal conductivity needs a periodic cell in all directions")
        if fixed:
            raise ValueError("Green-Kubo thermal conductivity: unfix the selected atoms (NVE of all atoms)")
        lines += green_kubo_lines(run)
    elif task == "single point":
        lines += ["run             0"]
    elif task.startswith("minimize"):
        if task == "minimize (atoms + box)":
            p = run["pressure"]
            dims = "iso" if all(periodic) else " ".join(f"{a} {p:g}" for a, q in zip("xyz", periodic) if q)
            lines.append(f"fix             relaxbox all box/relax {dims}" + (f" {p:g}" if dims == "iso" else "")
                         + " vmax 0.001")
        lines += [f"min_style       {run['min_style']}",
                  f"minimize        {run['etol']:g} {run['ftol']:g} {run['maxiter']} {10 * run['maxiter']}"]
    else:
        t = run["temperature"]
        lines += [f"timestep        {run['timestep']:g}",
                  f"velocity        {mobile} create {t:g} {run['seed']} mom yes rot yes dist gaussian"]
        if task == "md nve":
            lines.append(f"fix             integrate {mobile} nve")
        elif task == "md nvt":
            lines.append(f"fix             integrate {mobile} nvt temp {t:g} {t:g} {run['tdamp']:g}")
        elif task == "md npt":
            lines.append(f"fix             integrate {mobile} npt temp {t:g} {t:g} {run['tdamp']:g} "
                         f"iso {run['pressure']:g} {run['pressure']:g} {run['pdamp']:g}")
        elif task == "md langevin":
            lines += [f"fix             integrate {mobile} nve",
                      f"fix             thermostat {mobile} langevin {t:g} {t:g} {run['tdamp']:g} {run['seed']}"]
        lines.append(f"run             {run['steps']}")
    lines += ["", "write_data      final.data", 'print           "Final potential energy: $(pe) eV"']
    return "\n".join(lines) + "\n"


def green_kubo_steps(run):
    """NVE steps per production run: a multiple of the correlation window (sample interval × length)."""
    window = run["gk_sample"] * run["gk_corr"]
    return max(1, -(-run["gk_steps"] // window)) * window


def green_kubo_lines(run) -> list:
    """Heat flux J of the atoms (compute heat/flux from per-atom kinetic, potential energies and stresses) during
    NVE runs after an NVT equilibration, for the Green-Kubo thermal conductivity
    κ = V / (kB T²) ∫ <J(0)·J(t)> dt.

    Every run r writes the flux components (J·V, eV·Å/ps) every s steps to heatflux_r.dat (fix ave/time) and their
    running autocorrelation to hcacf_r.dat (fix ave/correlate); runs start from new random velocities."""
    t, s, p = run["temperature"], run["gk_sample"], run["gk_corr"]
    if t <= 0:
        raise ValueError("Green-Kubo: the temperature must be > 0 K")
    steps = green_kubo_steps(run)
    stress = run.get("gk_stress", "centroid/stress/atom")
    lines = ["# --- Green-Kubo thermal conductivity: heat flux autocorrelation in NVE",
             f"timestep        {run['timestep']:g}",
             "compute         gk_ke all ke/atom",
             "compute         gk_pe all pe/atom",
             f"compute         gk_stress all {stress} NULL virial",
             "compute         gk_flux all heat/flux gk_ke gk_pe gk_stress",
             ""]
    for r in range(1, run["gk_runs"] + 1):
        lines += [f"# run {r}: equilibration (NVT) and production (NVE)",
                  f"velocity        all create {t:g} {run['seed'] + r} mom yes rot yes dist gaussian"]
        if run["gk_equil"] > 0:
            lines += [f"fix             integrate all nvt temp {t:g} {t:g} {run['tdamp']:g}",
                      f"run             {run['gk_equil']}",
                      "unfix           integrate"]
        lines += ["fix             integrate all nve",
                  f"fix             gk_series all ave/time {s} 1 {s} c_gk_flux[1] c_gk_flux[2] c_gk_flux[3] "
                  f"c_thermo_temp file heatflux_{r}.dat",
                  f"fix             gk_corr all ave/correlate {s} {p} {s * p} c_gk_flux[1] c_gk_flux[2] "
                  f"c_gk_flux[3] type auto file hcacf_{r}.dat ave running",
                  f"run             {steps}",
                  "unfix           gk_corr",
                  "unfix           gk_series",
                  "unfix           integrate",
                  ""]
    return lines


def green_kubo_info(frame, values, structure: StructureOptions) -> str:
    """JSON settings of a Green-Kubo run (written next to the input) used by the analysis of its outputs."""
    import json
    run = values["Run"]
    cell, _, _ = build_cell(frame, structure)
    return json.dumps({"pysnow_lammps": "green_kubo", "units": "metal", "temperature": run["temperature"],
                       "volume": abs(float(np.linalg.det(cell))), "timestep": run["timestep"],
                       "sample_every": run["gk_sample"], "correlation_length": run["gk_corr"],
                       "production_steps": green_kubo_steps(run), "runs": run["gk_runs"],
                       "flux_files": [f"heatflux_{r}.dat" for r in range(1, run["gk_runs"] + 1)],
                       "correlation_files": [f"hcacf_{r}.dat" for r in range(1, run["gk_runs"] + 1)],
                       "n_atoms": int(frame.n_atoms)}, indent=1)


def rgl_table_name(types):
    return "".join(dict.fromkeys(types)) + "_rgl.eam.fs"


def generated_potential(potential: LammpsPotential, frame) -> dict:
    """{file name: text} of potential files generated from parameters (RGL tabulated as eam/fs)."""
    if potential.style == "rgl" and potential.rgl_file:
        from snow.gui.core.potentials import rgl_eam_fs
        types = type_order(frame)
        return {rgl_table_name(types): rgl_eam_fs(potential.rgl_file, types)}
    return {}


def potential_files(potential: LammpsPotential) -> dict:
    """{file name: source path} of the potential files copied next to the input."""
    if PAIR_STYLES[potential.style].parameters:
        return {}
    return {os.path.basename(f): f for f in potential.files if f}


__all__ = ["RUN_FIELDS", "GREEN_KUBO", "green_kubo_lines", "green_kubo_info", "LammpsPotential", "SMATBPair", "data_file", "input_script", "potential_files",
           "generated_potential", "lammps_box", "default_values"]
