"""Quantum ESPRESSO tasks beyond pw.x, run as workflows (snow.electronic.workflow.run_workflow):

* post        scf → pp.x: charge density, spin density, electrostatic potential (planar average, work function),
              ELF as cube files; nscf → projwfc.x (DOS/PDOS); bands
* optics      TDDFPT: turbo_lanczos.x + turbo_spectrum.x (absorption spectrum) or turbo_davidson.x (excitations),
              for molecules; epsilon.x (dielectric function, independent particles) for crystals
* phonons     ph.x at Γ (+ dielectric tensor, Born charges, Raman tensor) → dynmat.x: modes, IR and Raman;
              or on a q-grid → q2r.x → matdyn.x: phonon bands and DOS
* hubbard     scf with a HUBBARD card → hp.x: Hubbard U from linear response (DFPT)
* wannier     scf → nscf on the full grid → wannier90.x -pp → pw2wannier90.x → wannier90.x: maximally localized
              Wannier functions (centres, spreads, interpolated bands)
* orderings   one scf per collinear magnetic configuration (ferro- and antiferromagnetic arrangements of the
              moments): relative energies
* stm         scf → nscf (no symmetry, empty bands) → pp.x plot_num = 5 per sample bias: Tersoff-Hamann LDOS cubes
              for STM images (snow.electronic.stm, results panel results_stm)
* fatbands    scf → bands along the path → projwfc.x (k-resolved projections, filproj): orbital-projected bands
              (snow.electronic.fatbands, results panel results_fatbands)
* bader       scf → pp.x valence density (plot_num = 0) and, with PAW, the all-electron density (plot_num = 21) as
              the reference of the partition: Bader charges (snow.electronic.bader, results panel results_bader)
* workfunction, surface_energy, adsorption, eos, elastic, density_difference, bonding, effective_mass: see
              snow.electronic.qe_analysis_tasks (results panels results_workfunction, results_surface_energy,
              results_qe_adsorption, results_qe_eos, results_elastic, results_density_difference, results_bonding,
              results_effective_mass)

`build_task` writes the inputs and the steps; `collect` (called by run_workflow after every step) reads the
results; `workflow_progress` gives the stages of any workflow run for the live panel.
"""

import itertools
import json
import math
import os
import re
from dataclasses import replace

import numpy as np

from snow.electronic import qe_analysis_tasks as XA
from snow.electronic.workflow import read_text
from snow.gui.core.fields import Field

RY = 13.605693122994
BOHR = 0.529177210903
CM_PER_MEV = 8.0655439

TASKS = {
    "post": "Densities, potential, DOS and bands (pp.x, projwfc.x)",
    "optics": "Optical spectrum (TDDFPT for molecules, epsilon.x for crystals)",
    "phonons": "Phonons, IR and Raman (ph.x)",
    "hubbard": "Hubbard U from linear response (hp.x)",
    "wannier": "Wannier functions (wannier90)",
    "orderings": "Magnetic orderings (energies of ferro/antiferro configurations)",
    "stm": "STM images (Tersoff-Hamann, pp.x)",
    "fatbands": "Fat bands: orbital-projected band structure (projwfc.x)",
    "bader": "Bader charges (pp.x densities)",
    **XA.TASKS,
}
# programs that run serially (no MPI launcher)
SERIAL = {"dynmat.x", "q2r.x", "matdyn.x", "turbo_spectrum.x", "wannier90.x", "lobster"}
PLOTS = {"density": (0, "Charge density", "e/bohr³"), "spin": (6, "Spin density", "μB/bohr³"),
         "potential": (11, "Electrostatic potential (bare + Hartree)", "Ry"), "elf": (8, "ELF", "")}


def task_fields(task, periodic=True):
    """Settings of a task (Field list); periodic: the structure is a crystal/slab (shows the band options)."""
    _periodic = lambda v: periodic        # noqa: E731
    if task in XA.TASKS:
        return XA.task_fields(task, periodic)
    if task == "post":
        return [
            Field("relax", "choice", "none", choices=["none", "relax", "vc-relax"], label="Relax first"),
            Field("density", "bool", True, label="Charge density (cube)"),
            Field("spin", "bool", False, label="Spin density (cube, nspin = 2)"),
            Field("potential", "bool", False, label="Electrostatic potential (cube, planar average, work function)",
                  tooltip="Work function = vacuum level of the planar average − Fermi level (slabs with vacuum)"),
            Field("axis", "choice", "z", choices=["x", "y", "z"], label="Planar average along",
                  when=lambda v: v["potential"]),
            Field("elf", "bool", False, label="Electron localization function (cube, norm-conserving)"),
            Field("dos", "bool", False, label="DOS and projected DOS (nscf + projwfc.x)"),
            Field("bands", "bool", False, label="Band structure", when=_periodic),
        ]
    if task == "optics":
        return [
            Field("method", "choice", "turbo_lanczos", label="Method",
                  choices=["turbo_lanczos", "turbo_davidson", "epsilon"],
                  tooltip="turbo_lanczos: absorption spectrum of a molecule (TDDFPT, Liouville-Lanczos); "
                          "turbo_davidson: the lowest excitations with oscillator strengths; epsilon: dielectric "
                          "function of a crystal (independent particles, norm-conserving pseudopotentials)"),
            Field("emax", "float", 15.0, label="Spectrum up to (eV)", minimum=1.0, maximum=60.0),
            Field("broadening", "float", 0.15, label="Broadening (eV)", minimum=0.01, maximum=2.0),
            Field("itermax", "int", 1500, label="Lanczos iterations", minimum=100, maximum=100000,
                  when=lambda v: v["method"] == "turbo_lanczos",
                  tooltip="More iterations: converged spectrum to higher energies"),
            Field("n_states", "int", 10, label="Excited states", minimum=1, maximum=500,
                  when=lambda v: v["method"] == "turbo_davidson"),
            Field("nscf_spacing", "float", 0.1, label="nscf k-spacing (1/Å)", minimum=0.02, maximum=1.0,
                  when=lambda v: v["method"] == "epsilon"),
            Field("band_factor", "float", 3.0, label="Empty bands: occupied ×", minimum=1.2, maximum=20.0,
                  when=lambda v: v["method"] == "epsilon"),
            Field("intrasmear", "float", 0.1, label="Metals: Drude (intraband) broadening (eV)", minimum=0.0,
                  maximum=2.0, when=lambda v: v["method"] == "epsilon",
                  tooltip="With smearing occupations epsilon.x treats the crystal as a metal: the intraband "
                          "(Drude) term with this broadening is added to the interband one (broadened by the "
                          "'Broadening' above). Use fixed occupations for insulators"),
        ]
    if task == "phonons":
        return [
            Field("mode", "choice", "Γ point (modes, IR, Raman)", label="Phonons",
                  choices=["Γ point (modes, IR, Raman)", "dispersion (q-grid, bands and DOS)"]),
            Field("ir", "bool", True, label="Dielectric tensor and Born charges (IR, LO-TO): insulators only",
                  when=lambda v: v["mode"].startswith("Γ")),
            Field("raman", "bool", False, label="Raman tensor (LDA, norm-conserving)",
                  when=lambda v: v["mode"].startswith("Γ")),
            Field("nq", "int", 4, label="q-grid (n × n × n)", minimum=1, maximum=16,
                  when=lambda v: not v["mode"].startswith("Γ")),
            Field("tr2_ph", "float", 1e-14, label="ph.x convergence (tr2_ph)", minimum=1e-20, maximum=1e-8),
            Field("band_density", "float", 40.0, label="q-points per 1/Å along the path", minimum=2, maximum=500,
                  when=lambda v: not v["mode"].startswith("Γ")),
        ]
    if task == "hubbard":
        return [
            Field("manifolds", "str", "", label="Hubbard manifolds",
                  tooltip="e.g. Fe-3d, O-2p (empty: the d/f shells of the transition metals, lanthanides and "
                          "actinides)"),
            Field("projector", "choice", "ortho-atomic", choices=["ortho-atomic", "atomic"],
                  label="Projectors"),
            Field("nq", "int", 2, label="q-grid of hp.x (n × n × n)", minimum=1, maximum=10),
            Field("conv_thr_chi", "float", 1e-5, label="Convergence of the response (conv_thr_chi)",
                  minimum=1e-10, maximum=1e-2),
        ]
    if task == "wannier":
        return [
            Field("num_wann", "int", 4, label="Wannier functions (num_wann)", minimum=1, maximum=2000),
            Field("num_bands", "int", 0, label="Bands (0 = num_wann; more: disentanglement)", minimum=0,
                  maximum=4000),
            Field("projections", "str", "random", label="Projections",
                  tooltip="wannier90 syntax, ';' between lines, e.g. 'Si:sp3' or 'Fe:d;O:p' or 'random'"),
            Field("dis_win_max", "float", 0.0, label="Outer window maximum (eV, 0 = automatic)",
                  when=lambda v: v["num_bands"] > v["num_wann"]),
            Field("dis_froz_max", "float", 0.0, label="Frozen window maximum (eV, 0 = none)",
                  when=lambda v: v["num_bands"] > v["num_wann"]),
            Field("nk", "int", 4, label="k-grid (n × n × n)", minimum=1, maximum=20),
            Field("num_iter", "int", 200, label="Iterations", minimum=0, maximum=100000),
            Field("bands", "bool", True, label="Wannier-interpolated band structure", when=_periodic),
        ]
    if task == "orderings":
        return [
            Field("elements", "str", "", label="Magnetic elements",
                  tooltip="Comma separated; empty: the transition metals and rare earths of the structure"),
            Field("moment", "float", 3.0, label="Starting moment (μB)", minimum=0.1, maximum=10.0),
            Field("max_configs", "int", 8, label="At most configurations", minimum=2, maximum=200),
        ]
    if task == "stm":
        return [
            Field("biases", "str", "-1.0, 1.0", label="Sample biases (V)",
                  tooltip="One LDOS cube per bias (comma separated): negative = occupied states, positive = empty "
                          "states"),
            Field("normal", "choice", "auto", choices=["auto", "a", "b", "c"], label="Surface normal along",
                  tooltip="auto: the non-periodic axis of the structure, else c; the surface is on top"),
            Field("band_factor", "float", 1.6, label="Bands: occupied ×", minimum=1.1, maximum=10.0,
                  tooltip="Enough empty bands for the largest positive bias"),
        ]
    if task == "fatbands":
        return [
            Field("path", "str", "", label="Band path (empty: standard path)",
                  tooltip="e.g. GXWKGLUWLK,UX (ASE special points); empty: the standard path of the lattice"),
            Field("band_density", "float", 40.0, label="k-points per 1/Å along the path", minimum=2, maximum=500),
            Field("band_factor", "float", 1.3, label="Bands: occupied ×", minimum=1.0, maximum=10.0),
        ]
    if task == "bader":
        return [
            Field("method", "choice", "auto", choices=["auto", "bader program", "python"], label="Partition",
                  tooltip="auto: the Henkelman bader program if found, else pySNOW's near-grid partition"),
            Field("reference", "choice", "all-electron density if PAW", label="Partition of",
                  choices=["all-electron density if PAW", "valence density"],
                  tooltip="The basins of the all-electron density (cores included, maxima on the nuclei: "
                          "pp.x plot_num = 21, PAW pseudopotentials only); the charges always integrate the "
                          "valence density, charge = valence − population"),
            Field("vacuum", "float", 0.0, label="Vacuum threshold (e/Å³, 0 = none)", minimum=0.0, maximum=0.1),
        ]
    raise ValueError(f"Unknown task {task}")


def check_keys(task, settings):
    """Pseudopotential requirements (pseudos.TASK_REQUIREMENTS keys) of a task."""
    keys = list(XA.check_keys(task, settings)) if task in XA.TASKS else []
    if task == "optics":
        keys.append("epsilon" if settings.get("method") == "epsilon" else "turbo")
    if task == "phonons" and settings.get("raman") and settings.get("mode", "").startswith("Γ"):
        keys.append("raman")
    if task == "post" and settings.get("elf"):
        keys.append("elf")
    if task == "fatbands" or (task == "post" and settings.get("dos")):
        keys.append("projwfc")
    return tuple(keys)


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------

MAGNETIC = set("Sc Ti V Cr Mn Fe Co Ni Cu Y Zr Nb Mo Tc Ru Rh Pd Hf Ta W Re Os Ir Pt Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho "
               "Er Tm Yb U Np Pu".split())
HUBBARD_SHELL = {**{el: "3d" for el in "Sc Ti V Cr Mn Fe Co Ni Cu Zn".split()},
                 **{el: "4d" for el in "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd".split()},
                 **{el: "5d" for el in "Hf Ta W Re Os Ir Pt Au Hg".split()},
                 **{el: "4f" for el in "Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb".split()},
                 **{el: "5f" for el in "U Np Pu".split()}}


def _pw_writer(frame, values, species, structure, kpoints, extra, initial):
    import copy
    from snow.gui.core import qe
    prefix = values["CONTROL"].get("prefix") or "pwscf"
    outdir = values["CONTROL"].get("outdir") or "./out"

    def pw(calculation, kp=None, system=None, control=None, electrons=None, cards=None, frame_=None,
           initial_=None, prefix_=None, structure_=None):
        v = copy.deepcopy(values)
        v["CONTROL"]["calculation"] = calculation
        v["CONTROL"]["prefix"] = prefix_ or prefix
        v["CONTROL"]["outdir"] = outdir
        ex = dict(extra or {})
        for nl, changes in (("SYSTEM", system), ("CONTROL", control), ("ELECTRONS", electrons)):
            declared = {f.name for f in qe.NAMELISTS[nl]}
            for key, val in (changes or {}).items():
                if key in declared:
                    v[nl][key] = val
                else:                  # keys the dialog does not declare (nosym, noinv, ...): free lines
                    ex[nl] = (ex.get(nl) or "") + f"\n{key} = {qe.fortran(val)}"
        for (nl, key), val in qe.dynamics_corrections(v).items():
            v[nl][key] = val
        if cards is not None:
            ex["CARDS"] = cards
        return qe.pw_input(frame_ or frame, v, species, structure_ or structure, kp or kpoints, ex,
                           initial if initial_ is None else initial_)
    return pw, prefix, outdir


def _step(name, program, inp, out, **kw):
    return dict({"name": name, "program": program, "input": inp, "output": out}, **kw)


def build_task(task, settings, frame, values, species, structure, kpoints, extra=None, initial=None):
    """({file: text}, [steps], info) of a task (inputs of the arguments of snow.gui.core.qe.pw_input)."""
    from snow.electronic import workflow as W
    from snow.gui.core import qe
    s = dict(settings)
    pw, prefix, outdir = _pw_writer(frame, values, species, structure, kpoints, extra, initial)
    cell, _pos, periodic = qe.build_cell(frame, structure)
    files, steps = {}, []
    info = {"task": task, "prefix": prefix, "outdir": outdir, "settings": s, "results_kind": "qe_task",
            "elements": frame.elements.tolist(), "positions": np.asarray(frame.positions).tolist(),
            "cell": np.asarray(cell).tolist(), "periodic": list(periodic)}
    strict = {"conv_thr": min(float(values["ELECTRONS"].get("conv_thr", 1e-8)), 1e-10)}
    # ph.x, hp.x, epsilon.x and pw2wannier90.x cannot restart from a Γ-trick run: an explicit 1×1×1 grid instead
    full_k = replace(kpoints, mode="automatic", grid=(1, 1, 1), shift=(0, 0, 0)) if kpoints.mode == "gamma" \
        else kpoints
    if task in XA.TASKS:
        return XA.build(task, s, frame, values, species, structure, kpoints, extra, initial, pw, prefix, outdir,
                        info)

    if task == "post":
        wf = W.WorkflowSettings(relax=s["relax"], dos=s["dos"], bands=s.get("bands", False) and any(periodic))
        files, steps, winfo = W.workflow_inputs(frame, values, species, structure, kpoints, extra, initial, wf)
        info.update(labels=winfo["labels"], path=winfo["path"], lattice=winfo["lattice"])
        scf = next(i for i, st in enumerate(steps) if st["name"] == "scf")
        pp_steps = []
        for key, (plot_num, label, units) in PLOTS.items():
            if not s.get(key):
                continue
            if key == "spin" and int(values["SYSTEM"].get("nspin", 1)) != 2:
                continue
            files[f"pp_{key}.in"] = (f"&INPUTPP\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                                     f"  filplot = '{prefix}.{key}.dat'\n  plot_num = {plot_num}\n/\n"
                                     f"&PLOT\n  iflag = 3\n  output_format = 6\n  fileout = '{key}.cube'\n/\n")
            pp_steps.append(_step(key, "pp.x", f"pp_{key}.in", f"pp_{key}.out", collect="cube", cube=f"{key}.cube",
                                  label=label, units=units, axis=s.get("axis", "z")))
        steps[scf + 1:scf + 1] = pp_steps
        info["results_kind"] = "qe_task"
        return files, steps, info

    if task == "optics":
        method = s["method"]
        if method != "epsilon" and any(periodic):
            raise ValueError("TDDFPT (turbo_*) here is for molecules: use epsilon.x for crystals, or a box "
                             "without periodicity (CELL & POSITIONS → vacuum)")
        if method == "epsilon" and not any(periodic):
            raise ValueError("epsilon.x is for crystals: use TDDFPT (turbo_lanczos/turbo_davidson) for molecules")
        if method == "epsilon":
            files[f"{prefix}.scf.pwi"] = pw("scf", full_k, electrons=strict)
            steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
            nscf_kp = replace(kpoints, mode="spacing", spacing=s["nscf_spacing"], shift=(0, 0, 0))
            files[f"{prefix}.nscf.pwi"] = pw("nscf", nscf_kp, system={"nosym": True, "noinv": True})
            steps.append(_step("nscf", "pw.x", f"{prefix}.nscf.pwi", f"{prefix}.nscf.pwo", nbnd=True,
                               band_factor=s["band_factor"]))
            metal = values["SYSTEM"].get("occupations") == "smearing"
            intra = f"  intrasmear = {float(s.get('intrasmear') or 0.1):g}\n" if metal else ""
            files["epsilon.in"] = (f"&INPUTPP\n  outdir = '{outdir}'\n  prefix = '{prefix}'\n"
                                   "  calculation = 'eps'\n/\n&ENERGY_GRID\n  smeartype = 'gauss'\n"
                                   f"  intersmear = {s['broadening']:g}\n{intra}  wmin = 0.0\n"
                                   f"  wmax = {s['emax']:g}\n  nw = {int(s['emax'] / 0.02)}\n/\n")
            info["metal"] = metal
            steps.append(_step("epsilon", "epsilon.x", "epsilon.in", "epsilon.out", collect="epsilon"))
            return files, steps, info
        # TDDFPT: no symmetry needed for a molecule, Γ only
        gamma = replace(kpoints, mode="gamma")
        files[f"{prefix}.scf.pwi"] = pw("scf", gamma, system={"occupations": "fixed", "nosym": True},
                                        electrons=strict)
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        if method == "turbo_lanczos":
            n = int(s["itermax"])
            files["lanczos.in"] = (f"&lr_input\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                                   f"  restart_step = {max(100, n // 5)}\n/\n&lr_control\n  itermax = {n}\n"
                                   "  ipol = 4\n/\n")
            steps.append(_step("lanczos", "turbo_lanczos.x", "lanczos.in", "lanczos.out"))
            files["spectrum.in"] = (f"&lr_input\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                                    f"  itermax0 = {n}\n  itermax = {max(20000, 10 * n)}\n"
                                    f"  extrapolation = 'osc'\n  epsil = {s['broadening'] / RY:.6f}\n"
                                    f"  units = 1\n  start = 0.0\n  end = {s['emax']:g}\n  increment = 0.01\n"
                                    "  ipol = 4\n/\n")
            steps.append(_step("spectrum", "turbo_spectrum.x", "spectrum.in", "spectrum.out", stdin=True,
                               collect="turbo_spectrum"))
        else:
            n = int(s["n_states"])
            files["davidson.in"] = (f"&lr_input\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n/\n&lr_dav\n"
                                    f"  num_eign = {n}\n  num_init = {2 * n}\n  num_basis_max = {max(60, 20 * n)}\n"
                                    "  residue_conv_thr = 1.0d-4\n  start = 0.0\n"
                                    f"  finish = {s['emax'] / RY:.4f}\n  step = 0.0005\n"
                                    f"  broadening = {s['broadening'] / RY:.5f}\n  reference = 0.3\n/\n")
            steps.append(_step("davidson", "turbo_davidson.x", "davidson.in", "davidson.out",
                               collect="turbo_davidson"))
        info["results_kind"] = "uvvis"
        return files, steps, info

    if task == "phonons":
        files[f"{prefix}.scf.pwi"] = pw("scf", full_k, electrons={"conv_thr": 1e-12})
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        asr = "crystal" if any(periodic) else "zero-dim"
        masses = {sp.element: sp.mass for sp in species}
        info["masses"] = [masses.get(el, 1.0) for el in frame.elements]
        if s["mode"].startswith("Γ"):
            flags = ""
            if s.get("ir"):
                flags += "  epsil = .true.\n"
            if s.get("raman"):
                flags += "  lraman = .true.\n"
            files["ph.in"] = (f"phonons at Gamma\n&INPUTPH\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                              f"  fildyn = '{prefix}.dyn'\n  tr2_ph = {s['tr2_ph']:.1e}\n{flags}/\n0.0 0.0 0.0\n")
            steps.append(_step("ph", "ph.x", "ph.in", "ph.out"))
            files["dynmat.in"] = f"&INPUT\n  fildyn = '{prefix}.dyn'\n  asr = '{asr}'\n/\n"
            steps.append(_step("dynmat", "dynmat.x", "dynmat.in", "dynmat.out", stdin=True, collect="dynmat",
                               fildyn=f"{prefix}.dyn"))
            info["results_kind"] = "vibrations"
            return files, steps, info
        if not any(periodic):
            raise ValueError("Phonon dispersion needs a periodic structure: use the Γ point for molecules")
        nq = int(s["nq"])
        files["ph.in"] = (f"phonon dispersion\n&INPUTPH\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                          f"  fildyn = '{prefix}.dyn'\n  tr2_ph = {s['tr2_ph']:.1e}\n  ldisp = .true.\n"
                          f"  nq1 = {nq}\n  nq2 = {nq}\n  nq3 = {nq}\n/\n")
        steps.append(_step("ph", "ph.x", "ph.in", "ph.out"))
        files["q2r.in"] = f"&INPUT\n  fildyn = '{prefix}.dyn'\n  zasr = 'crystal'\n  flfrc = '{prefix}.fc'\n/\n"
        steps.append(_step("q2r", "q2r.x", "q2r.in", "q2r.out", stdin=True))
        kpts, labels, path_text, lattice = W.band_path(cell, periodic, "", s["band_density"])
        files["matdyn.in"] = (f"&INPUT\n  asr = 'crystal'\n  flfrc = '{prefix}.fc'\n  flfrq = '{prefix}.freq'\n"
                              "  q_in_cryst_coord = .true.\n/\n" + f"{len(kpts)}\n"
                              + "".join(f"  {k[0]:.8f} {k[1]:.8f} {k[2]:.8f}\n" for k in kpts))
        steps.append(_step("matdyn", "matdyn.x", "matdyn.in", "matdyn.out", stdin=True, collect="matdyn_bands"))
        nd = max(8, 4 * nq)
        files["matdyn_dos.in"] = (f"&INPUT\n  asr = 'crystal'\n  flfrc = '{prefix}.fc'\n  dos = .true.\n"
                                  f"  fldos = '{prefix}.phdos'\n  nk1 = {nd}\n  nk2 = {nd}\n  nk3 = {nd}\n"
                                  "  deltaE = 1.0\n/\n")
        steps.append(_step("phonon DOS", "matdyn.x", "matdyn_dos.in", "matdyn_dos.out", stdin=True,
                           collect="matdyn_dos"))
        info.update(results_kind="phonons", qpoints=np.asarray(kpts).tolist(),
                    labels={str(k): v for k, v in labels.items()}, path=path_text)
        return files, steps, info

    if task == "hubbard":
        manifolds = [m.strip() for m in re.split(r"[,;\s]+", s.get("manifolds") or "") if m.strip()]
        if not manifolds:
            manifolds = [f"{el}-{HUBBARD_SHELL[el]}" for el in dict.fromkeys(frame.elements.tolist())
                         if el in HUBBARD_SHELL]
        if not manifolds:
            raise ValueError("No Hubbard manifold: write them (e.g. Fe-3d, O-2p)")
        card = f"HUBBARD {{{s['projector']}}}\n" + "\n".join(f"U {m} 1.0d-8" for m in manifolds)
        files[f"{prefix}.scf.pwi"] = pw("scf", full_k, electrons=strict, cards=card)
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        nq = int(s["nq"]) if any(periodic) else 1
        files["hp.in"] = (f"&INPUTHP\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n  nq1 = {nq}\n  nq2 = {nq}\n"
                          f"  nq3 = {nq}\n  conv_thr_chi = {s['conv_thr_chi']:.1e}\n/\n")
        steps.append(_step("hp", "hp.x", "hp.in", "hp.out", collect="hp"))
        info.update(manifolds=manifolds, projector=s["projector"])
        return files, steps, info

    if task == "wannier":
        if not any(periodic):
            raise ValueError("Wannier functions need a periodic cell")
        nw = int(s["num_wann"])
        nb = max(nw, int(s["num_bands"] or nw))
        n = int(s["nk"])
        kgrid = [(i / n, j / n, l / n) for i in range(n) for j in range(n) for l in range(n)]
        files[f"{prefix}.scf.pwi"] = pw("scf", full_k, electrons=strict)
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        text = pw("nscf", system={"nosym": True, "noinv": True, "nbnd": nb})
        block = (f"K_POINTS crystal\n  {len(kgrid)}\n"
                 + "".join(f"  {a:.10f} {b:.10f} {c:.10f} {1 / len(kgrid):.10f}\n" for a, b, c in kgrid))
        from snow.electronic.workflow import _replace_kpoints
        files[f"{prefix}.nscf.pwi"] = _replace_kpoints(text, block)
        steps.append(_step("nscf", "pw.x", f"{prefix}.nscf.pwi", f"{prefix}.nscf.pwo"))
        seed = prefix
        frac = np.asarray(frame.positions - (frame.origin if frame.box is not None else 0)) @ np.linalg.inv(cell)
        projections = "\n".join(p.strip() for p in (s.get("projections") or "random").split(";") if p.strip())
        win = [f"num_wann = {nw}", f"num_bands = {nb}", f"num_iter = {int(s['num_iter'])}", "write_xyz = true",
               "begin unit_cell_cart", "ang"] + ["  " + " ".join(f"{x:.10f}" for x in v) for v in cell] + \
              ["end unit_cell_cart", "begin atoms_frac"] + \
              [f"  {el} " + " ".join(f"{x:.10f}" for x in f) for el, f in zip(frame.elements, frac)] + \
              ["end atoms_frac", "begin projections", projections, "end projections"]
        if nb > nw:
            if s.get("dis_win_max"):
                win.append(f"dis_win_max = {s['dis_win_max']:g}")
            if s.get("dis_froz_max"):
                win.append(f"dis_froz_max = {s['dis_froz_max']:g}")
        if s.get("bands"):
            kpts, labels, path_text, lattice = W.band_path(cell, periodic, "", 40.0)
            special = [(int(k), lab) for k, lab in sorted(labels.items(), key=lambda kv: int(kv[0]))]
            win += ["bands_plot = true", "begin kpoint_path"]
            for (i, a), (j, b) in zip(special, special[1:]):
                ka, kb = kpts[i], kpts[j]
                win.append(f"  {a} {ka[0]:.6f} {ka[1]:.6f} {ka[2]:.6f}  {b} {kb[0]:.6f} {kb[1]:.6f} {kb[2]:.6f}")
            win.append("end kpoint_path")
            info["band_labels"] = [lab for _, lab in special]
        win += [f"mp_grid = {n} {n} {n}", "begin kpoints"] + \
               [f"  {a:.10f} {b:.10f} {c:.10f}" for a, b, c in kgrid] + ["end kpoints"]
        files[f"{seed}.win"] = "\n".join(win) + "\n"
        steps.append(_step("wannier90 -pp", "wannier90.x", f"{seed}.win", "wannier90_pp.log",
                           args=["{program}", "-pp", seed], marker=None, product=f"{seed}.nnkp"))
        files["pw2wan.in"] = (f"&INPUTPP\n  outdir = '{outdir}'\n  prefix = '{prefix}'\n  seedname = '{seed}'\n"
                              "  write_mmn = .true.\n  write_amn = .true.\n  write_unk = .false.\n/\n")
        steps.append(_step("pw2wannier90", "pw2wannier90.x", "pw2wan.in", "pw2wan.out"))
        steps.append(_step("wannier90", "wannier90.x", f"{seed}.win", "wannier90.log",
                           args=["{program}", seed], marker=None, product=f"{seed}.wout", collect="wannier",
                           seed=seed))
        return files, steps, info

    if task == "orderings":
        from snow.gui.core.qe import AtomicInitial
        wanted = {e.strip() for e in (s.get("elements") or "").split(",") if e.strip()} or MAGNETIC
        sites = [i for i, el in enumerate(frame.elements) if el in wanted]
        if len(sites) < 2:
            raise ValueError("At least two magnetic atoms are needed (choose the magnetic elements)")
        configs = magnetic_configurations(len(sites), int(s["max_configs"]))
        info["configs"] = []
        for k, signs in enumerate(configs):
            moments = np.zeros(frame.n_atoms)
            moments[sites] = np.asarray(signs) * float(s["moment"])
            init = AtomicInitial(moments=moments, charges=None,
                                 z_valence=dict(initial.z_valence) if initial is not None else {})
            name = f"cfg{k}"
            files[f"{name}.pwi"] = pw("scf", system={"nspin": "2"}, initial_=init, prefix_=f"{prefix}_{name}")
            steps.append(_step(name, "pw.x", f"{name}.pwi", f"{name}.pwo", collect="energy", config=k))
            info["configs"].append({"name": name, "signs": list(map(int, signs)), "sites": sites,
                                    "label": ordering_label(signs)})
        return files, steps, info

    if task == "stm":
        if not any(periodic):
            raise ValueError("STM images need a slab: a periodic cell with vacuum above the surface")
        from snow.gui.core.electronic_tasks import _surface_axis, parse_biases
        biases = parse_biases(s["biases"])
        files[f"{prefix}.scf.pwi"] = pw("scf", full_k, electrons=strict)
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        # all the k-points of the grid (time reversal kept): the LDOS has the symmetry of the surface
        files[f"{prefix}.nscf.pwi"] = pw("nscf", full_k, system={"nosym": True})
        steps.append(_step("nscf", "pw.x", f"{prefix}.nscf.pwi", f"{prefix}.nscf.pwo", nbnd=True,
                           band_factor=s["band_factor"]))
        for k, bias in enumerate(biases):
            name = f"ldos_{bias:+.2f}V"
            files[f"pp_stm{k}.in"] = (f"&INPUTPP\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                                      f"  filplot = '{prefix}.stm{k}.dat'\n  plot_num = 5\n"
                                      f"  sample_bias = {bias / RY:.8f}\n/\n"
                                      f"&PLOT\n  iflag = 3\n  output_format = 6\n  fileout = '{name}.cube'\n/\n")
            steps.append(_step(f"STM {bias:+.2f} V", "pp.x", f"pp_stm{k}.in", f"pp_stm{k}.out", collect="stm",
                               cube=f"{name}.cube", bias=bias))
        info.update(results_kind="stm", stm_axis=_surface_axis(frame, s["normal"]),
                    method="Tersoff-Hamann (Quantum ESPRESSO pp.x)")
        return files, steps, info

    if task == "fatbands":
        if not any(periodic):
            raise ValueError("A band structure needs a periodic structure")
        wf = W.WorkflowSettings(relax="none", dos=False, bands=True, path=s["path"].strip(),
                                band_density=s["band_density"], band_factor=s["band_factor"])
        files, steps, winfo = W.workflow_inputs(frame, values, species, structure, kpoints, extra, initial, wf)
        for st in steps:
            if st.get("nbnd"):
                st["band_factor"] = s["band_factor"]
        files[f"{prefix}.projwfc.in"] = (f"&PROJWFC\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                                         f"  filproj = '{prefix}.fat'\n  filpdos = '{prefix}.bandpdos'\n"
                                         "  lsym = .false.\n/\n")
        steps.append(_step("projwfc", "projwfc.x", f"{prefix}.projwfc.in", f"{prefix}.projwfc.out",
                           collect="fatbands", filproj=f"{prefix}.fat", bands_output=f"{prefix}.bands.pwo"))
        info.update(labels=winfo["labels"], path=winfo["path"], lattice=winfo["lattice"], results_kind="fatbands",
                    method="Quantum ESPRESSO projwfc.x (Löwdin projections)")
        return files, steps, info

    if task == "bader":
        files[f"{prefix}.scf.pwi"] = pw("scf", electrons=strict)
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        paw = s["reference"].startswith("all-electron") and _all_paw(species, values["CONTROL"].get("pseudo_dir"))
        densities = [("valence", 0)] + ([("all_electron", 21)] if paw else [])
        for key, plot_num in densities:
            files[f"pp_{key}.in"] = (f"&INPUTPP\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                                     f"  filplot = '{prefix}.{key}.dat'\n  plot_num = {plot_num}\n/\n"
                                     f"&PLOT\n  iflag = 3\n  output_format = 6\n  fileout = '{key}.cube'\n/\n")
            steps.append(_step(f"{key.replace('_', '-')} density", "pp.x", f"pp_{key}.in", f"pp_{key}.out"))
        steps[-1].update(collect="bader", density="valence.cube", reference="all_electron.cube" if paw else None)
        info.update(results_kind="bader")
        return files, steps, info
    raise ValueError(f"Unknown task {task}")


def _all_paw(species, pseudo_dir):
    """Whether every pseudopotential is PAW (pp.x can then write the all-electron density)."""
    from snow.gui.core.pseudos import upf_info
    try:
        return all(upf_info(os.path.join(pseudo_dir or ".", sp.pseudo)).pseudo_type == "PAW" for sp in species)
    except OSError:
        return False


def magnetic_configurations(n, max_configs=8):
    """Sign patterns of n moments (the first one up): ferromagnetic, then the most compensated ones, then the
    others, at most max_configs."""
    patterns = [(1,) + rest for rest in itertools.product((1, -1), repeat=n - 1)]
    patterns.sort(key=lambda p: (0 if all(x == 1 for x in p) else 1, abs(sum(p)), p))
    return patterns[:max(2, max_configs)]


def ordering_label(signs):
    total = sum(signs)
    if total == len(signs):
        return "ferromagnetic"
    if total == 0:
        return "antiferromagnetic"
    return f"ferrimagnetic ({total:+d})"


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------

def collect(step, body, results, cfg, directory):
    """Read the results of a finished step into `results` (see the module docstring)."""
    kind = step.get("collect")
    if kind and kind.startswith("x_"):        # tasks of snow.electronic.qe_analysis_tasks
        XA.collect(step, body, results, cfg, directory)
        return
    if kind == "cube":
        path = os.path.join(directory, step["cube"])
        entry = {"name": step["name"], "label": step.get("label", step["name"]), "path": path,
                 "units": step.get("units", "")}
        results.setdefault("volumes", []).append(entry)
        if step["name"] == "potential":
            results["planar_average"] = planar_average(path, step.get("axis", "z"))
    elif kind == "epsilon":
        prefix = cfg["prefix"]
        try:
            ei = read_epsilon_table(os.path.join(directory, f"epsi_{prefix}.dat"))
            er = read_epsilon_table(os.path.join(directory, f"epsr_{prefix}.dat"))
            ok = np.all(np.isfinite(ei), axis=1) & np.all(np.isfinite(er), axis=1)    # overflows (metals, ω → 0)
            ei, er = ei[ok], er[ok]
            results["dielectric"] = {"energy_eV": ei[:, 0].tolist(), "eps2": ei[:, 1:4].tolist(),
                                     "eps1": er[:, 1:4].tolist(), "metal": bool(cfg.get("metal")),
                                     "intrasmear": cfg["settings"].get("intrasmear") if cfg.get("metal") else None}
        except (OSError, ValueError, IndexError):
            pass
    elif kind == "turbo_spectrum":
        try:
            d = np.loadtxt(os.path.join(directory, f"{cfg['prefix']}.plot_S.dat"), comments="#")
            d = d[d[:, 0] > 0]
            de = d[1, 0] - d[0, 0]
            grid = np.arange(d[0, 0], d[-1, 0], 0.01) if de > 0.01 else d[:, 0]
            results["uvvis"] = {"continuous": True, "energies_eV": grid.tolist(),
                                "S_per_eV": np.interp(grid, d[:, 0], d[:, 1]).tolist(), "R_per_eV": None,
                                "sigma_eV": cfg["settings"]["broadening"] / 2.355, "directions": ["x", "y", "z"]}
        except (OSError, ValueError, IndexError):
            pass
    elif kind == "turbo_davidson":
        try:
            d = np.atleast_2d(np.loadtxt(os.path.join(directory, f"{cfg['prefix']}.eigen"), comments="#"))
            results["uvvis"] = {"energies_eV": d[:, 1].tolist(), "wavelengths_nm": d[:, 2].tolist(),
                                "f_osc": d[:, 3].tolist()}
        except (OSError, ValueError, IndexError):
            pass
    elif kind == "dynmat":
        results.update(read_dynmat(body, os.path.join(directory, step["fildyn"]), cfg))
    elif kind == "matdyn_bands":
        results.update(read_matdyn_bands(directory, cfg))
    elif kind == "matdyn_dos":
        try:
            d = np.loadtxt(os.path.join(directory, f"{cfg['prefix']}.phdos"), comments="#")
            results["dos_meV"] = (d[:, 0] / CM_PER_MEV).tolist()
            results["dos"] = d[:, 1].tolist()
        except (OSError, ValueError, IndexError):
            pass
    elif kind == "hp":
        results["hubbard"] = read_hp(read_text(os.path.join(directory, f"{cfg['prefix']}.Hubbard_parameters.dat"))
                                     or body)
        results["hubbard_card"] = hubbard_card(results["hubbard"], cfg.get("projector", "ortho-atomic"))
    elif kind == "wannier":
        results.update(read_wannier(directory, step["seed"], cfg))
    elif kind == "energy":
        mag = re.findall(r"total magnetization\s+=\s+([-\d.]+)", body)
        absm = re.findall(r"absolute magnetization\s+=\s+([-\d.]+)", body)
        config = dict(cfg["configs"][step["config"]])
        config.update(energy_eV=XA.total_energy(body),
                      magnetization=float(mag[-1]) if mag else None,
                      abs_magnetization=float(absm[-1]) if absm else None)
        results.setdefault("orderings", []).append(config)
    elif kind == "stm":
        results.setdefault("ldos", []).append({"bias": step["bias"], "path": step["cube"]})
        results.update(axis=cfg.get("stm_axis", 2), method=cfg.get("method"), fermi=results.get("fermi"))
    elif kind == "fatbands":
        from snow.electronic.bands import read_pw_bands
        from snow.electronic.fatbands import qe_fatbands, save_npz
        fermi = results.get("fermi_scf")
        bands_output = os.path.join(directory, step["bands_output"])
        distances = read_pw_bands(bands_output).distances
        ticks = [[float(distances[int(k)]), "Γ" if v in ("G", "Gamma") else v]
                 for k, v in sorted(cfg.get("labels", {}).items(), key=lambda kv: int(kv[0]))
                 if int(k) < len(distances)]
        fat = qe_fatbands(bands_output, os.path.join(directory, step["filproj"]), cfg["elements"], fermi, ticks)
        save_npz(os.path.join(directory, "fatbands.npz"), fat)
        results.update(data="fatbands.npz", ticks=ticks, fermi=fermi, method=cfg.get("method"))
    elif kind == "bader":
        from snow.electronic.bader import atomic_charges, qe_valences
        valence = qe_valences(read_text(os.path.join(directory, f"{cfg['prefix']}.scf.pwo")))
        if len(valence) != len(cfg["elements"]) or any(np.isnan(valence)):
            raise ValueError("Valence charges not found in the scf output")
        method = {"bader program": "bader", "python": "python"}.get(cfg["settings"].get("method"), "auto")
        reference = os.path.join(directory, step["reference"]) if step.get("reference") else None
        r = atomic_charges(os.path.join(directory, step["density"]), valence, reference, method,
                           periodic=cfg.get("periodic"), vacuum=float(cfg["settings"].get("vacuum") or 0.0),
                           workdir=os.path.join(directory, "bader"))
        r["note"] = ("partition of the all-electron density (PAW), valence density integrated" if reference else
                     "partition of the valence (pseudo) density") + ": charge = valence − population"
        results.update({k: v for k, v in r.items() if k not in ("elements",)})


def read_epsilon_table(path):
    """Columns of an epsilon.x table (fixed-width Fortran fields of 15 characters, which run together or overflow
    to '*****' for the large values of metals at low energy: NaN)."""
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            line = line.rstrip("\n")
            fields = [line[k:k + 15] for k in range(0, len(line), 15)]
            try:
                row = [float(x) for x in line.split()]
            except ValueError:
                row = []
            if len(row) < 2:                # numbers run together: fixed-width fields
                row = []
                for x in fields:
                    try:
                        row.append(float(x))
                    except ValueError:
                        row.append(np.nan)
            rows.append(row)
    width = max(len(r) for r in rows)
    return np.array([r + [np.nan] * (width - len(r)) for r in rows], float)


def planar_average(path, axis="z"):
    """Planar average of a potential cube (Ry) along an axis: {'x' (Å), 'v_eV'}."""
    from snow.electronic.volumetric import read_cube
    vf = read_cube(path)
    volume = next(iter(vf.volumes.values()))
    data = np.asarray(volume.data, float) * BOHR ** 3        # read_cube converts 1/bohr³ → 1/Å³: undone
    k = "xyz".index(axis)
    other = tuple(i for i in range(3) if i != k)
    v = data.mean(axis=other) * RY                  # Ry -> eV
    length = float(np.linalg.norm(volume.span[k]))
    return {"axis": axis, "x": np.linspace(0, length, len(v), endpoint=False).tolist(), "v_eV": v.tolist()}


def read_dynmat(text, fildyn, cfg):
    """Modes, IR and Raman of dynmat.x (and the eigenvectors of the dynamical matrix file) in the format of
    vib.json (snow.gui.app.results_panel.VibrationsPanel)."""
    table = []
    header = re.search(r"# mode\s+\[cm-1\][^\n]*\n", text)
    raman = header is not None and "Raman" in header.group(0)
    if header:
        for line in text[header.end():].splitlines():
            parts = line.split()
            if len(parts) < 4 or not parts[0].isdigit():
                break
            table.append([float(x) for x in parts[1:]])
    table = np.asarray(table, float).reshape(-1, 5 if raman else 3) if table else np.zeros((0, 3))
    freqs = table[:, 0] if len(table) else np.zeros(0)
    n = len(cfg["elements"])
    modes = []
    dyn = read_text(fildyn)
    for block in re.split(r"freq \(\s*\d+\)", dyn.split("Diagonalizing")[-1])[1:]:
        rows = re.findall(r"\(\s*([-\d.]+)\s+[-\d.]+\s+([-\d.]+)\s+[-\d.]+\s+([-\d.]+)\s+[-\d.]+\s*\)", block)
        if len(rows) >= n:
            modes.append([[float(a), float(b), float(c)] for a, b, c in rows[:n]])
    if len(modes) != len(freqs):
        modes = [[[0.0, 0.0, 0.0]] * n for _ in freqs]
    energies = freqs / CM_PER_MEV / 1000.0
    out = {"pysnow_results": "vibrations", "indices": list(range(n)), "frequencies_cm": freqs.tolist(),
           "energies_eV": energies.tolist(), "modes": modes, "zpe_eV": float(0.5 * energies[energies > 0].sum()),
           "elements": cfg["elements"], "positions": cfg["positions"],
           "cell": cfg["cell"] if any(cfg["periodic"]) else None, "pbc": cfg["periodic"],
           "masses": cfg.get("masses"), "ir_intensities_km_mol": None, "raman_activities_A4_amu": None,
           "depolarization_ratios": None, "code": "Quantum ESPRESSO (ph.x, dynmat.x)"}
    if len(table) and table.shape[1] >= 3 and np.any(table[:, 2] != 0):
        out["ir_intensities_km_mol"] = (table[:, 2] * 42.2561).tolist()     # (D/A)^2/amu -> km/mol
    if raman and len(table):
        out["raman_activities_A4_amu"] = table[:, 3].tolist()
        out["depolarization_ratios"] = table[:, 4].tolist()
    eps = re.search(r"Dielectric constant in cartesian axis\s*\n\s*\n((?:\s*\([^)]*\)\s*\n){3})", read_text(
        os.path.join(os.path.dirname(fildyn), "ph.out")))
    if eps:
        out["dielectric_tensor"] = [[float(x) for x in row.strip(" ()\n").split()]
                                    for row in eps.group(1).strip().splitlines()]
    return out


def read_matdyn_bands(directory, cfg):
    """Phonon bands of matdyn.x along the path, in the format of phonons.json."""
    prefix = cfg["prefix"]
    try:
        d = np.loadtxt(os.path.join(directory, f"{prefix}.freq.gp"))
    except (OSError, ValueError):
        return {}
    cell = np.asarray(cfg["cell"], float)
    recip = 2 * np.pi * np.linalg.inv(cell).T
    q = np.asarray(cfg["qpoints"], float) @ recip
    x = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    labels = {int(k): v for k, v in cfg.get("labels", {}).items()}
    special = sorted(labels)
    bands = d[:, 1:] / CM_PER_MEV
    return {"pysnow_results": "phonons", "x": x.tolist(), "special_x": [float(x[i]) for i in special],
            "labels": [labels[i] for i in special], "bands_meV": bands.tolist(),
            "min_meV": float(bands.min()), "dos": [], "dos_meV": [], "code": "Quantum ESPRESSO (ph.x, matdyn.x)"}


def read_hp(text):
    """Rows (site, label, manifold, U eV) of the final table of hp.x."""
    rows = []
    block = text.split("Hubbard U parameters:")[-1] if "Hubbard U parameters:" in text else ""
    for line in block.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0].isdigit():
            try:
                rows.append({"site": int(parts[0]), "label": parts[5], "manifold": parts[6],
                             "U_eV": float(parts[7])})
            except ValueError:
                continue
    return rows


def hubbard_card(rows, projector="ortho-atomic"):
    """HUBBARD card (QE >= 7.1) with the U of every label and manifold (averaged over equivalent sites)."""
    values = {}
    for r in rows:
        values.setdefault((r["label"], r["manifold"]), []).append(r["U_eV"])
    if not values:
        return ""
    return f"HUBBARD {{{projector}}}\n" + "\n".join(f"U {label}-{manifold} {np.mean(u):.4f}"
                                                   for (label, manifold), u in values.items())


def read_wannier(directory, seed, cfg):
    text = read_text(os.path.join(directory, f"{seed}.wout"))
    final = text.split("Final State")[-1] if "Final State" in text else ""
    centres = re.findall(r"WF centre and spread\s+\d+\s+\(\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\s*\)\s+([-\d.]+)",
                         final)
    out = {"wannier": {"centres": [[float(a), float(b), float(c)] for a, b, c, _ in centres],
                       "spreads": [float(s) for *_, s in centres], "seed": seed}}
    spread = re.search(r"Omega Total\s*=\s*([-\d.]+)", final)
    if spread:
        out["wannier"]["omega_total"] = float(spread.group(1))
    band = os.path.join(directory, f"{seed}_band.dat")
    if os.path.isfile(band):
        blocks = [np.loadtxt(b.splitlines()) for b in re.split(r"\n\s*\n", read_text(band).strip()) if b.strip()]
        if blocks:
            x = blocks[0][:, 0]
            out["wannier"]["bands"] = {"x": x.tolist(), "energies": [b[:, 1].tolist() for b in blocks]}
            ticks = []
            for line in read_text(os.path.join(directory, f"{seed}_band.labelinfo.dat")).splitlines():
                parts = line.split()
                if len(parts) >= 3:
                    ticks.append((parts[0], float(parts[2])))
            out["wannier"]["bands"]["ticks"] = ticks
    return out


# --------------------------------------------------------------------------------------------
# Progress of a workflow run (any task, and the DOS/bands workflow)
# --------------------------------------------------------------------------------------------

def workflow_progress(directory):
    """Stages of a workflow run (workflow_config.json and workflow.log) for the live panel, with the SCF
    convergence of the running pw.x step."""
    try:
        with open(os.path.join(directory, "workflow_config.json")) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return None
    log = read_text(os.path.join(directory, "workflow.log"))
    steps = cfg.get("steps", [])
    started = [int(m) for m in re.findall(r"^=== Step (\d+)/\d+", log, re.M)]
    current = max(started) if started else 0
    failed = re.search(r"^Step (.+) failed", log, re.M)
    finished = "Workflow finished" in log and not failed
    stages, plot, fraction = [], None, None
    for k, st in enumerate(steps, 1):
        if finished or k < current:
            state = "done"
        elif k == current:
            state = "error" if failed else "active"
        else:
            state = "pending"
        stages.append((st["name"], state, st["program"]))
    files = [os.path.join(directory, "workflow.log")]
    if 0 < current <= len(steps) and not finished:
        st = steps[current - 1]
        out = os.path.join(directory, st["output"])
        files.append(out)
        body = read_text(out)
        if st["program"] == "pw.x":
            acc = [float(x) for x in re.findall(r"estimated scf accuracy\s+<\s+([\d.Ee+-]+)", body)]
            ionic = len(re.findall(r"^!\s+total energy", body, re.M))
            tail = acc[len(acc) - (len(acc) - _last_scf_start(body)):] if acc else []
            if len(tail) >= 2:
                plot = {"title": f"{st['name']}: SCF" + (f" of ionic step {ionic + 1}" if ionic else ""),
                        "x": list(range(1, len(tail) + 1)),
                        "y": [math.log10(max(a, 1e-30)) for a in tail], "ylabel": "log10 accuracy (Ry)",
                        "target": math.log10(1e-8), "xlabel": "iteration"}
            kpt = re.findall(r"Computing kpt #\s*:\s*(\d+)\s+total cpu time spent up to now is[^\n]*\n?", body)
            nk = re.search(r"number of k points=\s*(\d+)", body)
            if kpt and nk:
                fraction = min(0.99, int(kpt[-1]) / int(nk.group(1)))
        elif st["program"] in ("ph.x",):
            reps = re.findall(r"Representation #\s*(\d+)", body)
            total = re.search(r"There are\s+(\d+)\s+irreducible representations", body)
            if reps and total:
                fraction = min(0.99, (int(reps[-1]) - 1) / int(total.group(1)))
        elif st["program"] == "turbo_lanczos.x":
            its = re.findall(r"Lanczos iteration:\s*(\d+)", body)
            n = cfg.get("settings", {}).get("itermax")
            if its and n:
                fraction = min(0.99, int(its[-1]) / (3 * int(n)))
    return {"stages": stages, "plot": plot, "fraction": fraction, "eta": "", "finished": finished,
            "files": files}


def _last_scf_start(body):
    """Number of SCF accuracy lines before the last ionic step started (the plot shows the current SCF)."""
    head = body.rsplit("!", 1)[0] if body.count("!    total energy") else ""
    return len(re.findall(r"estimated scf accuracy", head))


__all__ = ["TASKS", "SERIAL", "task_fields", "check_keys", "build_task", "collect", "workflow_progress",
           "magnetic_configurations", "read_dynmat", "read_hp", "hubbard_card", "read_wannier", "planar_average"]
