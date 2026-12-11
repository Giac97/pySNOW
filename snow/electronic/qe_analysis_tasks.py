"""Quantum ESPRESSO tasks of surfaces, mechanics and bonding (part of snow.electronic.qe_tasks, run as workflows by
snow.electronic.workflow.run_workflow):

* workfunction        (relax) → scf with the dipole correction in the vacuum → pp.x plot_num = 11 (bare + Hartree
                      potential): planar and macroscopic averages, vacuum levels on both sides, Φ = V_vac − E_F
* surface_energy      oriented bulk + slabs of several thicknesses built from the bulk on screen (same in-plane
                      k-point density): γ from the linear fit E(N) = 2Aγ + N ε (Fiorentini-Methfessel) and with the
                      bulk reference; or the slab on screen with a bulk energy per atom given
* adsorption          slab + adsorbate, clean slab and the reference molecules relaxed in a box (Γ,
                      Martyna-Tuckerman): E_ads = E(slab + ads) − E(slab) − Σ n_X μ_X (μ_H = ½E(H2), μ_O = E(H2O) −
                      E(H2), ...)
* eos                 scf (or relax of the ions) at isotropically scaled cells, same k-grid: Birch-Murnaghan,
                      Vinet and Murnaghan fits (V0, E0, B0, B0')
* elastic             stress at ±δ strains (symmetry-reduced set), ions fixed or relaxed: C_ij from linear fits,
                      Voigt-Reuss-Hill moduli, Born stability
* density_difference  scf + pp.x density of the whole structure and of its two fragments on the same FFT grid:
                      Δρ = ρ(AB) − ρ(A) − ρ(B) as a cube, planar average and charge displacement curve
* bonding             scf (no symmetry) → projwfc.x: Löwdin charges, Wiberg-Mayer bond indices of the neighbour
                      pairs from the projections; LOBSTER input (and its ICOHP when lobster is installed)
* effective_mass      scf → bands along the path (band edges located) → bands on fine lines through the VBM and
                      CBM: parabolic, Kane and finite-difference masses

Every point computed is collected into results['points'] and the analysis is redone after each step, so that a
stopped run still shows what was computed.
"""

import os
import re
import shutil
from dataclasses import replace

import numpy as np

from snow.electronic.workflow import read_text
from snow.gui.core.fields import Field

RY = 13.605693122994
BOHR = 0.529177210903

TASKS = {
    "workfunction": "Work function of a slab (dipole correction, pp.x potential)",
    "surface_energy": "Surface energy from a slab series (Fiorentini-Methfessel fit)",
    "adsorption": "Adsorption energy (slab, adsorbate and reference molecules)",
    "eos": "Equation of state E(V): bulk modulus (Birch-Murnaghan, Vinet, Murnaghan)",
    "elastic": "Elastic constants from stress-strain (C_ij, moduli, stability)",
    "density_difference": "Charge density difference Δρ = ρ(AB) − ρ(A) − ρ(B)",
    "bonding": "Bonding analysis: Löwdin charges, bond indices (projwfc.x), LOBSTER input",
    "effective_mass": "Effective masses at the band edges",
}
KINDS = {"workfunction": "workfunction", "surface_energy": "surface_energy", "adsorption": "qe_adsorption",
         "eos": "qe_eos", "elastic": "elastic", "density_difference": "density_difference", "bonding": "bonding",
         "effective_mass": "effective_mass"}

_FRAGMENT = ["auto", "selection", "expression", "indices"]


def _fragment_fields():
    return [
        Field("fragment", "choice", "auto", choices=_FRAGMENT, label="Fragment A (adsorbate)",
              tooltip="auto: the selected atoms, else the non-metal atoms above the topmost metal atom (an "
                      "adsorbate), else the molecule of the first atom; expression: e.g. Element == \"H\" or "
                      "Position.Z > 12; indices: 0-based, e.g. 0-3, 7"),
        Field("expression", "str", "", label="Expression / indices",
              when=lambda v: v["fragment"] in ("expression", "indices")),
    ]


def task_fields(task, periodic=True):
    if task == "workfunction":
        return [
            Field("relax", "choice", "none", choices=["none", "relax"], label="Relax the slab first",
                  tooltip="relax: ionic relaxation (with the dipole correction) before the scf of the potential"),
            Field("normal", "choice", "auto", choices=["auto", "a", "b", "c"], label="Surface normal along",
                  tooltip="auto: the cell vector with the widest vacuum gap"),
            Field("dipole", "bool", True, label="Dipole correction in the vacuum (tefield, dipfield)",
                  tooltip="Needed for asymmetric slabs (adsorbates on one side): the two sides then have different "
                          "vacuum levels and work functions. emaxpos/eopreg are placed in the middle of the vacuum"),
            Field("density", "bool", False, label="Also the charge density (cube)"),
        ]
    if task == "surface_energy":
        return [
            Field("mode", "choice", "slabs from the bulk on screen", label="Structures",
                  choices=["slabs from the bulk on screen", "slab on screen + bulk energy"],
                  tooltip="slabs from the bulk: the structure on screen is the bulk crystal, slabs of the given "
                          "thicknesses are built from it (ASE surface); slab on screen: one slab, with the bulk "
                          "energy per atom of a run with the same settings"),
            Field("miller", "str", "111", label="Miller indices (h k l)",
                  when=lambda v: v["mode"].startswith("slabs"),
                  tooltip="Relative to the cell on screen (ASE surface): use the conventional cubic cell for the "
                          "usual cubic indices (in the primitive fcc cell (100) is a {111} plane)"),
            Field("layers", "str", "3, 4, 5", label="Thicknesses (layers)",
                  when=lambda v: v["mode"].startswith("slabs"),
                  tooltip="Repeats of the oriented bulk cell along the normal; ≥ 2 thicknesses for the linear "
                          "fit (3 or more to check it)"),
            Field("vacuum", "float", 7.0, label="Vacuum on each side (Å)", minimum=2.0, maximum=50.0,
                  when=lambda v: v["mode"].startswith("slabs")),
            Field("bulk_reference", "bool", True, label="Bulk reference (oriented bulk cell, same k-density)",
                  when=lambda v: v["mode"].startswith("slabs")),
            Field("bulk_energy", "float", 0.0, label="Bulk energy (eV/atom)", minimum=-1e7, maximum=1e7,
                  when=lambda v: not v["mode"].startswith("slabs")),
            Field("relax", "bool", False, label="Relax the slabs (ions)"),
            Field("k_spacing", "float", 0.25, label="k-point spacing for all structures (1/Å)", minimum=0.02,
                  maximum=2.0, tooltip="The same in-plane density for the slabs and the bulk reference"),
        ]
    if task == "adsorption":
        return _fragment_fields() + [
            Field("relax", "bool", True, label="Relax slab + adsorbate and the clean slab"),
            Field("relax_refs", "bool", True, label="Relax the reference molecules"),
            Field("dipole", "bool", True, label="Dipole correction for the slabs"),
            Field("c_ref", "choice", "CO", choices=["CO", "CH4"], label="Reference of C",
                  tooltip="CO: μ_C = E(CO) − E(H2O) + E(H2); CH4: μ_C = E(CH4) − 2E(H2)"),
            Field("n_ref", "choice", "N2", choices=["N2", "NH3"], label="Reference of N"),
            Field("box", "float", 12.0, label="Box of the molecules (Å)", minimum=6.0, maximum=40.0,
                  tooltip="Cubic box, Γ point, Martyna-Tuckerman isolated boundary conditions"),
        ]
    if task == "eos":
        return [
            Field("range", "float", 6.0, label="Volume range (± %)", minimum=0.5, maximum=40.0),
            Field("points", "int", 7, label="Volumes", minimum=4, maximum=41),
            Field("relax", "bool", False, label="Relax the internal coordinates at each volume",
                  tooltip="Needed for structures with free internal parameters (wurtzite, hcp c/a is not "
                          "relaxed: only the ions)"),
            Field("stress", "bool", True, label="Pressure at each volume (tstress)",
                  tooltip="P(V) checks the fit: with a cutoff that is not converged the pressure of the "
                          "minimum is not zero (Pulay stress): raise ecutwfc (and ecutrho)"),
        ]
    if task == "elastic":
        return [
            Field("symmetry", "choice", "auto", choices=["auto", "cubic", "hexagonal", "general"],
                  label="Crystal symmetry",
                  tooltip="Strain types applied: cubic ε1, ε4 (C11, C12, C44); hexagonal ε1, ε3, ε4 (C11, C12, "
                          "C13, C33, C44, c along z); general ε1 … ε6 (21 constants). auto: from the lattice"),
            Field("max_strain", "float", 1.0, label="Largest strain (%)", minimum=0.1, maximum=5.0),
            Field("points", "int", 2, label="Strains per sign", minimum=1, maximum=6,
                  tooltip="e.g. 2: ±δ/2 and ±δ (plus the unstrained cell)"),
            Field("relax", "bool", False, label="Relax the ions at every strain (relaxed-ion constants)",
                  tooltip="Needed when the atoms are not at centres of symmetry (diamond C44, wurtzite...)"),
        ]
    if task == "density_difference":
        return _fragment_fields() + [
            Field("axis", "choice", "z", choices=["x", "y", "z"], label="Planar average along"),
        ]
    if task == "bonding":
        return [
            Field("cutoff_factor", "float", 1.2, label="Bonds: distance < factor × (r_cov,A + r_cov,B)",
                  minimum=0.8, maximum=2.0),
            Field("max_distance", "float", 3.5, label="Longest bond (Å)", minimum=1.0, maximum=6.0),
            Field("lobster", "bool", False, label="LOBSTER: write lobsterin (no symmetry), run it if installed",
                  tooltip="LOBSTER (COHP/ICOHP) reads the pw.x wavefunctions of an scf without symmetry (nosym, "
                          "noinv), norm-conserving or PAW; the inputs are written in the run folder"),
        ]
    if task == "effective_mass":
        return [
            Field("path", "str", "", label="Band path (empty: standard path)",
                  tooltip="Where the band edges are looked for, e.g. GXWKGLUWLK,UX"),
            Field("band_density", "float", 30.0, label="k-points per 1/Å along the path", minimum=2, maximum=500),
            Field("directions", "str", "path, 100, 010, 001", label="Directions through the edges",
                  tooltip="'path': the path segments through each edge; Cartesian directions as 100, 110, 1-10 or "
                          "'1 1 1', separated by commas"),
            Field("k_range", "float", 0.08, label="Line half-length (1/Å)", minimum=0.005, maximum=0.5),
            Field("n_half", "int", 8, label="Points on each side", minimum=2, maximum=50),
            Field("window", "float", 50.0, label="Fit window from the edge (meV)", minimum=1.0, maximum=1000.0),
            Field("band_factor", "float", 1.3, label="Bands: occupied ×", minimum=1.0, maximum=10.0),
        ]
    raise ValueError(f"Unknown task {task}")


def check_keys(task, settings):
    return ("projwfc",) if task == "bonding" else ()


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------

def _step(name, program, inp, out, **kw):
    return dict({"name": name, "program": program, "input": inp, "output": out}, **kw)


def _fixed_grid(kpoints, cell, n_atoms, periodic):
    """The k-points resolved on the cell as an explicit grid (the same sampling for strained/scaled cells)."""
    mode, grid = kpoints.resolve(cell, n_atoms, periodic)
    return kpoints if mode == "gamma" else replace(kpoints, mode="automatic", grid=tuple(grid))


def _empty_initial(initial):
    from snow.gui.core.qe import AtomicInitial
    return AtomicInitial(z_valence=dict(initial.z_valence) if initial is not None else {})


def _sub_initial(initial, mask):
    from snow.gui.core.qe import AtomicInitial
    if initial is None:
        return None
    return AtomicInitial(moments=None if initial.moments is None else np.asarray(initial.moments)[mask],
                         charges=None if initial.charges is None else np.asarray(initial.charges)[mask],
                         z_valence=dict(initial.z_valence))


def _with_cell(frame, cell, positions):
    fr = frame.copy()
    fr.box = np.asarray(cell, float)
    fr.positions = np.asarray(positions, float)
    return fr


def _pp(prefix, outdir, plot_num, cube, filplot=None):
    return (f"&INPUTPP\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n  filplot = '{filplot or cube + '.dat'}'\n"
            f"  plot_num = {plot_num}\n/\n&PLOT\n  iflag = 3\n  output_format = 6\n  fileout = '{cube}'\n/\n")


def _axis_choice(choice):
    return {"a": 0, "b": 1, "c": 2}.get(choice)


def build(task, s, frame, values, species, structure, kpoints, extra, initial, pw, prefix, outdir, info):
    """({file: text}, [steps], info) of the tasks of this module; pw is the writer of qe_tasks._pw_writer."""
    from snow.electronic import surfaces as SF
    from snow.gui.core import qe
    cell, _pos, periodic = qe.build_cell(frame, structure)
    files, steps = {}, []
    info["results_kind"] = KINDS[task]
    strict = {"conv_thr": min(float(values["ELECTRONS"].get("conv_thr", 1e-8)), 1e-9)}

    if task == "workfunction":
        if not any(periodic) or frame.box is None:
            raise ValueError("The work function needs a slab: a periodic cell with vacuum along the normal")
        geo = SF.slab_geometry(cell, frame.positions, _axis_choice(s["normal"]), frame.origin)
        if geo["vacuum"] < 4.0:
            raise ValueError(f"Only {geo['vacuum']:.1f} Å of vacuum along {'abc'[geo['axis']]}: at least ~8-10 Å "
                             "are needed for a vacuum level")
        control, system = SF.dipole_parameters(geo) if s["dipole"] else ({}, {})
        if s["relax"] == "relax":
            files[f"{prefix}.relax.pwi"] = pw("relax", system=system, control=dict(control, tprnfor=True))
            steps.append(_step("relax", "pw.x", f"{prefix}.relax.pwi", f"{prefix}.relax.pwo"))
        files[f"{prefix}.scf.pwi"] = pw("scf", system=system, control=control, electrons=strict)
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        files["pp_potential.in"] = _pp(prefix, outdir, 11, "potential.cube")
        steps.append(_step("potential", "pp.x", "pp_potential.in", "pp_potential.out", collect="x_workfunction",
                           cube="potential.cube"))
        if s.get("density"):
            files["pp_density.in"] = _pp(prefix, outdir, 0, "density.cube")
            steps.append(_step("density", "pp.x", "pp_density.in", "pp_density.out"))
        info.update(geometry={k: v for k, v in geo.items() if k != "z_atoms"}, dipole=system or None)
        return files, steps, info

    if task == "surface_energy":
        kp = replace(kpoints, mode="spacing", spacing=float(s["k_spacing"]), shift=(0, 0, 0), only_periodic=True)
        relax = "relax" if s["relax"] else "scf"
        init0 = _empty_initial(initial)
        if s["mode"].startswith("slabs"):
            if frame.box is None or not all(frame.pbc):
                raise ValueError("Slabs are built from a periodic bulk structure: load the bulk crystal")
            miller = SF.parse_miller(s["miller"])
            layers = sorted({int(x) for x in re.split(r"[,;\s]+", s["layers"]) if x.strip()})
            if not layers or min(layers) < 1:
                raise ValueError("Thicknesses: positive numbers of layers, e.g. 3, 4, 5")
            if len(layers) < 2 and not s["bulk_reference"]:
                raise ValueError("At least two thicknesses (linear fit) or a bulk reference")
            area = None
            if s["bulk_reference"]:
                bulk = SF.oriented_bulk(frame, miller)
                files["bulk.pwi"] = pw("scf", kp, frame_=bulk, initial_=init0, prefix_=f"{prefix}_bulk",
                                       electrons=strict)
                steps.append(_step("oriented bulk", "pw.x", "bulk.pwi", "bulk.pwo", collect="x_point",
                                   point={"kind": "bulk", "n_atoms": bulk.n_atoms}))
            for n in layers:
                slab = SF.build_slab(frame, miller, n, s["vacuum"])
                geo = SF.slab_geometry(slab.box, slab.positions, 2)
                area = geo["area"]
                name = f"slab{n}"
                files[f"{name}.pwi"] = pw(relax, kp, frame_=slab, initial_=init0, prefix_=f"{prefix}_{name}",
                                          electrons=strict)
                steps.append(_step(f"slab {n} layers", "pw.x", f"{name}.pwi", f"{name}.pwo", collect="x_point",
                                   point={"kind": "slab", "layers": n, "n_atoms": slab.n_atoms}))
            info.update(miller=list(miller), area=area, layers=layers)
        else:
            if frame.box is None:
                raise ValueError("The slab needs a periodic cell")
            geo = SF.slab_geometry(cell, frame.positions, None, frame.origin)
            if not s["bulk_energy"]:
                raise ValueError("Give the bulk energy per atom (eV) of a run with the same cutoffs and k-density")
            files[f"{prefix}.slab.pwi"] = pw(relax, kp, electrons=strict)
            steps.append(_step("slab", "pw.x", f"{prefix}.slab.pwi", f"{prefix}.slab.pwo", collect="x_point",
                               point={"kind": "slab", "layers": len(geo["layers"]), "n_atoms": frame.n_atoms}))
            info.update(area=geo["area"], bulk_per_atom=float(s["bulk_energy"]))
        return files, steps, info

    if task == "adsorption":
        if frame.box is None or not any(periodic):
            raise ValueError("The adsorption energy needs a periodic slab with the adsorbate")
        mask = SF.fragment_mask(frame, s["fragment"], s.get("expression", ""))
        ads = frame.elements[mask].tolist()
        composition = SF.composition_of(ads)
        scheme = SF.reference_scheme(composition, {"C": s["c_ref"], "N": s["n_ref"]})
        molecules = SF.molecules_needed(scheme)
        calc = "relax" if s["relax"] else "scf"
        control, system = ({}, {})
        if s["dipole"]:
            geo = SF.slab_geometry(cell, frame.positions, None, frame.origin)
            if geo["vacuum"] > 4.0:
                control, system = SF.dipole_parameters(geo)
        files["total.pwi"] = pw(calc, system=system, control=control, prefix_=f"{prefix}_total", electrons=strict)
        steps.append(_step("slab + adsorbate", "pw.x", "total.pwi", "total.pwo", collect="x_point",
                           point={"kind": "total"}))
        clean = SF.subframe(frame, ~mask)
        files["substrate.pwi"] = pw(calc, system=system, control=control, frame_=clean,
                                    initial_=_sub_initial(initial, ~mask) or _empty_initial(initial),
                                    prefix_=f"{prefix}_substrate", electrons=strict)
        steps.append(_step("clean slab", "pw.x", "substrate.pwi", "substrate.pwo", collect="x_point",
                           point={"kind": "substrate"}))
        box_k = replace(kpoints, mode="gamma")
        box = qe.StructureOptions(cell_mode="frame", positions_units="angstrom")
        for m in molecules:
            mol = SF.reference_molecule(m, float(s["box"]))
            files[f"ref_{m}.pwi"] = pw("relax" if s["relax_refs"] else "scf", box_k, frame_=mol,
                                       initial_=_empty_initial(initial), prefix_=f"{prefix}_{m}", structure_=box,
                                       system={"assume_isolated": "martyna-tuckerman", "nspin": "1",
                                               "tot_charge": 0.0, "occupations": "smearing", "degauss": 0.005,
                                               "smearing": "gaussian"},
                                       electrons=strict)
            steps.append(_step(f"{m} (box)", "pw.x", f"ref_{m}.pwi", f"ref_{m}.pwo", collect="x_point",
                               point={"kind": "molecule", "molecule": m}))
        info.update(adsorbate=np.flatnonzero(mask).tolist(), composition=composition,
                    scheme={el: [[m, c] for m, c in terms] for el, terms in scheme.items()})
        return files, steps, info

    if task == "eos":
        if frame.box is None or not all(periodic):
            raise ValueError("The equation of state needs a 3D periodic crystal")
        n = int(s["points"])
        factors = np.linspace(1 - s["range"] / 100.0, 1 + s["range"] / 100.0, n)
        kp = _fixed_grid(kpoints, cell, frame.n_atoms, periodic)
        v_ref = float(abs(np.linalg.det(cell)))
        from snow.electronic.eos import scale_cell
        control = {"tstress": True} if s["stress"] else {}
        for k, f in enumerate(factors):
            new_cell, new_pos = scale_cell(cell, frame.positions, f, frame.origin)
            fr = _with_cell(frame, new_cell, new_pos)
            name = f"v{k:02d}"
            files[f"{name}.pwi"] = pw("relax" if s["relax"] else "scf", kp, frame_=fr, prefix_=f"{prefix}_{name}",
                                      control=control, electrons=strict)
            steps.append(_step(f"V = {f:.3f} V₀", "pw.x", f"{name}.pwi", f"{name}.pwo", collect="x_point",
                               point={"factor": float(f), "volume": float(v_ref * f)}))
        info.update(volume_ref=v_ref, n_atoms=frame.n_atoms)
        return files, steps, info

    if task == "elastic":
        from snow.electronic import elastic as EL
        if frame.box is None or not all(periodic):
            raise ValueError("Elastic constants need a 3D periodic crystal")
        symmetry = EL.detect_symmetry(cell) if s["symmetry"] == "auto" else s["symmetry"]
        kp = _fixed_grid(kpoints, cell, frame.n_atoms, periodic)
        calc = "relax" if s["relax"] else "scf"
        control = {"tstress": True}
        files["e0.pwi"] = pw(calc, kp, prefix_=f"{prefix}_e0", control=control, electrons=strict)
        steps.append(_step("unstrained", "pw.x", "e0.pwi", "e0.pwo", collect="x_point",
                           point={"voigt": None, "strain": 0.0}))
        for j in EL.SYMMETRIES[symmetry]:
            for k, e in enumerate(EL.strain_values(s["max_strain"] / 100.0, s["points"])):
                new_cell, new_pos = EL.strained_cell(cell, frame.positions, j, e, frame.origin)
                fr = _with_cell(frame, new_cell, new_pos)
                name = f"e{j + 1}_{k}"
                files[f"{name}.pwi"] = pw(calc, kp, frame_=fr, prefix_=f"{prefix}_{name}", control=control,
                                          electrons=strict)
                steps.append(_step(f"ε{j + 1} {100 * e:+.2f} %", "pw.x", f"{name}.pwi", f"{name}.pwo",
                                   collect="x_point", point={"voigt": j, "strain": float(e)}))
        info.update(symmetry=symmetry)
        return files, steps, info

    if task == "density_difference":
        mask = SF.fragment_mask(frame, s["fragment"], s.get("expression", ""))
        parts = {"AB": (frame, initial), "A": (SF.subframe(frame, mask), _sub_initial(initial, mask)),
                 "B": (SF.subframe(frame, ~mask), _sub_initial(initial, ~mask))}
        for key, (fr, init) in parts.items():
            files[f"{key}.pwi"] = pw("scf", frame_=fr, initial_=init if init is not None else _empty_initial(initial),
                                     prefix_=f"{prefix}_{key}", electrons=strict)
            st = _step(f"scf {key}", "pw.x", f"{key}.pwi", f"{key}.pwo")
            if key == "AB":
                st.update(collect="x_fft", patch=["A.pwi", "B.pwi"])
            steps.append(st)
            files[f"pp_{key}.in"] = _pp(f"{prefix}_{key}", outdir, 0, f"rho_{key}.cube")
            steps.append(_step(f"density {key}", "pp.x", f"pp_{key}.in", f"pp_{key}.out"))
        steps[-1].update(collect="x_density_difference")
        info.update(fragment=np.flatnonzero(mask).tolist())
        return files, steps, info

    if task == "bonding":
        lobster = bool(s.get("lobster"))
        sym = {"nosym": True, "noinv": True} if lobster else {"nosym": True}
        files[f"{prefix}.scf.pwi"] = pw("scf", system=sym, electrons=strict)
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        files[f"{prefix}.projwfc.in"] = (f"&PROJWFC\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n"
                                         f"  filpdos = '{prefix}'\n  DeltaE = 0.05\n/\n")
        steps.append(_step("projwfc", "projwfc.x", f"{prefix}.projwfc.in", f"{prefix}.projwfc.out",
                           collect="x_bonding"))
        if lobster:
            from snow.electronic.bonding import lobsterin
            files["lobsterin"] = lobsterin(frame.elements.tolist(), min(float(s["max_distance"]), 3.5))
            if shutil.which("lobster"):
                steps.append(_step("lobster", "lobster", "lobsterin", "lobster.log", args=["{program}"], marker=None,
                                   product="ICOHPLIST.lobster", collect="x_lobster"))
        return files, steps, info

    if task == "effective_mass":
        from snow.electronic import workflow as W
        if not any(periodic):
            raise ValueError("Effective masses need a periodic crystal")
        from snow.electronic.effective_mass import parse_directions
        parse_directions(s["directions"])                     # checks the syntax now
        files[f"{prefix}.scf.pwi"] = pw("scf", electrons=strict)
        steps.append(_step("scf", "pw.x", f"{prefix}.scf.pwi", f"{prefix}.scf.pwo"))
        kpts, labels, path_text, lattice = W.band_path(cell, periodic, s["path"].strip(), s["band_density"])
        files[f"{prefix}.bands.pwi"] = W._replace_kpoints(pw("bands", control={"verbosity": "high"}),
                                                          W.kpoints_block(kpts))
        steps.append(_step("bands", "pw.x", f"{prefix}.bands.pwi", f"{prefix}.bands.pwo", nbnd=True,
                           band_factor=s["band_factor"], collect="x_edges", fine_input=f"{prefix}.edges.pwi"))
        files[f"{prefix}.edges.pwi"] = W._replace_kpoints(pw("bands", control={"verbosity": "high"}),
                                                          W.kpoints_block(np.zeros((1, 3))))
        steps.append(_step("bands at the edges", "pw.x", f"{prefix}.edges.pwi", f"{prefix}.edges.pwo", nbnd=True,
                           band_factor=s["band_factor"], collect="x_masses"))
        info.update(labels={str(k): v for k, v in labels.items()}, path=path_text, lattice=lattice,
                    nspin=int(values["SYSTEM"].get("nspin", 1)))
        return files, steps, info
    raise ValueError(f"Unknown task {task}")


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------

def total_energy(text):
    m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", text)
    return float(m[-1]) * RY if m else None


def final_positions(text):
    """Positions (Å) of the final structure of a relax output, or None."""
    from snow.electronic.workflow import relaxed_blocks
    _cell, block = relaxed_blocks(text)
    if not block or "angstrom" not in block.splitlines()[0]:
        return None
    return [[float(x) for x in ln.split()[1:4]] for ln in block.strip().splitlines()[1:]]


def collect(step, body, results, cfg, directory):
    kind = step["collect"]
    task = cfg.get("task")
    for key in ("fragment", "miller", "area", "adsorbate", "composition", "symmetry", "volume_ref"):
        if key in cfg:                       # task information the panels show
            results.setdefault(key, cfg[key])
    if kind == "x_point":
        from snow.electronic.elastic import read_stress, to_voigt
        point = dict(step.get("point", {}), name=step["name"], energy=total_energy(body), output=step["output"])
        stress = read_stress(body)
        if stress is not None:
            point["stress"] = to_voigt(stress).tolist()
            point["pressure"] = float(-np.trace(stress) / 3.0)          # GPa
        pos = final_positions(body) if "Begin final coordinates" in body else None
        if pos:
            point["positions"] = pos
        results.setdefault("points", []).append(point)
        ANALYSIS[task](results, cfg)
    elif kind == "x_workfunction":
        _workfunction(step, results, cfg, directory)
    elif kind == "x_fft":
        from snow.electronic.bonding import fft_grid
        grid = fft_grid(body)
        if grid:
            for name in step.get("patch", []):
                path = os.path.join(directory, name)
                text = re.sub(r"\n\s*nr[123]\s*=\s*\d+", "", read_text(path))
                text = re.sub(r"(&SYSTEM[^\n]*\n)", rf"\1  nr1 = {grid[0]}\n  nr2 = {grid[1]}\n  nr3 = {grid[2]}\n",
                              text, count=1, flags=re.I)
                with open(path, "w") as f:
                    f.write(text)
            results["fft_grid"] = list(grid)
    elif kind == "x_density_difference":
        from snow.electronic.bonding import density_difference
        axis = "xyz".index(cfg["settings"].get("axis", "z"))
        r = density_difference(os.path.join(directory, "rho_AB.cube"),
                               [os.path.join(directory, "rho_A.cube"), os.path.join(directory, "rho_B.cube")],
                               os.path.join(directory, "density_difference.cube"), axis)
        r["cube"] = "density_difference.cube"
        energies = {k: total_energy(read_text(os.path.join(directory, f"{k}.pwo"))) for k in ("AB", "A", "B")}
        if all(v is not None for v in energies.values()):
            r["interaction_energy"] = energies["AB"] - energies["A"] - energies["B"]
        r["energies"] = energies
        results.update(r)
    elif kind == "x_bonding":
        _bonding(body, results, cfg, directory)
    elif kind == "x_lobster":
        from snow.electronic.bonding import read_icohplist
        results["icohp"] = read_icohplist(os.path.join(directory, "ICOHPLIST.lobster"))
    elif kind == "x_edges":
        _edges(step, results, cfg, directory)
    elif kind == "x_masses":
        _masses(step, results, cfg, directory)


# --- analyses redone after every point ------------------------------------------------------

def _analysis_surface(results, cfg):
    from snow.electronic.surfaces import surface_energies
    pts = [p for p in results.get("points", []) if p.get("energy") is not None]
    slabs = sorted((p for p in pts if p.get("kind") == "slab"), key=lambda p: p["layers"])
    bulk = next((p for p in pts if p.get("kind") == "bulk"), None)
    if not slabs:
        return
    per_layer = bulk["energy"] if bulk else None
    r = surface_energies([p["layers"] for p in slabs], [p["energy"] for p in slabs], cfg["area"],
                         [p["n_atoms"] for p in slabs], bulk_per_layer=per_layer,
                         bulk_per_atom=cfg.get("bulk_per_atom"))
    if bulk:
        r["bulk_per_atom"] = bulk["energy"] / bulk["n_atoms"]
    results["surface"] = r


def _analysis_adsorption(results, cfg):
    from snow.electronic.surfaces import adsorption_energy, chemical_potentials
    pts = results.get("points", [])
    e = {p["kind"]: p["energy"] for p in pts if p.get("kind") in ("total", "substrate")}
    mols = {p["molecule"]: p["energy"] for p in pts if p.get("kind") == "molecule"}
    scheme = {el: [(m, c) for m, c in terms] for el, terms in cfg["scheme"].items()}
    needed = {m for terms in scheme.values() for m, _ in terms}
    out = {"composition": cfg["composition"], "molecule_energies": mols,
           "scheme": cfg["scheme"], "e_total": e.get("total"), "e_substrate": e.get("substrate")}
    if needed <= set(mols) and all(v is not None for v in mols.values()):
        mu = chemical_potentials(scheme, mols)
        out["mu"] = mu
        if e.get("total") is not None and e.get("substrate") is not None:
            out["e_ads"] = adsorption_energy(e["total"], e["substrate"], cfg["composition"], mu)
            n = sum(cfg["composition"].values())
            out["e_ads_per_atom"] = out["e_ads"] / n
    results["adsorption"] = out


def _analysis_eos(results, cfg):
    from snow.electronic.eos import fit_eos
    pts = sorted((p for p in results.get("points", []) if p.get("energy") is not None), key=lambda p: p["volume"])
    if len(pts) >= 4:
        try:
            results["fits"] = fit_eos([p["volume"] for p in pts], [p["energy"] for p in pts])
        except Exception as err:
            results["fits"] = {"error": str(err)}


def _analysis_elastic(results, cfg):
    from snow.electronic import elastic as EL
    pts = results.get("points", [])
    sym = cfg.get("symmetry", "general")
    c, slopes, fits = EL.fit_constants(pts, sym)
    results.update(symmetry=sym, slopes={str(k): v for k, v in slopes.items()},
                   fits={str(k): v for k, v in fits.items()})
    if np.all(np.isfinite(c)):
        results["C"] = c.tolist()
        results["moduli"] = EL.vrh(c)
        results["stability"] = EL.born_stability(c, sym)


def _analysis_none(results, cfg):
    pass


ANALYSIS = {"surface_energy": _analysis_surface, "adsorption": _analysis_adsorption, "eos": _analysis_eos,
            "elastic": _analysis_elastic}
for _t in TASKS:
    ANALYSIS.setdefault(_t, _analysis_none)


def _workfunction(step, results, cfg, directory):
    from snow.electronic import surfaces as SF
    from snow.electronic.volumetric import read_cube
    path = os.path.join(directory, step["cube"])
    vf = read_cube(path)
    vol = next(iter(vf.volumes.values()))
    pot = vol.copy(data=np.asarray(vol.data) * BOHR ** 3 * RY)       # read_cube: 1/bohr³ → 1/Å³; here Ry → eV
    pot.periodic = True
    axis = cfg["geometry"]["axis"]
    x, v = pot.planar_average(axis)
    geo = SF.slab_geometry(cfg["cell"], vf.positions, axis)            # the (relaxed) atoms of the cube
    fermi = results.get("fermi_scf")
    if fermi is None:
        from snow.electronic.workflow import fermi_of
        fermi = fermi_of(read_text(os.path.join(directory, f"{cfg['prefix']}.scf.pwo")))
    wf = SF.work_function(x, v, fermi, geo, cfg.get("dipole"))
    results.update(profile={"x": x.tolist(), "v": v.tolist(), "macroscopic": wf.pop("macroscopic"),
                            "axis": "abc"[axis]},
                   workfunction=wf, geometry={k: val for k, val in geo.items() if k != "z_atoms"},
                   z_atoms=geo["z_atoms"], dipole=cfg.get("dipole"), cube=step["cube"], fermi=fermi)


def _bonding(body, results, cfg, directory):
    from snow.electronic import bonding as B
    low = B.read_lowdin(body, len(cfg["elements"]))
    scf = read_text(os.path.join(directory, f"{cfg['prefix']}.scf.pwo"))
    zval = B.valence_charges(scf)
    charges = [None if p is None or el not in zval else zval[el] - p
               for el, p in zip(cfg["elements"], low["populations"])]
    results.update(lowdin=low, valence=zval, charges=charges)
    states = B.read_states(body)
    save = os.path.join(directory, cfg["outdir"], f"{cfg['prefix']}.save")
    s = cfg["settings"]
    try:
        pairs, pops = B.bond_indices(save, states, cfg["cell"], cfg["positions"], cfg["elements"],
                                     float(s.get("cutoff_factor", 1.2)), float(s.get("max_distance", 3.5)))
        results.update(bonds=pairs, populations_dm=pops)
    except (OSError, ValueError, KeyError) as err:
        results["bonds_error"] = f"{type(err).__name__}: {err}"
    lobster = os.path.join(directory, "ICOHPLIST.lobster")
    if os.path.isfile(lobster):
        results["icohp"] = B.read_icohplist(lobster)


def _edges(step, results, cfg, directory):
    from snow.electronic import effective_mass as EM
    from snow.electronic.bands import read_pw_bands
    from snow.electronic.workflow import _replace_kpoints, kpoints_block
    bs = read_pw_bands(os.path.join(directory, step["output"]))
    nspin = int(cfg.get("nspin", 1))
    edges = EM.band_edges(bs.energies, bs.n_electrons, nspin, bs.fermi)
    if edges is None:
        raise ValueError("No band gap along the path: effective masses at the band edges need a semiconductor")
    s = cfg["settings"]
    use_path, extra = EM.parse_directions(s["directions"])
    cell = np.asarray(cfg["cell"], float)
    lines, kall = [], []
    for kind in ("vbm", "cbm"):
        kidx, band, energy = edges[kind]
        k0 = bs.kpoints[kidx]
        dirs = (EM.path_directions(bs.kpoints, k0, bs.breaks) if use_path else []) + list(extra)
        dirs = EM._unique_directions(dirs)
        kl, t = EM.k_lines(k0, dirs, float(s["k_range"]), int(s["n_half"]))
        for d, pts in zip(dirs, kl):
            lines.append({"edge": kind, "name": f"{kind.upper()} {EM.direction_label(d)}",
                          "direction": EM.direction_label(d), "vector": d.tolist(), "k0": k0.tolist(),
                          "band": band, "t": t.tolist(), "n": len(t)})
            kall.append(pts)
    frac = np.concatenate(kall) @ cell.T / (2 * np.pi)
    path = os.path.join(directory, step["fine_input"])
    text = _replace_kpoints(read_text(path), kpoints_block(frac))
    with open(path, "w") as f:
        f.write(text)
    rec = 2 * np.pi * np.linalg.inv(cell).T
    results["edges"] = {kind: {"k_index": edges[kind][0], "band": edges[kind][1], "energy": edges[kind][2],
                               "k_cart": bs.kpoints[edges[kind][0]].tolist(),
                               "k_frac": (bs.kpoints[edges[kind][0]] @ np.linalg.inv(rec)).tolist()}
                        for kind in ("vbm", "cbm")}
    results.update(gap=edges["gap"], lines_meta=lines, bands_path=step["output"])


def _masses(step, results, cfg, directory):
    from snow.electronic import effective_mass as EM
    from snow.electronic.bands import read_pw_bands
    bs = read_pw_bands(os.path.join(directory, step["output"]))
    e = bs.energies[:, :, 0]
    lines, start = [], 0
    for meta in results.get("lines_meta", []):
        n = meta["n"]
        block = e[start:start + n]
        start += n
        centre = block[n // 2]
        edge_e = centre[meta["band"]]
        bands = EM.edge_bands(centre, meta["band"], edge_e, meta["edge"])
        names = {}
        for k, b in enumerate(bands):
            names[("VB" if meta["edge"] == "vbm" else "CB") + (f"{'-' if meta['edge'] == 'vbm' else '+'}{k}"
                                                                 if k else "")] = block[:, b].tolist()
        lines.append(dict(meta, bands=names))
    window = float(cfg["settings"].get("window", 50.0))
    results.update(lines=lines, window_meV=window, masses=EM.analyze(lines, window))


__all__ = ["TASKS", "KINDS", "task_fields", "check_keys", "build", "collect", "total_energy"]
