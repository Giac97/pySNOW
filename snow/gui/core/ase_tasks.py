"""ASE tasks with machine-learning potentials (or any ASE calculator), besides the stage protocols of ase_run:

* NEB          minimum energy path between two structures (climbing image, IDPP interpolation); the band is
               rewritten at every recorded iteration and followed live (images = frames, energy profile)
* vibrations   finite-difference Hessian (central differences) of all or selected atoms, normal modes and
               frequencies (imaginary as negative), zero-point energy -> vib.json
* phonons      ASE Phonons in a supercell: band structure along the standard path of the cell and DOS
               -> phonons.json
* adsorption   relaxation of the substrate, of the isolated molecule and of every adsorption configuration;
               adsorption energies E(config) - E(substrate) - E(molecule) -> adsorption.json

Every script uses the calculator definitions, record/stop helpers and log conventions of ase_run, and writes a
results JSON file with "pysnow_results" set to the kind of results.
"""

import json
import os
from dataclasses import dataclass

import numpy as np

from snow.gui.core.ase_run import (_MIN_HELPERS, calculator_lines, iter_steps, log_file, read_log, script_header,
                                   xtb_options)
from snow.gui.core.fields import Field
from snow.gui.core.run_output import RunOutput

OPTIMIZERS = ["FIRE", "BFGS", "LBFGS"]


def _common_imports(calc_values, custom_code, extra=()):
    calc_imports, calc_lines = calculator_lines(calc_values, custom_code)
    imports = {line: True for line in list(extra) + list(calc_imports)}
    return imports, calc_lines


def _fixed_line(name, fixed):
    return [f"{name}.set_constraint(FixAtoms(indices={list(map(int, fixed))}))"] if len(fixed) else []


# ============================================================================================
# NEB
# ============================================================================================

NEB_FIELDS = [
    Field("images", "int", 7, label="Intermediate images", minimum=1, maximum=60),
    Field("climb", "bool", True, label="Climbing image (exact saddle point)"),
    Field("interpolation", "choice", "idpp", choices=["idpp", "linear"], label="Initial path",
          tooltip="idpp: image dependent pair potential, avoids atoms coming too close (recommended)"),
    Field("spring", "float", 0.1, label="Spring constant (eV/Å²)"),
    Field("fmax", "float", 0.05, label="Force threshold (eV/Å)"),
    Field("steps", "int", 500, label="Max iterations", minimum=1, maximum=100000),
    Field("optimizer", "choice", "FIRE", choices=["FIRE", "BFGS", "LBFGS"], label="Optimizer"),
    Field("relax_endpoints", "bool", True, label="Relax the end points first"),
    Field("endpoint_fmax", "float", 0.02, label="End points force threshold (eV/Å)"),
    Field("every", "int", 2, label="Rewrite the band every (iterations)", minimum=1, maximum=10000),
]

_NEB_HELPERS = '''

def frame_text(atoms, energy, forces, **info):
    head = []
    if atoms.cell.rank == 3:
        head.append('Lattice="' + ' '.join(f'{x:.8f}' for x in atoms.cell.array.ravel()) + '"')
    head.append('Properties=species:S:1:pos:R:3:forces:R:3')
    head.append(f'energy={energy:.8f}')
    head += [f'{k}={v}' for k, v in info.items()]
    head.append('pbc="' + ' '.join('T' if p else 'F' for p in atoms.pbc) + '"')
    lines = [str(len(atoms)), ' '.join(head)]
    for s, p, f in zip(atoms.get_chemical_symbols(), atoms.positions, forces):
        lines.append(f'{s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}')
    return '\\n'.join(lines) + '\\n'


def write_band(neb, iteration, residual):
    """Rewrite TRAJECTORY with the current images (atomically: pySNOW may be reading it)."""
    text = ''.join(frame_text(image, neb.energies[k], neb.real_forces[k], image=k, iteration=iteration)
                   for k, image in enumerate(neb.images))
    with open(TRAJECTORY + '.tmp', 'w') as out:
        out.write(text)
    os.replace(TRAJECTORY + '.tmp', TRAJECTORY)
    e = neb.energies - neb.energies[0]
    print(f'NEB iteration {iteration:>5}  max force = {residual:.4f} eV/Å  barrier = {e.max():.4f} eV  '
          f'reaction energy = {e[-1]:.4f} eV', flush=True)


def relax_endpoint(atoms, fmax, label):
    atoms.calc = calc
    opt = OPTIMIZER(atoms, logfile=None)
    opt.attach(check_stop)
    opt.run(fmax=fmax, steps=1000)
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    print(f'{label}: E = {energy:.6f} eV after {opt.nsteps} steps', flush=True)
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
    return energy
'''


def neb_script(initial, final, calc_values, neb, custom_code="", fixed=(), stop_file="",
               trajectory="neb_band.extxyz") -> str:
    """Script computing the NEB between `initial.xyz` and `final.xyz` (written next to it)."""
    if initial.n_atoms != final.n_atoms or list(initial.elements) != list(final.elements):
        raise ValueError("Initial and final structures must have the same atoms in the same order "
                         "(use 'Match atoms' for structures from different runs)")
    imports, calc_lines = _common_imports(calc_values, custom_code, [
        "import json", f"from ase.optimize import {neb['optimizer']}", "from ase.constraints import FixAtoms",
        "from ase.calculators.singlepoint import SinglePointCalculator"])
    head = script_header(f"NEB with {calc_values['calculator']}",
                         [f"{neb['images']} intermediate images, {'climbing image, ' if neb['climb'] else ''}"
                          f"{neb['interpolation']} interpolation, fmax {neb['fmax']:g} eV/Å"],
                         imports, trajectory, stop_file, neb["every"], 0)
    lines = head + ["try:", "    from ase.mep import NEB", "except ImportError:  # ASE < 3.23",
                    "    from ase.neb import NEB", f"OPTIMIZER = {neb['optimizer']}"]
    lines += _NEB_HELPERS.splitlines()
    periodic = bool(any(initial.pbc)) and initial.box is not None
    body = ["", "", f"print({'pySNOW run: NEB with ' + calc_values['calculator']!r}, flush=True)"]
    body += calc_lines
    body += ["initial = read('initial.xyz')", "final = read('final.xyz')"]
    body += _fixed_line("initial", fixed) + _fixed_line("final", fixed)
    body += ["if os.path.exists(TRAJECTORY):", "    os.remove(TRAJECTORY)", "try:"]
    if neb["relax_endpoints"]:
        body += [f"    e_initial = relax_endpoint(initial, {neb['endpoint_fmax']:g}, 'initial state')",
                 f"    e_final = relax_endpoint(final, {neb['endpoint_fmax']:g}, 'final state')"]
    else:
        body += ["    e_initial = relax_endpoint(initial, 1e9, 'initial state')",
                 "    e_final = relax_endpoint(final, 1e9, 'final state')"]
    body += [f"    images = [initial] + [initial.copy() for _ in range({int(neb['images'])})] + [final]",
             "    for image in images[1:-1]:",
             "        image.calc = calc",
             f"    neb = NEB(images, k={neb['spring']:g}, climb={bool(neb['climb'])}, method='improvedtangent', "
             "allow_shared_calculator=True)",
             f"    neb.interpolate(method={neb['interpolation']!r}, mic={periodic}, apply_constraint=False)",
             "    opt = OPTIMIZER(neb, logfile=None)",
             "",
             "    def observe():",
             "        check_stop()",
             "        if opt.nsteps % EVERY == 0:",
             "            write_band(neb, opt.nsteps, neb.get_residual())",
             "    opt.attach(observe)",
             f"    converged = opt.run(fmax={neb['fmax']:g}, steps={int(neb['steps'])})",
             "    write_band(neb, opt.nsteps, neb.get_residual())",
             "    print(f'NEB {\"converged\" if converged else \"not converged\"} after {opt.nsteps} iterations', "
             "flush=True)",
             "except StopRequested:",
             "    print('Stopped on request', flush=True)",
             "    if 'neb' in dir() and getattr(neb, 'real_forces', None) is not None:",
             "        write_band(neb, opt.nsteps, neb.get_residual())",
             "",
             "if 'neb' in dir() and getattr(neb, 'real_forces', None) is not None:",
             "    e = neb.energies - neb.energies[0]",
             "    k = int(np.argmax(e))",
             "    results = {'pysnow_results': 'neb', 'energies': neb.energies.tolist(), 'saddle_image': k,",
             "               'barrier_forward': float(e.max()), 'barrier_backward': float(e.max() - e[-1]),",
             "               'reaction_energy': float(e[-1])}",
             "    with open('neb.json', 'w') as out:",
             "        json.dump(results, out, indent=1)",
             "    write('neb_saddle.xyz', neb.images[k])",
             "    print(f'NEB barrier: forward {e.max():.4f} eV, backward {e.max() - e[-1]:.4f} eV, '",
             "          f'reaction energy {e[-1]:.4f} eV (saddle: image {k})', flush=True)",
             "    print(f'Final energy: {neb.energies[k]:.6f} eV', flush=True)"]
    return "\n".join(lines + body) + "\n"


def path_coordinate(steps, cell=None, pbc=(False, False, False)):
    """Cumulative distance (Å) along the band: sqrt(sum |Δr|²) between consecutive images."""
    from snow.gui.core.geometry import minimum_image
    s = [0.0]
    for a, b in zip(steps[:-1], steps[1:]):
        d = minimum_image(b.positions - a.positions, cell, pbc)
        s.append(s[-1] + float(np.sqrt(np.sum(d ** 2))))
    return np.array(s)


def read_neb(path, log_path=None) -> RunOutput:
    out = RunOutput(steps=[], code="NEB", calculation="neb", scf_label="")
    for info, step, pbc in iter_steps(path):
        if pbc is not None:
            out.pbc = pbc
        step.extra["image"] = int(info.get("image", len(out.steps)))
        step.extra["iteration"] = int(info.get("iteration", 0))
        out.steps.append(step)
    if out.steps:
        cell = out.steps[0].cell
        s = path_coordinate(out.steps, cell, out.pbc or (False,) * 3)
        e = np.array([st.energy for st in out.steps], float)
        out.series["NEB energy E - E0 (eV) vs path (Å)"] = (s.tolist(), (e - e[0]).tolist())
        for st, x in zip(out.steps, s):
            st.extra["Path coordinate (Å)"] = float(x)
            st.extra["E - E(initial) (eV)"] = float(st.energy - e[0])
    if log_path is None and os.path.isfile(log_file(path)):
        log_path = log_file(path)
    if log_path:
        log = read_log(out, log_path, ("NEB ", "initial state", "final state"))
        it, barrier = [], []
        for line in log.splitlines():
            if line.startswith("NEB iteration"):
                parts = line.split()
                try:
                    it.append(int(parts[2]))
                    barrier.append(float(parts[parts.index("barrier") + 2]))
                except (ValueError, IndexError):
                    pass
        if it:
            out.series["NEB barrier (eV) vs iteration"] = (it, barrier)
        out.messages = [m for m in out.messages if not m.startswith("NEB iteration")][-6:]
    return out


# ============================================================================================
# Vibrations and phonons
# ============================================================================================

VIB_FIELDS = [
    Field("mode", "choice", "vibrations", choices=["vibrations", "phonons"], label="Calculation",
          tooltip="vibrations: finite differences at Γ of the structure as it is (molecules, clusters, adsorbates);"
                  " phonons: band structure and DOS of a periodic crystal in a supercell"),
    Field("relax", "bool", True, label="Relax first (frequencies need a minimum)"),
    Field("fmax", "float", 0.01, label="Relaxation force threshold (eV/Å)"),
    Field("optimizer", "choice", "BFGS", choices=OPTIMIZERS, label="Optimizer"),
    Field("delta", "float", 0.01, label="Displacement (Å)"),
    Field("only_selected", "bool", False, when=lambda v: v["mode"] == "vibrations",
          label="Only the selected atoms (e.g. an adsorbate on a fixed surface)"),
    Field("raman", "bool", False, when=lambda v: v["mode"] == "vibrations",
          label="Raman activities (xTB: polarizability by finite electric fields)",
          tooltip="6 more xTB calculations per displaced configuration. The minimal basis of xTB underestimates "
                  "polarizabilities: selection rules and depolarization ratios are right, intensities qualitative "
                  "(within about a factor 2 of DFT for benzene)"),
    Field("supercell", "int", 4, when=lambda v: v["mode"] == "phonons", label="Supercell N×N×N",
          minimum=1, maximum=12),
    Field("npoints", "int", 150, when=lambda v: v["mode"] == "phonons", label="Points along the band path",
          minimum=10, maximum=5000),
    Field("dos_kpts", "int", 20, when=lambda v: v["mode"] == "phonons", label="DOS k-grid", minimum=2,
          maximum=200),
]

_VIB_BODY = '''
try:
    if RELAX:
        minimize(OPTIMIZER, 1, fmax=FMAX, steps=2000)
    indices = INDICES if INDICES else [i for i in range(len(atoms)) if i not in FIXED]
    n = len(indices)
    hessian = np.zeros((3 * n, 3 * n))
    dipole_derivatives = np.zeros((3 * n, 3))
    polarizability_derivatives = np.zeros((3 * n, 3, 3)) if RAMAN else None
    with_dipoles = not atoms.pbc.any()           # IR intensities when the calculator gives the dipole (xTB)
    step = 0
    for a, atom in enumerate(indices):
        for c in range(3):
            forces, dipoles, alphas = [], [], []
            for sign in (1, -1):
                check_stop()
                displaced = atoms.copy()
                displaced.set_constraint()
                displaced.calc = calc
                displaced.positions[atom, c] += sign * DELTA
                forces.append(displaced.get_forces()[indices].ravel())
                if with_dipoles:
                    try:
                        dipoles.append(displaced.get_dipole_moment())
                    except Exception:
                        with_dipoles = False
                if RAMAN:
                    alphas.append(polarizability(displaced))
                record(displaced, 2, 'vibrations', step, displacement=float(sign * DELTA))
                step += 1
            hessian[3 * a + c] = -(forces[0] - forces[1]) / (2 * DELTA)
            if with_dipoles:
                dipole_derivatives[3 * a + c] = (dipoles[0] - dipoles[1]) / (2 * DELTA)
            if RAMAN:
                polarizability_derivatives[3 * a + c] = (alphas[0] - alphas[1]) / (2 * DELTA)
        print(f'atom {atom}: {a + 1}/{n} done', flush=True)
    hessian = 0.5 * (hessian + hessian.T)
    masses = np.repeat(atoms.get_masses()[indices], 3)
    w2, vectors = np.linalg.eigh(hessian / np.sqrt(np.outer(masses, masses)))
    s = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
    energies = s * np.sqrt(np.abs(w2)) * np.sign(w2)          # eV, negative = imaginary
    modes = np.zeros((3 * n, len(atoms), 3))
    for k in range(3 * n):
        d = (vectors[:, k] / np.sqrt(masses)).reshape(n, 3)
        modes[k, indices] = d / np.abs(d).max()
    zpe = 0.5 * energies[energies > 0].sum()
    ir = None
    if with_dipoles:     # (e/sqrt(amu))^2 -> (D/A)^2/amu -> km/mol, as ase.vibrations.Infrared
        dmu_dq = (vectors / np.sqrt(masses)[:, None]).T @ dipole_derivatives
        ir = ((dmu_dq ** 2).sum(axis=1) * 4.80320471 ** 2 * 42.2561).tolist()
    raman = depolarization = None
    if RAMAN:          # activity 45 a'^2 + 7 g'^2 (A^4/amu) and depolarization ratio of each mode
        d = np.einsum('kn,kij->nij', vectors / np.sqrt(masses)[:, None], polarizability_derivatives)
        iso = np.trace(d, axis1=1, axis2=2) / 3
        aniso = 0.5 * ((d[:, 0, 0] - d[:, 1, 1]) ** 2 + (d[:, 1, 1] - d[:, 2, 2]) ** 2 + (d[:, 2, 2] - d[:, 0, 0]) ** 2
                       + 6 * (d[:, 0, 1] ** 2 + d[:, 1, 2] ** 2 + d[:, 0, 2] ** 2))
        raman = (45 * iso ** 2 + 7 * aniso).tolist()
        denominator = 45 * iso ** 2 + 4 * aniso
        depolarization = np.where(denominator > 1e-12, 3 * aniso / np.maximum(denominator, 1e-12), 0.0).tolist()
    results = {'pysnow_results': 'vibrations', 'indices': list(map(int, indices)),
               'energies_eV': energies.tolist(), 'frequencies_cm': (energies / units.invcm).tolist(),
               'modes': modes.tolist(), 'zpe_eV': float(zpe), 'elements': atoms.get_chemical_symbols(),
               'positions': atoms.positions.tolist(),
               'cell': atoms.cell.array.tolist() if atoms.cell.rank == 3 else None, 'pbc': atoms.pbc.tolist(),
               'energy_eV': float(atoms.get_potential_energy()), 'ir_intensities_km_mol': ir,
               'raman_activities_A4_amu': raman, 'depolarization_ratios': depolarization,
               'masses': atoms.get_masses().tolist()}
    with open('vib.json', 'w') as out:
        json.dump(results, out)
    freqs = energies / units.invcm
    print('Frequencies (cm-1, negative = imaginary): ' + ' '.join(f'{f:.1f}' for f in freqs), flush=True)
    print(f'Vibrations: {np.sum(freqs < -10)} imaginary mode(s) below -10 cm-1, ZPE = {zpe:.4f} eV', flush=True)
    print(f'Final energy: {atoms.get_potential_energy():.6f} eV', flush=True)
except StopRequested:
    print('Stopped on request', flush=True)
'''

_RAMAN_HELPER = '''

def _electric_field_fix():
    """tblite <= 0.7 passes the field array to C without conversion: give it a C buffer."""
    from tblite import interface
    from tblite.library import ffi, lib
    keep = []

    def new_electric_field(ctx, mol, calc, efield):
        buffer = np.ascontiguousarray(efield, dtype=np.float64)
        keep.append(buffer)
        return lib.tblite_new_electric_field(ffi.from_buffer('double[]', buffer))
    interface.Calculator._interaction['electric-field'] = new_electric_field


_electric_field_fix()


def polarizability(config, field=0.02):
    """Static polarizability (A^3) by central differences of the dipole in uniform fields of +-field V/A."""
    alpha = np.zeros((3, 3))
    for j in range(3):
        dipoles = []
        for sign in (1, -1):
            efield = np.zeros(3)
            efield[j] = sign * field
            other = config.copy()
            other.set_constraint()
            other.calc = tblite_calculator(**dict(XTB_OPTIONS, electric_field=efield))
            other.get_potential_energy()
            dipoles.append(other.get_dipole_moment())
        alpha[:, j] = (dipoles[0] - dipoles[1]) / (2 * field)
    return 0.5 * (alpha + alpha.T) * 14.399645          # e A^2/V -> A^3 (4 pi eps0 = 1/14.3996 e^2/(eV A))
'''

_PHONON_BODY = '''
try:
    if RELAX:
        minimize(OPTIMIZER, 1, fmax=FMAX, steps=2000)
    atoms.set_constraint()
    print(f'Phonons: {SUPERCELL}x{SUPERCELL}x{SUPERCELL} supercell, {6 * len(atoms)} displaced calculations', flush=True)
    phonons = Phonons(atoms, calc, supercell=(SUPERCELL,) * 3, delta=DELTA, name='phonon')
    phonons.clean()
    phonons.run()
    phonons.read(acoustic=True)
    path = atoms.cell.bandpath(npoints=NPOINTS)
    bands = phonons.get_band_structure(path)
    x, special_x, labels = path.get_linear_kpoint_axis()
    dos = phonons.get_dos(kpts=(DOS_KPTS,) * 3).sample_grid(npts=400, width=1e-3)
    energies = bands.energies[0] * 1000
    results = {'pysnow_results': 'phonons', 'x': list(map(float, x)), 'special_x': list(map(float, special_x)),
               'labels': list(labels), 'bands_meV': energies.tolist(),
               'dos_meV': (dos.get_energies() * 1000).tolist(), 'dos': dos.get_weights().tolist(),
               'min_meV': float(energies.min())}
    with open('phonons.json', 'w') as out:
        json.dump(results, out)
    stable = 'stable' if energies.min() > -0.5 else 'imaginary modes: dynamically unstable'
    print(f'Phonons: lowest energy {energies.min():.3f} meV ({stable})', flush=True)
    print(f'Final energy: {atoms.get_potential_energy():.6f} eV', flush=True)
except StopRequested:
    print('Stopped on request', flush=True)
'''


def vib_script(frame, calc_values, vib, custom_code="", fixed=(), selected=(), stop_file="",
               trajectory="vib.extxyz", structure_file="structure.xyz") -> str:
    phonons = vib["mode"] == "phonons"
    if phonons and not (frame.box is not None and all(frame.pbc)):
        raise ValueError("Phonons need a structure periodic in all directions (use 'vibrations' otherwise)")
    if not phonons and vib["only_selected"] and not len(selected):
        raise ValueError("No selected atoms: select the atoms to vibrate, or uncheck 'Only the selected atoms'")
    raman = not phonons and vib.get("raman", False)
    if raman and calc_values["calculator"] != "xTB (tblite)":
        raise ValueError("Raman activities need the xTB (tblite) calculator (polarizability in electric fields)")
    if raman and frame.box is not None and any(frame.pbc):
        raise ValueError("Raman activities are for molecules and clusters (no periodicity)")
    extra = ["import json", "from ase import units", f"from ase.optimize import {vib['optimizer']}",
             "from ase.constraints import FixAtoms"]
    if phonons:
        extra.append("from ase.phonons import Phonons")
    imports, calc_lines = _common_imports(calc_values, custom_code, extra)
    title = f"{'Phonons' if phonons else 'Vibrations'} with {calc_values['calculator']}"
    head = script_header(title, ["Relaxation, then " + ("phonons in a supercell" if phonons else
                                                        "finite-difference Hessian and normal modes")],
                         imports, trajectory, stop_file, 1 if not phonons else 10, 0)
    head += _MIN_HELPERS.splitlines()
    body = ["", "", f"print({'pySNOW run: ' + title!r}, flush=True)", f"atoms = read({structure_file!r})"]
    body += _fixed_line("atoms", fixed)
    body += calc_lines + ["atoms.calc = calc", "if os.path.exists(TRAJECTORY):", "    os.remove(TRAJECTORY)",
                          f"OPTIMIZER = {vib['optimizer']}", f"RELAX = {bool(vib['relax'])}",
                          f"FMAX = {vib['fmax']:g}", f"DELTA = {vib['delta']:g}",
                          f"FIXED = {list(map(int, fixed))}"]
    if phonons:
        body += [f"SUPERCELL = {int(vib['supercell'])}", f"NPOINTS = {int(vib['npoints'])}",
                 f"DOS_KPTS = {int(vib['dos_kpts'])}"]
        body += _PHONON_BODY.splitlines()
    else:
        body += [f"INDICES = {list(map(int, selected)) if vib['only_selected'] else []}",
                 f"RAMAN = {bool(raman)}"]
        if raman:
            body += [f"XTB_OPTIONS = {dict(method=calc_values['xtb_method'], verbosity=0, **xtb_options(calc_values))!r}"]
            body += _RAMAN_HELPER.splitlines()
        body += _VIB_BODY.splitlines()
    return "\n".join(head + body) + "\n"


def mode_frames(results, mode, amplitude=0.5, n_frames=20):
    """(elements, positions list, displacement vector) animating normal mode `mode` (amplitude in Å for the atom
    moving most)."""
    pos = np.asarray(results["positions"], float)
    vec = np.asarray(results["modes"][mode], float)
    return results["elements"], [pos + amplitude * np.sin(2 * np.pi * k / n_frames) * vec
                                 for k in range(n_frames)], vec


# ============================================================================================
# Adsorption energies
# ============================================================================================

ADS_FIELDS = [
    Field("fmax", "float", 0.05, label="Force threshold (eV/Å)"),
    Field("steps", "int", 500, label="Max steps per relaxation", minimum=1, maximum=100000),
    Field("optimizer", "choice", "FIRE", choices=OPTIMIZERS, label="Optimizer"),
    Field("reference", "choice", "relaxed isolated molecule", choices=["relaxed isolated molecule",
                                                                         "given energy"],
          label="Molecule reference"),
    Field("reference_energy", "float", 0.0, when=lambda v: v["reference"] == "given energy",
          label="Reference energy (eV)", tooltip="e.g. E(O2)/2 for O, computed with the same calculator"),
    Field("every", "int", 5, label="Write a frame every (steps)", minimum=1, maximum=100000),
]

_ADS_BODY = '''
results = {'pysnow_results': 'adsorption', 'configs': []}


def relax(structure, stage, kind):
    global atoms
    atoms = structure
    atoms.calc = calc
    minimize(OPTIMIZER, stage, fmax=FMAX, steps=STEPS)
    print(f'{kind} {stage}: E = {atoms.get_potential_energy():.6f} eV', flush=True)
    return atoms.get_potential_energy()


try:
    substrate = read('substrate.xyz')
    substrate.set_constraint(FixAtoms(indices=FIXED))
    e_substrate = relax(substrate, 0, 'substrate')
    write('substrate_relaxed.xyz', atoms)
    if REFERENCE is None:
        molecule = read('molecule.xyz')
        molecule.center(vacuum=8.0)
        molecule.pbc = False
        e_molecule = relax(molecule, 0, 'molecule')
    else:
        e_molecule = REFERENCE
    results.update(e_substrate=e_substrate, e_molecule=e_molecule)
    configs = read('configs.extxyz', index=':')
    if os.path.exists('configs_relaxed.extxyz'):
        os.remove('configs_relaxed.extxyz')
    for k, config in enumerate(configs, 1):
        site = SITES[k - 1]
        config.set_constraint(FixAtoms(indices=FIXED))
        anchor = config.positions[N_SUBSTRATE].copy()
        energy = relax(config, k, 'configuration')
        e_ads = energy - e_substrate - e_molecule
        moved = float(np.linalg.norm(atoms.positions[N_SUBSTRATE] - anchor))
        write('configs_relaxed.extxyz', atoms, append=True)
        results['configs'].append({'config': k, 'site': site['type'], 'site_atoms': site['atoms'],
                                   'gcn': site.get('gcn'), 'energy': energy, 'e_ads': e_ads,
                                   'anchor_shift': moved})
        with open('adsorption.json', 'w') as out:
            json.dump(results, out, indent=1)
        print(f'Adsorption {k}/{len(configs)} ({site["type"]}): E_ads = {e_ads:.4f} eV, anchor moved '
              f'{moved:.2f} Å', flush=True)
    best = min(results['configs'], key=lambda c: c['e_ads'])
    print(f'Adsorption: best configuration {best["config"]} ({best["site"]}) E_ads = {best["e_ads"]:.4f} eV',
          flush=True)
    print(f'Final energy: {best["energy"]:.6f} eV', flush=True)
except StopRequested:
    print('Stopped on request', flush=True)
'''


def adsorption_script(calc_values, ads, n_substrate, sites, custom_code="", fixed=(), stop_file="",
                      trajectory="adsorption.extxyz") -> str:
    if not sites:
        raise ValueError("No adsorption configurations: change the sites or the surface CN threshold")
    imports, calc_lines = _common_imports(calc_values, custom_code, [
        "import json", f"from ase.optimize import {ads['optimizer']}", "from ase.constraints import FixAtoms"])
    title = f"Adsorption energies with {calc_values['calculator']}"
    head = script_header(title, [f"{len(sites)} configurations: substrate, molecule and every configuration "
                                 "relaxed"], imports, trajectory, stop_file, ads["every"], 0)
    head += _MIN_HELPERS.splitlines()
    reference = None if ads["reference"] == "relaxed isolated molecule" else float(ads["reference_energy"])
    body = ["", "", f"print({'pySNOW run: ' + title!r}, flush=True)"] + calc_lines
    body += ["if os.path.exists(TRAJECTORY):", "    os.remove(TRAJECTORY)",
             f"OPTIMIZER = {ads['optimizer']}", f"FMAX = {ads['fmax']:g}", f"STEPS = {int(ads['steps'])}",
             f"FIXED = {list(map(int, fixed))}", f"REFERENCE = {reference!r}", f"N_SUBSTRATE = {int(n_substrate)}",
             f"SITES = {json.dumps(sites)}"]
    body += _ADS_BODY.splitlines()
    return "\n".join(head + body) + "\n"


@dataclass
class AdsorptionSite:
    type: str
    position: np.ndarray
    direction: np.ndarray
    atoms: list


def unique_sites(frame, kinds, cutoff, surface_cn, facing="all", pbc=False, tolerance=0.08, max_sites=50):
    """Adsorption sites of the requested kinds on `frame`, one per environment: sites whose sorted distances (with
    the elements) to their 12 nearest atoms agree within `tolerance` Å are equivalent by symmetry. Distances use
    the minimum image convention with `pbc`."""
    from snow.catalysis.add_molecule import surface_sites
    from snow.gui.core.geometry import minimum_image
    axes = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
    coords, box, offset = frame.pbc_transform(pbc)
    el = np.asarray(frame.elements).astype(str)
    cell = frame.box if pbc else None
    periodic = tuple(frame.pbc) if pbc else (False, False, False)
    r_max = np.inf          # minimum image distances are unique only within the inscribed sphere of the cell
    if cell is not None:
        c = np.asarray(cell, float)
        volume = abs(np.linalg.det(c))
        for i in range(3):
            if periodic[i]:
                r_max = min(r_max, 0.5 * volume / np.linalg.norm(np.cross(c[(i + 1) % 3], c[(i + 2) % 3])))
    found, keys = [], []
    for kind in kinds:
        n_site = {"atop": 1, "bridge": 2, "three-hollow": 3, "four-hollow": 4}[kind]
        sites, directions = surface_sites(coords, cutoff, surface_cn, kind, pbc=pbc, box=box)
        sites = np.asarray(sites, float).reshape(-1, 3) + offset
        directions = np.asarray(directions, float).reshape(-1, 3)
        for site, direction in zip(sites, directions):
            if not np.all(np.isfinite(direction)):
                continue
            if facing != "all" and np.dot(direction, axes[facing]) <= 0.5:
                continue
            d = np.linalg.norm(minimum_image(frame.positions - site, cell, periodic), axis=1)
            order = np.argsort(d)[:13]
            close = d[order[:n_site]]
            if n_site > 1 and close.max() > 1.08 * close.min():
                continue        # not a real n-fold site (surface_sites may also return other combinations)
            shell = order[(d[order] < d[order[-1]] - tolerance) & (d[order] < r_max - tolerance)]  # complete shells
            env = sorted(zip(np.round(d[shell] / tolerance).astype(int).tolist(), el[shell].tolist()))
            bins, names = np.array([e[0] for e in env]), [e[1] for e in env]
            duplicate = False
            for k_kind, k_bins, k_names in keys:
                if k_kind == kind and k_names == names and len(k_bins) == len(bins) and \
                        np.max(np.abs(k_bins - bins)) <= 1:
                    duplicate = True
                    break
            if duplicate:
                continue
            keys.append((kind, bins, names))
            if facing != "all":          # start the molecule along the surface normal
                direction = np.array(axes[facing], float)
            found.append(AdsorptionSite(kind, site, direction, sorted(map(int, order[:n_site]))))
            if len(found) >= max_sites:
                return found
    return found


def build_configurations(frame, molecule_name, sites, bond=0.0, theta=0.0, phi=0.0):
    """One structure (substrate + one molecule) per site: list of (elements, positions)."""
    from scipy.spatial import cKDTree
    from snow.catalysis import molecules
    from snow.catalysis.add_molecule import cover_sites
    from snow.gui.core.elements import element_radius
    el_mol, coords_mol = molecules.get_molecule(molecule_name)
    bond = bond or molecules.bond_length(molecule_name)
    d_nn = float(np.median(cKDTree(frame.positions).query(frame.positions, k=2)[0][:, 1]))
    radii = {e: 0.5 * element_radius(e) for e in set(frame.elements.tolist()) | set(el_mol)}
    out = []
    for site in sites:
        height = molecules.site_height(bond, site.type, d_nn)
        el, pos = cover_sites(list(frame.elements), frame.positions, site.position[None, :],
                              site.direction[None, :], el_mol, coords_mol, height, radii, ratio=1.0,
                              theta=np.radians(theta), phi=np.radians(phi), seed=0, verbose=False)
        if len(el) > frame.n_atoms:
            out.append((np.asarray(el), np.asarray(pos, float)))
        else:
            out.append(None)          # the molecule did not fit on this site
    return out


def molecule_xyz(molecule_name) -> str:
    from snow.catalysis import molecules
    el, pos = molecules.get_molecule(molecule_name)
    return f"{len(el)}\n{molecule_name}\n" + "".join(f"{e} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n"
                                                     for e, p in zip(el, np.asarray(pos, float)))


def configs_extxyz(frame, configs) -> str:
    lines = []
    lattice = None
    if frame.box is not None:
        lattice = " ".join(f"{x:.8f}" for x in np.asarray(frame.box, float).ravel())
    pbc = " ".join("T" if p else "F" for p in frame.pbc)
    for k, (el, pos) in enumerate(configs, 1):
        head = (f'Lattice="{lattice}" ' if lattice else "") + f'Properties=species:S:1:pos:R:3 config={k} pbc="{pbc}"'
        lines += [str(len(el)), head] + [f"{e} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for e, p in zip(el, pos)]
    return "\n".join(lines) + "\n"


def load_results(path):
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict) or "pysnow_results" not in data:
        raise ValueError(f"{path} is not a pySNOW results file")
    return data


def results_file(directory, kind):
    return os.path.join(directory, {"neb": "neb.json", "vibrations": "vib.json", "phonons": "phonons.json",
                                    "adsorption": "adsorption.json", "xtb_properties": "props.json",
                                    "dataset": "dataset.json", "exafs": "exafs.json", "xps": "xps.json"}[kind])


__all__ = ["NEB_FIELDS", "VIB_FIELDS", "ADS_FIELDS", "neb_script", "read_neb", "vib_script", "adsorption_script",
           "unique_sites", "build_configurations", "mode_frames", "load_results"]


# ============================================================================================
# Framework stability: cell relaxation and equation of state
# ============================================================================================

EOS_FIELDS = [
    Field("fmax", "float", 0.02, label="Force threshold (eV/Å)"),
    Field("steps", "int", 1000, label="Max relaxation steps", minimum=1, maximum=100000),
    Field("optimizer", "choice", "FIRE", choices=OPTIMIZERS, label="Optimizer"),
    Field("points", "int", 7, label="Volumes in the equation of state", minimum=0, maximum=31,
          tooltip="0: only the relaxation"),
    Field("strain", "float", 0.04, label="Largest volume strain (±)"),
    Field("every", "int", 5, label="Write a frame every (steps)", minimum=1, maximum=100000),
]

_EOS_BODY = '''
results = {'pysnow_results': 'eos'}
try:
    initial_cell = atoms.cell.array.copy()
    initial_positions = atoms.positions.copy()
    minimize(OPTIMIZER, 1, fmax=FMAX, steps=STEPS, target=FrechetCellFilter(atoms))
    write('relaxed.cif', atoms)
    relaxed = atoms.copy()
    a0, a1 = initial_cell, atoms.cell.array
    results.update(volume_initial=float(abs(np.linalg.det(a0))), volume_relaxed=float(atoms.get_volume()),
                   cell_initial=np.linalg.norm(a0, axis=1).tolist() + [float(x) for x in Cell(a0).angles()],
                   cell_relaxed=atoms.cell.cellpar().tolist(), energy_relaxed=float(atoms.get_potential_energy()))
    frac0 = initial_positions @ np.linalg.inv(a0)
    frac1 = atoms.positions @ np.linalg.inv(a1)
    d = frac1 - frac0
    d -= np.round(d)
    results['max_fractional_displacement_A'] = float(np.max(np.linalg.norm(d @ a1, axis=1)))
    print(f"Relaxed volume change: {100 * (results['volume_relaxed'] / results['volume_initial'] - 1):+.2f} %",
          flush=True)
    volumes, energies = [], []
    for k, s in enumerate(np.linspace(-STRAIN, STRAIN, POINTS) if POINTS > 1 else []):
        atoms = relaxed.copy()
        atoms.set_cell(relaxed.cell.array * (1 + s) ** (1 / 3), scale_atoms=True)
        atoms.calc = calc
        minimize(OPTIMIZER, k + 2, fmax=FMAX, steps=STEPS)
        volumes.append(atoms.get_volume())
        energies.append(atoms.get_potential_energy())
        print(f"EOS point {k + 1}/{POINTS}: V = {volumes[-1]:.2f} A^3, E = {energies[-1]:.6f} eV", flush=True)
    if len(volumes) >= 5:
        eos = EquationOfState(volumes, energies, eos='birchmurnaghan')
        v0, e0, b0 = eos.fit()
        results.update(volumes=volumes, energies=energies, v0=float(v0), e0=float(e0),
                       bulk_modulus_GPa=float(b0 / units.GPa), bulk_modulus_derivative=float(eos.eos_parameters[2]))
        print(f"Bulk modulus: {b0 / units.GPa:.2f} GPa (V0 = {v0:.2f} A^3)", flush=True)
    with open('eos.json', 'w') as out:
        json.dump(results, out, indent=1)
    print(f"Final energy: {results['energy_relaxed']:.6f} eV", flush=True)
except StopRequested:
    print('Stopped on request', flush=True)
'''


def eos_script(frame, calc_values, eos, custom_code="", fixed=(), stop_file="", trajectory="stability.extxyz",
               structure_file="structure.xyz") -> str:
    """Relaxation of atoms and cell, then energies of uniformly strained cells (atoms relaxed) fitted with the
    Birch-Murnaghan equation of state: bulk modulus, equilibrium volume, cell changes."""
    if frame.box is None or not all(frame.pbc):
        raise ValueError("The stability analysis needs a crystal periodic in all directions")
    imports, calc_lines = _common_imports(calc_values, custom_code, [
        "import json", "from ase import units", "from ase.cell import Cell", "from ase.eos import EquationOfState",
        "from ase.filters import FrechetCellFilter", "from ase.constraints import FixAtoms",
        f"from ase.optimize import {eos['optimizer']}"])
    title = f"Framework stability with {calc_values['calculator']}"
    head = script_header(title, ["Relaxation of atoms and cell, equation of state (Birch-Murnaghan)"], imports,
                         trajectory, stop_file, eos["every"], 0)
    head += _MIN_HELPERS.splitlines()
    body = ["", "", f"print({'pySNOW run: ' + title!r}, flush=True)", f"atoms = read({structure_file!r})"]
    body += _fixed_line("atoms", fixed)
    body += calc_lines + ["atoms.calc = calc", "if os.path.exists(TRAJECTORY):", "    os.remove(TRAJECTORY)",
                          f"OPTIMIZER = {eos['optimizer']}", f"FMAX = {eos['fmax']:g}", f"STEPS = {int(eos['steps'])}",
                          f"POINTS = {int(eos['points'])}", f"STRAIN = {eos['strain']:g}"]
    body += _EOS_BODY.splitlines()
    return "\n".join(head + body) + "\n"
