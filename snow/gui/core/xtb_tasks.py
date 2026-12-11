"""xTB tasks besides the generic ASE ones (snow.gui.core.ase_tasks):

* properties   single point (after an optional relaxation) with tblite: Mulliken charges, Wiberg bond orders, dipole,
               orbital energies and HOMO-LUMO gap; condensed Fukui indices from the N-1 / N+1 electron systems
               (f+ = q(N) - q(N+1): sites attacked by nucleophiles; f- = q(N-1) - q(N): by electrophiles; f0 the
               mean, radical attack), vertical ionization potential and electron affinity (GFN2: with the empirical
               shift of xtb, 4.8455 eV; acetaldehyde 10.27 eV, experiment 10.23 eV) and global reactivity indices; optional UV/Vis absorption spectrum with sTDA-xTB (xtb4stda + stda, Grimme lab) -> props.json
* dataset      training data for machine-learning potentials: MD at several temperatures (optionally with random
               rattling and the relaxed structure), labelled with the energies, forces (and stress) of the
               calculator, split into training and validation extended XYZ files with the REF_ keys of MACE
               -> dataset.json

The scripts are self-contained (only ASE, numpy and the calculator are needed in the interpreter that runs them).
"""

import os
import re

import numpy as np

from snow.gui.core.ase_run import _MIN_HELPERS, calculator_lines, script_header, xtb_options
from snow.gui.core.fields import Field

OPTIMIZERS = ["BFGS", "FIRE", "LBFGS"]
# solvents of sTDA-xTB (GBSA parameter files of xtb4stda), by the tblite name
STDA_SOLVENTS = {"water": "h2o", "methanol": "methanol", "acetonitrile": "acetonitrile", "acetone": "acetone",
                 "dmso": "dmso", "thf": "thf", "toluene": "toluene", "benzene": "benzene", "ch2cl2": "ch2cl2",
                 "chcl3": "chcl3", "cs2": "cs2", "ether": "ether"}


def stda_executables():
    """(xtb4stda, stda) paths, or None if sTDA-xTB is not installed (PATH or pySNOW's tools folder)."""
    import shutil
    from snow.gui.core.components import tools_dir
    found = []
    for name in ("xtb4stda", "stda"):
        path = shutil.which(name) or os.path.join(tools_dir("stda"), name)
        if not os.path.isfile(path):
            return None
        found.append(path)
    return tuple(found)


# ============================================================================================
# Electronic properties
# ============================================================================================

PROPS_FIELDS = [
    Field("relax", "bool", False, label="Relax first"),
    Field("fmax", "float", 0.02, label="Relaxation force threshold (eV/Å)", when=lambda v: v["relax"]),
    Field("optimizer", "choice", "BFGS", choices=OPTIMIZERS, label="Optimizer", when=lambda v: v["relax"]),
    Field("fukui", "bool", True, label="Fukui indices, IP and EA (2 more single points)",
          tooltip="Charges of the cation and of the anion at the same geometry: condensed Fukui functions per atom "
                  "and global reactivity (vertical IP/EA, hardness, electrophilicity)"),
    Field("bond_threshold", "float", 0.3, label="List bonds with Wiberg order above", minimum=0.0, maximum=3.0),
    Field("uvvis", "bool", False, label="UV/Vis and ECD spectra (sTDA-xTB)",
          tooltip="Absorption and electronic circular dichroism (chiral molecules). Needs xtb4stda and stda (Tools → "
                  "Install simulation codes and tools → sTDA-xTB). Molecules and clusters (not periodic)"),
    Field("uv_emax", "float", 8.0, label="Excitations up to (eV)", minimum=1.0, maximum=30.0,
          when=lambda v: v["uvvis"]),
]

_STDA_HELPER = r'''
import re


def transition_labels(pairs, nocc):
    """[[label, weight %], ...] per state from the sTDA amplitudes ((amplitude, i, a), MO numbers from 1)."""
    out = []
    for state in pairs:
        items = []
        for amp, i, a in state:
            i, a = int(i), int(a)
            if nocc:
                hole = 'H' if i == nocc else f'H-{nocc - i}'
                part = 'L' if a == nocc + 1 else f'L+{a - nocc - 1}'
            else:
                hole, part = str(i), str(a)
            items.append([f'{hole}→{part}', round(100 * float(amp) ** 2, 1)])
        out.append(items)
    return out


def stda_excitations(atoms, folder, charge, uhf, solvent, xtb4stda, stda):
    """Runs xtb4stda and stda in `folder`: {'energies_eV', 'wavelengths_nm', 'f_osc', ...} or None."""
    import shutil
    import subprocess
    os.makedirs(folder, exist_ok=True)
    home = os.path.dirname(os.path.realpath(xtb4stda))
    for name in os.listdir(home):          # parameters next to the run: long paths are cut by the Fortran code
        if name.startswith('.param_'):
            shutil.copy(os.path.join(home, name), os.path.join(folder, name))
    write(os.path.join(folder, 'mol.xyz'), atoms, format='xyz')
    args = [xtb4stda, 'mol.xyz', '-chrg', str(charge)] + (['-uhf', str(uhf)] if uhf else [])
    if solvent:
        args += ['-gbsa', solvent]
    env = dict(os.environ, XTB4STDAHOME='.', OMP_STACKSIZE='1G')
    for argv, log in ((args, 'xtb4stda.out'), ([stda, '-xtb', '-e', str(UV_EMAX)], 'stda.out')):
        with open(os.path.join(folder, log), 'w') as out:
            subprocess.run(argv, cwd=folder, stdout=out, stderr=subprocess.STDOUT, env=env)
    with open(os.path.join(folder, 'stda.out')) as f:
        text = f.read()
    rows, pairs = [], []
    block = text.split('excitation energies, transition moments and TDA amplitudes')
    if len(block) > 1:
        for line in block[1].splitlines()[2:]:
            parts = line.split()
            if len(parts) < 5 or not parts[0].isdigit():
                break
            rows.append([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
            pairs.append(re.findall(r'([-\d.]+)\(\s*(\d+)->\s*(\d+)\)', line))
    if not rows:
        return None
    rows = np.array(rows)
    nocc = re.search(r'oMOs in TDA:\s*(\d+)', text)
    return {'energies_eV': rows[:, 0].tolist(), 'wavelengths_nm': rows[:, 1].tolist(), 'f_osc': rows[:, 2].tolist(),
            'rotatory_strengths': rows[:, 3].tolist(),       # velocity gauge, 10^-40 esu^2 cm^2 (ECD)
            'transitions': transition_labels(pairs, int(nocc.group(1)) if nocc else None)}


def run_stda(atoms, charge, uhf, solvent):
    """sTDA-xTB excitations in the folder uvvis: {'energies_eV', 'wavelengths_nm', 'f_osc'} or None."""
    import shutil
    xtb4stda = shutil.which('xtb4stda') or os.path.join(STDA_HOME, 'xtb4stda')
    stda = shutil.which('stda') or os.path.join(STDA_HOME, 'stda')
    if not (os.path.isfile(xtb4stda) and os.path.isfile(stda)):
        print('UV/Vis skipped: xtb4stda/stda not found (install sTDA-xTB from pySNOW)', flush=True)
        return None
    uv = stda_excitations(atoms, 'uvvis', charge, uhf, solvent, xtb4stda, stda)
    if uv is None:
        print('UV/Vis failed: see uvvis/xtb4stda.out and uvvis/stda.out', flush=True)
        return None
    e, f_osc = np.array(uv['energies_eV']), np.array(uv['f_osc'])
    print(f'UV/Vis: {len(e)} excitations up to {e.max():.2f} eV; brightest at '
          f'{uv["wavelengths_nm"][int(np.argmax(f_osc))]:.1f} nm (f = {f_osc.max():.3f})', flush=True)
    return uv
'''

_PROPS_BODY = '''

def orbitals(calc):
    """(energies eV, occupations) of the converged xTB wave function (spin channels concatenated)."""
    res = calc._res
    get = res.get if hasattr(res, 'get') else res.__getitem__        # Result.get (tblite 0.3) or indexing
    try:
        eps = np.asarray(get('orbital-energies')) * units.Hartree
        occ = np.asarray(get('orbital-occupations'))
    except Exception:
        return None, None
    return eps.reshape(-1), occ.reshape(-1)


def frontier(eps, occ):
    if eps is None:
        return None, None
    full = 2.0 if occ.max() > 1.0 + 1e-6 else 1.0          # restricted: 2 electrons per orbital
    occupied = occ > 0.5 * full
    homo = float(eps[occupied].max()) if occupied.any() else None
    lumo = float(eps[~occupied].min()) if (~occupied).any() else None
    return homo, lumo


def ion(charge_change):
    """Energy and charges at the same geometry with `charge_change` electrons removed (+1) or added (-1)."""
    electrons = int(atoms.numbers.sum()) - CHARGE - charge_change   # same parity as the valence electrons
    options = dict(OPTIONS, charge=CHARGE + charge_change, multiplicity=1 if electrons % 2 == 0 else 2)
    other = atoms.copy()
    other.calc = tblite_calculator(**options)
    return other.get_potential_energy(), other.get_charges()


try:
    if RELAX:
        minimize(OPTIMIZER, 1, fmax=FMAX, steps=2000)
    record(atoms, 2, 'single point', 0)
    energy = atoms.get_potential_energy()
    charges = atoms.get_charges()
    dipole = atoms.get_dipole_moment()                     # e*A
    eps, occ = orbitals(calc)
    homo, lumo = frontier(eps, occ)
    results = {'pysnow_results': 'xtb_properties', 'method': METHOD, 'charge': CHARGE, 'uhf': UHF,
               'solvation': SOLVATION, 'elements': atoms.get_chemical_symbols(), 'positions': atoms.positions.tolist(),
               'cell': atoms.cell.array.tolist() if atoms.cell.rank == 3 else None, 'pbc': atoms.pbc.tolist(),
               'energy_eV': float(energy), 'charges': charges.tolist(), 'dipole_eA': dipole.tolist(),
               'dipole_debye': float(np.linalg.norm(dipole) / 0.20819434), 'homo_eV': homo, 'lumo_eV': lumo,
               'gap_eV': None if homo is None or lumo is None else lumo - homo,
               'orbital_energies_eV': None if eps is None else eps.tolist(),
               'orbital_occupations': None if occ is None else occ.tolist()}
    print(f'Energy {energy:.6f} eV; dipole {results["dipole_debye"]:.3f} D', flush=True)
    if homo is not None and lumo is not None:
        print(f'HOMO {homo:.3f} eV, LUMO {lumo:.3f} eV, gap {lumo - homo:.3f} eV', flush=True)
    orders = calc.results.get('bond-orders')
    if orders is not None:
        orders = np.asarray(orders)
        if orders.ndim == 3:        # (n, n, spin channels), each normalized like a total: mean (CH3: 0.995 each)
            orders = orders.mean(axis=2)
        i, j = np.nonzero(np.triu(orders, 1) > BOND_THRESHOLD)
        results['bonds'] = [[int(a), int(b), float(orders[a, b])] for a, b in zip(i, j)]
        results['valence'] = orders.sum(axis=1).tolist()
        print(f'{len(i)} bonds with Wiberg order > {BOND_THRESHOLD:g}', flush=True)
    else:
        print('Bond orders not available with this tblite version (>= 0.4 needed)', flush=True)
    ions = None
    if FUKUI:
        try:
            check_stop()
            e_cation, q_cation = ion(+1)
            check_stop()
            ions = (e_cation, q_cation) + ion(-1)
        except SystemExit as err:              # old tblite: no charge/multiplicity keywords
            print(f'Fukui indices skipped: {err}', flush=True)
    if ions is not None:
        e_cation, q_cation, e_anion, q_anion = ions
        # empirical shift of GFN2-xTB vertical IP/EA (as xtb --vipea: 4.8455 eV); cancels in the hardness
        ip, ea = e_cation - energy - IPEA_SHIFT, energy - e_anion - IPEA_SHIFT
        mu, eta = -(ip + ea) / 2, ip - ea
        results.update(fukui_plus=(charges - q_anion).tolist(), fukui_minus=(q_cation - charges).tolist(),
                       fukui_zero=((q_cation - q_anion) / 2).tolist(), ip_eV=float(ip), ea_eV=float(ea),
                       chemical_potential_eV=float(mu), hardness_eV=float(eta),
                       electrophilicity_eV=float(mu ** 2 / (2 * eta)) if eta > 0 else None)
        print(f'Vertical IP {ip:.3f} eV, EA {ea:.3f} eV, hardness {eta:.3f} eV', flush=True)
    if UVVIS:
        check_stop()
        results['uvvis'] = run_stda(atoms, CHARGE, UHF, STDA_SOLVENT)
    with open('props.json', 'w') as out:
        json.dump(results, out)
    print(f'Final energy: {energy:.6f} eV', flush=True)
except StopRequested:
    print('Stopped on request', flush=True)
'''


def props_script(frame, calc_values, props, custom_code="", fixed=(), stop_file="", trajectory="props.extxyz",
                 structure_file="structure.xyz") -> str:
    """Electronic properties of the structure with xTB (see the module docstring)."""
    if calc_values["calculator"] != "xTB (tblite)":
        raise ValueError("The electronic properties need the xTB (tblite) calculator")
    if props["uvvis"] and frame.box is not None and any(frame.pbc):
        raise ValueError("UV/Vis spectra are for molecules and clusters: remove the periodicity or uncheck UV/Vis")
    options = xtb_options(calc_values)
    imports, calc_lines = calculator_lines(calc_values, custom_code)
    imports = {line: True for line in ["import json", "from ase import units", "from ase.constraints import FixAtoms",
                                       f"from ase.optimize import {props['optimizer']}"] + list(imports)}
    title = f"Electronic properties with {calc_values['xtb_method']}"
    lines = ["Single point: charges, bond orders, dipole, orbitals"]
    if props["fukui"]:
        lines.append("Fukui indices from the cation and the anion at the same geometry")
    if props["uvvis"]:
        lines.append("UV/Vis absorption with sTDA-xTB")
    head = script_header(title, lines, imports, trajectory, stop_file, 1, 0)
    head += _MIN_HELPERS.splitlines()
    if props["uvvis"]:
        head += _STDA_HELPER.splitlines()
    from snow.gui.core.components import tools_dir
    solvation = options.get("solvation")
    stda_solvent = STDA_SOLVENTS.get(solvation[1]) if solvation else None
    body = ["", "", f"print({'pySNOW run: ' + title!r}, flush=True)", f"atoms = read({structure_file!r})"]
    if len(fixed):
        body.append(f"atoms.set_constraint(FixAtoms(indices={list(map(int, fixed))}))")
    body += calc_lines + ["atoms.calc = calc", "if os.path.exists(TRAJECTORY):", "    os.remove(TRAJECTORY)",
                          f"OPTIONS = {dict(method=calc_values['xtb_method'], verbosity=0, **options)!r}",
                          f"METHOD = {calc_values['xtb_method']!r}", f"CHARGE = {int(options.get('charge', 0))}",
                          f"UHF = {int(calc_values.get('xtb_uhf', 0))}",
                          f"SOLVATION = {list(solvation) if solvation else None!r}",
                          f"OPTIMIZER = {props['optimizer']}", f"RELAX = {bool(props['relax'])}",
                          f"FMAX = {props['fmax']:g}", f"FUKUI = {bool(props['fukui'])}",
                          f"BOND_THRESHOLD = {props['bond_threshold']:g}", f"UVVIS = {bool(props['uvvis'])}",
                          f"UV_EMAX = {props['uv_emax']:g}",
                          f"IPEA_SHIFT = {4.8455 if calc_values['xtb_method'] == 'GFN2-xTB' else 0.0}", f"STDA_HOME = {tools_dir('stda')!r}",
                          f"STDA_SOLVENT = {stda_solvent!r}"]
    if solvation and props["uvvis"] and not stda_solvent:
        body.append(f"print('UV/Vis in vacuum: sTDA-xTB has no parameters for {solvation[1]}', flush=True)")
    body += _PROPS_BODY.splitlines()
    return "\n".join(head + body) + "\n"


_STDA_ROW = re.compile(r"^\s*(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)")


def parse_stda(text):
    """(energies eV, wavelengths nm, oscillator strengths, rotatory strengths 10⁻⁴⁰ cgs) of the excitation table of
    an stda output (rotatory strengths: velocity gauge, origin independent; zero for achiral molecules)."""
    rows = []
    parts = text.split("excitation energies, transition moments and TDA amplitudes")
    if len(parts) > 1:
        for line in parts[1].splitlines()[2:]:
            m = _STDA_ROW.match(line)
            if not m:
                break
            rows.append([float(m.group(k)) for k in (2, 3, 4, 5)])
    rows = np.array(rows).reshape(-1, 4)
    return rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]


def uv_spectrum(energies_ev, f_osc, grid_ev, width_ev=0.3):
    """Absorption spectrum: Gaussians (FWHM width_ev) with areas proportional to the oscillator strengths, scaled
    to the molar absorption coefficient ε (L mol⁻¹ cm⁻¹; 1 unit of f over 1 eV ↔ 28700 L mol⁻¹ cm⁻¹ eV)."""
    e = np.asarray(energies_ev, float)
    f = np.asarray(f_osc, float)
    sigma = width_ev / (2 * np.sqrt(2 * np.log(2)))
    grid = np.asarray(grid_ev, float)
    gauss = np.exp(-0.5 * ((grid[:, None] - e[None, :]) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    return 28700.0 * (gauss * f[None, :]).sum(axis=1)


def ecd_spectrum(energies_ev, rotatory_strengths, grid_ev, width_ev=0.3):
    """Electronic circular dichroism Δε (L mol⁻¹ cm⁻¹) from rotatory strengths R (10⁻⁴⁰ esu² cm²): Gaussians of FWHM
    width_ev, Δε(E) = Σ E_i R_i g(E - E_i) / 22.96 with g normalized (Stephens and Harada, Chirality 22, 229 (2010))."""
    e = np.asarray(energies_ev, float)
    r = np.asarray(rotatory_strengths, float)
    sigma = width_ev / (2 * np.sqrt(2 * np.log(2)))
    grid = np.asarray(grid_ev, float)
    gauss = np.exp(-0.5 * ((grid[:, None] - e[None, :]) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    return (gauss * (e * r)[None, :]).sum(axis=1) / 22.96


HC_EV_NM = 1239.84198            # E (eV) = HC_EV_NM / λ (nm)
EV_CM = 8065.54393               # 1 eV in cm⁻¹
X_UNITS = {"Wavelength (nm)": "nm", "Energy (eV)": "eV", "Wavenumber (cm⁻¹)": "cm-1"}
# absorption: ε, cross section σ = 1000 ln(10) ε / N_A (cm² → Å²), oscillator strength per eV, normalized
ABS_UNITS = {"ε (L mol⁻¹ cm⁻¹)": 1.0, "σ (Å²)": 1000 * np.log(10) / 6.02214076e23 * 1e16,
             "f per eV": 1 / 28700.0, "Normalized (max 1)": None}
# ECD: Δε, molar ellipticity [θ] = 3298.2 Δε (deg cm² dmol⁻¹), normalized
ECD_UNITS = {"Δε (L mol⁻¹ cm⁻¹)": 1.0, "[θ] (deg cm² dmol⁻¹)": 3298.2, "Normalized (max |Δε| 1)": None}


def energy_to(x_unit, energies_ev):
    e = np.asarray(energies_ev, float)
    return {"nm": HC_EV_NM / e, "eV": e, "cm-1": e * EV_CM}[x_unit]


def excitation_spectra(uv, width_ev=0.3, x_unit="nm", abs_unit="ε (L mol⁻¹ cm⁻¹)",
                       ecd_unit="Δε (L mol⁻¹ cm⁻¹)", x_range=None, n_points=1500, mirror=False):
    """Broadened spectra of a 'uvvis' block ({energies_eV, f_osc, rotatory_strengths?}): (x, absorption, ecd or
    None), Gaussians of FWHM width_ev in energy; x in nm, eV or cm⁻¹ on a grid uniform in x over x_range (default:
    the bands and their tails); mirror: the other enantiomer (ECD × −1)."""
    if uv.get("continuous"):
        return _continuous_spectra(uv, width_ev, x_unit, abs_unit, ecd_unit, x_range, n_points, mirror)
    e = np.asarray(uv["energies_eV"], float)
    if x_range is None:
        margin = max(0.5, 3 * width_ev)
        lo, hi = energy_to(x_unit, [max(0.5, e.min() - margin), e.max() + margin])
        x_range = (min(lo, hi), max(lo, hi))
    x = np.linspace(x_range[0], x_range[1], int(n_points))
    grid = {"nm": HC_EV_NM / np.clip(x, 1e-6, None), "eV": x, "cm-1": x / EV_CM}[x_unit]
    absorption = uv_spectrum(e, uv["f_osc"], grid, width_ev)
    scale = ABS_UNITS[abs_unit]
    absorption = absorption / max(np.abs(absorption).max(), 1e-30) if scale is None else absorption * scale
    ecd = None
    rotatory = uv.get("rotatory_strengths")
    if rotatory:
        ecd = ecd_spectrum(e, np.asarray(rotatory, float) * (-1 if mirror else 1), grid, width_ev)
        scale = ECD_UNITS[ecd_unit]
        ecd = ecd / max(np.abs(ecd).max(), 1e-30) if scale is None else ecd * scale
    return x, absorption, ecd


def stored_fwhm(uv):
    """FWHM (eV) of the broadening already in a continuous spectrum (real-time TDDFT), 0 for sticks."""
    return 2 * np.sqrt(2 * np.log(2)) * float(uv.get("sigma_eV", 0.0)) if uv.get("continuous") else 0.0


def _continuous_spectra(uv, width_ev, x_unit, abs_unit, ecd_unit, x_range, n_points, mirror):
    """Spectra of a continuous 'uvvis' block (dipole strength S(E) in 1/eV, rotatory strength R(E) in
    10⁻⁴⁰ cgs/eV, Gaussian broadening sigma_eV): broadened further to FWHM width_ev (a Gaussian convolution: the
    widths add in quadrature), converted like the stick spectra (ε = 28700 S, Δε = E R / 22.96)."""
    e = np.asarray(uv["energies_eV"], float)
    s = np.asarray(uv["S_per_eV"], float)
    r = np.asarray(uv["R_per_eV"], float) if uv.get("R_per_eV") is not None else None
    sigma0 = float(uv.get("sigma_eV", 0.0))
    sigma = width_ev / (2 * np.sqrt(2 * np.log(2)))
    extra = np.sqrt(max(sigma ** 2 - sigma0 ** 2, 0.0))
    if extra > 1e-6 and len(e) > 2:
        de = e[1] - e[0]
        half = int(np.ceil(4 * extra / de))
        kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * de / extra) ** 2)
        kernel /= kernel.sum()
        smooth = lambda y: np.convolve(np.pad(y, half, mode="edge"), kernel, mode="valid")   # noqa: E731
        s = smooth(s)
        if r is not None:
            r = smooth(r)
    absorption = 28700.0 * s
    ecd = None if r is None else e * r / 22.96 * (-1 if mirror else 1)
    keep = e > 0.3                                  # the zero-frequency end of the Fourier transform
    e, absorption = e[keep], absorption[keep]
    ecd = None if ecd is None else ecd[keep]
    x = energy_to(x_unit, e)
    order = np.argsort(x)
    x, absorption = x[order], absorption[order]
    ecd = None if ecd is None else ecd[order]
    if x_range is not None:
        sel = (x >= min(x_range)) & (x <= max(x_range))
        x, absorption = x[sel], absorption[sel]
        ecd = None if ecd is None else ecd[sel]
    scale = ABS_UNITS[abs_unit]
    absorption = absorption / max(np.abs(absorption).max(), 1e-30) if scale is None else absorption * scale
    if ecd is not None:
        scale = ECD_UNITS[ecd_unit]
        ecd = ecd / max(np.abs(ecd).max(), 1e-30) if scale is None else ecd * scale
    return x, absorption, ecd


def export_spectra(path, uv, method="", sticks=True, **options):
    """Write the broadened spectra (and the transitions) as CSV (.csv) or whitespace-separated text."""
    x_unit = options.get("x_unit", "nm")
    x, absorption, ecd = excitation_spectra(uv, **options)
    names = [dict((v, k) for k, v in X_UNITS.items())[x_unit], options.get("abs_unit", "ε (L mol⁻¹ cm⁻¹)")]
    columns = [x, absorption]
    if ecd is not None:
        names.append(options.get("ecd_unit", "Δε (L mol⁻¹ cm⁻¹)"))
        columns.append(ecd)
    csv = path.lower().endswith(".csv")
    sep = "," if csv else "  "
    comment = "" if csv else "# "
    lines = []
    if not csv:
        lines += [f"# Spectra {method}".rstrip(), f"# Gaussian FWHM {options.get('width_ev', 0.3):g} eV"
                  + (", other enantiomer (ECD x -1)" if options.get("mirror") else "")]
    lines.append(comment + sep.join(f'"{n}"' if csv else n.replace(" ", "_") for n in names))
    lines += [sep.join(f"{v:.6g}" for v in row) for row in zip(*columns)]
    with open(path, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    if sticks and not uv.get("continuous"):
        e = np.asarray(uv["energies_eV"], float)
        rot = uv.get("rotatory_strengths") or [0.0] * len(e)
        sign = -1 if options.get("mirror") else 1
        head = ["state", "E (eV)", "λ (nm)", "ν (cm⁻¹)", "f", "R (1e-40 esu2 cm2)"]
        rows = [sep.join([str(k + 1)] + [f"{v:.6g}" for v in (ek, HC_EV_NM / ek, ek * EV_CM, f, sign * r)])
                for k, (ek, f, r) in enumerate(zip(e, uv["f_osc"], rot))]
        root, ext = os.path.splitext(path)
        with open(f"{root}_transitions{ext}", "w", encoding="utf-8") as out:
            out.write("\n".join([comment + sep.join(f'"{h}"' if csv else h.replace(" ", "_") for h in head)]
                                 + rows) + "\n")


# ============================================================================================
# Training data for machine-learning potentials
# ============================================================================================

DATASET_FIELDS = [
    Field("temperatures", "str", "300 600 1000", label="MD temperatures (K)",
          tooltip="One MD run per temperature, each starting from the (relaxed) structure"),
    Field("steps", "int", 2000, label="MD steps per temperature", minimum=10, maximum=10 ** 7),
    Field("sample_every", "int", 20, label="Keep a configuration every (steps)", minimum=1, maximum=10 ** 6,
          tooltip="Consecutive MD steps are strongly correlated: keep one every few tens of femtoseconds"),
    Field("timestep", "float", 1.0, label="Time step (fs)", minimum=0.05, maximum=10.0),
    Field("friction", "float", 0.02, label="Langevin friction (1/fs)", minimum=1e-4, maximum=1.0),
    Field("relax", "bool", True, label="Relax first (and include the relaxation path)"),
    Field("rattle", "int", 20, label="Extra rattled configurations", minimum=0, maximum=100000,
          tooltip="Random displacements of all the atoms around the relaxed structure (normal distribution)"),
    Field("rattle_sigma", "float", 0.05, label="Rattle amplitude σ (Å)", minimum=0.001, maximum=1.0,
          when=lambda v: v["rattle"] > 0),
    Field("validation", "float", 0.1, label="Validation fraction", minimum=0.0, maximum=0.9),
    Field("seed", "int", 1, label="Random seed", minimum=0, maximum=2 ** 31 - 1),
]

_DATASET_BODY = '''

def label(config, kind, temperature):
    """Configuration with the reference energy, forces (and stress) of the calculator, as MACE expects them."""
    config.calc = calc
    energy = config.get_potential_energy()
    forces = config.get_forces()
    out = config.copy()
    out.calc = None
    out.info.update(REF_energy=float(energy), config_type=kind, temperature=float(temperature))
    out.arrays['REF_forces'] = forces
    if out.pbc.all():
        try:
            out.info['REF_stress'] = config.get_stress()
        except Exception:
            pass
    return out


def sample_md(start, temperature, stage):
    config = start.copy()
    config.calc = calc
    MaxwellBoltzmannDistribution(config, temperature_K=temperature, rng=rng)
    Stationary(config)
    dyn = Langevin(config, TIMESTEP * units.fs, temperature_K=temperature, friction=FRICTION / units.fs, rng=rng)
    samples = []

    def observe():
        check_stop()
        if dyn.nsteps and dyn.nsteps % SAMPLE_EVERY == 0:
            samples.append(label(config.copy(), 'md', temperature))
            record(config, stage, 'md', dyn.nsteps, temperature=config.get_temperature(), target=temperature)
    dyn.attach(observe)
    dyn.run(STEPS)
    return samples


configs = []
try:
    if RELAX:
        relaxed_path = []
        opt = BFGS(atoms, logfile=None)
        opt.attach(lambda: relaxed_path.append(label(atoms.copy(), 'relaxation', 0)), interval=5)
        opt.run(fmax=0.05, steps=500)
        configs += relaxed_path + [label(atoms.copy(), 'relaxed', 0)]
        record(atoms, 1, 'minimize', opt.nsteps)
    for k in range(RATTLE):
        check_stop()
        rattled = atoms.copy()
        rattled.positions += rng.normal(0.0, RATTLE_SIGMA, rattled.positions.shape)
        configs.append(label(rattled, 'rattled', 0))
    for stage, temperature in enumerate(TEMPERATURES, 2):
        print(f'MD at {temperature:g} K', flush=True)
        configs += sample_md(atoms, temperature, stage)
except StopRequested:
    print('Stopped on request: writing the configurations sampled so far', flush=True)

order = rng.permutation(len(configs))
n_valid = int(round(VALIDATION * len(configs)))
valid = [configs[i] for i in order[:n_valid]]
train = [configs[i] for i in order[n_valid:]]
write('train.extxyz', train, format='extxyz')
if valid:
    write('valid.extxyz', valid, format='extxyz')
energies = np.array([c.info['REF_energy'] / len(c) for c in configs]) if configs else np.zeros(0)
forces = np.concatenate([np.linalg.norm(c.arrays['REF_forces'], axis=1) for c in configs]) if configs else np.zeros(0)
summary = {'pysnow_results': 'dataset', 'n_train': len(train), 'n_valid': len(valid),
           'kinds': {k: sum(c.info['config_type'] == k for c in configs)
                     for k in sorted({c.info['config_type'] for c in configs})},
           'temperatures': [float(t) for t in TEMPERATURES], 'energy_per_atom_eV': energies.tolist(),
           'temperature_of_config': [float(c.info['temperature']) for c in configs],
           'force_norms_hist': np.histogram(forces, bins=40)[0].tolist() if len(forces) else [],
           'force_norms_edges': np.histogram(forces, bins=40)[1].tolist() if len(forces) else [],
           'max_force': float(forces.max()) if len(forces) else 0.0, 'calculator': CALCULATOR,
           'elements': sorted(set(atoms.get_chemical_symbols())), 'train_file': 'train.extxyz',
           'valid_file': 'valid.extxyz' if valid else None}
with open('dataset.json', 'w') as out:
    json.dump(summary, out)
print(f'Dataset: {len(train)} training and {len(valid)} validation configurations '
      f'({", ".join(f"{v} {k}" for k, v in summary["kinds"].items())})', flush=True)
'''


def parse_temperatures(text):
    try:
        values = [float(x) for x in str(text).replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"Temperatures must be numbers in K: {text!r}")
    if not values or any(t <= 0 for t in values):
        raise ValueError("Give at least one positive temperature (K)")
    return values


def dataset_script(frame, calc_values, ds, custom_code="", fixed=(), stop_file="", trajectory="dataset_md.extxyz",
                   structure_file="structure.xyz") -> str:
    """MD sampling and labelling of a training set for machine-learning potentials (see the module docstring)."""
    temperatures = parse_temperatures(ds["temperatures"])
    imports, calc_lines = calculator_lines(calc_values, custom_code)
    imports = {line: True for line in ["import json", "from ase import units", "from ase.constraints import FixAtoms",
                                       "from ase.optimize import BFGS", "from ase.md.langevin import Langevin",
                                       "from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, "
                                       "Stationary"] + list(imports)}
    title = f"ML training data with {calc_values['calculator']}"
    n_md = len(temperatures) * (ds["steps"] // ds["sample_every"])
    lines = [f"MD at {', '.join(f'{t:g}' for t in temperatures)} K, {ds['steps']} steps each, a configuration every "
             f"{ds['sample_every']} steps (~{n_md} configurations)",
             f"{ds['rattle']} rattled configurations (σ = {ds['rattle_sigma']:g} Å)" if ds["rattle"] else "",
             f"Validation fraction {ds['validation']:g}; files train.extxyz and valid.extxyz (REF_energy, REF_forces)"]
    head = script_header(title, [x for x in lines if x], imports, trajectory, stop_file, 1, int(ds["seed"]))
    body = ["", "", f"print({'pySNOW run: ' + title!r}, flush=True)", f"atoms = read({structure_file!r})"]
    if len(fixed):
        body.append(f"atoms.set_constraint(FixAtoms(indices={list(map(int, fixed))}))")
    body += calc_lines + ["atoms.calc = calc", "if os.path.exists(TRAJECTORY):", "    os.remove(TRAJECTORY)",
                          f"TEMPERATURES = {temperatures!r}", f"STEPS = {int(ds['steps'])}",
                          f"SAMPLE_EVERY = {int(ds['sample_every'])}", f"TIMESTEP = {ds['timestep']:g}",
                          f"FRICTION = {ds['friction']:g}", f"RELAX = {bool(ds['relax'])}",
                          f"RATTLE = {int(ds['rattle'])}", f"RATTLE_SIGMA = {ds['rattle_sigma']:g}",
                          f"VALIDATION = {ds['validation']:g}", f"CALCULATOR = {calc_values['calculator']!r}"]
    body += _DATASET_BODY.splitlines()
    return "\n".join(head + body) + "\n"


def mace_command(results, directory=".", name="finetuned", foundation="medium"):
    """Suggested mace_run_train command line to fine-tune a MACE foundation model on the dataset."""
    args = [f"mace_run_train --name={name}", f"--foundation_model={foundation}",
            f"--train_file={os.path.join(directory, results['train_file'])}"]
    if results.get("valid_file"):
        args.append(f"--valid_file={os.path.join(directory, results['valid_file'])}")
    else:
        args.append("--valid_fraction=0.1")
    args += ["--energy_key=REF_energy", "--forces_key=REF_forces", "--E0s=estimated", "--loss=universal",
             "--max_num_epochs=50", "--batch_size=4", "--default_dtype=float64", "--device=cpu"]
    return " \\\n    ".join(args)


__all__ = ["excitation_spectra", "export_spectra", "stored_fwhm", "energy_to", "X_UNITS", "ABS_UNITS", "ECD_UNITS", "PROPS_FIELDS", "DATASET_FIELDS", "props_script", "dataset_script", "parse_stda", "uv_spectrum",
           "ecd_spectrum", "mace_command", "stda_executables", "STDA_SOLVENTS"]
