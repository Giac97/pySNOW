"""Grand-canonical Monte Carlo adsorption isotherms of single-site gases (CH4, Ar, Kr, Xe, H2) in rigid
frameworks.

Framework: UFF Lennard-Jones parameters (Rappé et al. 1992), Lorentz-Berthelot mixing, cutoff 12.8 Å (truncated),
precomputed on an energy grid of the unit cell (trilinear interpolation). Adsorbates: TraPPE / single-site models,
adsorbate-adsorbate interactions with the minimum image in a supercell at least twice the cutoff wide. Moves:
insertion, deletion, translation; fugacities from the Peng-Robinson equation of state. Isosteric heats from the
fluctuation formula.

Molecules with charges and several sites (CO2, N2, H2O) need Ewald sums and rotations: use `raspa_input` to
prepare a RASPA simulation for them.
"""

import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree

KB = 1.380649e-23
NA = 6.02214076e23
R = 8.314462618

# UFF: element -> (epsilon / kB in K, sigma in Å)
UFF = {
    "H": (22.14, 2.571), "He": (28.18, 2.104), "Li": (12.58, 2.184), "Be": (42.77, 2.446), "B": (90.58, 3.638),
    "C": (52.84, 3.431), "N": (34.72, 3.261), "O": (30.19, 3.118), "F": (25.16, 2.997), "Ne": (21.13, 2.889),
    "Na": (15.09, 2.658), "Mg": (55.86, 2.691), "Al": (254.09, 4.008), "Si": (202.29, 3.826),
    "P": (153.48, 3.695), "S": (137.88, 3.595), "Cl": (114.23, 3.516), "Ar": (93.10, 3.446),
    "K": (17.61, 3.396), "Ca": (119.77, 3.028), "Sc": (9.56, 2.936), "Ti": (8.55, 2.829), "V": (8.05, 2.801),
    "Cr": (7.55, 2.693), "Mn": (6.54, 2.638), "Fe": (6.54, 2.594), "Co": (7.05, 2.559), "Ni": (7.55, 2.525),
    "Cu": (2.52, 3.114), "Zn": (62.40, 2.462), "Ga": (208.81, 3.905), "Ge": (190.69, 3.813),
    "As": (155.49, 3.769), "Se": (146.43, 3.746), "Br": (126.30, 3.732), "Kr": (110.69, 3.689),
    "Rb": (20.13, 3.665), "Sr": (118.26, 3.244), "Y": (36.23, 2.980), "Zr": (34.72, 2.783), "Nb": (29.69, 2.820),
    "Mo": (28.18, 2.719), "Ru": (28.18, 2.640), "Rh": (26.67, 2.609), "Pd": (24.15, 2.583), "Ag": (18.11, 2.805),
    "Cd": (114.73, 2.537), "In": (301.43, 3.976), "Sn": (285.33, 3.913), "Sb": (225.95, 3.938),
    "Te": (200.29, 3.982), "I": (170.59, 4.009), "Xe": (167.04, 3.924), "Cs": (22.64, 4.024),
    "Ba": (183.15, 3.299), "La": (8.55, 3.137), "Ce": (6.54, 3.168), "Pr": (5.03, 3.213), "Nd": (5.03, 3.185),
    "Sm": (4.03, 3.136), "Eu": (4.03, 3.112), "Gd": (4.53, 3.001), "Tb": (3.52, 3.074), "Dy": (3.52, 3.054),
    "Ho": (3.52, 3.037), "Er": (3.52, 3.021), "Tm": (3.02, 3.006), "Yb": (114.73, 2.989), "Lu": (20.63, 3.243),
    "Hf": (36.23, 2.798), "Ta": (40.76, 2.824), "W": (33.71, 2.734), "Re": (33.21, 2.632), "Os": (18.62, 2.780),
    "Ir": (36.73, 2.530), "Pt": (40.26, 2.454), "Au": (19.62, 2.934), "Hg": (193.71, 2.410),
    "Tl": (342.20, 3.873), "Pb": (333.60, 3.828), "Bi": (260.65, 3.893), "U": (11.07, 3.025),
}

# single-site adsorbates: epsilon (K), sigma (Å), molar mass (g/mol), critical T (K), critical P (bar), acentric
ADSORBATES = {
    "CH4 (TraPPE)": dict(eps=148.0, sigma=3.73, mass=16.043, tc=190.56, pc=45.99, omega=0.011, symbol="C"),
    "Ar": dict(eps=119.8, sigma=3.405, mass=39.948, tc=150.86, pc=48.98, omega=-0.002, symbol="Ar"),
    "Kr": dict(eps=166.4, sigma=3.636, mass=83.798, tc=209.48, pc=55.25, omega=-0.001, symbol="Kr"),
    "Xe": dict(eps=221.0, sigma=4.10, mass=131.29, tc=289.73, pc=58.42, omega=0.008, symbol="Xe"),
    "H2 (Buch)": dict(eps=34.2, sigma=2.96, mass=2.016, tc=33.19, pc=13.13, omega=-0.216, symbol="H"),
}


def fugacity_coefficient(pressure_pa, temperature, tc, pc_bar, omega):
    """Peng-Robinson fugacity coefficient of a pure gas."""
    pc = pc_bar * 1e5
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega ** 2
    alpha = (1 + kappa * (1 - np.sqrt(temperature / tc))) ** 2
    a = 0.45724 * R ** 2 * tc ** 2 / pc * alpha
    b = 0.07780 * R * tc / pc
    A = a * pressure_pa / (R * temperature) ** 2
    B = b * pressure_pa / (R * temperature)
    roots = np.roots([1, -(1 - B), A - 3 * B ** 2 - 2 * B, -(A * B - B ** 2 - B ** 3)])
    z = max(r.real for r in roots if abs(r.imag) < 1e-10)
    ln_phi = z - 1 - np.log(z - B) - A / (2 * np.sqrt(2) * B) * np.log((z + (1 + np.sqrt(2)) * B) /
                                                                       (z + (1 - np.sqrt(2)) * B))
    return float(np.exp(ln_phi))


def energy_grid(elements, positions, cell, adsorbate, spacing=0.2, cutoff=12.8, cap=5e4, progress=None, shifted=True):
    """Framework-adsorbate LJ energy (K) on a grid of fractional coordinates of the unit cell (potential shifted to
    zero at the cutoff, as RASPA's generic MOF force fields, or simply truncated)."""
    cell = np.asarray(cell, float)
    lengths = np.linalg.norm(cell, axis=1)
    shape = tuple(int(max(16, np.ceil(L / spacing))) for L in lengths)
    eps_a, sig_a = adsorbate["eps"], adsorbate["sigma"]
    el = np.asarray(elements).astype(str)
    missing = sorted(set(el.tolist()) - set(UFF))
    if missing:
        raise ValueError(f"No UFF parameters for {', '.join(missing)}")
    eps = np.array([np.sqrt(UFF[e][0] * eps_a) for e in el])
    sig = np.array([0.5 * (UFF[e][1] + sig_a) for e in el])
    from snow.porous.pores import _images
    images, idx = _images(positions, cell, cutoff + 0.5)
    tree = cKDTree(images)
    na, nb, nc = shape
    frac = np.stack(np.meshgrid(np.arange(na) / na, np.arange(nb) / nb, np.arange(nc) / nc, indexing="ij"),
                    axis=-1).reshape(-1, 3)
    points = frac @ cell
    grid = np.empty(len(points))
    chunk = 4000
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        sd = cKDTree(block).sparse_distance_matrix(tree, cutoff, output_type="ndarray")
        r = np.maximum(sd["v"], 0.5)
        k = idx[sd["j"]]
        x = (sig[k] / r) ** 6
        e = 4 * eps[k] * (x * x - x)
        if shifted:
            xc = (sig[k] / cutoff) ** 6
            e -= 4 * eps[k] * (xc * xc - xc)
        grid[start:start + chunk] = np.bincount(sd["i"], weights=e, minlength=len(block))
        if progress and (start // chunk) % 20 == 0:
            progress(start / len(points))
    return np.minimum(grid, cap).reshape(shape)


class Interpolator:
    def __init__(self, grid, cell):
        self.grid = grid
        self.shape = np.array(grid.shape)
        self.inv = np.linalg.inv(cell)

    def __call__(self, positions):
        f = (np.atleast_2d(positions) @ self.inv) % 1.0
        g = f * self.shape
        i0 = np.floor(g).astype(int)
        t = g - i0
        i0 %= self.shape
        i1 = (i0 + 1) % self.shape
        out = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ix = i1[:, 0] if dx else i0[:, 0]
                    iy = i1[:, 1] if dy else i0[:, 1]
                    iz = i1[:, 2] if dz else i0[:, 2]
                    w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * \
                        (t[:, 2] if dz else 1 - t[:, 2])
                    out = out + w * self.grid[ix, iy, iz]
        return out


@dataclass
class GCMCSettings:
    adsorbate: str = "CH4 (TraPPE)"
    temperature: float = 298.0
    pressures_bar: tuple = (0.05, 0.5, 1.0, 5.0, 10.0, 35.0)
    cycles: int = 2000
    equilibration: int = 1000
    cutoff: float = 12.8
    grid_spacing: float = 0.2
    block_pockets: bool = False
    seed: int = 12345
    snapshot_every: int = 50
    shifted: bool = False       # LJ shifted to zero at the cutoff; False: truncated (as the hMOF database)


def supercell_reps(cell, cutoff):
    heights = abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
    return np.maximum(1, np.ceil(2 * cutoff / heights).astype(int))


def run(elements, positions, cell, settings: GCMCSettings, trajectory=None, results=None, stop_file=None,
        log=print):
    """Isotherm: list of dicts per pressure (loading in molecules/cell, mol/kg, cm³ STP/g and /cm³, Qst kJ/mol)."""
    from snow.misc.constants import mass
    rng = np.random.default_rng(settings.seed)
    if trajectory and os.path.exists(trajectory):
        os.remove(trajectory)
    ads = ADSORBATES[settings.adsorbate]
    cell = np.asarray(cell, float)
    el = np.asarray(elements).astype(str)
    t0 = time.time()
    log(f"GCMC {settings.adsorbate} at {settings.temperature:g} K: energy grid…")
    grid = energy_grid(el, positions, cell, ads, settings.grid_spacing, settings.cutoff,
                       progress=lambda f: log(f"energy grid {100 * f:.0f}%"), shifted=settings.shifted)
    if settings.block_pockets:
        from snow.porous.pores import analyse
        res = analyse(el, positions, cell, probe=0.5 * ads["sigma"], spacing=settings.grid_spacing, asa_samples=10)
        # map the accessibility (pore grid) on the energy grid
        idx = np.stack(np.meshgrid(*[np.minimum((np.arange(n) / n * m).astype(int), m - 1)
                                     for n, m in zip(grid.shape, res.accessible.shape)], indexing="ij"), -1)
        blocked = ~res.accessible[idx[..., 0], idx[..., 1], idx[..., 2]]
        grid = np.where(blocked, 1e9, grid)
        log(f"blocked pockets: {100 * blocked.mean():.1f}% of the cell")
    log(f"energy grid {grid.shape} done in {time.time() - t0:.0f} s; minimum {grid.min():.0f} K")
    framework = Interpolator(grid, cell)
    reps = supercell_reps(cell, settings.cutoff)
    box = cell * reps[:, None]
    box_inv = np.linalg.inv(box)
    volume_m3 = abs(np.linalg.det(box)) * 1e-30
    n_cells = int(np.prod(reps))
    cell_mass = sum(mass[e] for e in el)                    # g/mol per unit cell
    density = cell_mass / NA / (abs(np.linalg.det(cell)) * 1e-24)
    beta = 1.0 / settings.temperature
    eps_aa, sig_aa, rc2 = ads["eps"], ads["sigma"], settings.cutoff ** 2
    xc = (sig_aa / settings.cutoff) ** 6
    shift_aa = 4 * eps_aa * (xc * xc - xc) if settings.shifted else 0.0

    def pair_energy(p, others):
        if not len(others):
            return 0.0
        d = (others - p) @ box_inv
        d -= np.round(d)
        r2 = np.sum((d @ box) ** 2, axis=1)
        r2 = r2[r2 < rc2]
        x = (sig_aa * sig_aa / np.maximum(r2, 0.25)) ** 3
        return float(np.sum(4 * eps_aa * (x * x - x) - shift_aa))

    results_list = []
    positions_ads = np.zeros((0, 3))
    step_size = 1.0
    for k, p_bar in enumerate(settings.pressures_bar):
        pressure = p_bar * 1e5
        phi = fugacity_coefficient(pressure, settings.temperature, ads["tc"], ads["pc"], ads["omega"])
        bfv = phi * pressure * volume_m3 / (KB * settings.temperature)       # beta f V
        energies = [framework(x)[0] + pair_energy(x, np.delete(positions_ads, i, 0)) * 0.5
                    for i, x in enumerate(positions_ads)]
        u_total = float(sum(energies)) if energies else 0.0
        samples_n, samples_u, samples_nu = [], [], []
        accepted, tried = 0, 0
        total_cycles = settings.equilibration + settings.cycles
        for cycle in range(total_cycles):
            if stop_file and os.path.exists(stop_file):
                log("Stopped on request")
                return results_list
            n_moves = max(20, len(positions_ads))
            for _ in range(n_moves):
                move = rng.random()
                n = len(positions_ads)
                if move < 1 / 3 and n:                                        # translation
                    i = rng.integers(n)
                    old = positions_ads[i]
                    new = old + rng.uniform(-step_size, step_size, 3)
                    others = np.delete(positions_ads, i, 0)
                    du = (framework(new)[0] + pair_energy(new, others)) - (framework(old)[0] +
                                                                            pair_energy(old, others))
                    tried += 1
                    if du < 0 or rng.random() < np.exp(-beta * du):
                        positions_ads[i] = new
                        u_total += du
                        accepted += 1
                elif move < 2 / 3:                                            # insertion
                    new = rng.random(3) @ box
                    du = framework(new)[0] + pair_energy(new, positions_ads)
                    if du < 1e8 and rng.random() < bfv / (n + 1) * np.exp(-beta * du):
                        positions_ads = np.vstack([positions_ads, new])
                        u_total += du
                elif n:                                                       # deletion
                    i = rng.integers(n)
                    others = np.delete(positions_ads, i, 0)
                    du = -(framework(positions_ads[i])[0] + pair_energy(positions_ads[i], others))
                    if rng.random() < n / bfv * np.exp(-beta * du):
                        positions_ads = others
                        u_total += du
            if cycle < settings.equilibration and tried > 50:                 # adapt the step to ~50% acceptance
                step_size = float(np.clip(step_size * (1.1 if accepted / tried > 0.5 else 0.9), 0.05, 5.0))
                accepted = tried = 0
            if cycle >= settings.equilibration:
                n = len(positions_ads)
                samples_n.append(n)
                samples_u.append(u_total)
                samples_nu.append(n * u_total)
            if trajectory and cycle % settings.snapshot_every == 0:
                _snapshot(trajectory, el, positions, cell, positions_ads, ads["symbol"], k, cycle, p_bar,
                          len(positions_ads) / n_cells, u_total)
        n_mean = float(np.mean(samples_n)) if samples_n else 0.0
        blocks = np.array_split(np.array(samples_n, float), 5) if len(samples_n) >= 5 else [np.array(samples_n)]
        err = float(np.std([b.mean() for b in blocks]) / np.sqrt(len(blocks))) if len(blocks) > 1 else 0.0
        var_n = np.mean(np.square(samples_n)) - n_mean ** 2 if samples_n else 0.0
        qst = None
        if var_n > 1e-9:
            cov = np.mean(samples_nu) - np.mean(samples_u) * n_mean
            qst = float((settings.temperature - cov / var_n) * R / 1000)        # kJ/mol
        per_cell = n_mean / n_cells
        mol_kg = per_cell / cell_mass * 1000
        row = {"pressure_bar": p_bar, "fugacity_coefficient": phi, "molecules_per_cell": per_cell,
               "error_per_cell": err / n_cells, "mol_kg": mol_kg, "cm3stp_g": mol_kg * 22.414,
               "cm3stp_cm3": mol_kg * 22.414 * density, "qst_kj_mol": qst}
        results_list.append(row)
        log(f"GCMC P = {p_bar:g} bar: {per_cell:.3f} molecules/cell, {mol_kg:.4f} mol/kg "
            f"({row['cm3stp_cm3']:.1f} cm3 STP/cm3)" + (f", Qst = {qst:.2f} kJ/mol" if qst is not None else ""))
        if results:
            with open(results, "w") as f:
                json.dump({"pysnow_results": "isotherm", "settings": asdict(settings), "isotherm": results_list,
                           "density_g_cm3": density}, f, indent=1)
    log(f"Final energy: {u_total * KB / 1.602176634e-19:.6f} eV")
    return results_list


def _snapshot(path, elements, positions, cell, ads, symbol, stage, cycle, pressure, loading, u_total):
    """Framework (unit cell) and the adsorbates folded into it, appended as an extended XYZ frame."""
    inv = np.linalg.inv(cell)
    folded = ((ads @ inv) % 1.0) @ cell if len(ads) else np.zeros((0, 3))
    n = len(elements) + len(folded)
    lattice = " ".join(f"{x:.6f}" for x in np.asarray(cell).ravel())
    lines = [str(n), f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 energy={u_total * 8.617333e-5:.6f} '
                     f'stage={stage} kind=gcmc step={cycle} loading={loading:.4f} pressure={pressure:g} pbc="T T T"']
    lines += [f"{e} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" for e, p in zip(elements, positions)]
    lines += [f"{symbol} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" for p in folded]
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def read_gcmc(path, log_path=None):
    """Live view of a GCMC run: the latest snapshot and the isotherm so far (from the results file)."""
    from snow.gui.core.ase_run import iter_steps, log_file, read_log
    from snow.gui.core.run_output import RunOutput
    out = RunOutput(steps=[], code="GCMC", calculation="gcmc", scf_label="")
    for info, step, pbc in iter_steps(path):
        out.pbc = pbc
        for key in ("loading", "pressure"):
            if key in info:
                step.extra[key] = float(info[key])
        out.steps.append(step)
    res = os.path.join(os.path.dirname(path), "gcmc.json")
    if os.path.isfile(res):
        try:
            with open(res) as f:
                iso = json.load(f)["isotherm"]
            out.series["Isotherm (mol/kg vs bar)"] = ([r["pressure_bar"] for r in iso], [r["mol_kg"] for r in iso])
        except (ValueError, KeyError, OSError):
            pass
    log_path = log_path or (log_file(path) if os.path.isfile(log_file(path)) else None)
    if log_path:
        read_log(out, log_path, ("GCMC P =",))
    return out


def raspa_input(directory, framework_cif, molecule="CO2", temperature=298.0, pressures_bar=(0.1, 1.0, 10.0),
                cycles=5000, init_cycles=2000, cutoff=12.8, unit_cells=(1, 1, 1), use_charges=False):
    """Input of a RASPA2 GCMC simulation (simulation.input, with the framework CIF copied as framework.cif) using
    the GenericMOFs force field (UFF + TraPPE) and RASPA's TraPPE molecule definitions."""
    import shutil
    os.makedirs(directory, exist_ok=True)
    shutil.copyfile(framework_cif, os.path.join(directory, "framework.cif"))
    name = {"CO2": "CO2", "N2": "N2", "CH4": "methane", "H2O": "TIP4P", "Ar": "argon", "Kr": "krypton",
            "Xe": "xenon", "H2": "hydrogen"}.get(molecule, molecule)
    charged = use_charges or molecule in ("CO2", "N2", "H2O")
    text = f"""SimulationType                MonteCarlo
NumberOfCycles                {cycles}
NumberOfInitializationCycles  {init_cycles}
PrintEvery                    1000

Forcefield                    GenericMOFs
UseChargesFromCIFFile         {'yes' if use_charges else 'no'}
CutOff                        {cutoff}
ChargeMethod                  {'Ewald' if charged else 'None'}
EwaldPrecision                1e-6

Framework 0
FrameworkName framework
RemoveAtomNumberCodeFromLabel yes
UnitCells {unit_cells[0]} {unit_cells[1]} {unit_cells[2]}
ExternalTemperature {temperature:g}
ExternalPressure {' '.join(f'{p * 1e5:g}' for p in pressures_bar)}

Component 0 MoleculeName             {name}
            MoleculeDefinition       {'TIP4P' if molecule == 'H2O' else 'TraPPE'}
            TranslationProbability   0.5
            {'RotationProbability      0.5' if molecule not in ('CH4', 'Ar', 'Kr', 'Xe') else ''}
            ReinsertionProbability   0.5
            SwapProbability          1.0
            CreateNumberOfMolecules  0
"""
    with open(os.path.join(directory, "simulation.input"), "w") as f:
        f.write(text)
    return os.path.join(directory, "simulation.input")
