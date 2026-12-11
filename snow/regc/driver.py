"""pySNOW driver of a REGC run: the structure on screen (a slab or a nanoparticle) -> surface phase diagram.

A general version of the Fe(110)+H production example of gcmc_re, configured by a JSON file written by the GUI
(snow.gui.core.regc_tasks):

* geometry: the lowest `frozen_layers` layers of the slab are frozen, the others can relax (substrate atoms of
  snow.regc), the gas lives above the frozen block (optionally only in a window above the surface); or, for a
  nanoparticle (geometry kind 'cluster', snow.regc.ClusterSystem), the core is frozen, the outer `relax_shells`
  shells relax and the gas lives in a sphere around it (insertions in the sphere, a window around the atoms or a
  spherical shell), with adsorbed atoms classified by region (vertex, edge, facets) and site;
* calculator: EMT, an EAM file (ASE), any LAMMPS pair style (LammpsCalculator, fast), or any ASE calculator of
  pySNOW (MACE, UMA, xTB, ... through a factory module written next to the config);
* reservoir: diatomic gas (H2, O2, N2 or custom constants) with D0 and the isolated-atom energy from the same
  calculator (or the experimental D0), the ladder given in (T, p); or directly a (T, mu) ladder;
* protocol: run_regc in chunks with checkpoints (samples.npz), rho(u) convergence checks, trajectories;
* analysis: MBAR (pymbar) coverage and most probable N on a fine (T, p) or (T, mu) grid -> regc.json.

Progress lines are machine readable ('[stage k/4] ...', 'REGC done/total ...') for the live panel.

Run:  python -m snow.regc.driver regc_config.json   (modes: check, run, analyze)
"""

import functools
import importlib
import importlib.util
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

# gas reservoirs: bond length (A), vibrational wavenumber (cm-1), symmetry number, experimental D0 (eV, ZPE incl.)
DIATOMICS = {"H": (0.741, 4401.2, 2, 4.478), "O": (1.208, 1580.2, 2, 5.116), "N": (1.098, 2358.6, 2, 9.759),
             "F": (1.412, 916.6, 2, 1.602), "Cl": (1.988, 559.7, 2, 2.479)}


def log(text):
    print(text, flush=True)


class _Quiet:
    """Captures what a library prints (pymbar's JAX banners and install hints, its timeseries warning); the text
    is kept in `.text` and shown only if the block fails."""

    def __enter__(self):
        import contextlib
        import io
        import warnings
        self.buffer = io.StringIO()
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(contextlib.redirect_stdout(self.buffer))
        self._stack.enter_context(contextlib.redirect_stderr(self.buffer))
        self._stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore")
        import logging
        self._level = logging.getLogger("pymbar").level
        logging.getLogger("pymbar").setLevel(logging.ERROR)
        return self

    def __exit__(self, kind, value, tb):
        import logging
        self._stack.close()
        logging.getLogger("pymbar").setLevel(self._level)
        self.text = self.buffer.getvalue()
        if kind is not None and self.text.strip():
            log(self.text.rstrip())
        return False


def pymbar_info():
    """'pymbar 4.0.3, JAX acceleration on/off' (pymbar imported quietly), or raises ImportError with the fix."""
    try:
        with _Quiet():
            import pymbar
    except ImportError:
        raise ImportError("pymbar is needed for the phase diagram: install it in this Python (pySNOW: Tools → "
                          "Install simulation codes and tools → pymbar), then re-analyze") from None
    jax = importlib.util.find_spec("jax") is not None
    return f"pymbar {getattr(pymbar, '__version__', '?')}, JAX acceleration {'on' if jax else 'off (optional)'}"


# --------------------------------------------------------------------------------------------
# Configuration pieces
# --------------------------------------------------------------------------------------------

def mass_of(symbol):
    from snow.regc.units import default_mass_amu
    return float(default_mass_amu(symbol))


def is_cluster(cfg):
    return cfg["geometry"].get("kind", "slab") == "cluster"


def cluster_geometry(cfg, atoms):
    """Frozen core, relaxing shell, wall sphere and insertion region of a nanoparticle (no periodicity).

    The cluster is centred (centroid) in a cubic box of edge L = 2 (r_wall + 1 A); the outer `relax_shells`
    atomic shells (depth from the surface through the neighbour graph, 0 = surface) relax, the core is frozen; the
    gas lives inside the sphere of radius r_wall = R_cluster + gas_space (R_cluster: the outermost atom); insertions
    in the whole sphere, in a window of distances to the nearest cluster atom, or in a spherical shell
    R_cluster + [lo, hi]."""
    from snow.regc.observables import cluster_surface
    g = cfg["geometry"]
    pos = atoms.positions.copy()
    species = np.array(atoms.get_chemical_symbols())
    surf = cluster_surface(pos, surface_cn=int(g.get("surface_cn", 10)))
    shell = surf["shell"]
    n_shells = int(shell.max()) + 1
    relax = int(g.get("relax_shells", 1))
    relax_substrate = bool(g.get("relax_substrate", True))
    if relax_substrate and not 0 <= relax < n_shells:
        raise ValueError(f"relax_shells must be between 0 and {n_shells - 1} (the cluster has {n_shells} shells; "
                         "keep at least its centre frozen, otherwise the cluster drifts through the gas region)")
    frozen = shell >= relax if relax_substrate else np.ones(len(pos), bool)
    centroid = pos.mean(axis=0)
    r_cluster = float(np.max(np.linalg.norm(pos - centroid, axis=1)))
    r_wall = r_cluster + float(g.get("gas_space", 5.0))
    L = 2.0 * (r_wall + 1.0)
    pos += 0.5 * L - centroid
    center = np.full(3, 0.5 * L)
    # surface atoms as indices into the system's substrate block [frozen atoms, relaxing atoms]
    order = np.concatenate([np.flatnonzero(frozen), np.flatnonzero(~frozen)])
    block_of = np.empty(len(pos), int)
    block_of[order] = np.arange(len(pos))
    surface = surf["surface"]
    mode = g.get("insertion", "sphere")
    geo = {"kind": "cluster", "Lx": L, "Ly": L, "Lz": L, "L": L, "center": center.tolist(), "r_cluster": r_cluster,
           "r_wall": r_wall, "frozen": pos[frozen], "frozen_species": species[frozen],
           "substrate": pos[~frozen], "substrate_species": species[~frozen],
           "n_layers": n_shells, "n_frozen_layers": n_shells - relax if relax_substrate else n_shells,
           "n_surface": int(len(surface)), "region_counts": surf["region_counts"], "n_facets": len(surf["facets"]),
           "a_top": surf["a"], "relax_substrate": relax_substrate, "insertion": mode, "insertion_z_range": None,
           "_surface": [int(block_of[i]) for i in surface], "_region": list(surf["region"]),
           "_in_facets": {int(block_of[i]): f for i, f in surf["in_facets"].items()},
           "_facet_types": [f["type"] for f in surf["facets"]], "_cn": [int(surf["cn"][i]) for i in surface]}
    if mode == "window":
        lo, hi = (float(x) for x in g.get("insertion_window") or (1.0, 3.0))
        geo["insertion_window"] = [lo, hi]
    elif mode == "shell":
        lo, hi = (float(x) for x in g.get("insertion_shell") or (-1.0, 3.0))
        r_in, r_out = max(0.0, r_cluster + lo), min(r_wall, r_cluster + hi)
        if r_in >= r_out:
            raise ValueError("The insertion shell is empty: check its limits and the gas space")
        geo["insertion_shell"] = [r_in, r_out]
    probe = _cluster_system(geo, None, cfg["gas"]["species"], {})
    geo["volume"] = float(probe.volume)
    geo["window_volume"] = geo["volume"] if mode == "window" else None
    return geo


def _cluster_system(geo, calc, gas, masses, substrate=True, **kw):
    from snow.regc import ClusterSystem
    if substrate and len(geo["substrate"]):
        kw.update(substrate_positions=geo["substrate"], substrate_species=geo["substrate_species"])
        frozen, frozen_species = geo["frozen"], geo["frozen_species"]
    else:
        frozen = np.concatenate([geo["frozen"], geo["substrate"]])
        frozen_species = np.concatenate([geo["frozen_species"], geo["substrate_species"]])
    ref = np.concatenate([geo["frozen"], geo["substrate"]])
    return ClusterSystem(geo["L"], calc, geo["r_wall"], center=geo["center"], exchange_species=gas,
                         frozen_positions=frozen, frozen_species=frozen_species, insertion=geo["insertion"],
                         shell=geo.get("insertion_shell"), window=geo.get("insertion_window"),
                         reference_positions=ref, window_volume=geo.get("window_volume"),
                         mass_of_species=masses, **kw)


def geometry(cfg):
    """Frozen block, relaxing substrate and gas box from the slab (orthogonal cell, surface normal along z), or
    the frozen core, relaxing shell and gas sphere of a nanoparticle (geometry kind 'cluster')."""
    from snow.regc.observables import nn_distance_xy
    from ase.io import read
    atoms = read(cfg["structure_file"])
    if is_cluster(cfg):
        return cluster_geometry(cfg, atoms)
    cell = np.asarray(atoms.cell[:], float)
    if not np.allclose(cell - np.diag(np.diag(cell)), 0.0, atol=1e-6):
        raise ValueError("REGC needs an orthogonal cell (surface normal along z): rebuild the slab as an "
                         "orthogonal supercell, e.g. Build → Surface slab with 'orthogonal'")
    g = cfg["geometry"]
    pos = atoms.positions.copy()
    species = np.array(atoms.get_chemical_symbols())
    tol = float(g.get("layer_tolerance", 0.4))
    order = np.argsort(pos[:, 2])
    layer_of = np.zeros(len(pos), int)
    layer, last = 0, None
    for i in order:
        if last is not None and pos[i, 2] - last > tol:
            layer += 1
        layer_of[i] = layer
        last = pos[i, 2]
    n_layers = layer + 1
    n_frozen = int(g.get("frozen_layers", 1))
    if not 1 <= n_frozen <= n_layers:
        raise ValueError(f"frozen_layers must be between 1 and the {n_layers} layers of the slab")
    z_frozen_top = max(pos[layer_of == n_frozen - 1, 2])
    pos[:, 2] -= z_frozen_top                    # frozen block at z <= 0, the gas box starts at z = 0
    frozen = layer_of < n_frozen
    top_z = float(pos[:, 2].max())
    Lz = top_z + float(g.get("headroom", 5.0))
    window = g.get("insertion_window")
    insertion = (top_z + float(window[0]), top_z + float(window[1])) if window else None
    return {"Lx": float(cell[0, 0]), "Ly": float(cell[1, 1]), "Lz": Lz, "top_z": top_z,
            "frozen": pos[frozen], "frozen_species": species[frozen],
            "substrate": pos[~frozen], "substrate_species": species[~frozen],
            "n_layers": n_layers, "n_frozen_layers": n_frozen,
            "n_surface": int(np.sum(layer_of == n_layers - 1)), "insertion_z_range": insertion,
            "frozen_top": np.flatnonzero(layer_of[frozen] == n_layers - 1),
            "substrate_top": np.flatnonzero(layer_of[~frozen] == n_layers - 1),
            "frozen_second": np.flatnonzero(layer_of[frozen] == n_layers - 2),
            "substrate_second": np.flatnonzero(layer_of[~frozen] == n_layers - 2),
            "a_top": nn_distance_xy(pos[layer_of == n_layers - 1, :2], cell[0, 0], cell[1, 1]),
            "relax_substrate": bool(g.get("relax_substrate", True))}


def _user_factory(cfg):
    """make_calc() of the pySNOW calculator module written next to the config (picklable: a module function)."""
    directory = os.path.dirname(os.path.abspath(cfg["_path"]))
    if directory not in sys.path:
        sys.path.insert(0, directory)
    os.environ["PYTHONPATH"] = directory + os.pathsep + os.environ.get("PYTHONPATH", "")   # worker processes
    return importlib.import_module("regc_calculator").make_calc


def ase_factory(cfg):
    """Zero-argument factory of a fresh ASE calculator of the configured potential."""
    c = cfg["calculator"]
    kind = c["type"]
    if kind == "EMT":
        from ase.calculators.emt import EMT
        return EMT
    if kind == "EAM":
        from ase.calculators.eam import EAM
        return functools.partial(EAM, potential=c["potential"])
    if kind == "LAMMPS":
        from ase.calculators.lammpslib import LAMMPSlib
        return functools.partial(LAMMPSlib, lmpcmds=c["pair_commands"], log_file=None, keep_alive=True,
                                 atom_types={s: i + 1 for i, s in enumerate(c["species"])})
    if kind == "ASE":
        return _user_factory(cfg)
    raise ValueError(f"Unknown calculator type {kind}")


def system_factory(cfg, geo):
    from snow.regc import ASECalculatorAdapter, SlabLJSystem
    from snow.regc.lammps_backend import LammpsCalculator
    c = cfg["calculator"]
    gas = cfg["gas"]["species"]
    masses = {gas: cfg["gas"]["mass_amu"]}
    for s in set(geo["frozen_species"]) | set(geo["substrate_species"]):
        masses.setdefault(str(s), mass_of(str(s)))
    factory = None if c["type"] == "LAMMPS" else ase_factory(cfg)
    substrate = geo["relax_substrate"] and len(geo["substrate"])
    frozen = geo["frozen"] if substrate else np.concatenate([geo["frozen"], geo["substrate"]])
    frozen_species = geo["frozen_species"] if substrate else np.concatenate([geo["frozen_species"],
                                                                             geo["substrate_species"]])

    observer = classifier(cfg, geo, substrate)

    def make(rng):
        system = _make(rng)
        if observer is not None:
            system.observer = observer
        return system

    def _make(rng):
        if c["type"] == "LAMMPS":
            calc = LammpsCalculator(c["pair_commands"], c["species"], masses=masses,
                                    min_distance=c.get("min_distance") or None)
        elif geo.get("kind") == "cluster":
            calc = ASECalculatorAdapter(factory, cell=[geo["L"]] * 3, pbc=(False, False, False))
        else:
            calc = ASECalculatorAdapter(factory, cell=[geo["Lx"], geo["Ly"], geo["Lz"]], pbc=(True, True, False))
        if geo.get("kind") == "cluster":
            return _cluster_system(geo, calc, gas, masses, substrate=bool(substrate))
        kw = dict(substrate_positions=geo["substrate"], substrate_species=geo["substrate_species"]) \
            if substrate else {}
        return SlabLJSystem(geo["Lx"], geo["Ly"], geo["Lz"], calc, exchange_species=gas,
                            frozen_positions=frozen, frozen_species=frozen_species,
                            insertion_z_range=geo["insertion_z_range"], mass_of_species=masses, **kw)
    return make


def classifier(cfg, geo, substrate_relaxes=True):
    """SurfaceClassifier of the gas atoms (adsorbed / subsurface / gas) recorded with every sample, or None."""
    from snow.regc.observables import DEFAULT_BOND, SurfaceClassifier
    spec = cfg["geometry"].get("classify")
    if not spec:
        return None
    if geo.get("kind") == "cluster":
        from snow.regc.observables import ClusterClassifier
        r_bond = spec.get("r_bond") or DEFAULT_BOND.get(cfg["gas"]["species"], 3.0)
        return ClusterClassifier(geo["_surface"], geo["_region"], geo["_in_facets"], geo["_facet_types"], r_bond,
                                 spec.get("subsurface_tol", 0.5), cn=geo["_cn"])
    n_frozen = len(geo["frozen"])
    # top-layer atoms in the system's substrate block: [frozen atoms, relaxing atoms] (or all frozen)
    top = np.concatenate([geo["frozen_top"], n_frozen + geo["substrate_top"]])
    second = np.concatenate([geo["frozen_second"], n_frozen + geo["substrate_second"]])
    r_bond = spec.get("r_bond") or DEFAULT_BOND.get(cfg["gas"]["species"], 3.0)
    return SurfaceClassifier(top, geo["Lx"], geo["Ly"], r_bond, spec.get("subsurface_tol", 0.5), second_layer=second,
                             a=geo["a_top"] if spec.get("sites", True) else None)


def reservoir(cfg):
    """{'type', D0_used_eV, e_atom_eV, r0, ...} of the gas reservoir, from the configured potential."""
    from snow.regc import diatomic_dissociation_energy_eV
    r = cfg["reservoir"]
    gas = cfg["gas"]["species"]
    if r["type"] == "mu":
        return {"type": "mu"}
    info = diatomic_dissociation_energy_eV(ase_factory(cfg)(), gas, mass_amu=cfg["gas"]["mass_amu"],
                                           r_scan=np.linspace(0.4, 3.5, 90))
    info = {k: float(v) for k, v in info.items() if np.isscalar(v)}
    exp = DIATOMICS.get(gas, (None, None, None, None))[3]
    if r.get("d0") == "experimental":
        if r.get("D0_eV"):
            info["D0_used_eV"] = float(r["D0_eV"])
        elif exp is None:
            raise ValueError(f"No experimental D0 for {gas}2: give it")
        else:
            info["D0_used_eV"] = exp
    else:
        info["D0_used_eV"] = info["D0_eV"]
    info.update(type="diatomic", d0_mode=r.get("d0", "self"), D0_experimental_eV=exp,
                bond_length=float(r["bond_length"]), wavenumber=float(r["wavenumber"]),
                symmetry=int(r["symmetry"]), mass_molecule=2 * cfg["gas"]["mass_amu"])
    return info


def mu_of(T_K, p_bar, ref):
    from snow.regc import mu_atomic_from_diatomic_reservoir_eV
    return mu_atomic_from_diatomic_reservoir_eV(T_K, p_bar * 1e5, ref["D0_used_eV"], ref["mass_molecule"],
                                                ref["bond_length"], ref["wavenumber"], ref["symmetry"],
                                                e_atom_eV=ref["e_atom_eV"])


def p_of(T_K, mu, ref):
    from snow.regc import pressure_from_atomic_mu_reservoir_pascal
    return pressure_from_atomic_mu_reservoir_pascal(T_K, mu, ref["D0_used_eV"], ref["mass_molecule"],
                                                    ref["bond_length"], ref["wavenumber"], ref["symmetry"],
                                                    e_atom_eV=ref["e_atom_eV"]) / 1e5


def mu_grid(cfg, ref):
    ladder = cfg["ladder"]
    T = ladder["temperatures_K"]
    if ref["type"] == "mu":
        mus = ladder["mu_eV"]
        return np.array([list(mus) for _ in T], float)
    return np.array([[mu_of(t, p, ref) for p in ladder["pressures_bar"]] for t in T])


def diffusion_kwargs(cfg):
    p = cfg["protocol"]
    if p["diffusion"] == "md":
        return {"timestep_fs": p.get("timestep_fs", 0.5), "thermostat": "bussi", "taut_fs": p.get("taut_fs", 20.0)}
    if p["diffusion"] in ("mc", "mc_moves"):
        return {"displace_substrate": bool(cfg["geometry"].get("relax_substrate", True))}
    return {}


# --------------------------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------------------------

def check(cfg):
    from snow.regc import kelvin_to_eV, thermal_wavelength_cubed_angstrom3
    from snow.regc.replica import Replica
    from snow.regc.state import ThermoState
    t0 = time.time()
    log("[stage 1/4] setup: geometry, reservoir and checks")
    geo = geometry(cfg)
    ref = reservoir(cfg)
    gas = cfg["gas"]["species"]
    report = {"n_layers": geo["n_layers"], "n_frozen_layers": geo["n_frozen_layers"],
              "frozen_atoms": len(geo["frozen"]), "substrate_atoms": len(geo["substrate"]),
              "n_surface": geo["n_surface"], "cell": [geo["Lx"], geo["Ly"], geo["Lz"]], "reservoir": ref}
    if geo.get("kind") == "cluster":
        report.update({k: geo[k] for k in ("r_cluster", "r_wall", "volume", "region_counts", "insertion")})
        rc = geo["region_counts"]
        log(f"nanoparticle: {geo['n_layers']} shells, {len(geo['frozen'])} frozen + {len(geo['substrate'])} "
            f"{'relaxing' if geo['relax_substrate'] else 'frozen'} atoms, {geo['n_surface']} surface atoms "
            f"({rc['vertex']} vertex, {rc['edge']} edge, {rc['facet111']} (111) facet, {rc['facet100']} (100) "
            f"facet; {geo['n_facets']} facets); radius {geo['r_cluster']:.2f} A, gas sphere r = {geo['r_wall']:.2f} A; "
            f"insertion region '{geo['insertion']}' of {geo['volume']:.1f} A^3")
    else:
        log(f"slab: {geo['n_layers']} layers, {len(geo['frozen'])} frozen + {len(geo['substrate'])} "
            f"{'relaxing' if geo['relax_substrate'] else 'frozen'} atoms, {geo['n_surface']} in the surface layer; "
            f"gas box {geo['Lx']:.2f} x {geo['Ly']:.2f} x {geo['Lz']:.2f} A")
    if ref["type"] == "diatomic":
        log(f"{gas}2 with this potential: r0 = {ref.get('r0_angstrom', float('nan')):.3f} A (exp "
            f"{ref['bond_length']}), D0 = {ref['D0_eV']:.3f} eV (exp {ref['D0_experimental_eV']}); "
            f"isolated {gas}: e_atom = {ref['e_atom_eV']:.4f} eV; D0 used: {ref['D0_used_eV']:.3f} eV")
        if ref["D0_experimental_eV"] and abs(ref["D0_eV"] - ref["D0_experimental_eV"]) > 0.5:
            log(f"WARNING: the potential's {gas}2 is far from experiment: consider the experimental D0")
    mus = mu_grid(cfg, ref)
    report["mu_grid"] = mus.tolist()
    log("mu grid (eV), rows T: " + "; ".join(f"{t:g} K: " + " ".join(f"{m:.3f}" for m in row)
                                              for t, row in zip(cfg["ladder"]["temperatures_K"], mus)))
    make = system_factory(cfg, geo)
    p = cfg["protocol"]
    T = kelvin_to_eV(cfg["ladder"]["temperatures_K"][len(cfg["ladder"]["temperatures_K"]) // 2])
    rep = Replica(ThermoState(T, float(mus[len(mus) // 2, -1]), (0, 0),
                              lambda_cubed=thermal_wavelength_cubed_angstrom3(T / kelvin_to_eV(1.0),
                                                                             cfg["gas"]["mass_amu"])),
                  make(np.random.default_rng(1)), np.random.default_rng(2), max_disp=p.get("max_disp", 0.3),
                  hmc_leapfrog_steps=p.get("hmc_leapfrog_steps", 10),
                  hmc_dt=p.get("hmc_dt_fs", 0.5) / 10.18)
    kw = diffusion_kwargs(cfg)
    rep.regc_local_step(gc=True, mode=p["diffusion"], n=p["diffusion_steps"], **kw)
    t1 = time.time()
    n_probe = 3
    for _ in range(n_probe):
        rep.regc_local_step(gc=True, mode=p["diffusion"], n=p["diffusion_steps"], **kw)
    per_step = (time.time() - t1) / n_probe
    n_rep = mus.size
    total = per_step * n_rep * p["n_steps"]
    report.update(seconds_per_step_per_replica=per_step, cpu_hours=total / 3600,
                  minutes_on_workers=total / 60 / max(1, p.get("workers", 1)),
                  energy_bookkeeping_exact=bool(abs(rep.energy - rep.system.total_energy()) < 1e-6))
    log(f"timing: {per_step * 1e3:.1f} ms per REGC step per replica; {n_rep} replicas x {p['n_steps']} steps = "
        f"{total / 3600:.2f} CPU-hours, ~{total / 60 / max(1, p.get('workers', 1)):.0f} min on "
        f"{p.get('workers', 1)} workers (grows with the coverage)")
    with open("regc_check.json", "w") as f:
        json.dump(report, f, indent=1, default=float)
    log(f"check done in {time.time() - t0:.0f} s")
    return geo, ref, mus


def simulate(cfg, geo, ref, mus):
    from snow.regc import ReplicaExchangeGCMC, kelvin_to_eV, thermal_wavelength_cubed_angstrom3
    p = cfg["protocol"]
    mass = cfg["gas"]["mass_amu"]
    T_K = cfg["ladder"]["temperatures_K"]
    observer = classifier(cfg, geo)
    meta = {"geometry": {k: v for k, v in geo.items() if not isinstance(v, np.ndarray) and not k.startswith("_")},
            "reservoir": ref, "observables": list(observer.names) if observer is not None else None,
            "temperatures_K": T_K, "pressures_bar": cfg["ladder"].get("pressures_bar"),
            "mu_eV": cfg["ladder"].get("mu_eV"), "mu_grid": mus.tolist(), "config": cfg}
    with open("meta.json", "w") as f:
        json.dump(meta, f, indent=1, default=float)

    def lambda_cubed(T_eV):
        return thermal_wavelength_cubed_angstrom3(T_eV / kelvin_to_eV(1.0), mass)

    log(f"[stage 2/4] REGC: {mus.size} replicas, {p['n_steps']} steps")
    history = []
    traj_every = p.get("trajectory_every") or None
    with ReplicaExchangeGCMC([kelvin_to_eV(t) for t in T_K], mus, system_factory(cfg, geo), seed=p.get("seed", 0),
                             max_disp=p.get("max_disp", 0.3), n_workers=p.get("workers", 1),
                             lambda_cubed_of_T=lambda_cubed, hmc_leapfrog_steps=p.get("hmc_leapfrog_steps", 10),
                             hmc_dt=p.get("hmc_dt_fs", 0.5) / 10.18) as sim:
        done, t0, converged, n_last, changes = 0, time.time(), False, None, []
        chunk = max(1, int(p.get("chunk", 500)))
        conv_every = int(p.get("convergence_every") or 0)
        while done < p["n_steps"] and not converged:
            if os.path.exists(cfg.get("stop_file", "STOP_SNOW")):
                log("Stopped on request: analyzing the samples so far")
                break
            n = min(chunk, p["n_steps"] - done)
            sim.run_regc(n_steps=n, x0=p.get("x0", 0.9), diffusion=p["diffusion"],
                         diffusion_steps=p["diffusion_steps"], record_every=p.get("record_every", 10),
                         verbose=False, trajectory_dir="trajectories" if traj_every else None,
                         trajectory_every=traj_every, **diffusion_kwargs(cfg))
            done += n
            n_now = len(next(iter(sim.samples.values()))["U"])
            if conv_every and (done % conv_every < chunk or done >= p["n_steps"]):
                if n_last is not None and n_last >= 2:
                    changes.append(float(sim._rho_u_change(n_last, 30)))
                    converged = changes[-1] < p.get("convergence_tol", 0.05)
                n_last = n_now
            keys = sorted(sim.samples)
            obs = [sim.samples[k].get("obs") or [] for k in keys]
            extra = {"OBS": np.array(obs, float)} if obs and all(len(o) and len(o[0]) for o in obs) else {}
            np.savez("samples.npz", U=np.array([sim.samples[k]["U"] for k in keys]),
                     N=np.array([sim.samples[k]["N"] for k in keys]), keys=np.array(keys), **extra)
            mean_n = float(np.mean([r.system.n for r in sim.grid.values()]))
            acc = sim.swap_acceptance()
            history.append({"step": done, "seconds": time.time() - t0, "mean_N": mean_n,
                            "rho_change": changes[-1] if changes else None,
                            "N_grid": [[int(sim.grid[(i, j)].system.n) for j in range(mus.shape[1])]
                                       for i in range(mus.shape[0])]})
            with open("progress.json", "w") as f:
                json.dump(history, f)
            write_final_states(sim, cfg, mus)
            log(f"REGC {done}/{p['n_steps']} steps  {time.time() - t0:.0f} s  mean N = {mean_n:.2f}  RE acc "
                + ", ".join(f"{t} {x:.2f}" for t, x in acc.items())
                + (f"  rho(u) change {changes[-1]:.3f}" if changes else ""))
        if converged:
            log("rho(u) converged (Zhou-Scheffler-Ghiringhelli criterion): stopping early")
        acceptance = {k: float(v) for k, v in sim.swap_acceptance().items()}
    return history, acceptance, converged


def write_final_states(sim, cfg, mus, path="final_states.extxyz"):
    """Current configuration of every replica (one extxyz frame each, T/p/μ/N in the comment line), rewritten
    after every chunk: the final states of the run (shown as a grid in pySNOW)."""
    from ase import Atoms
    from ase.io import write
    pressures = cfg["ladder"].get("pressures_bar")
    frames = []
    for i, t in enumerate(cfg["ladder"]["temperatures_K"]):
        for j in range(mus.shape[1]):
            system = sim.grid[(i, j)].system
            positions, species = system.full_configuration()
            atoms = Atoms(symbols=list(species), positions=positions, cell=list(system.cell),
                          pbc=list(system.pbc))
            atoms.info.update(replica=f"T{i}_mu{j}", T_index=i, y_index=j, T_K=float(t), mu_eV=float(mus[i, j]),
                              N=int(system.n))
            if system.observer is not None and hasattr(system.observer, "classify"):
                obs = system.observer
                if hasattr(obs, "classify_full"):           # nanoparticle: site types and regions
                    cls, regions = obs.classify_full(system)
                    counts = obs.counts(cls, regions)
                    region = np.zeros(len(atoms), int)       # 0 cluster / not adsorbed, 1 vertex ... 4 (100)
                    region[len(atoms) - len(regions):] = regions
                    atoms.new_array("site_region", region)
                else:
                    cls = obs.classify(system)
                    counts = obs.counts(cls)
                atoms.info.update(dict(zip(obs.names, counts)))
                full = np.full(len(atoms), -1, int)     # -1 for the slab, 0 adsorbed, 1 subsurface, 2 gas
                full[len(atoms) - len(cls):] = cls
                atoms.new_array("site_class", full)
            if pressures:
                atoms.info["p_bar"] = float(pressures[j])
            frames.append(atoms)
    write(path + ".tmp", frames, format="extxyz")
    os.replace(path + ".tmp", path)


def reweight_grid(analysis, T_eV, y, diatomic, obs=None, min_eff=50):
    """MBAR on the fine (T, y) grid in one pass over the weights: means and standard errors of N (and of the
    recorded observables), the effective number of samples (Kish), the most probable N (and N_ads), and the
    phase boundaries (equal-probability crossings of the most probable N, located by bisection)."""
    N = analysis.N_all.astype(int)
    shape = (len(T_eV), len(y))
    out = {"mean_N": np.zeros(shape), "sigma_N": np.zeros(shape), "n_eff": np.zeros(shape),
           "most_N": np.zeros(shape, int)}
    if obs is not None:
        out.update(mean_obs=np.zeros(shape + (obs.shape[1],)), sigma_obs=np.zeros(shape + (obs.shape[1],)),
                   most_ads=np.zeros(shape, int))
        ads = obs[:, 0].astype(int)

    def weights(t, v):
        mu = analysis.mu_from_p(t, 10 ** v) if diatomic else v
        return np.exp(analysis._log_weights(t, mu))

    for i, t in enumerate(T_eV):
        for j, v in enumerate(y):
            w = weights(t, v)
            n_eff = 1.0 / float(np.sum(w ** 2))
            m = float(w @ N)
            out["mean_N"][i, j] = m
            out["sigma_N"][i, j] = np.sqrt(max(float(w @ (N - m) ** 2), 0.0) / n_eff)
            out["n_eff"][i, j] = n_eff
            out["most_N"][i, j] = int(np.argmax(np.bincount(N, weights=w)))
            if obs is not None:
                mo = w @ obs
                out["mean_obs"][i, j] = mo
                out["sigma_obs"][i, j] = np.sqrt(np.maximum(w @ (obs - mo) ** 2, 0.0) / n_eff)
                out["most_ads"][i, j] = int(np.argmax(np.bincount(ads, weights=w)))

    def boundaries(values, most):
        """[{T_eV, y, between: [a, b], first_order}]: where the most probable value changes between neighbouring
        grid points (along y and along T), bisected on the straight line between them for equal P(a) = P(b)."""
        found = []

        def crossing(p0, p1, n_a, n_b):
            def diff(s):
                t, v = p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1])
                h = np.bincount(values, weights=weights(t, v), minlength=max(n_a, n_b) + 1)
                return h[n_a] - h[n_b], h
            lo, hi = 0.0, 1.0
            d_lo = diff(lo)[0]
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                d_mid = diff(mid)[0]
                if d_lo * d_mid <= 0:
                    hi = mid
                else:
                    lo, d_lo = mid, d_mid
            s_ = 0.5 * (lo + hi)
            h = diff(s_)[1]
            between = h[min(n_a, n_b) + 1:max(n_a, n_b)]
            first_order = bool(len(between) and between.min() < 0.5 * min(h[n_a], h[n_b]))
            found.append({"T_eV": float(p0[0] + s_ * (p1[0] - p0[0])), "y": float(p0[1] + s_ * (p1[1] - p0[1])),
                          "between": [n_a, n_b], "first_order": first_order})

        for i in range(len(T_eV)):
            for j in range(len(y)):
                for di, dj in ((0, 1), (1, 0)):
                    k, l = i + di, j + dj
                    if k < len(T_eV) and l < len(y) and most[i, j] != most[k, l]:
                        crossing((T_eV[i], y[j]), (T_eV[k], y[l]), int(most[i, j]), int(most[k, l]))
        return found

    out["boundaries_N"] = boundaries(N, out["most_N"])
    if obs is not None:
        out["boundaries_ads"] = boundaries(ads, out["most_ads"])
    return out


def ladder_advice(overlap, states, T_K, meta, diatomic, threshold=0.03):
    """Neighbouring replicas with poor MBAR overlap and where to add ladder points (pymbar recommends an overlap
    above ~0.03 between neighbours)."""
    index = {k: n for n, k in enumerate(states)}
    n_T = len(T_K)
    n_y = len(meta["mu_grid"][0])
    pairs, low_T, low_y = [], set(), set()
    for (i, j), k in index.items():
        for di, dj in ((1, 0), (0, 1)):
            nb = (i + di, j + dj)
            if nb in index:
                o = float(overlap[k, index[nb]])
                pairs.append({"a": [i, j], "b": list(nb), "overlap": o, "axis": "T" if di else "y"})
                if o < threshold:
                    (low_T if di else low_y).add(i if di else j)
    messages = []
    temps = list(T_K)
    if low_T:
        new = sorted(set(temps) | {round(0.5 * (T_K[i] + T_K[i + 1]), 1) for i in low_T})
        messages.append(f"poor overlap between temperatures {', '.join(f'{T_K[i]:g}-{T_K[i + 1]:g} K' for i in sorted(low_T))}: "
                        f"use {' '.join(f'{t:g}' for t in new)} K")
        temps = new
    suggestion = {"temperatures_K": temps}
    if low_y:
        if diatomic:
            pb = meta["pressures_bar"]
            messages.append("poor overlap between pressures " + ", ".join(f"{pb[j]:.2g}-{pb[j + 1]:.2g} bar"
                                                                      for j in sorted(low_y))
                            + f": use {2 * n_y - 1} pressures (half the log spacing)")
        else:
            mu = meta["mu_grid"][0]
            messages.append("poor overlap between μ " + ", ".join(f"{mu[j]:.2f}-{mu[j + 1]:.2f} eV"
                                                              for j in sorted(low_y))
                            + f": use {2 * n_y - 1} μ values (half the spacing)")
        suggestion["n_y"] = 2 * n_y - 1
    if not messages:
        messages.append(f"all neighbouring replicas overlap (min {min(p['overlap'] for p in pairs):.2f})"
                        if pairs else "a single replica: no overlap to check")
    return {"pairs": pairs, "threshold": threshold, "messages": messages, "suggestion": suggestion,
            "n_T": n_T, "n_y": n_y}


def analyze(cfg, history=None, acceptance=None, converged=None):
    from snow.regc import MBARSurfaceAnalysis, kelvin_to_eV, thermal_wavelength_cubed_angstrom3
    log("[stage 3/4] MBAR analysis")
    log(f"MBAR: {pymbar_info()}")
    with open("meta.json") as f:
        meta = json.load(f)
    ref = meta["reservoir"]
    data = np.load("samples.npz")
    U, N, keys = data["U"], data["N"], [tuple(int(x) for x in k) for k in data["keys"]]
    keep = int(cfg["analysis"].get("discard", 0.2) * U.shape[1])
    if U.shape[1] - keep < 2:
        raise ValueError("Too few samples for the analysis: run longer (or lower record_every)")
    samples = {k: {"U": list(U[i, keep:]), "N": list(N[i, keep:])} for i, k in enumerate(keys)}
    T_K = meta["temperatures_K"]
    mass = cfg["gas"]["mass_amu"]
    mus = np.array(meta["mu_grid"])
    sim = SimpleNamespace(temperatures=[kelvin_to_eV(t) for t in T_K], mu_grid=mus, samples=samples,
                          lambda_cubed_of_T=lambda T: thermal_wavelength_cubed_angstrom3(T / kelvin_to_eV(1.0), mass))
    n_surf = max(1, meta["geometry"]["n_surface"])
    a = cfg["analysis"]
    n_T = int(a.get("n_T", 26))
    n_y = int(a.get("n_p", 49))
    T_lo, T_hi = a.get("T_min") or min(T_K), a.get("T_max") or max(T_K)
    T_fine = np.linspace(T_lo, T_hi, n_T)
    extrapolated = []
    if T_lo < min(T_K) - 1e-9 or T_hi > max(T_K) + 1e-9:
        extrapolated.append(f"T {T_lo:g}-{T_hi:g} K beyond the sampled {min(T_K):g}-{max(T_K):g} K")
    T_fine_eV = np.array([kelvin_to_eV(t) for t in T_fine])
    out = {"pysnow_results": "regc", "gas": cfg["gas"]["species"], "temperatures_K": T_K, "mu_grid": mus.tolist(),
           "n_surface": n_surf, "samples_per_state": int(U.shape[1] - keep), "discarded": keep,
           "reservoir": ref, "geometry": meta["geometry"], "history": history, "acceptance": acceptance,
           "converged": converged, "calculator": cfg["calculator"]["type"],
           "mean_N_replicas": [[float(np.mean(samples[(i, j)]["N"])) for j in range(mus.shape[1])]
                               for i in range(mus.shape[0])]}
    diatomic = ref["type"] == "diatomic"
    with _Quiet():                   # pymbar's banners (JAX, timeseries) stay out of the log
        if diatomic:
            analysis = MBARSurfaceAnalysis(sim, mu_of_Tp=lambda T, p: mu_of(T / kelvin_to_eV(1.0), p, ref),
                                           p_of_Tmu=lambda T, mu: p_of(T / kelvin_to_eV(1.0), mu, ref))
            pb = meta["pressures_bar"]
            p_lo, p_hi = a.get("y_min") or min(pb), a.get("y_max") or max(pb)
            if p_lo < min(pb) * (1 - 1e-9) or p_hi > max(pb) * (1 + 1e-9):
                extrapolated.append(f"p {p_lo:g}-{p_hi:g} bar beyond the sampled {min(pb):g}-{max(pb):g} bar")
            y = np.linspace(np.log10(p_lo), np.log10(p_hi), n_y)
            out.update(axis="log10 p (bar)", pressures_bar=pb, y=y.tolist())
        else:
            analysis = MBARSurfaceAnalysis(sim)
            mu_lo = a["y_min"] if a.get("y_min") is not None else mus.min()
            mu_hi = a["y_max"] if a.get("y_max") is not None else mus.max()
            if mu_lo < mus.min() - 1e-9 or mu_hi > mus.max() + 1e-9:
                extrapolated.append(f"mu {mu_lo:g}-{mu_hi:g} eV beyond the sampled {mus.min():g}-{mus.max():g} eV")
            y = np.linspace(mu_lo, mu_hi, n_y)
            out.update(axis="mu (eV)", y=y.tolist())
        try:
            overlap = np.asarray(analysis.mbar.compute_overlap()["matrix"])
        except Exception:
            overlap = None
    obs = None
    if "OBS" in data.files:
        index = {k: n for n, k in enumerate(keys)}
        obs = np.concatenate([np.asarray(data["OBS"][index[k], keep:], float) for k in analysis.states])
    grid = reweight_grid(analysis, T_fine_eV, y, diatomic, obs)
    for key in ("boundaries_N", "boundaries_ads"):
        for b in grid.get(key, []):
            b["T"] = b.pop("T_eV") / kelvin_to_eV(1.0)
    theta, most = grid["mean_N"] / n_surf, grid["most_N"]
    out.update(T_fine_K=T_fine.tolist(), coverage=theta.tolist(), most_probable_N=most.tolist(),
               sigma_coverage=(grid["sigma_N"] / n_surf).tolist(), n_eff=grid["n_eff"].tolist(),
               boundaries={"N": grid["boundaries_N"]}, extrapolated=extrapolated,
               uncertainty_note="standard errors from the effective number of MBAR samples (Kish); "
                                "correlations between successive samples are not included")
    if obs is not None:
        from snow.regc.observables import OBSERVABLES
        names = list((meta.get("observables") or OBSERVABLES)[:obs.shape[1]])
        out.update(classes=names, coverage_classes=(grid["mean_obs"] / n_surf).tolist(),
                   sigma_classes=(grid["sigma_obs"] / n_surf).tolist(),
                   most_probable_N_ads=grid["most_ads"].tolist())
        out["boundaries"]["N_ads"] = grid["boundaries_ads"]
        means = np.zeros(mus.shape + (obs.shape[1],))
        for n, (i, j) in enumerate(keys):
            means[i, j] = data["OBS"][n, keep:].mean(axis=0)
        out["mean_classes_replicas"] = means.tolist()
        log("adsorbed / subsurface / gas atoms per replica (mean): " + "; ".join(
            f"T{i}_mu{j} {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for i, row in enumerate(means)
            for j, v in enumerate(row)))
    if overlap is not None:
        out["ladder"] = ladder_advice(overlap, analysis.states, T_K, meta, diatomic)
        for line in out["ladder"]["messages"]:
            log(f"ladder: {line}")
    low = float(np.mean(grid["n_eff"] < 50))
    if low > 0:
        log(f"{100 * low:.0f}% of the phase-diagram points have fewer than 50 effective samples (unreliable)")
    for msg in extrapolated:
        log(f"WARNING: phase diagram extrapolated: {msg} (MBAR is reliable only inside the sampled ladder)")
    log("[stage 4/4] phase diagram")
    with open("regc.json", "w") as f:
        json.dump(out, f, default=float)
    log(f"coverage {theta.min():.3f}-{theta.max():.3f} ML ({cfg['gas']['species']} per surface atom); most probable "
        f"N: {sorted(set(np.asarray(most).ravel().tolist()))}")
    log("REGC: phase diagram written to regc.json")
    return out


def main(path="regc_config.json", mode=None):
    """Run the configured REGC pipeline; mode overrides the config's ('analyze': MBAR again on the saved samples,
    e.g. with a new grid from the results panel)."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    with open(path) as f:
        cfg = json.load(f)
    cfg["_path"] = path
    os.chdir(os.path.dirname(os.path.abspath(path)))
    cfg["structure_file"] = os.path.abspath(cfg.get("structure_file", "structure.xyz"))
    log(f"pySNOW run: REGC surface phase diagram ({cfg['gas']['species']} on the "
        f"{'nanoparticle' if is_cluster(cfg) else 'slab'}, {cfg['calculator']['type']})")
    mode = mode or cfg.get("mode", "run")
    if mode == "analyze":
        analyze(cfg)
        return
    geo, ref, mus = check(cfg)
    if mode == "check":
        log("Check only: no simulation")
        return
    history, acceptance, converged = simulate(cfg, geo, ref, mus)
    analyze(cfg, history, acceptance, converged)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "regc_config.json", sys.argv[2] if len(sys.argv) > 2 else None)
