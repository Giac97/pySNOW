"""
LAMMPS as the energy/force engine *and* the MD engine.

`LammpsCalculator` runs any LAMMPS pair style -- EAM (`eam/fs`,
`eam/alloy`), GRACE-FS (`grace/fs`), ACE (`pace`), ... -- given only its
``pair_style`` / ``pair_coeff`` lines and the species order those lines use.
It plugs into `ParticleSystem` like every other `Calculator`:

* energies and forces come from ``run 0`` on a persistent LAMMPS instance
  (all atom categories -- frozen, displaceable substrate, mobile -- are
  loaded), so GCMC insertion/removal and MC/HMC moves work unchanged
  through the generic clone-and-recompute path;
* `run_md` runs a whole thermostatted MD segment natively in LAMMPS
  (``fix nve`` + ``fix temp/csvr`` -- the Bussi thermostat -- and
  ``fix wall/reflect`` at the system's hard z-walls, frozen atoms excluded),
  which `Replica.diffuse('md')` uses automatically instead of ASE's MD.

Units are LAMMPS ``metal`` (eV, Angstrom, ps, amu): the same as this
package's real-units convention. Requires the LAMMPS Python module built
with the pair style you use (e.g. ML-PACE with GRACE support for
``grace/fs``).

Pickling (process-pool workers) drops the LAMMPS handle; it is rebuilt
lazily in the receiving process.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .calculators import Calculator

KB_EV_PER_K = 8.617333262e-5


def _f(x) -> str:
    """A number as LAMMPS input text (plain Python float repr, full precision)."""
    return repr(float(x))


class LammpsCalculator(Calculator):
    """
    Energies, forces and native MD from LAMMPS, for any pair style.

    Parameters
    ----------
    pair_commands : sequence of str
        The LAMMPS commands defining the interaction, e.g.
        ``["pair_style eam/fs", "pair_coeff * * Fe-H.eam.fs Fe H"]`` or
        ``["pair_style grace/fs", "pair_coeff * * model.yaml Fe H"]``.
    species : sequence of str
        Species in LAMMPS atom-type order (type 1 = species[0], ...); must
        match the element order in `pair_commands`.
    masses : dict, optional
        Mass (amu) per species; defaults to ASE's tables.
    min_distance : float, optional
        Hard core: the energy is +inf if any mobile atom is closer than
        this to any other atom (an exact modification of the potential).
        Guards GCMC insertions against unphysical, off-training-set
        configurations of machine-learned potentials. Choose it below any
        physically reachable separation. Default None (off).
    z_padding : float, optional
        Extra space (A) below the lowest and above the highest atom/wall
        in the non-periodic z direction of the LAMMPS box. Default 5.0.
    """

    supports_incremental = False
    supports_forces = True

    def __init__(self, pair_commands: Sequence[str], species: Sequence[str],
                 masses: Optional[dict] = None, min_distance: Optional[float] = None,
                 z_padding: float = 5.0):
        self.pair_commands = list(pair_commands)
        self.species = list(species)
        self.type_of = {s: i + 1 for i, s in enumerate(self.species)}
        self.masses = dict(masses) if masses else {}
        self.min_distance = min_distance
        self.z_padding = z_padding
        self._lmp = None
        self._box_key = None

    # -- LAMMPS instance ---------------------------------------------------------
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state['_lmp'] = None  # not picklable; rebuilt on first use
        state['_box_key'] = None
        return state

    def _mass(self, s: str) -> float:
        if s in self.masses:
            return float(self.masses[s])
        from .units import default_mass_amu
        return default_mass_amu(s)

    @staticmethod
    def _cell_matrix(system) -> np.ndarray:
        cell = system.cell
        if np.ndim(cell) == 1:
            return np.diag(np.asarray(cell, dtype=float))
        return np.asarray(cell, dtype=float)

    def _setup(self, system, lo, hi) -> None:
        """Create (or re-create) the LAMMPS instance and box for `system`.

        lo, hi: box bounds along x, y, z (used along the non-periodic axes; a
        periodic axis spans the cell)."""
        from lammps import lammps
        H = self._cell_matrix(system)
        if abs(H[0, 1]) > 1e-12 or abs(H[0, 2]) > 1e-12 or abs(H[1, 2]) > 1e-12:
            raise ValueError("LammpsCalculator needs a1 along x and a2 in the xy plane "
                             "(LAMMPS's restricted-triclinic convention)")
        Lx, xy, Ly = H[0, 0], H[1, 0], H[1, 1]
        if self._lmp is not None:
            self._lmp.close()
        lmp = lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
        pbc = tuple(getattr(system, 'pbc', (True, True, False)))
        bnd = " ".join("p" if p else "f" for p in pbc)
        tilt = abs(xy) > 1e-12
        if tilt and not (pbc[0] and pbc[1]):
            raise ValueError("LammpsCalculator: a tilted cell needs x and y periodic")
        x_lo, x_hi = (0.0, Lx) if pbc[0] else (lo[0], hi[0])
        y_lo, y_hi = (0.0, Ly) if pbc[1] else (lo[1], hi[1])
        z_lo, z_hi = lo[2], hi[2]
        cmds = ["units metal", "atom_style atomic", "atom_modify map array sort 0 0.0",
                f"boundary {bnd}"]
        if tilt:
            cmds.append(f"region box prism 0 {_f(Lx)} 0 {_f(Ly)} {_f(z_lo)} {_f(z_hi)} {_f(xy)} 0 0 units box")
        else:
            cmds.append(f"region box block {_f(x_lo)} {_f(x_hi)} {_f(y_lo)} {_f(y_hi)} {_f(z_lo)} "
                        f"{_f(z_hi)} units box")
        cmds.append(f"create_box {len(self.species)} box")
        cmds += [f"mass {i + 1} {_f(self._mass(s))}" for i, s in enumerate(self.species)]
        cmds += self.pair_commands
        cmds += ["neighbor 1.0 bin", "neigh_modify every 1 delay 0 check yes",
                 "thermo_style custom step pe", "thermo 0"]
        lmp.commands_list(cmds)
        self._lmp = lmp
        self._H = H
        self._Hinv = np.linalg.inv(H[:2, :2])
        self._lo = np.array([x_lo, y_lo, z_lo])
        self._hi = np.array([x_hi, y_hi, z_hi])
        self._pbc = pbc

    def _load(self, system) -> int:
        """Replace LAMMPS's atoms by `system`'s full configuration.

        Returns the number of frozen atoms (they come first, with ids
        1..n_frozen, then substrate, then mobile -- `full_configuration`'s
        order).
        """
        pos, sp = system.full_configuration()
        pbc = tuple(getattr(system, 'pbc', (True, True, False)))
        lo = pos.min(axis=0) if len(pos) else np.zeros(3)
        hi = pos.max(axis=0) if len(pos) else np.zeros(3)
        walls = system.md_z_bounds() if hasattr(system, 'md_z_bounds') else None
        if walls is not None:
            lo[2], hi[2] = min(lo[2], walls[0]), max(hi[2], walls[1])
        sphere = system.md_sphere() if hasattr(system, 'md_sphere') else None
        if sphere is not None:
            lo = np.minimum(lo, sphere[0] - sphere[1])
            hi = np.maximum(hi, sphere[0] + sphere[1])
        key = (tuple(np.round(self._cell_matrix(system).ravel(), 10)), pbc)
        free = [k for k in range(3) if not pbc[k]]
        if (self._lmp is None or self._box_key != key
                or any(lo[k] < self._lo[k] or hi[k] > self._hi[k] for k in free)):
            self._setup(system, lo - self.z_padding, hi + self.z_padding)
            self._box_key = key
        lmp = self._lmp
        lmp.command("delete_atoms group all compress yes")
        n = len(pos)
        if n:
            x = pos.copy()
            if pbc[0] or pbc[1]:
                frac = x[:, :2] @ self._Hinv
                for k in (0, 1):
                    if pbc[k]:
                        frac[:, k] %= 1.0
                x[:, :2] = frac @ self._H[:2, :2]
            types = [self.type_of[str(s)] for s in sp]
            lmp.create_atoms(n, list(range(1, n + 1)), types, x.ravel().tolist())
            if lmp.get_natoms() != n:
                raise RuntimeError(f"LAMMPS kept {lmp.get_natoms()} of {n} atoms "
                                   "(an atom outside the box?)")
        return system.frozen_positions.shape[0]

    def _gather(self, name: str, n: int) -> np.ndarray:
        data = self._lmp.gather_atoms(name, 1, 3)
        return np.ctypeslib.as_array(data, shape=(n * 3,)).reshape(n, 3).copy()

    # -- Calculator interface ------------------------------------------------------
    def _violates_hard_core(self, system) -> bool:
        if self.min_distance is None or system.n == 0:
            return False
        others = np.vstack([system.frozen_positions, system.substrate_positions, system.positions])
        n_other = others.shape[0] - system.n
        # every mobile atom against everything else, in row chunks to bound the (rows, N, 3) temporary
        step = max(1, 1_000_000 // others.shape[0])
        for k in range(0, system.n, step):
            mob = system.positions[k:k + step]
            d = system._min_image(others[None, :, :] - mob[:, None, :])
            r2 = np.einsum('ijk,ijk->ij', d, d)
            rows = np.arange(len(mob))
            r2[rows, n_other + k + rows] = np.inf     # not with itself
            if r2.min() < self.min_distance ** 2:
                return True
        return False

    def total_energy(self, system) -> float:
        """
        Potential energy of the full configuration (``run 0``).

        Returns
        -------
        float
            The LAMMPS potential energy in eV (0 for an empty system;
            +inf if the optional hard core is violated).
        """
        if system.full_configuration()[0].shape[0] == 0:
            return 0.0
        if self._violates_hard_core(system):
            return np.inf
        self._load(system)
        self._lmp.command("run 0 post no")
        return float(self._lmp.get_thermo("pe"))

    def forces(self, system) -> np.ndarray:
        """
        Forces on substrate + mobile atoms (frozen rows dropped).

        Returns
        -------
        numpy.ndarray
            Shape (n_substrate + n_mobile, 3), in eV/A.
        """
        n_tot = system.full_configuration()[0].shape[0]
        n_fr = system.frozen_positions.shape[0]
        if n_tot - n_fr == 0:
            return np.zeros((0, 3))
        self._load(system)
        self._lmp.command("run 0 post no")
        return self._gather("f", n_tot)[n_fr:]

    # -- native MD -----------------------------------------------------------------
    def run_md(self, system, n_steps: int, temperature_eV: float, timestep_fs: float,
               taut_fs: float, seed: int, thermostat: str = "bussi") -> np.ndarray:
        """
        One NVT MD segment inside LAMMPS.

        Fresh Maxwell-Boltzmann velocities at T for the moving atoms
        (exact: momenta and positions are independent in the canonical
        ensemble), ``fix nve`` + ``fix temp/csvr`` (Bussi; or ``langevin``),
        ``fix wall/reflect`` at the system's hard z-walls, frozen atoms
        excluded from integration.

        Parameters
        ----------
        system : ParticleSystem
            The system to propagate (not modified here).
        n_steps : int
            Number of MD steps.
        temperature_eV : float
            k_B T in eV.
        timestep_fs, taut_fs : float
            Time step and thermostat time constant, in fs.
        seed : int
            Random seed (velocities and thermostat).
        thermostat : str, optional
            ``'bussi'`` (default) or ``'langevin'``.

        Returns
        -------
        numpy.ndarray
            New positions of the substrate + mobile atoms, shape
            (n_substrate + n_mobile, 3), unwrapped in x, y.
        """
        n_fr = self._load(system)
        n_tot = system.full_configuration()[0].shape[0]
        lmp = self._lmp
        T_K = temperature_eV / KB_EV_PER_K
        seed = int(seed) % 900000000 + 1
        cmds = []
        if n_fr:
            cmds += [f"group frozen id 1:{n_fr}", "group mobile subtract all frozen"]
        else:
            cmds += ["group mobile union all"]
        # temperature of the moving atoms with all 3N degrees of freedom (the momentum is not zeroed, and a
        # single moving atom, e.g. one adsorbate on a frozen slab, would otherwise have 0 dof and T = 0)
        cmds += ["compute gcmc_temp mobile temp", "compute_modify gcmc_temp extra/dof 0",
                 f"velocity mobile create {_f(T_K)} {seed} dist gaussian mom no rot no temp gcmc_temp",
                 f"timestep {_f(timestep_fs / 1000.0)}", "fix gcmc_nve mobile nve"]
        if thermostat == "bussi":
            cmds.append(f"fix gcmc_thermo mobile temp/csvr {_f(T_K)} {_f(T_K)} "
                        f"{_f(taut_fs / 1000.0)} {seed + 1}")
        elif thermostat == "langevin":
            cmds.append(f"fix gcmc_thermo mobile langevin {_f(T_K)} {_f(T_K)} "
                        f"{_f(taut_fs / 1000.0)} {seed + 1}")
        else:
            raise ValueError(f"thermostat must be 'bussi' or 'langevin', got {thermostat!r}")
        if thermostat == "bussi":
            cmds.append("fix_modify gcmc_thermo temp gcmc_temp")
        walls = system.md_z_bounds() if hasattr(system, 'md_z_bounds') else None
        if walls is not None:
            cmds.append(f"fix gcmc_walls mobile wall/reflect zlo {_f(walls[0])} zhi {_f(walls[1])}")
        sphere = system.md_sphere() if hasattr(system, 'md_sphere') else None
        if sphere is not None:
            # spherical hard wall of a nanoparticle (LAMMPS has no spherical wall/reflect): a steep, purely
            # repulsive 9-3 wall on a sphere 1 A larger, cut at its minimum (0.85 A), so it acts only beyond
            # r_wall + 0.15 A (never on an atom of the starting configuration) and turns the atoms back before
            # r_wall + 1 A; atoms that end the segment beyond r_wall are mirrored back inside below
            (cx, cy, cz), radius = sphere
            cmds += [f"region gcmc_sphere sphere {_f(cx)} {_f(cy)} {_f(cz)} {_f(radius + 1.0)} side in units box",
                     "fix gcmc_sphere mobile wall/region gcmc_sphere lj93 1.0 1.0 0.85"]
        lmp.commands_list(cmds)
        lmp.command(f"run {int(n_steps)} post no")
        x = self._gather("x", n_tot)
        lmp.commands_list(["unfix gcmc_nve", "unfix gcmc_thermo"]
                          + (["unfix gcmc_walls"] if walls is not None else [])
                          + (["unfix gcmc_sphere", "region gcmc_sphere delete"] if sphere is not None else [])
                          + ["uncompute gcmc_temp", "group mobile delete"]
                          + (["group frozen delete"] if n_fr else []))
        x = x[n_fr:]
        if sphere is not None:
            d = x - sphere[0]
            r = np.linalg.norm(d, axis=1)
            out = r > sphere[1]
            if out.any():
                x[out] = sphere[0] + (np.maximum(2.0 * sphere[1] - r[out], 0.0) / r[out])[:, None] * d[out]
        return x
