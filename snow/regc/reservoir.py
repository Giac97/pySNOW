"""
Referencing a GCMC-exchangeable atomic species (e.g. H) against a real
gas-phase diatomic reservoir (e.g. H2) at a given (T, p).

The subtlety this module exists to handle: GCMC here inserts/deletes single
atoms, but a real experiment controls a diatomic gas's pressure, and
mu_atom = (1/2) mu_molecule(p, T) only once mu_molecule is referenced to
"two separated ground-state atoms" as its zero of energy -- which requires
subtracting the molecule's dissociation energy D0. If your Calculator is an
approximation (EMT, EAM, an MLIP), D0 must come from THAT SAME calculator,
not from an experimental table: the calculator has its own energy scale
(e.g. EMT's isolated-atom reference has no absolute physical meaning), and
mixing in an external D0 would silently introduce an offset error into
every mu_atom you compute. This is the standard "atomistic thermodynamics"
approach used throughout surface science (Reuter & Scheffler-style ab
initio phase diagrams) -- the gas-phase reservoir's rotational/vibrational
entropy is real physics (universal, spectroscopic, calculator-independent),
but the energy reference connecting gas-phase molecule to separated atoms
must be computed self-consistently with whatever potential will evaluate
the adsorbed atoms.

`diatomic_dissociation_energy_eV` computes that self-consistent D0 (well
depth minus zero-point energy, via a bond-length scan and a local harmonic
fit) for ANY ASE-compatible calculator and ANY homonuclear diatomic --
not just H2/EMT, though that's this package's running example.

The second ingredient is the calculator's isolated-atom energy e_atom.
GCMC acceptance rules measure energies on the calculator's own scale, on
which an isolated gas atom has energy e_atom, not 0 (EMT's isolated H
atom: +3.21 eV). The reservoir mu_atom must be on that same scale:

    mu_atom = (1/2) * [mu_molecule(T, p) - D0] + e_atom

(equivalently, (1/2) of the molecule's chemical potential measured from
the calculator's own energy of the relaxed molecule plus its zero-point
energy). Dropping e_atom shifts every mu_atom by -e_atom. Both conversion
functions below therefore take `e_atom_eV` as a required keyword
argument; `diatomic_dissociation_energy_eV` returns it as ``'e_atom_eV'``,
and it is exactly 0 for the native `LJCalculator`.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .units import AMU, BOLTZMANN_K_SI, EV_IN_JOULES, PLANCK_H, kelvin_to_eV, thermal_wavelength_angstrom

PLANCK_HBAR = PLANCK_H / (2.0 * math.pi)

# Standard experimental H2 spectroscopic constants (calculator-independent --
# real physics of the gas-phase molecule, not tied to any particular
# potential). Bond length and vibrational wavenumber are well-established
# textbook values.
H2_BOND_LENGTH_ANGSTROM = 0.741
H2_VIBRATIONAL_WAVENUMBER_CM = 4401.2
H_MASS_AMU = 1.008
H2_MASS_AMU = 2.016


def diatomic_dissociation_energy_eV(ase_calculator, symbol: str,
                                     mass_amu: Optional[float] = None,
                                     r_scan: Optional[np.ndarray] = None,
                                     cell: float = 20.0) -> Dict[str, float]:
    """
    Compute a self-consistent, zero-point-corrected dissociation energy.

    Computes D0 of the homonuclear diatomic ``symbol``+``symbol``, as
    `ase_calculator` sees it: a coarse bond-length scan locates the well,
    a local scan refines it, and a central finite difference gives the
    harmonic force constant (hence the vibrational frequency and
    zero-point energy).

    Parameters
    ----------
    ase_calculator : ase.calculators.calculator.Calculator
        The ASE calculator to evaluate the diatomic and isolated-atom
        energies with. D0 must come from this same calculator (not an
        experimental table) for approximate potentials -- see this
        module's docstring.
    symbol : str
        The element symbol of the homonuclear diatomic (e.g. ``'H'`` for
        H2).
    mass_amu : float, optional
        Atomic mass, in atomic mass units. Default is None, which looks
        it up via ASE's data tables for `symbol`.
    r_scan : numpy.ndarray, optional
        Bond lengths (in Angstrom) for the initial coarse scan. Default is
        None, which uses ``numpy.linspace(0.4, 2.5, 60)``.
    cell : float, optional
        Cubic cell edge length (in Angstrom) for the (non-periodic)
        evaluation cell. Default is 20.0.

    Returns
    -------
    dict
        Keys ``'r0_angstrom'`` (equilibrium bond length),
        ``'e_min_eV'`` (energy at that bond length),
        ``'e_atom_eV'`` (isolated-atom energy),
        ``'force_constant_eV_per_A2'`` (harmonic force constant),
        ``'omega_rad_per_s'`` (vibrational angular frequency),
        ``'zpe_eV'`` (zero-point energy),
        ``'De_eV'`` (well depth, 2*e_atom - e_min), and
        ``'D0_eV'`` (zero-point-corrected dissociation energy,
        De - zpe). Inspect these (particularly r0_angstrom and De_eV
        against known experimental values) before trusting the
        potential's gas-phase description at all.
    """
    from ase import Atoms
    from ase.data import atomic_masses, atomic_numbers

    if mass_amu is None:
        mass_amu = float(atomic_masses[atomic_numbers[symbol]])
    if r_scan is None:
        r_scan = np.linspace(0.4, 2.5, 60)

    def energy_at(r: float) -> float:
        atoms = Atoms(f"{symbol}2", positions=[[0.0, 0.0, 0.0], [r, 0.0, 0.0]],
                       cell=[cell, cell, cell], pbc=False)
        atoms.calc = ase_calculator
        return float(atoms.get_potential_energy())

    atom = Atoms(symbol, positions=[[0.0, 0.0, 0.0]], cell=[cell, cell, cell], pbc=False)
    atom.calc = ase_calculator
    e_atom = float(atom.get_potential_energy())

    coarse_e = np.array([energy_at(r) for r in r_scan])
    r0_guess = float(r_scan[int(np.argmin(coarse_e))])

    fine_r = np.linspace(max(r_scan[0], r0_guess - 0.05), min(r_scan[-1], r0_guess + 0.05), 21)
    fine_e = np.array([energy_at(r) for r in fine_r])
    i_fine = int(np.argmin(fine_e))
    r0 = float(fine_r[i_fine])
    e_min = float(fine_e[i_fine])

    h = 0.01
    k_eV_per_A2 = (energy_at(r0 + h) - 2.0 * e_min + energy_at(r0 - h)) / h ** 2

    mu_reduced_kg = (mass_amu * AMU) / 2.0
    k_SI = k_eV_per_A2 * EV_IN_JOULES / (1.0e-10) ** 2
    omega = math.sqrt(k_SI / mu_reduced_kg) if k_SI > 0 else 0.0
    zpe_eV = 0.5 * PLANCK_HBAR * omega / EV_IN_JOULES

    De = 2.0 * e_atom - e_min
    D0 = De - zpe_eV
    return {
        "r0_angstrom": r0, "e_min_eV": e_min, "e_atom_eV": e_atom,
        "force_constant_eV_per_A2": k_eV_per_A2, "omega_rad_per_s": omega,
        "zpe_eV": zpe_eV, "De_eV": De, "D0_eV": D0,
    }


def _diatomic_partition_factors(T_kelvin: float, mass_amu: float, bond_length_angstrom: float,
                                vib_wavenumber_cm: float, symmetry_number: int) -> tuple:
    """
    Ideal-gas factors of a homonuclear diatomic shared by the mu <-> p conversions.

    Parameters are as for `diatomic_gas_mu_eV` (mass in amu, bond length in
    Angstrom, wavenumber in cm^-1).

    Returns
    -------
    tuple of float
        ``(p0_pascal, q_rot, q_vib)``: the quantum pressure kT / Lambda^3 (Pa),
        and the classical rotational and harmonic vibrational partition
        functions.
    """
    lam_m = thermal_wavelength_angstrom(T_kelvin, mass_amu) * 1.0e-10
    T_J = BOLTZMANN_K_SI * T_kelvin
    p0_pascal = T_J / lam_m ** 3

    r_m = bond_length_angstrom * 1.0e-10
    mu_reduced_kg = (mass_amu * AMU) / 2.0
    I = mu_reduced_kg * r_m ** 2
    theta_rot = PLANCK_HBAR ** 2 / (2.0 * I * BOLTZMANN_K_SI)
    q_rot = T_kelvin / (symmetry_number * theta_rot)

    theta_vib = PLANCK_H * (vib_wavenumber_cm * 2.99792458e10) / BOLTZMANN_K_SI
    q_vib = 1.0 / (1.0 - math.exp(-theta_vib / T_kelvin))
    return p0_pascal, q_rot, q_vib


def diatomic_gas_mu_eV(T_kelvin: float, p_pascal: float, mass_amu: float,
                        bond_length_angstrom: float, vib_wavenumber_cm: float,
                        symmetry_number: int = 2) -> float:
    """
    Compute the chemical potential of a real diatomic gas at (T, p).

    Chemical potential (eV) of a real, classical-rotor/harmonic-oscillator
    ideal gas of homonuclear diatomic molecules at (T, p), referenced to
    the molecule's own ground rotational/vibrational/electronic state
    (i.e. NOT yet shifted to separated atoms -- combine with a
    self-consistent D0, see `mu_atomic_from_diatomic_reservoir_eV`, to get
    that).

    Uses the classical (high-temperature) rotational partition function,
    valid whenever T is well above the rotational temperature theta_rot
    (true for H2 -- theta_rot ~ 87 K -- at any remotely ordinary
    temperature).

    Parameters
    ----------
    T_kelvin : float
        Temperature, in Kelvin.
    p_pascal : float
        Gas pressure, in Pascal.
    mass_amu : float
        Molecular mass, in atomic mass units.
    bond_length_angstrom : float
        Equilibrium bond length, in Angstrom.
    vib_wavenumber_cm : float
        Vibrational wavenumber, in cm^-1.
    symmetry_number : int, optional
        Rotational symmetry number (2 for a homonuclear diatomic).
        Default is 2.

    Returns
    -------
    float
        The molecule's chemical potential, in eV.
    """
    T_eV = kelvin_to_eV(T_kelvin)
    p0_pascal, q_rot, q_vib = _diatomic_partition_factors(T_kelvin, mass_amu, bond_length_angstrom,
                                                          vib_wavenumber_cm, symmetry_number)

    return T_eV * math.log(p_pascal / p0_pascal) - T_eV * math.log(q_rot * q_vib)


def mu_atomic_from_diatomic_reservoir_eV(T_kelvin: float, p_pascal: float, D0_eV: float,
                                          mass_molecule_amu: float, bond_length_angstrom: float,
                                          vib_wavenumber_cm: float, symmetry_number: int = 2,
                                          *, e_atom_eV: float) -> float:
    """
    Compute an atomic species' chemical potential from a diatomic reservoir.

    mu_atom(T, p) = (1/2) * [mu_molecule(T, p) - D0] + e_atom, with
    mu_molecule from real gas-phase spectroscopy, and D0 and e_atom
    computed self-consistently with whatever Calculator will evaluate the
    adsorbed atoms (see `diatomic_dissociation_energy_eV` and this module's
    docstring). This is the number to feed `ReplicaExchangeGCMC` as `mu`
    for an atomic species in equilibrium with a real diatomic gas
    reservoir.

    Parameters
    ----------
    T_kelvin : float
        Temperature, in Kelvin.
    p_pascal : float
        Reservoir gas pressure, in Pascal.
    D0_eV : float
        Self-consistent, zero-point-corrected dissociation energy, in eV
        (see `diatomic_dissociation_energy_eV`).
    mass_molecule_amu : float
        Molecular mass, in atomic mass units.
    bond_length_angstrom : float
        Equilibrium bond length, in Angstrom.
    vib_wavenumber_cm : float
        Vibrational wavenumber, in cm^-1.
    symmetry_number : int, optional
        Rotational symmetry number (2 for a homonuclear diatomic).
        Default is 2.
    e_atom_eV : float
        The calculator's energy of one isolated atom (keyword-only,
        required): the zero of the GCMC energy scale. ``'e_atom_eV'`` from
        `diatomic_dissociation_energy_eV`; 0 for `LJCalculator`.

    Returns
    -------
    float
        The atomic species' chemical potential, in eV, on the calculator's
        energy scale.
    """
    mu_molecule = diatomic_gas_mu_eV(T_kelvin, p_pascal, mass_molecule_amu,
                                      bond_length_angstrom, vib_wavenumber_cm, symmetry_number)
    return 0.5 * (mu_molecule - D0_eV) + e_atom_eV


def pressure_from_atomic_mu_reservoir_pascal(T_kelvin: float, mu_atom_eV: float, D0_eV: float,
                                              mass_molecule_amu: float, bond_length_angstrom: float,
                                              vib_wavenumber_cm: float, symmetry_number: int = 2,
                                              *, e_atom_eV: float) -> float:
    """
    Invert `mu_atomic_from_diatomic_reservoir_eV` for the reservoir pressure.

    Computes the real gas pressure (Pa) whose reservoir would produce the
    given atomic mu_atom at temperature T. Useful for translating a mu
    range you've already explored (e.g. by direct GCMC scanning) into
    "what real pressure would this correspond to".

    Parameters
    ----------
    T_kelvin : float
        Temperature, in Kelvin.
    mu_atom_eV : float
        The atomic species' chemical potential, in eV.
    D0_eV : float
        Self-consistent, zero-point-corrected dissociation energy, in eV.
    mass_molecule_amu : float
        Molecular mass, in atomic mass units.
    bond_length_angstrom : float
        Equilibrium bond length, in Angstrom.
    vib_wavenumber_cm : float
        Vibrational wavenumber, in cm^-1.
    symmetry_number : int, optional
        Rotational symmetry number (2 for a homonuclear diatomic).
        Default is 2.
    e_atom_eV : float
        The calculator's isolated-atom energy (keyword-only, required);
        see `mu_atomic_from_diatomic_reservoir_eV`.

    Returns
    -------
    float
        The reservoir gas pressure, in Pascal.
    """
    T_eV = kelvin_to_eV(T_kelvin)
    p0_pascal, q_rot, q_vib = _diatomic_partition_factors(T_kelvin, mass_molecule_amu, bond_length_angstrom,
                                                          vib_wavenumber_cm, symmetry_number)

    mu_molecule = 2.0 * (mu_atom_eV - e_atom_eV) + D0_eV
    return p0_pascal * math.exp(mu_molecule / T_eV) * q_rot * q_vib
