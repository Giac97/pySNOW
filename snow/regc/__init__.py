"""
snow.regc: multidimensional replica-exchange grand canonical Monte Carlo (REGC) -- the gcmc_re package
(G. Becatti), integrated in pySNOW. Method: Zhou, Scheffler & Ghiringhelli, Phys. Rev. B 100, 174106 (2019);
see REGC_algorithm.md next to this file. The pySNOW driver (structure on screen -> phase diagram) is
snow.regc.driver; the GUI dialog is snow.gui.app.regc_dialog.

Core (numpy only):
    Calculator, LJCalculator, PairLJCalculator, ASECalculatorAdapter   -- calculators.py
    ParticleSystem, LJSystem, SlabLJSystem, ClusterSystem -- systems.py
    ThermoState                                      -- state.py
    Replica                                          -- replica.py
    ReplicaExchangeGCMC                              -- engine.py
    p0_reduced_units, p0_ideal_gas_wavelength,
    mu_from_pressure, pressure_from_mu,
    mu_grid_from_pressures                           -- pressure.py
    kelvin_to_eV, thermal_wavelength_angstrom,
    thermal_wavelength_cubed_angstrom3,
    default_mass_amu                                  -- units.py

Optional (each imported lazily, only when actually used, by its own module):
    MBARSurfaceAnalysis   -- analysis.py   (needs: pip install pymbar)
    plot_phase_diagram    -- plotting.py   (needs: pip install matplotlib)
    ASECalculatorAdapter  -- calculators.py (needs: pip install ase, plus
                              whatever EAM/MLIP package you point it at)

So `import snow.regc` always succeeds with only numpy installed; you only
need the extra packages for the specific pieces you actually call.
"""

from .calculators import ASECalculatorAdapter, Calculator, LJCalculator, PairLJCalculator
from .lammps_backend import LammpsCalculator
from .systems import ClusterSystem, LJSystem, ParticleSystem, SlabLJSystem
from .state import ThermoState
from .replica import Replica
from .engine import ReplicaExchangeGCMC
from .pressure import (
    mu_from_pressure,
    mu_grid_from_pressures,
    invert_mu_of_Tp,
    p0_ideal_gas_wavelength,
    p0_reduced_units,
    pressure_from_mu,
)
from .analysis import MBARSurfaceAnalysis
from .plotting import plot_phase_diagram
from .units import (
    default_mass_amu,
    kelvin_to_eV,
    thermal_wavelength_angstrom,
    thermal_wavelength_cubed_angstrom3,
)
from .reservoir import (
    H2_BOND_LENGTH_ANGSTROM,
    H2_MASS_AMU,
    H2_VIBRATIONAL_WAVENUMBER_CM,
    H_MASS_AMU,
    diatomic_dissociation_energy_eV,
    diatomic_gas_mu_eV,
    mu_atomic_from_diatomic_reservoir_eV,
    pressure_from_atomic_mu_reservoir_pascal,
)

__all__ = [
    "Calculator", "LJCalculator", "PairLJCalculator", "ASECalculatorAdapter", "LammpsCalculator",
    "ParticleSystem", "LJSystem", "SlabLJSystem", "ClusterSystem",
    "ThermoState", "Replica", "ReplicaExchangeGCMC",
    "p0_reduced_units", "p0_ideal_gas_wavelength",
    "mu_from_pressure", "pressure_from_mu", "mu_grid_from_pressures", "invert_mu_of_Tp",
    "MBARSurfaceAnalysis", "plot_phase_diagram",
    "kelvin_to_eV", "thermal_wavelength_angstrom", "thermal_wavelength_cubed_angstrom3",
    "default_mass_amu",
    "diatomic_dissociation_energy_eV", "diatomic_gas_mu_eV",
    "mu_atomic_from_diatomic_reservoir_eV", "pressure_from_atomic_mu_reservoir_pascal",
    "H2_BOND_LENGTH_ANGSTROM", "H2_VIBRATIONAL_WAVENUMBER_CM", "H_MASS_AMU", "H2_MASS_AMU",
]

__version__ = "0.1.0"
