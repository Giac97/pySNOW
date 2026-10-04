"""Code-independent description of a simulation run (ionic steps of a relaxation or MD, or a single point).

Readers of the outputs of pw.x, SIESTA, GPAW and LAMMPS fill a `RunOutput`; the GUI shows any of them in the
same way (trajectory of the steps, energy/force/SCF plots). Units: eV, eV/Å, Å, kbar.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

@dataclass
class RunStep:
    elements: list
    positions: np.ndarray
    cell: Optional[np.ndarray]
    fixed: Optional[np.ndarray] = None
    energy: Optional[float] = None          # eV
    forces: Optional[np.ndarray] = None      # eV/Å
    total_force: Optional[float] = None      # eV/Å, as printed by pw.x
    stress: Optional[np.ndarray] = None      # kbar
    pressure: Optional[float] = None         # kbar
    magnetization: Optional[float] = None    # Bohr mag / cell
    abs_magnetization: Optional[float] = None
    fermi: Optional[float] = None            # eV
    scf_energies: list = field(default_factory=list)   # eV, one per SCF iteration
    scf_accuracy: list = field(default_factory=list)   # eV, estimated accuracy per iteration
    scf_converged: Optional[bool] = None
    temperature: Optional[float] = None      # K (md)
    ekin_etot: Optional[float] = None        # eV (md, conserved quantity)
    time: Optional[float] = None             # ps (md)
    max_force_value: Optional[float] = None  # when only the maximum force is printed (e.g. SIESTA)
    extra: dict = field(default_factory=dict)  # other per-step quantities (e.g. LAMMPS thermo columns)

    @property
    def n_scf(self):
        return len(self.scf_accuracy)

    def max_force(self):
        """Largest force on the atoms that are free to move (eV/Å)."""
        if self.forces is None:
            return self.max_force_value
        norms = np.linalg.norm(self.forces, axis=1)
        if self.fixed is not None and (~self.fixed).any():
            norms = norms[~self.fixed]
        return float(norms.max()) if len(norms) else 0.0


@dataclass
class RunOutput:
    steps: list
    calculation: str = "scf"
    version: str = ""
    status: str = "running"           # 'running', 'done', 'error'
    messages: list = field(default_factory=list)
    error: str = ""
    wall_time: str = ""
    pending_scf: list = field(default_factory=list)  # (energy, accuracy) of an SCF still running
    code: str = "pw.x"
    pbc: Optional[tuple] = None                     # periodic directions, when the code reports them
    series: dict = field(default_factory=dict)      # {name: (x, y)} full resolution series (LAMMPS thermo)
    extra_files: list = field(default_factory=list)  # files read besides the main one
    scf_label: str = "Estimated accuracy (eV)"     # meaning of RunStep.scf_accuracy for this code

    @property
    def converged(self):
        return any("converged" in m.lower() and "not" not in m.lower() for m in self.messages)


