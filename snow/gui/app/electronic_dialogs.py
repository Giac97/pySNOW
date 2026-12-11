"""Dialogs of the GPAW electronic structure runs (snow.gui.core.electronic_tasks): STM images (Tersoff-Hamann), fat
bands with band unfolding, Bader charges of the all-electron density. They write a run folder and run live in
pySNOW like the spectroscopy runs; the Quantum ESPRESSO versions are tasks of the QE tasks dialog."""

from snow.gui.app.spectro_dialogs import ScriptTaskDialog
from snow.gui.core import electronic_tasks as E


class _GpawTaskDialog(ScriptTaskDialog):
    package = "gpaw"
    mpi = True
    run_description = ("Run with a Python interpreter that has GPAW (Tools → Install simulation codes and tools); "
                       "several MPI processes go through 'gpaw python'.")
    files = None          # electronic_tasks function writing {file: text}

    def task_files(self, stop_file=""):
        from snow.gui.core.gpaw_input import structure_xyz
        from snow.gui.core.qe import StructureOptions
        files = type(self).files(self.frame, self.page.values(), stop_file)
        files["structure.xyz"] = structure_xyz(self.frame, StructureOptions())
        return files


class StmDialog(_GpawTaskDialog):
    settings_key = "inputs/stm"
    title = "STM images (GPAW, Tersoff-Hamann)"
    code_label = "STM"
    script = "stm.py"
    trajectory = "stm.extxyz"
    results = "stm.json"
    description = ("Simulated STM images of the surface shown in the Tersoff-Hamann approximation: the current is "
                   "proportional to the local density of states at the tip, integrated between the Fermi level "
                   "and the sample bias (occupied states for a negative bias, empty states for a positive one). "
                   "The run computes the ground state and one LDOS grid per bias; the results panel makes "
                   "constant-height and constant-current images, line profiles and periodic repetitions from "
                   "them. Use a slab with enough vacuum (≥ 8 Å) above the surface, plane waves for a correct decay "
                   "of the LDOS into the vacuum.")
    progress = staticmethod(E.stm_progress)
    files = staticmethod(E.stm_files)

    def make_fields(self):
        return E.stm_fields()

    def run_task(self):
        return "stm"


class FatBandsDialog(_GpawTaskDialog):
    settings_key = "inputs/fatbands"
    title = "Fat bands and band unfolding (GPAW)"
    code_label = "Fat bands"
    script = "fatbands.py"
    trajectory = "fatbands.extxyz"
    results = "fatbands.json"
    description = ("Band structure along the high-symmetry path with the weight of every atomic orbital (atom, l) "
                   "in every state (bound PAW projectors, the weights of GPAW's projected DOS): fat bands colored "
                   "or sized by element, orbital or the atoms selected. For a supercell (defect, alloy, "
                   "reconstruction) the bands can also be unfolded onto the primitive cell (spectral weights, "
                   "Popescu-Zunger; plane waves), the primitive cell found from the translations of the structure "
                   "or given as a supercell matrix.")
    progress = staticmethod(E.fatbands_progress)
    files = staticmethod(E.fatbands_files)

    def make_fields(self):
        return E.fatbands_fields()

    def run_task(self):
        return "fatbands"


class BaderDialog(_GpawTaskDialog):
    settings_key = "inputs/bader_gpaw"
    title = "Bader charges (GPAW all-electron density)"
    code_label = "Bader"
    script = "bader.py"
    trajectory = "bader.extxyz"
    results = "bader.json"
    needs_snow = True
    description = ("Atomic charges from the all-electron density with the frozen cores (GPAW), partitioned into "
                   "Bader basins (zero-flux surfaces of the density): charge = Z − electrons in the basin. The "
                   "bader program of the Henkelman group is used when installed, otherwise pySNOW's on-grid "
                   "steepest-ascent partition (a few 0.01 e of grid bias). The density is also written as "
                   "density.cube (open it for isosurfaces, or the 'Bader charges' modifier). The charges color "
                   "the atoms from the results panel.")
    progress = staticmethod(E.bader_progress)
    files = staticmethod(E.bader_files)

    def make_fields(self):
        return E.bader_fields()

    def run_task(self):
        return "bader"


__all__ = ["StmDialog", "FatBandsDialog", "BaderDialog"]
