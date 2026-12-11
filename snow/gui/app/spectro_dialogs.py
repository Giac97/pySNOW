"""Dialogs of the spectroscopy runs with external codes (snow.gui.core.spectro_tasks): EXAFS with FEFF (xraylarch)
over the frames of a trajectory, XPS core-level shifts and UV/Vis-ECD (LR-TDDFT) with GPAW. They write a run folder and run live in pySNOW
with a Python interpreter that has the package (detected on the Run page)."""

import os
from functools import partial

import numpy as np

from snow.gui.app import theme
from snow.gui.app.code_dialogs import _python_problem, _run_button
from snow.gui.app.execution_page import ExecutionPage
from snow.gui.app.input_widgets import FieldsPage, InputDialog
from snow.gui.core import conformers, regc_tasks, spectro_tasks


def _values(fields, saved):
    values = {f.name: f.default for f in fields}
    values.update({k: v for k, v in (saved or {}).items() if k in values})
    for f in fields:                          # a saved element may not exist in this structure
        if f.kind == "choice" and values[f.name] not in f.choices:
            values[f.name] = f.default
    return values


class ScriptTaskDialog(InputDialog):
    """Settings page, Run page and live run of a Python script (subclasses: fields, files, results)."""

    title = "Spectroscopy"
    code_label = "Script"
    package = ""
    mpi = False           # several MPI processes (GPAW scripts)
    progress = None       # progress(directory): stages of the run for the live panel
    needs_snow = False    # the script imports snow (PYTHONPATH set to pySNOW's source)
    script = ""
    trajectory = ""
    results = ""
    description = ""
    run_description = ""

    def __init__(self, frame, directory, parent=None):
        super().__init__(self.title, frame, directory, parent)
        self.window = parent
        self.fields = self.make_fields()
        self.page = FieldsPage(self.title, self.description, self.fields, _values(self.fields,
                                                                                    self.state.get("settings")),
                               self.changed)
        self.add_page(self.title, self.page)
        self.add_extra_pages()
        self.exec_page = ExecutionPage("python", self.state.get("execution", {}), self.changed, self.run_description,
                                       check=lambda exe: _python_problem(exe, self.package), mpi=self.mpi)
        self.add_page("Run in pySNOW", self.exec_page)
        _run_button(self, "Write the inputs in a new run folder, run them and follow the run live")
        self.add_preview_page()
        self.finish_setup()

    def make_fields(self):
        raise NotImplementedError

    def add_extra_pages(self):
        """Pages between the settings and the execution page (subclasses)."""

    def task_files(self, stop_file="") -> dict:
        raise NotImplementedError

    def generate(self):
        files = self.task_files()
        if len(files) > 12:                         # many FEFF folders: preview the script and the first input
            keep = [n for n in files if not n.startswith("sites/")] + [n for n in files if n.startswith("sites/")][:1]
            return {n: files[n] for n in keep}
        return files

    def update_pages(self):
        self.page.show_relevant()

    def write_files(self, directory, files=None):
        files = self.task_files() if files is None else files
        for name in files:
            os.makedirs(os.path.dirname(os.path.join(directory, name)), exist_ok=True)
        return super().write_files(directory, files)

    def collect_state(self):
        return {"settings": self.page.values(), "execution": self.exec_page.state()}

    def run_live(self):
        from snow.gui.core.ase_run import read_ase_run
        from snow.gui.core.runners import STOP_FILE, LiveOutput, with_mpi
        from snow.gui.app.ase_dialog import _show_results_after
        try:
            files = self.task_files(STOP_FILE)
            exe = self.exec_page.validated()
            threads = str(self.exec_page.threads.value())
            argv, env = with_mpi(exe, [exe.path, "-u", self.script], self.exec_page.ranks.value() if self.mpi else 1,
                                 self.exec_page.threads.value(), gpaw=self.mpi)
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        for old in (self.trajectory, self.results):
            if os.path.exists(os.path.join(directory, old)):
                os.remove(os.path.join(directory, old))
        self.write_files(directory, files)
        self.save_state()
        trajectory = os.path.join(directory, self.trajectory)
        run = LiveOutput(trajectory, partial(read_ase_run, log_path=os.path.join(directory, "run.log")),
                         self.code_label, "ase-run", post=_show_results_after(self.results),
                         progress=self.progress)
        env = {**env, "MKL_NUM_THREADS": threads}
        if self.needs_snow:          # the script imports pySNOW (e.g. snow.regc): its source on the path
            import snow
            root = os.path.dirname(os.path.dirname(os.path.abspath(snow.__file__)))
            env.update(PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""), MPLBACKEND="Agg")
        self.run_request = {"directory": directory, "argv": argv, "env": env,
                            "code": self.code_label,
                            "run": run, "stdout": "run.log"}
        self.accept()


class ExafsDialog(ScriptTaskDialog):
    settings_key = "inputs/exafs"
    title = "EXAFS (FEFF)"
    code_label = "EXAFS"
    package = "larch"
    script = "exafs.py"
    trajectory = "exafs_progress.extxyz"
    results = "exafs.json"
    description = ("χ(k) and |χ(R)| of the absorbing element with FEFF (xraylarch): clusters cut around absorbers "
                   "chosen at random in frames spread over the trajectory (periodic images included), one FEFF run "
                   "each, in parallel, averaged. With MD frames the thermal and structural disorder is in the "
                   "average: no Debye-Waller factor to fit. Install larch from Tools → Install simulation codes and "
                   "tools → xraylarch.")
    run_description = "Run with a Python interpreter that has xraylarch (FEFF); the clusters are shown as they finish."

    progress = staticmethod(spectro_tasks.exafs_progress)

    def make_fields(self):
        return spectro_tasks.exafs_fields(self.frame.species())

    def run_task(self):
        return "exafs"

    def _frames(self):
        window = self.window
        source = getattr(getattr(window, "pipeline", None), "source", None)
        if source is None:
            return [self.frame]

        class Frames:
            n_frames = source.n_frames

            def __call__(self, i):
                return source.get_frame(int(i))
        return Frames()

    def task_files(self, stop_file=""):
        return spectro_tasks.exafs_files(self._frames(), self.page.values(), stop_file)


class XpsDialog(ScriptTaskDialog):
    settings_key = "inputs/xps"
    title = "XPS core-level shifts (GPAW)"
    code_label = "XPS"
    package = "gpaw"
    script = "xps.py"
    trajectory = "xps.extxyz"
    results = "xps.json"
    description = ("Core-level binding energy shifts by ΔSCF with GPAW: the total energy with a core hole on each "
                   "inequivalent atom of the element (core-hole dataset generated on the fly) minus the ground "
                   "state. Shifts are relative to the lowest (absolute binding energies need a reference). Full core "
                   "hole (ionized) for molecules, excited core hole (neutral, screened) for periodic systems and "
                   "metals. One DFT calculation per site: keep the system small.")
    run_description = "Run with a Python interpreter that has GPAW (Tools → Install simulation codes and tools)."

    progress = staticmethod(spectro_tasks.xps_progress)

    def make_fields(self):
        return spectro_tasks.xps_fields(self.frame.species())

    def run_task(self):
        return "xps"

    def task_files(self, stop_file=""):
        from snow.gui.core.gpaw_input import structure_xyz
        from snow.gui.core.qe import StructureOptions
        selected = np.flatnonzero(np.asarray(self.frame.properties.get("Selection", np.zeros(self.frame.n_atoms)))
                                  .astype(bool)).tolist()
        files = spectro_tasks.xps_files(self.frame, self.page.values(), selected, stop_file)
        files["structure.xyz"] = structure_xyz(self.frame, StructureOptions())
        return files


class UvVisDialog(ScriptTaskDialog):
    settings_key = "inputs/uvvis"
    title = "UV/Vis and ECD (GPAW LR-TDDFT)"
    code_label = "UV/Vis"
    package = "gpaw"
    mpi = True
    script = "uvvis.py"
    trajectory = "uvvis.extxyz"
    results = "uvvis.json"
    description = ("Excitation energies, oscillator strengths and rotatory strengths by linear-response TDDFT "
                   "(Casida equation) with GPAW on a real-space grid: UV/Vis absorption and, for chiral molecules, "
                   "electronic circular dichroism. Molecules and clusters only (no periodic boundaries). The cost "
                   "grows quickly with the number of Kohn-Sham transitions: start with a small energy window. "
                   "For large molecules the sTDA-xTB spectra of the xTB properties run are much faster.")
    run_description = ("Run with a Python interpreter that has GPAW (Tools → Install simulation codes and tools); "
                       "several MPI processes go through 'gpaw python'.")

    progress = staticmethod(spectro_tasks.tddft_progress)

    def make_fields(self):
        return spectro_tasks.tddft_fields()

    def run_task(self):
        return "uvvis"

    def task_files(self, stop_file=""):
        from snow.gui.core.gpaw_input import structure_xyz
        from snow.gui.core.qe import StructureOptions
        files = spectro_tasks.tddft_files(self.frame, self.page.values(), stop_file)
        files["structure.xyz"] = structure_xyz(self.frame, StructureOptions())
        return files


class RtTddftDialog(UvVisDialog):
    settings_key = "inputs/rt_tddft"
    title = "UV/Vis and ECD (GPAW real-time TDDFT)"
    code_label = "RT-TDDFT"
    script = "rt_tddft.py"
    trajectory = "rt_tddft.extxyz"
    description = ("Whole UV/Vis absorption and ECD spectrum at once from real-time propagation (GPAW LCAO): a weak "
                   "delta kick along x, y and z, the time-dependent dipole and magnetic moments, and their Fourier "
                   "transforms. The cost grows slowly with the size (good for larger molecules and clusters) but "
                   "with the propagation time: 15 fs (resolution ≈ 0.3 eV) is a good start. Molecules and "
                   "clusters only. A stopped run resumes the kicks already done when started again in the same "
                   "folder.")
    progress = staticmethod(spectro_tasks.rt_tddft_progress)

    def make_fields(self):
        return spectro_tasks.rt_tddft_fields()

    def run_task(self):
        return "rt-tddft"

    def task_files(self, stop_file=""):
        from snow.gui.core.gpaw_input import structure_xyz
        from snow.gui.core.qe import StructureOptions
        files = spectro_tasks.rt_tddft_files(self.frame, self.page.values(), stop_file)
        files["structure.xyz"] = structure_xyz(self.frame, StructureOptions())
        return files


class ExcitedStateDialog(ScriptTaskDialog):
    settings_key = "inputs/excited"
    title = "Excited-state relaxation (GPAW ΔSCF)"
    code_label = "Excited state"
    package = "gpaw"
    mpi = True
    script = "excited.py"
    trajectory = "excited.extxyz"
    results = "excited.json"
    description = ("Geometry of an excited state and the emission: the electron is promoted (HOMO → LUMO by default) "
                   "and kept there by the maximum overlap method (ΔSCF, GPAW LCAO). S1 is the spin-purified "
                   "singlet 2 E(mixed) − E(triplet) (energies and forces), T1 the lowest triplet. Steps: ground "
                   "state (relaxed) → vertical excitation (absorption) → relaxation on the excited surface → "
                   "ground state at the excited geometry (emission): adiabatic energy, Stokes shift and "
                   "reorganization energies. ΔSCF suits the lowest excitations of a given orbital character; "
                   "check the orbitals with an LR-TDDFT run first.")
    run_description = "Run with a Python interpreter that has GPAW (Tools → Install simulation codes and tools)."
    progress = staticmethod(spectro_tasks.excited_progress)

    def make_fields(self):
        return spectro_tasks.excited_fields()

    def run_task(self):
        return "excited"

    def task_files(self, stop_file=""):
        from snow.gui.core.gpaw_input import structure_xyz
        from snow.gui.core.qe import StructureOptions
        files = spectro_tasks.excited_files(self.frame, self.page.values(), stop_file)
        files["structure.xyz"] = structure_xyz(self.frame, StructureOptions())
        return files


class RegcDialog(ScriptTaskDialog):
    settings_key = "inputs/regc"
    title = "Surface phase diagram (replica-exchange GCMC)"
    code_label = "REGC"
    package = "ase"
    script = "run_regc.py"
    trajectory = "trajectories/replica_T0_mu0.xyz"
    results = "regc.json"
    description = ("Coverage of a gas on the slab or nanoparticle shown, as a function of temperature and pressure "
                   "(or chemical potential): replica-exchange grand canonical Monte Carlo on a (T, p) ladder — "
                   "particle insertions/removals, swaps between replicas, MD/HMC/MC diffusion — and MBAR reweighting "
                   "into a smooth phase diagram (Zhou, Scheffler & Ghiringhelli, PRB 100, 174106 (2019); the gcmc_re "
                   "package). Slab: the lowest layers are frozen, the others can relax. Nanoparticle (no "
                   "periodicity): the core is frozen, the outer shells relax, the gas lives in a sphere around it "
                   "and the adsorbed atoms are counted by vertex / edge / facet sites. The gas reservoir is "
                   "referenced with the potential's own molecule. Run 'check only' first. The analysis needs pymbar (Tools → "
                   "Install simulation codes and tools → pymbar); LAMMPS (Python module) makes EAM/ML potentials "
                   "much faster.")
    run_description = ("Run with a Python interpreter that has ASE (and pymbar for the phase diagram, the LAMMPS "
                       "Python module for the LAMMPS potentials). The middle replica is followed in the viewport.")
    progress = staticmethod(regc_tasks.regc_progress)
    needs_snow = True

    def make_fields(self):
        from snow.gui.core.regc_tasks import detect_geometry, regc_fields
        return regc_fields(max(1, (os.cpu_count() or 2) // 2),
                           auto_nanoparticle=detect_geometry(self.frame) == "nanoparticle")

    def run_task(self):
        return "regc"

    def __init__(self, frame, directory, parent=None):
        super().__init__(frame, directory, parent)
        from PySide6.QtWidgets import QPushButton
        from snow.gui.app import icons
        bundle = QPushButton(icons.icon("popout"), "Cluster bundle…")
        bundle.setToolTip("A self-contained folder (inputs, potentials, REGC code, SLURM script) to run on a cluster; "
                          "open its regc.json in pySNOW when it is back")
        bundle.clicked.connect(self.cluster_bundle)
        self.add_button(bundle)

    def cluster_bundle(self):
        import json as _json
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QLineEdit, QMessageBox,
                                       QPlainTextEdit, QSpinBox)
        from snow.gui.core import regc_bundle
        values = self.page.values()
        missing = ([self.pot_page.style_name()] if self._uses_page() and values["auto_fetch"]
                   and self.pot_page.needs_file() else [])
        if missing:
            self.error.setText("⚠ Choose (or fetch) the potential file first: the bundle copies it")
            return
        try:
            files = self.task_files("STOP_SNOW")
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            return
        st = QSettings("pySNOW", "snow-gui")
        try:
            saved = _json.loads(st.value("inputs/regc_bundle", "{}") or "{}")
        except (TypeError, ValueError):
            saved = {}
        dlg = QDialog(self)
        dlg.setWindowTitle("REGC cluster bundle")
        form = QFormLayout(dlg)
        folder = QLineEdit(saved.get("parent", self.directory or os.path.expanduser("~")))
        name = QLineEdit(f"{self.run_label()}_cluster")
        cpus = QSpinBox()
        cpus.setRange(1, 1024)
        cpus.setValue(int(saved.get("cpus", 32)))
        time_limit = QLineEdit(saved.get("time", "24:00:00"))
        python = QLineEdit(saved.get("python", "python"))
        setup = QPlainTextEdit(saved.get("setup", "# module load lammps\n# conda activate regc"))
        setup.setMaximumHeight(70)
        extra = QPlainTextEdit(saved.get("extra", "# --partition=cpu\n# --mem=32G"))
        extra.setMaximumHeight(60)
        form.addRow("Parent folder", folder)
        form.addRow("Bundle name", name)
        form.addRow("CPUs (worker processes)", cpus)
        form.addRow("Time limit", time_limit)
        form.addRow("Python command", python)
        form.addRow("Environment lines", setup)
        form.addRow("Extra #SBATCH options", extra)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        st.setValue("inputs/regc_bundle", _json.dumps({
            "parent": folder.text(), "cpus": cpus.value(), "time": time_limit.text(), "python": python.text(),
            "setup": setup.toPlainText(), "extra": extra.toPlainText()}))
        target = os.path.join(os.path.expanduser(folder.text()), name.text().strip() or "regc_cluster")
        if os.path.exists(target) and os.listdir(target):
            if QMessageBox.question(self, "Cluster bundle", f"{target} is not empty: write into it?") != \
                    QMessageBox.Yes:
                return
        try:
            from snow.gui.app.input_widgets import frame_formula
            text = regc_bundle.write_bundle(
                target, files, cpus=cpus.value(), time_limit=time_limit.text().strip(),
                job_name=(name.text().strip() or "regc")[:30], python=python.text().strip() or "python",
                setup="\n".join(x for x in setup.toPlainText().splitlines() if not x.strip().startswith("#")),
                sbatch_extra="\n".join(x for x in extra.toPlainText().splitlines() if not x.strip().startswith("#")),
                formula=frame_formula(self.frame.elements))
        except Exception as err:
            QMessageBox.critical(self, "Cluster bundle", f"{type(err).__name__}: {err}")
            return
        self.save_state()
        QMessageBox.information(self, "Cluster bundle", f"Written to {target}\n\n{text}")

    def add_extra_pages(self):
        from snow.gui.app.code_dialogs import LammpsPotentialPage
        self.pot_page = LammpsPotentialPage(
            self._elements(), self.state.get("potential", {}), self.changed, exclude=("kim",),
            intro="Potential of the 'LAMMPS pair style' calculator, for the structure's elements and the gas: pick the pair "
                  "style, then search the local files or the potentials folder of the LAMMPS repository (or let "
                  "the run fetch one, 'Fetch a missing potential file automatically').")
        self._pot_row = self.add_page("Interatomic potential", self.pot_page)

    def _elements(self):
        values = self.page.values()
        return regc_tasks.regc_elements(self.frame, values.get("gas", ""))

    def _uses_page(self):
        values = self.page.values()
        return values["calculator"].startswith("LAMMPS") and not regc_tasks._manual(values)

    def update_pages(self):
        super().update_pages()
        if not hasattr(self, "_pot_row"):
            return
        from PySide6.QtGui import QBrush, QColor
        self.pot_page.set_elements(self._elements())
        self.nav.item(self._pot_row).setForeground(QBrush() if self._uses_page() else
                                                   QBrush(QColor(theme.current().muted)))

    def collect_state(self):
        return {**super().collect_state(), "potential": self.pot_page.state()}

    def run_live(self):
        values = self.page.values()
        missing = ([self.pot_page.style_name()] if self._uses_page() and values["auto_fetch"]
                   and self.pot_page.needs_file() else [])
        if not self.fetch_missing(self.pot_page, missing, "interatomic potential"):
            return
        super().run_live()

    def _ase_calc(self):
        import json as _json
        from PySide6.QtCore import QSettings
        from snow.gui.core.ase_run import CALC_FIELDS, calculator_lines
        try:
            shared = _json.loads(QSettings("pySNOW", "snow-gui").value("inputs/ase_shared", "{}") or "{}")
        except (TypeError, ValueError):
            shared = {}
        values = {f.name: f.default for f in CALC_FIELDS}
        values.update(shared.get("calculator") or {})
        return calculator_lines(values, shared.get("custom_code", ""))

    def task_files(self, stop_file=""):
        from snow.gui.core.io import write_frame_xyz
        from snow.gui.core.regc_tasks import regc_files
        import tempfile
        values = self.page.values()
        ase_calc = self._ase_calc() if values["calculator"].startswith("pySNOW") else None
        files = regc_files(self.frame, values, stop_file, ase_calc,
                           self.pot_page.potential() if self._uses_page() else None)
        n_t = len(values["temperatures"].replace(",", " ").split())
        n_y = values["n_p"] if values["reservoir"].startswith("diatomic") else values["n_mu"]
        self.trajectory = f"trajectories/replica_T{n_t // 2}_mu{max(0, n_y - 1)}.xyz"
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "structure.xyz")
            write_frame_xyz(path, self.frame)
            with open(path) as f:
                files["structure.xyz"] = f.read()
        return files


class ConformerSpectraDialog(ScriptTaskDialog):
    settings_key = "inputs/conformers"
    title = "Conformer-averaged UV/Vis and ECD (sTDA-xTB)"
    code_label = "Conformers"
    package = "tblite"
    script = "conformers.py"
    trajectory = "conformers.extxyz"
    results = "conformers.json"
    description = ("Spectra averaged over conformers or MD snapshots: the frames chosen below (after the pipeline) "
                   "are relaxed (or not) with GFN2-xTB, their sTDA-xTB spectra computed, and the spectra averaged "
                   "with Boltzmann weights of the energies (relaxed conformers) or equal weights (MD snapshots, "
                   "already Boltzmann distributed). Temperature, weights and conformers in the average can be "
                   "changed in the results panel. Needs tblite and sTDA-xTB (Tools → Install simulation codes and "
                   "tools).")
    run_description = "Run with a Python interpreter that has tblite (xTB); sTDA-xTB is found in PATH or pySNOW."
    progress = staticmethod(conformers.conformer_progress)

    RANGE = ("first", "last", "every")       # frame range: of this trajectory, not remembered

    def __init__(self, frame, directory, parent=None):
        super().__init__(frame, directory, parent)
        for f in self.fields:
            if f.name in self.RANGE:
                self.page.widgets[f.name].setValue(f.default)

    def collect_state(self):
        state = super().collect_state()
        state["settings"] = {k: v for k, v in state["settings"].items() if k not in self.RANGE}
        return state

    def make_fields(self):
        from snow.gui.core.conformers import conformer_fields
        from snow.gui.core.fields import Field
        n = max(1, getattr(getattr(self.window, "pipeline", None), "n_frames", 1))
        return [Field("first", "int", 0, label="Conformers: from frame", minimum=0, maximum=n - 1),
                Field("last", "int", n - 1, label="to frame", minimum=0, maximum=n - 1),
                Field("every", "int", 1, label="every", minimum=1, maximum=max(1, n))] + conformer_fields()

    def run_task(self):
        return "conformers"

    def _frames(self):
        values = self.page.values()
        window = self.window
        if getattr(window, "pipeline", None) is None or window.pipeline.source is None:
            return [self.frame], ["current"]
        indices = list(range(int(values["first"]), int(values["last"]) + 1, max(1, int(values["every"]))))
        if len(indices) > 500:
            raise ValueError(f"{len(indices)} conformers: choose fewer frames (every …)")
        mods = window.pipeline.snapshot()
        return [window.pipeline.evaluate(i, mods)[0] for i in indices], [f"frame {i}" for i in indices]

    def task_files(self, stop_file=""):
        from snow.gui.core.conformers import conformer_files
        frames, labels = self._frames()
        settings = {k: v for k, v in self.page.values().items() if k not in ("first", "last", "every")}
        return conformer_files(frames, labels, settings, stop_file)


__all__ = ["ExafsDialog", "XpsDialog", "UvVisDialog", "RtTddftDialog", "ConformerSpectraDialog", "ExcitedStateDialog",
           "RegcDialog"]
