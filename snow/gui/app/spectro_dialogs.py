"""Dialogs of the spectroscopy runs with external codes (snow.gui.core.spectro_tasks): EXAFS with FEFF (xraylarch)
over the frames of a trajectory, XPS core-level shifts with GPAW. Both write a run folder and run live in pySNOW
with a Python interpreter that has the package (detected on the Run page)."""

import os
from functools import partial

import numpy as np

from snow.gui.app import theme
from snow.gui.app.code_dialogs import _python_problem, _run_button
from snow.gui.app.execution_page import ExecutionPage
from snow.gui.app.input_widgets import FieldsPage, InputDialog
from snow.gui.core import spectro_tasks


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
        self.exec_page = ExecutionPage("python", self.state.get("execution", {}), self.changed, self.run_description,
                                       check=lambda exe: _python_problem(exe, self.package), mpi=False)
        self.add_page("Run in pySNOW", self.exec_page)
        _run_button(self, "Write the inputs in a new run folder, run them and follow the run live")
        self.add_preview_page()
        self.finish_setup()

    def make_fields(self):
        raise NotImplementedError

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
        from snow.gui.core.runners import STOP_FILE, LiveOutput
        from snow.gui.app.ase_dialog import _show_results_after
        try:
            files = self.task_files(STOP_FILE)
            exe = self.exec_page.validated()
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            self.error.setStyleSheet(f"color: {theme.current().danger};")
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        for old in (self.trajectory, self.results):
            if os.path.exists(os.path.join(directory, old)):
                os.remove(os.path.join(directory, old))
        self.write_files(directory, files)
        self.save_state()
        threads = str(self.exec_page.threads.value())
        trajectory = os.path.join(directory, self.trajectory)
        run = LiveOutput(trajectory, partial(read_ase_run, log_path=os.path.join(directory, "run.log")),
                         self.code_label, "ase-run", post=_show_results_after(self.results))
        self.run_request = {"directory": directory, "argv": [exe.path, "-u", self.script],
                            "env": {"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}, "code": self.code_label,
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


__all__ = ["ExafsDialog", "XpsDialog"]
