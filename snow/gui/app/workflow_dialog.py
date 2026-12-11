"""Electronic structure workflow dialog: the pages of the pw.x input dialog (cutoffs, pseudopotentials, k-points,
magnetism, execution) plus a Workflow page; runs (relax) → scf → nscf → projwfc.x → bands live and shows the DOS
and the band structure at the end."""

import json
import os
import shutil
import sys
from dataclasses import asdict, replace

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QLabel, QLineEdit, QListWidgetItem)

from snow.electronic import workflow as W
from snow.gui.app import theme
from snow.gui.app.input_widgets import page_frame
from snow.gui.app.qe_dialog import QEInputDialog
from snow.gui.core import qe

STATE_KEY = "qe/workflow"


def _spin(lo, hi, value, step, decimals):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    return w


class ElectronicWorkflowDialog(QEInputDialog):
    single_pw_run = False

    def __init__(self, frame, directory, parent=None):
        self._wf_ready = False
        super().__init__(frame, directory, parent)
        self.setWindowTitle("Electronic structure workflow (Quantum ESPRESSO: DOS and bands)")
        try:
            st = json.loads(QSettings("pySNOW", "snow-gui").value(STATE_KEY, "{}"))
        except (TypeError, ValueError):
            st = {}
        s = W.WorkflowSettings(**{k: v for k, v in st.items() if k in W.WorkflowSettings.__dataclass_fields__})
        periodic = frame.box is not None and any(frame.pbc)
        page, layout = page_frame(
            "Workflow", "From the structure on screen to the density of states and the band structure. The "
            "settings of the other pages (cutoffs, pseudopotentials, smearing, spin, scf k-points) are used by every "
            "step; 'calculation' of &CONTROL is set by the workflow. Steps: optional relaxation (the relaxed "
            "structure is used by the next steps) → scf → nscf on a denser k-grid → projwfc.x (total and projected "
            "DOS) → bands along the standard high-symmetry path of the lattice (ASE; 2D path for slabs). The number "
            "of bands of the nscf and bands runs is the number of occupied bands × factor + 4.")
        form = QFormLayout()
        layout.addLayout(form)
        self.wf_relax = QComboBox()
        self.wf_relax.addItems(["none", "relax", "vc-relax"])
        self.wf_relax.setCurrentText(s.relax)
        form.addRow("Relax first", self.wf_relax)
        self.wf_dos = QCheckBox("Density of states (nscf + projwfc.x)")
        self.wf_dos.setChecked(s.dos)
        form.addRow(self.wf_dos)
        self.wf_spacing = _spin(0.02, 2.0, s.nscf_spacing, 0.01, 3)
        self.wf_spacing.setToolTip("k-point spacing of the nscf grid (1/Å, with 2π): smaller = denser")
        form.addRow("nscf k-spacing (1/Å)", self.wf_spacing)
        self.wf_broadening = _spin(0.001, 2.0, s.dos_broadening, 0.01, 3)
        form.addRow("DOS broadening (eV)", self.wf_broadening)
        self.wf_step = _spin(0.001, 0.5, s.dos_step, 0.005, 3)
        form.addRow("DOS energy step (eV)", self.wf_step)
        self.wf_bands = QCheckBox("Band structure")
        self.wf_bands.setChecked(s.bands and periodic)
        self.wf_bands.setEnabled(periodic)
        form.addRow(self.wf_bands)
        self.wf_path = QLineEdit(s.path)
        self.wf_path.setPlaceholderText("standard path of the lattice, e.g. GXWKGLUWLK,UX")
        self.wf_path.setToolTip("Special points of ASE's notation (G = Γ); a comma separates disconnected segments")
        form.addRow("Band path", self.wf_path)
        self.wf_density = _spin(2, 500, s.band_density, 5, 1)
        form.addRow("k-points per 1/Å along the path", self.wf_density)
        self.wf_factor = _spin(1.0, 5.0, s.band_factor, 0.1, 2)
        form.addRow("Empty bands factor", self.wf_factor)
        self.wf_info = QLabel()
        self.wf_info.setWordWrap(True)
        self.wf_info.setProperty("muted", True)
        layout.addWidget(self.wf_info)
        layout.addStretch(1)
        # the Workflow page goes before "Run in pySNOW"
        index = next(i for i in range(self.nav.count()) if self.nav.item(i).text() == "Run in pySNOW")
        item = QListWidgetItem("Workflow")
        item.setToolTip("Steps of the DOS and band structure workflow")
        self.nav.insertItem(index, item)
        self.stack.insertWidget(index, page)
        for w in (self.wf_relax,):
            w.currentTextChanged.connect(self._changed)
        for w in (self.wf_dos, self.wf_bands):
            w.toggled.connect(self._changed)
        for w in (self.wf_spacing, self.wf_broadening, self.wf_step, self.wf_density, self.wf_factor):
            w.valueChanged.connect(self._changed)
        self.wf_path.editingFinished.connect(self._changed)
        self.nav.setCurrentRow(index)
        self._wf_ready = True
        self._changed()

    def check_tasks(self):
        """projwfc.x (the DOS) needs atomic wavefunctions in the pseudopotentials."""
        if getattr(self, "_wf_ready", False) and self.wf_dos.isChecked():
            return ("projwfc",)
        return ()

    def run_label(self):
        from snow.gui.app.input_widgets import frame_formula
        if not getattr(self, "_wf_ready", False):       # called by the pw.x dialog before the Workflow page exists
            return super().run_label()
        steps = ["relax"] if self.wf_relax.currentText() != "none" else []
        steps += ["dos"] if self.wf_dos.isChecked() else []
        steps += ["bands"] if self.wf_bands.isChecked() else []
        return f"{frame_formula(self.frame.elements)}_{'-'.join(steps) or 'scf'}"

    def wf_settings(self):
        return W.WorkflowSettings(relax=self.wf_relax.currentText(), dos=self.wf_dos.isChecked(),
                                  bands=self.wf_bands.isChecked(), nscf_spacing=self.wf_spacing.value(),
                                  band_factor=self.wf_factor.value(), dos_step=self.wf_step.value(),
                                  dos_broadening=self.wf_broadening.value(), path=self.wf_path.text().strip(),
                                  band_density=self.wf_density.value())

    def workflow(self, absolute_pseudo_dir=False):
        values = self.values()
        if absolute_pseudo_dir:
            values["CONTROL"]["pseudo_dir"] = self.pseudo_dir()
        return W.workflow_inputs(self.frame, values, self.species_page.species(), self.structure_page.options(),
                                 self.kpoints_page.kpoints(), self.extra(), self.initial(), self.wf_settings())

    def _changed(self, *args):
        super()._changed(*args)
        if not getattr(self, "_wf_ready", False) or self._loading:
            return
        try:
            files, steps, info = self.workflow()
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        self.text.setPlainText("\n".join(f"! ===== {name} =====\n{text}" for name, text in files.items()))
        cell, _pos, periodic = qe.build_cell(self.frame, self.structure_page.options())
        nscf = replace(self.kpoints_page.kpoints(), mode="spacing", spacing=self.wf_spacing.value())
        _mode, grid = nscf.resolve(cell, self.frame.n_atoms, periodic)
        text = "Steps: " + " → ".join(s["name"] for s in steps) + "."
        if self.wf_dos.isChecked():
            text += f" nscf grid {' × '.join(map(str, grid or [1, 1, 1]))}."
        if info["path"]:
            n_k = files[f"{info['prefix']}.bands.pwi"].split("K_POINTS crystal\n")[1].split()[0]
            labels = [info["labels"][k] for k in sorted(info["labels"], key=int)]
            text += (f" Band path {info['path']} ({info['lattice']} lattice), {n_k} k-points: "
                     + " ".join(labels) + ".")
        elif self.wf_bands.isChecked():
            text += " No band structure for a non-periodic structure."
        self.wf_info.setText(text)

    def _save_state(self):
        super()._save_state()
        if getattr(self, "_wf_ready", False):
            QSettings("pySNOW", "snow-gui").setValue(STATE_KEY, json.dumps(asdict(self.wf_settings())))

    def run_live(self):
        from snow.gui.core.runners import STOP_FILE, with_mpi
        self._changed()
        try:
            files, steps, info = self.workflow(absolute_pseudo_dir=True)
            exe = self.exec_page.validated()
            ranks, threads = self.exec_page.ranks.value(), self.exec_page.threads.value()
            pw_argv, env = with_mpi(exe, [exe.path, "-in", "{input}"], ranks, threads)
            commands = {"pw.x": pw_argv}
            if any(s["program"] == "projwfc.x" for s in steps):
                local = os.path.join(os.path.dirname(exe.path), "projwfc.x")
                projwfc = local if os.path.isfile(local) else shutil.which("projwfc.x")
                if not projwfc:
                    raise ValueError("projwfc.x not found next to pw.x or in PATH (needed for the DOS)")
                commands["projwfc.x"], _ = with_mpi(replace(exe, path=projwfc, code="projwfc.x"),
                                                    [projwfc, "-in", "{input}"], ranks, threads)
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        missing = [sp.pseudo for sp in self.species_page.species()
                   if not os.path.isfile(os.path.join(self.pseudo_dir(), sp.pseudo))]
        if missing:
            self.error.setText(f"⚠ Pseudopotentials not found in pseudo_dir: {', '.join(missing)}")
            theme.set_status(self.error, "danger")
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        config = dict(info, steps=steps, band_factor=self.wf_factor.value(), stop_file=STOP_FILE,
                      commands=commands)
        start_workflow(self, directory, files, config, env, "QE workflow")


def start_workflow(dialog, directory, files, config, env, code):
    """Write the inputs `files`, workflow_config.json (`config`, with its "steps") and the driver script of a
    workflow (snow.electronic.workflow) in `directory`, remove the outputs of a previous run there, and request its
    live run from `dialog` (its run_request; the dialog is accepted)."""
    from snow.electronic.qe_tasks import workflow_progress
    from snow.gui.app.ase_dialog import _show_results_after
    from snow.gui.core.qe_output import read_pw_output
    from snow.gui.core.runners import LiveOutput
    steps = config["steps"]
    for name, text in files.items():
        with open(os.path.join(directory, name), "w") as f:
            f.write(text)
    with open(os.path.join(directory, "workflow_config.json"), "w") as f:
        json.dump(config, f, indent=1)
    with open(os.path.join(directory, "workflow.py"), "w") as f:
        f.write(W.driver_script())
    for old in ["workflow.json"] + [s["output"] for s in steps]:
        if os.path.exists(os.path.join(directory, old)):
            os.remove(os.path.join(directory, old))
    dialog._save_state()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(W.__file__))))
    env = dict(env, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    first = os.path.join(directory, steps[0]["output"])
    run = LiveOutput(first, read_pw_output, code, "qe-out", post=_show_results_after("workflow.json"),
                     progress=workflow_progress)
    dialog.run_request = {"directory": directory, "argv": [sys.executable, "-u", "workflow.py"], "env": env,
                          "code": code, "run": run, "stdout": "workflow.log"}
    dialog.accept()
