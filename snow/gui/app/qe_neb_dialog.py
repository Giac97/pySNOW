"""Nudged elastic band with Quantum ESPRESSO (neb.x): the pages of the pw.x dialog for the electronic settings plus a
NEB page (end points and intermediate images from the trajectory or a file, number of images, climbing image,
optimizer, convergence). The band is followed live (energy profile, largest force) and the barrier is shown at the
end in the NEB results panel."""

import json
import os

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidgetItem,
                               QPushButton, QSpinBox, QWidget)

from snow.electronic import qe_neb as N
from snow.gui.app import icons, theme
from snow.gui.app.input_widgets import FieldsPage, page_frame
from snow.gui.app.qe_dialog import QEInputDialog
from snow.gui.core import qe
from snow.gui.core.fields import Field

STATE_KEY = "qe/neb"
FIELDS = [
    Field("num_of_images", "int", 7, label="Images (with the end points)", minimum=3, maximum=100),
    Field("CI_scheme", "choice", "auto", choices=["auto", "no-CI", "manual"], label="Climbing image",
          tooltip="auto: the highest image climbs to the saddle point once the band is roughly converged"),
    Field("opt_scheme", "choice", "broyden", choices=["broyden", "broyden2", "quick-min", "sd", "langevin"],
          label="Optimizer"),
    Field("nstep_path", "int", 100, label="Maximum iterations", minimum=1, maximum=10000),
    Field("path_thr", "float", 0.05, label="Convergence: largest force (eV/Å)", minimum=0.001, maximum=2.0),
    Field("k_max", "float", 0.3, label="Spring constant max (a.u.)", minimum=0.01, maximum=5.0),
    Field("k_min", "float", 0.2, label="Spring constant min (a.u.)", minimum=0.01, maximum=5.0),
]


class QENebDialog(QEInputDialog):
    single_pw_run = False

    def __init__(self, frame, directory, parent=None):
        self._neb_ready = False
        self.window_ = parent
        super().__init__(frame, directory, parent)
        self.setWindowTitle("Quantum ESPRESSO nudged elastic band (neb.x)")
        try:
            saved = json.loads(QSettings("pySNOW", "snow-gui").value(STATE_KEY, "{}"))
        except (TypeError, ValueError):
            saved = {}
        page, layout = page_frame(
            "NEB", "Minimum energy path between the structure shown (first image) and a final one. Intermediate "
            "images are interpolated by neb.x, or taken from the frames of the trajectory between the two. The "
            "electronic settings of the other pages are used for every image; fixed atoms (CELL & POSITIONS → fix "
            "the selected atoms) stay fixed along the path.")
        form = QFormLayout()
        layout.addLayout(form)
        pipeline = getattr(parent, "pipeline", None)
        n = pipeline.n_frames if pipeline is not None and pipeline.source is not None else 1
        self.n_frames = n
        self.first = QSpinBox()
        self.first.setRange(0, max(0, n - 1))
        self.first.setValue(getattr(parent, "current_frame_index", 0) or 0)
        self.final_mode = QComboBox()
        self.final_mode.addItems(["frame of this trajectory", "structure file"])
        self.final_frame = QSpinBox()
        self.final_frame.setRange(0, max(0, n - 1))
        self.final_frame.setValue(n - 1)
        self.final_file = QLineEdit(saved.get("final_file", ""))
        browse = QPushButton(icons.icon("open"), "")
        browse.clicked.connect(self._browse)
        self.intermediate = QComboBox()
        self.intermediate.addItems(["interpolated by neb.x", "frames of the trajectory in between"])
        form.addRow("First image: frame", self.first)
        form.addRow("Final image from", self.final_mode)
        form.addRow("Final frame", self.final_frame)
        row = QHBoxLayout()
        row.addWidget(self.final_file, 1)
        row.addWidget(browse)
        self.file_row = QWidget()
        row.setContentsMargins(0, 0, 0, 0)
        self.file_row.setLayout(row)
        form.addRow("Final structure file", self.file_row)
        form.addRow("Intermediate images", self.intermediate)
        values = {f.name: f.default for f in FIELDS}
        values.update({k: v for k, v in saved.get("path", {}).items() if k in values})
        self.path_page = FieldsPage("Path", "", FIELDS, values, self._changed)
        layout.addWidget(self.path_page)
        self.neb_info = QLabel()
        self.neb_info.setWordWrap(True)
        self.neb_info.setProperty("muted", True)
        layout.addWidget(self.neb_info)
        index = next(i for i in range(self.nav.count()) if self.nav.item(i).text() == "Run in pySNOW")
        self.nav.insertItem(index, QListWidgetItem("NEB"))
        self.stack.insertWidget(index, page)
        for w in (self.first, self.final_frame):
            w.valueChanged.connect(self._changed)
        for w in (self.final_mode, self.intermediate):
            w.currentTextChanged.connect(self._changed)
        self.final_file.editingFinished.connect(self._changed)
        if n < 2:
            self.final_mode.setCurrentIndex(1)
        self.nav.setCurrentRow(index)
        self._neb_ready = True
        self._changed()

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Final structure", self.directory)
        if path:
            self.final_file.setText(path)
            self._changed()

    def images(self):
        """Frames of the images given to neb.x (first, intermediates, last)."""
        w = self.window_
        pipeline = w.pipeline
        first = pipeline.evaluate(self.first.value())[0] if self.n_frames > 1 else self.frame
        if self.final_mode.currentIndex() == 0:
            if self.n_frames < 2:
                raise ValueError("The trajectory has one frame: choose a structure file for the final image")
            last_index = self.final_frame.value()
            if last_index == self.first.value():
                raise ValueError("The first and the final frames are the same")
            last = pipeline.evaluate(last_index)[0]
        else:
            path = self.final_file.text().strip()
            if not path or not os.path.isfile(path):
                raise ValueError("Choose the file of the final structure")
            from snow.gui.core.io import open_source
            source = open_source(path)
            last = source.get_frame(source.n_frames - 1)
            last_index = None
        frames = [first]
        if self.intermediate.currentIndex() == 1 and last_index is not None:
            a, b = sorted((self.first.value(), last_index))
            inner = list(range(a + 1, b))
            want = max(0, self.path_page.values()["num_of_images"] - 2)
            if inner and want:
                picks = np.unique(np.linspace(0, len(inner) - 1, min(want, len(inner))).round().astype(int))
                frames += [pipeline.evaluate(inner[i])[0] for i in picks]
        frames.append(last)
        for f in frames[1:]:
            if f.n_atoms != first.n_atoms or not np.array_equal(f.elements, first.elements):
                raise ValueError("The images must have the same atoms in the same order")
        return frames

    def build(self, absolute_pseudo_dir=False):
        values = self.values()
        values["CONTROL"]["calculation"] = "scf"
        if absolute_pseudo_dir:
            values["CONTROL"]["pseudo_dir"] = self.pseudo_dir()
        texts = [qe.pw_input(f, values, self.species_page.species(), self.structure_page.options(),
                             self.kpoints_page.kpoints(), self.extra(), self.initial()) for f in self.images()]
        return N.neb_input(texts, self.path_page.values()), len(texts)

    def run_label(self):
        from snow.gui.app.input_widgets import frame_formula
        return f"{frame_formula(self.frame.elements)}_qe-neb"

    def _changed(self, *args):
        super()._changed(*args)
        if not getattr(self, "_neb_ready", False) or self._loading:
            return
        self.final_frame.setEnabled(self.final_mode.currentIndex() == 0)
        self.file_row.setEnabled(self.final_mode.currentIndex() == 1)
        self.intermediate.setEnabled(self.final_mode.currentIndex() == 0)
        self.path_page.show_relevant()
        try:
            text, n_given = self.build()
        except Exception as err:
            self.neb_info.setText(f"⚠ {err}")
            theme.set_status(self.neb_info, "danger")
            return
        self.text.setPlainText(text)
        theme.set_status(self.neb_info)
        n = self.path_page.values()["num_of_images"]
        self.neb_info.setText(f"{n_given} image(s) given, {n} in the band; every iteration runs {n - 2} scf "
                              "calculations (the end points are computed once).")

    def _save_state(self):
        super()._save_state()
        if getattr(self, "_neb_ready", False):
            QSettings("pySNOW", "snow-gui").setValue(STATE_KEY, json.dumps(
                {"path": self.path_page.values(), "final_file": self.final_file.text()}))

    def run_live(self):
        from functools import partial
        from dataclasses import replace
        import shutil
        from snow.gui.core.runners import LiveOutput, with_mpi
        self._changed()
        if not self.checks_allow_run():
            return
        try:
            text, _ = self.build(absolute_pseudo_dir=True)
            exe = self.exec_page.validated()
            local = os.path.join(os.path.dirname(exe.path), "neb.x")
            path = local if os.path.isfile(local) else shutil.which("neb.x")
            if not path:
                raise ValueError("neb.x not found next to pw.x or in PATH")
            argv, env = with_mpi(replace(exe, path=path, code="neb.x"), [path, "-inp", "neb.in"],
                                 self.exec_page.ranks.value(), self.exec_page.threads.value())
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        if not self._fetch_missing():
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        with open(os.path.join(directory, "neb.in"), "w") as f:
            f.write(text)
        self._save_state()
        prefix = self.values()["CONTROL"]["prefix"] or "pwscf"
        cell, _pos, periodic = qe.build_cell(self.frame, self.structure_page.options())
        xyz = os.path.join(directory, f"{prefix}.xyz")

        def post(window, run=None):
            path = N.finish(directory, prefix, cell, periodic)
            if path:
                window.show_results(path)

        run = LiveOutput(xyz, partial(N.read_neb_run, cell=cell), "neb.x", "qe-neb", replaces_steps=True, post=post,
                         progress=N.neb_progress)
        self.run_request = {"directory": directory, "argv": argv, "env": env, "code": "QE NEB", "run": run,
                            "stdout": "neb.out"}
        self.accept()


__all__ = ["QENebDialog"]
