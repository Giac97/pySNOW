"""Convergence test dialog (pw.x): the pages of the pw.x dialog plus a Convergence page; runs the scan live and
shows the energy, force and pressure differences with the suggested value."""

import json
import os
import sys
from dataclasses import asdict

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QLabel, QLineEdit, QListWidgetItem

from snow.electronic import convergence as C
from snow.gui.app import theme
from snow.gui.app.input_widgets import frame_formula, page_frame
from snow.gui.app.qe_dialog import QEInputDialog

STATE_KEY = "qe/convergence"
DEFAULT_VALUES = {"ecutwfc": "25:60:5", "kpoints": "0.5 0.4 0.3 0.25 0.2 0.15 0.12",
                  "degauss": "0.04 0.03 0.02 0.01 0.005"}


def _spin(lo, hi, value, step, decimals, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    return w


class ConvergenceDialog(QEInputDialog):
    def __init__(self, frame, directory, parent=None):
        self._scan_ready = False
        super().__init__(frame, directory, parent)
        self.setWindowTitle("Convergence test (Quantum ESPRESSO)")
        try:
            st = json.loads(QSettings("pySNOW", "snow-gui").value(STATE_KEY, "{}"))
        except (TypeError, ValueError):
            st = {}
        page, layout = page_frame(
            "Convergence", "Independent scf runs for a list of values of one parameter, all the other settings "
            "from the other pages. The total energy per atom, the largest force and the pressure are compared with "
            "the most converged run; the suggested value is the smallest one within all the tolerances (for all "
            "the larger values too). Typical targets: 1 meV/atom, 10 meV/Å, 1 kbar.")
        form = QFormLayout()
        layout.addLayout(form)
        self.sc_param = QComboBox()
        self.sc_param.addItem("Plane-wave cutoff ecutwfc (Ry)", "ecutwfc")
        self.sc_param.addItem("k-point spacing (1/Å, with 2π)", "kpoints")
        self.sc_param.addItem("Smearing degauss (Ry)", "degauss")
        self.sc_param.setCurrentIndex(max(0, self.sc_param.findData(st.get("parameter", "ecutwfc"))))
        form.addRow("Parameter", self.sc_param)
        self.sc_values = QLineEdit(st.get("values_text", DEFAULT_VALUES[self.sc_param.currentData()]))
        self.sc_values.setToolTip("start:stop:step or a list of values")
        form.addRow("Values", self.sc_values)
        self.sc_dual = _spin(1, 20, st.get("dual", 8.0), 1, 1)
        self.sc_dual.setToolTip("ecutrho = dual × ecutwfc: 8-12 for ultrasoft/PAW, 4 for norm-conserving")
        form.addRow("ecutrho / ecutwfc", self.sc_dual)
        self.sc_e = _spin(0.01, 1000, st.get("energy_tol", 1.0), 0.5, 2, " meV/atom")
        self.sc_f = _spin(0, 10000, st.get("force_tol", 10.0), 5, 1, " meV/Å")
        self.sc_p = _spin(0, 10000, st.get("pressure_tol", 1.0), 0.5, 2, " kbar")
        self.sc_f.setSpecialValueText("not checked")
        self.sc_p.setSpecialValueText("not checked")
        form.addRow("Energy tolerance", self.sc_e)
        form.addRow("Force tolerance", self.sc_f)
        form.addRow("Pressure tolerance", self.sc_p)
        self.sc_info = QLabel()
        self.sc_info.setWordWrap(True)
        self.sc_info.setProperty("muted", True)
        layout.addWidget(self.sc_info)
        layout.addStretch(1)
        index = next(i for i in range(self.nav.count()) if self.nav.item(i).text() == "Run in pySNOW")
        self.nav.insertItem(index, QListWidgetItem("Convergence"))
        self.stack.insertWidget(index, page)
        self.sc_param.currentIndexChanged.connect(self._param_changed)
        self.sc_values.editingFinished.connect(self._changed)
        for w in (self.sc_dual, self.sc_e, self.sc_f, self.sc_p):
            w.valueChanged.connect(self._changed)
        self.nav.setCurrentRow(index)
        self._scan_ready = True
        self._changed()

    def _param_changed(self, *args):
        self.sc_values.setText(DEFAULT_VALUES[self.sc_param.currentData()])
        self.sc_dual.setEnabled(self.sc_param.currentData() == "ecutwfc")
        self._changed()

    def scan(self):
        p = self.sc_param.currentData()
        return C.ScanSettings(p, C.parse_values(self.sc_values.text(), p), self.sc_dual.value(), self.sc_e.value(),
                              self.sc_f.value(), self.sc_p.value())

    def scan_files(self, absolute=False):
        values = self.values()
        if absolute:
            values["CONTROL"]["pseudo_dir"] = self.pseudo_dir()
        return C.scan_inputs(self.frame, values, self.species_page.species(), self.structure_page.options(),
                             self.kpoints_page.kpoints(), self.extra(), self.initial(), self.scan())

    def run_label(self):
        return f"{frame_formula(self.frame.elements)}_conv-{self.sc_param.currentData()}" if self._scan_ready \
            else super().run_label()

    def _changed(self, *args):
        super()._changed(*args)
        if not getattr(self, "_scan_ready", False) or self._loading:
            return
        try:
            files, steps = self.scan_files()
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            self.error.setStyleSheet(f"color: {theme.current().danger};")
            return
        self.text.setPlainText("\n".join(f"! ===== {n} =====\n{t}" for n, t in files.items()))
        self.sc_info.setText(f"{len(steps)} scf runs: " + ", ".join(s["label"] for s in steps))
        self.exec_page.set_run_label(self.run_label(), self.directory)

    def _save_state(self):
        super()._save_state()
        if getattr(self, "_scan_ready", False):
            QSettings("pySNOW", "snow-gui").setValue(STATE_KEY, json.dumps({
                "parameter": self.sc_param.currentData(), "values_text": self.sc_values.text(),
                "dual": self.sc_dual.value(), "energy_tol": self.sc_e.value(), "force_tol": self.sc_f.value(),
                "pressure_tol": self.sc_p.value()}))

    def run_live(self):
        from snow.gui.app.ase_dialog import _show_results_after
        from snow.gui.core.qe_output import read_pw_output
        from snow.gui.core.runners import STOP_FILE, LiveOutput, with_mpi
        self._changed()
        t = theme.current()
        try:
            files, steps = self.scan_files(absolute=True)
            exe = self.exec_page.validated()
            argv, env = with_mpi(exe, [exe.path, "-in", "{input}"], self.exec_page.ranks.value(),
                                 self.exec_page.threads.value())
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            self.error.setStyleSheet(f"color: {t.danger};")
            return
        if not self._fetch_missing():
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        for name, text in files.items():
            with open(os.path.join(directory, name), "w") as f:
                f.write(text)
        prefix = self.values()["CONTROL"]["prefix"] or "pwscf"
        with open(os.path.join(directory, "scan_config.json"), "w") as f:
            json.dump({"scan": asdict(self.scan()), "steps": steps, "command": argv, "prefix": prefix,
                       "stop_file": STOP_FILE}, f, indent=1)
        with open(os.path.join(directory, "scan.py"), "w") as f:
            f.write(C.driver_script())
        self._save_state()
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(C.__file__))))
        env = dict(env, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        run = LiveOutput(os.path.join(directory, steps[0]["output"]), read_pw_output, "Convergence", "qe-out",
                         post=_show_results_after("convergence.json"))
        self.run_request = {"directory": directory, "argv": [sys.executable, "-u", "scan.py"], "env": env,
                            "code": "Convergence", "run": run, "stdout": "scan.log"}
        self.accept()
