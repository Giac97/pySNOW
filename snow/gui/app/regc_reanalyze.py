"""Re-analysis of a finished REGC run: MBAR again on the saved samples (samples.npz) with another fine grid,
range or discarded fraction, without simulating again. Runs the driver in 'analyze' mode in the background with a
Python that has pymbar, then reopens the results."""

import json
import os
import shutil

from PySide6.QtCore import QProcess, QProcessEnvironment
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel,
                               QPlainTextEdit, QSpinBox, QVBoxLayout)

from snow.gui.app import theme


def _spin(lo, hi, value, decimals=None):
    w = QDoubleSpinBox() if decimals is not None else QSpinBox()
    if decimals is not None:
        w.setDecimals(decimals)
    w.setRange(lo, hi)
    w.setValue(value)
    return w


def _python_with_pymbar():
    """The REGC dialog's interpreter if set, else the first detected Python with ASE and pymbar."""
    from PySide6.QtCore import QSettings
    from snow.gui.core.runners import find_executables
    try:
        state = json.loads(QSettings("pySNOW", "snow-gui").value("inputs/regc", "{}") or "{}")
    except (TypeError, ValueError):
        state = {}
    chosen = (state.get("execution") or {}).get("executable", "")
    found = find_executables("python", [chosen] if chosen else [], require=("ase", "pymbar"))
    for exe in found:
        if exe.ok and "pymbar" in exe.packages and "ase" in exe.packages:
            return exe.path
    return None


class ReanalyzeDialog(QDialog):
    def __init__(self, window, directory, results, panel):
        super().__init__(panel)
        self.window, self.directory, self.r = window, directory, results
        self.setWindowTitle("Re-analyze the REGC run")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        intro = QLabel("MBAR again on the saved samples of this run: a new fine grid, range or discarded fraction. "
                       "The classes (adsorbed/subsurface/gas, sites) were recorded during the run with its cutoffs.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        with open(os.path.join(directory, "regc_config.json")) as f:
            self.cfg = json.load(f)
        a = self.cfg.get("analysis", {})
        diatomic = results["axis"].startswith("log10")
        T = results["temperatures_K"]
        form = QFormLayout()
        self.discard = _spin(0.0, 0.9, a.get("discard", 0.2), 2)
        self.discard.setSingleStep(0.05)
        self.n_T = _spin(2, 1000, a.get("n_T", 26))
        self.n_y = _spin(2, 2000, a.get("n_p", 49))
        self.custom = QCheckBox("custom range (beyond the ladder: extrapolated)")
        self.custom.setChecked("T_min" in a)
        self.T_min = _spin(1.0, 1e5, a.get("T_min") or min(T), 1)
        self.T_max = _spin(1.0, 1e5, a.get("T_max") or max(T), 1)
        if diatomic:
            pb = results["pressures_bar"]
            self.y_min = _spin(-40.0, 12.0, _log(a.get("y_min") or min(pb)), 2)
            self.y_max = _spin(-40.0, 12.0, _log(a.get("y_max") or max(pb)), 2)
            y_label = "log10(p / bar)"
        else:
            mu = [m for row in results["mu_grid"] for m in row]
            self.y_min = _spin(-100.0, 100.0, a["y_min"] if a.get("y_min") is not None else min(mu), 3)
            self.y_max = _spin(-100.0, 100.0, a["y_max"] if a.get("y_max") is not None else max(mu), 3)
            y_label = "μ (eV)"
        self.diatomic = diatomic
        form.addRow("Discard the first fraction", self.discard)
        form.addRow("Temperatures", self.n_T)
        form.addRow("Pressures / μ values", self.n_y)
        form.addRow(self.custom)
        form.addRow("Lowest T (K)", self.T_min)
        form.addRow("Highest T (K)", self.T_max)
        form.addRow(f"Lowest {y_label}", self.y_min)
        form.addRow(f"Highest {y_label}", self.y_max)
        self.python = QComboBox()
        self.python.setEditable(True)
        py = _python_with_pymbar()
        self.python.setEditText(py or "")
        self.python.lineEdit().setPlaceholderText("a Python with ASE and pymbar")
        form.addRow("Python", self.python)
        layout.addLayout(form)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        layout.addWidget(self.log)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Close)
        self.buttons.button(QDialogButtonBox.Ok).setText("Re-analyze")
        self.buttons.accepted.connect(self.start)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.custom.toggled.connect(self._custom)
        self._custom(self.custom.isChecked())
        self.process = None

    def _custom(self, on):
        for w in (self.T_min, self.T_max, self.y_min, self.y_max):
            w.setEnabled(on)

    def start(self):
        python = self.python.currentText().strip()
        if not python or not shutil.which(python) and not os.path.isfile(python):
            self.log.setPlainText("Choose a Python interpreter with ASE and pymbar (Tools → Install simulation codes "
                                  "and tools → pymbar).")
            return
        if not os.path.isfile(os.path.join(self.directory, "samples.npz")):
            self.log.setPlainText("This run has no samples.npz to analyze.")
            return
        a = dict(self.cfg.get("analysis", {}))
        for key in ("T_min", "T_max", "y_min", "y_max"):
            a.pop(key, None)
        a.update(discard=self.discard.value(), n_T=self.n_T.value(), n_p=self.n_y.value())
        if self.custom.isChecked():
            if self.T_min.value() >= self.T_max.value() or self.y_min.value() >= self.y_max.value():
                self.log.setPlainText("The lowest values must be below the highest ones.")
                return
            a.update(T_min=self.T_min.value(), T_max=self.T_max.value(),
                     y_min=10 ** self.y_min.value() if self.diatomic else self.y_min.value(),
                     y_max=10 ** self.y_max.value() if self.diatomic else self.y_max.value())
        backup = os.path.join(self.directory, "regc_config.original.json")
        path = os.path.join(self.directory, "regc_config.json")
        if not os.path.exists(backup):
            shutil.copy(path, backup)
        self.cfg["analysis"] = a
        with open(path, "w") as f:
            json.dump(self.cfg, f, indent=1)
        import snow
        root = os.path.dirname(os.path.dirname(os.path.abspath(snow.__file__)))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", root + os.pathsep + env.value("PYTHONPATH", ""))
        env.insert("MPLBACKEND", "Agg")
        self.process = QProcess(self)
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(self.directory)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(
            lambda: self.log.appendPlainText(bytes(self.process.readAllStandardOutput()).decode(errors="replace")
                                             .rstrip()))
        self.process.finished.connect(self._finished)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
        self.log.setPlainText("Re-analyzing…")
        self.process.start(python, ["-u", "-c", "from snow.regc.driver import main; "
                                                "main('regc_config.json', 'analyze')"])

    def _finished(self, code, _status):
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)
        if code == 0 and os.path.isfile(os.path.join(self.directory, "regc.json")):
            self.log.appendPlainText("Done: reopening the results.")
            self.accept()
            self.window.show_results(os.path.join(self.directory, "regc.json"))
        else:
            self.log.appendPlainText(f"Failed (exit code {code}).")
            theme.set_status(self.log, "danger")


def _log(v):
    import math
    return math.log10(v) if v > 0 else -8.0
