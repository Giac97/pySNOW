"""Diffusion analysis of the loaded trajectory: windowed MSD per species and direction, diffusion coefficients
with error bars, VACF and vibrational DOS (snow.gui.core.diffusion_tasks); the results are shown by
results_diffusion.py, where the fit window can be changed and other runs added for an Arrhenius fit."""

import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLabel, QMessageBox, QProgressDialog, QSpinBox)

from snow.gui.core import diffusion_tasks as dt


def _spin(lo, hi, value, decimals=3, step=None, suffix=""):
    w = QDoubleSpinBox()
    w.setDecimals(decimals)
    w.setRange(lo, hi)
    w.setValue(value)
    if step:
        w.setSingleStep(step)
    if suffix:
        w.setSuffix(suffix)
    return w


class DiffusionDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.result_path = None
        self.setWindowTitle("Diffusion analysis")
        source = window.pipeline.source
        self.source = source
        n = source.n_frames
        form = QFormLayout(self)
        info = QLabel("Mean squared displacement of every species along x, y, z, in plane (xy) and in 3D, "
                      "averaged over atoms and over every time origin (sliding windows), after undoing the periodic "
                      "jumps. D = slope / 2d is fitted in a window of lag times (changed later in the results); "
                      "the error bar is the spread of the fits of independent blocks of the trajectory. The "
                      "velocity autocorrelation (velocities of the frames, or finite differences of the positions) "
                      "gives the vibrational DOS and a Green-Kubo estimate of D.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        form.addRow(info)
        rng = QHBoxLayout()
        self.start, self.stop, self.step = QSpinBox(), QSpinBox(), QSpinBox()
        for w in (self.start, self.stop):
            w.setRange(0, max(n - 1, 0))
        self.stop.setValue(max(n - 1, 0))
        self.step.setRange(1, max(n, 1))
        for label, w in (("from", self.start), ("to", self.stop), ("every", self.step)):
            rng.addWidget(QLabel(label))
            rng.addWidget(w)
        form.addRow("Frames", rng)
        self.timing = dt.detect_timing(source)
        self.frame_dt = _spin(0.0, 1e6, self.timing["frame_dt"] or 0.0, 5, suffix=" ps")
        self.frame_dt.setToolTip("Time between consecutive frames of the file (before 'every')")
        form.addRow("Time between frames", self.frame_dt)
        self.md_dt = _spin(0.0, 100.0, self.timing["md_dt"] or 0.001, 5, suffix=" ps")
        self.md_dt.valueChanged.connect(self._from_md_dt)
        self.md_dt_label = QLabel("MD time step")
        form.addRow(self.md_dt_label, self.md_dt)
        needs_md_dt = self.timing["frame_dt"] is None and bool(self.timing["steps_per_frame"])
        self.md_dt.setVisible(needs_md_dt)
        self.md_dt_label.setVisible(needs_md_dt)
        if needs_md_dt:
            self._from_md_dt()
        self.timing_label = QLabel("Time: " + self.timing["how"])
        self.timing_label.setProperty("muted", True)
        self.timing_label.setWordWrap(True)
        form.addRow(self.timing_label)
        temps = [source.get_frame(i).attributes.get("Temperature (K)") for i in sorted({0, n // 2, n - 1})]
        temps = [t for t in temps if t is not None]
        self.temperature = _spin(0.0, 1e5, float(np.mean(temps)) if temps else 0.0, 1, suffix=" K")
        self.temperature.setSpecialValueText("from the frames / unknown")
        self.temperature.setToolTip("Temperature of the run (for Arrhenius fits); 0: mean 'Temperature (K)' of the "
                                    "frames")
        form.addRow("Temperature", self.temperature)
        self.max_lag = _spin(0.05, 1.0, 0.5, 2, 0.05)
        self.max_lag.setToolTip("Longest lag time as a fraction of the analysed run (longer lags have few origins)")
        form.addRow("Longest lag (fraction of the run)", self.max_lag)
        fit = QHBoxLayout()
        self.fit_from, self.fit_to = _spin(0.0, 1.0, 0.2, 2, 0.05), _spin(0.0, 1.0, 0.8, 2, 0.05)
        for label, w in (("from", self.fit_from), ("to", self.fit_to)):
            fit.addWidget(QLabel(label))
            fit.addWidget(w)
        form.addRow("Fit window (fraction of the longest lag)", fit)
        self.blocks = QSpinBox()
        self.blocks.setRange(1, 100)
        self.blocks.setValue(5)
        self.blocks.setToolTip("Independent parts of the trajectory fitted separately: error = σ / √n (1: the "
                               "error of the regression)")
        form.addRow("Blocks for the error bars", self.blocks)
        self.drift = QCheckBox("Remove the centre-of-mass drift")
        self.drift.setChecked(True)
        form.addRow(self.drift)
        self.vacf = QCheckBox("Velocity autocorrelation and vibrational DOS")
        self.vacf.setChecked(True)
        form.addRow(self.vacf)
        f0 = source.get_frame(0)
        has_v = dt._velocities(f0) is not None
        self.velocities = QComboBox()
        self.velocities.addItems(["velocities of the frames", "finite differences"] if has_v
                                 else ["finite differences"])
        self.velocities.setToolTip("Finite differences need frames closer than the fastest vibrations "
                                   "(a few fs; dump the velocities otherwise)")
        form.addRow("Velocities", self.velocities)
        self.vacf_max = _spin(0.01, 1e5, 2.0, 3, suffix=" ps")
        form.addRow("VACF up to", self.vacf_max)
        out = window.output
        self.selection = QCheckBox("Also the selected atoms as a group")
        sel = None if out is None else out.properties.get("Selection")
        self._sel = None if sel is None or len(sel) != f0.n_atoms else np.asarray(sel).astype(bool)
        self.selection.setEnabled(self._sel is not None and self._sel.any())
        form.addRow(self.selection)
        self.error = QLabel()
        self.error.setWordWrap(True)
        form.addRow(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Analyse")
        buttons.accepted.connect(self.run)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _from_md_dt(self, *args):
        if self.timing["steps_per_frame"]:
            self.frame_dt.setValue(self.timing["steps_per_frame"] * self.md_dt.value())

    def settings(self):
        return {"max_lag_fraction": self.max_lag.value(), "fit_from": self.fit_from.value(),
                "fit_to": max(self.fit_to.value(), self.fit_from.value() + 0.01), "n_blocks": self.blocks.value(),
                "remove_drift": self.drift.isChecked(), "vacf": self.vacf.isChecked(),
                "vacf_max_ps": self.vacf_max.value(),
                "velocities": "auto" if self.velocities.currentIndex() == 0 and self.velocities.count() > 1
                else "finite differences"}

    def run(self):
        if self.frame_dt.value() <= 0:
            self.error.setText("⚠ Give the time between frames (it is not in the trajectory)")
            return
        indices = list(range(self.start.value(), self.stop.value() + 1, self.step.value()))
        if len(indices) < 8:
            self.error.setText("⚠ At least 8 frames are needed")
            return
        progress = QProgressDialog("Reading frames…", "Cancel", 0, len(indices), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)

        def report(k):
            progress.setValue(k)
            QApplication.processEvents()
        try:
            traj = dt.read_trajectory(self.source, indices, report, progress.wasCanceled)
            if traj is None:
                return
            if self.temperature.value() > 0:
                traj["temperature"] = self.temperature.value()
            progress.setLabelText("Computing MSD and VACF…")
            QApplication.processEvents()
            sel = self._sel if self.selection.isChecked() else None
            results = dt.analyse(traj, self.frame_dt.value() * self.step.value(), self.settings(), sel)
        except Exception as err:
            progress.close()
            self.error.setText(f"⚠ {type(err).__name__}: {err}")
            return
        progress.close()
        results["source"] = self.source.path
        results["frames"] = [self.start.value(), self.stop.value(), self.step.value()]
        results["timing"] = self.timing["how"]
        from snow.gui.app.execution_page import run_parent_for
        directory = os.path.dirname(self.source.path) if os.access(os.path.dirname(self.source.path), os.W_OK) \
            else run_parent_for(self.source.path)
        stem = os.path.splitext(os.path.basename(self.source.path))[0]
        path = os.path.join(directory, f"{stem}_{dt.RESULTS_NAME}")       # e.g. trajectory_diffusion.json
        try:
            dt.save(results, path)
        except OSError as err:
            QMessageBox.critical(self, "Diffusion analysis", f"Cannot write {path}: {err}")
            return
        self.result_path = path
        self.accept()


def diffusion_dialog(window):
    """Menu entry: configure and run the diffusion analysis of the loaded trajectory, then show the results."""
    if window.pipeline.source is None or window.pipeline.n_frames < 8:
        QMessageBox.information(window, "Diffusion analysis", "Load a trajectory (at least 8 frames) first.")
        return
    dialog = DiffusionDialog(window)
    if dialog.exec() and dialog.result_path:
        window.show_results(dialog.result_path)
