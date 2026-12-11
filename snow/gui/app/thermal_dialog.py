"""Analysis of LAMMPS heat flux outputs (Green-Kubo thermal conductivity): files of a pySNOW run folder
(green_kubo.json gives the settings) or any fix ave/time (Jx Jy Jz series) or fix ave/correlate output."""

import os

import numpy as np
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QListWidget, QPushButton, QSpinBox, QVBoxLayout)


class ThermalConductivityDialog(QDialog):
    """Heat flux files of independent runs → HCACF, κ(t) and κ (thermal.json shown in the inspector)."""

    def __init__(self, window, directory=None):
        super().__init__(window)
        self.window = window
        self.result_path = None
        self.setWindowTitle("Thermal conductivity (Green-Kubo)")
        self.resize(640, 520)
        layout = QVBoxLayout(self)
        info = QLabel("Heat flux outputs of LAMMPS equilibrium NVE runs (metal units): the series written by fix "
                      "ave/time (step, c_flux[1..3] and optionally the temperature) or the correlations of fix "
                      "ave/correlate. A run folder of the LAMMPS task 'thermal conductivity (Green-Kubo)' fills "
                      "everything in. One file per independent run: κ is averaged over them.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        self.files = QListWidget()
        layout.addWidget(self.files, 1)
        row = QHBoxLayout()
        for text, slot in (("Run folder…", self.choose_folder), ("Add files…", self.add_files),
                           ("Remove", self.remove)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        layout.addLayout(row)
        form = QFormLayout()
        layout.addLayout(form)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 1e5)
        self.temperature.setDecimals(2)
        self.temperature.setSpecialValueText("from the files")
        self.temperature.setSuffix(" K")
        self.temperature.setToolTip("0: mean of the temperature column of every flux series")
        form.addRow("Temperature", self.temperature)
        self.volume = QDoubleSpinBox()
        self.volume.setRange(0.0, 1e12)
        self.volume.setDecimals(3)
        self.volume.setSuffix(" Å³")
        f = window.output
        if f is not None and f.box is not None:
            self.volume.setValue(abs(float(np.linalg.det(f.box))))
        form.addRow("Volume", self.volume)
        self.timestep = QDoubleSpinBox()
        self.timestep.setRange(1e-6, 100)
        self.timestep.setDecimals(5)
        self.timestep.setValue(0.001)
        self.timestep.setSuffix(" ps")
        form.addRow("MD time step", self.timestep)
        self.every = QSpinBox()
        self.every.setRange(1, 10**7)
        self.every.setValue(1)
        self.every.setToolTip("Steps between flux samples of plain tables (fix ave/time files give it)")
        form.addRow("Flux sampled every (steps)", self.every)
        self.max_corr = QDoubleSpinBox()
        self.max_corr.setRange(0.0, 1e6)
        self.max_corr.setDecimals(3)
        self.max_corr.setSpecialValueText("automatic")
        self.max_corr.setSuffix(" ps")
        self.max_corr.setToolTip("Longest correlation time (0: the correlation length of the run, or 1/10 of the "
                                 "series)")
        form.addRow("Correlation time up to", self.max_corr)
        self.segments = QSpinBox()
        self.segments.setRange(1, 100)
        self.segments.setValue(8)
        self.segments.setToolTip("A single run: the error bar from the spread of κ over consecutive segments")
        form.addRow("Segments per run (error bar)", self.segments)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Analyse")
        buttons.accepted.connect(self.run)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.directory = None
        if directory:
            self.load_folder(directory)

    def paths(self):
        return [self.files.item(i).text() for i in range(self.files.count())]

    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Green-Kubo run folder", self.window._last_dir())
        if d:
            self.load_folder(d)

    def load_folder(self, directory):
        from snow.descriptors.green_kubo import find_run_files
        info, files = find_run_files(directory)
        self.directory = directory
        self.files.clear()
        self.files.addItems(files)
        if info:
            self.volume.setValue(info.get("volume", self.volume.value()))
            self.timestep.setValue(info.get("timestep", self.timestep.value()))
            self.every.setValue(int(info.get("sample_every", 1)))
            self.max_corr.setValue(info["sample_every"] * info["correlation_length"] * info["timestep"])
        if not files:
            self.error.setText("⚠ No heat flux files (heatflux_*.dat, hcacf_*.dat) in this folder")

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Heat flux files", self.directory or self.window._last_dir(),
                                                "LAMMPS outputs (*.dat *.txt *.out *)")
        self.files.addItems([p for p in paths if p not in self.paths()])
        if paths and self.directory is None:
            self.directory = os.path.dirname(paths[0])

    def remove(self):
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))

    def run(self):
        from snow.gui.core import thermal_tasks
        paths = self.paths()
        try:
            results = thermal_tasks.analyse_files(paths, self.temperature.value() or None, self.volume.value(),
                                                  self.timestep.value(), self.every.value(),
                                                  self.max_corr.value() or None, self.segments.value())
        except Exception as err:
            self.error.setText(f"⚠ {type(err).__name__}: {err}")
            return
        default = os.path.join(self.directory or os.path.dirname(paths[0]), thermal_tasks.RESULTS_NAME)
        out, _ = QFileDialog.getSaveFileName(self, "Save the results", default, "pySNOW results (*.json)")
        if not out:
            return
        thermal_tasks.save(results, out)
        self.result_path = out
        self.accept()


def thermal_conductivity_dialog(window):
    """Menu entry: analyse heat flux files and show the results panel."""
    dialog = ThermalConductivityDialog(window)
    if dialog.exec() and dialog.result_path:
        window.show_results(dialog.result_path)
