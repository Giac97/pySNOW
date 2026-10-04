"""Analysis tools working on whole trajectories: grouping frames into distinct isomers."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QMessageBox, QProgressDialog, QSpinBox)  # noqa: F401

from snow.gui.core import compare


class IsomersDialog(QDialog):
    """Fingerprints of the frames (pair distance distributions per element pair, rotation and permutation
    invariant), grouped by similarity; the lowest energy frame represents each group."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Find isomers")
        self.result = None
        n = window.pipeline.n_frames
        form = QFormLayout(self)
        info = QLabel("Groups the frames of the trajectory (e.g. basin hopping minima, relaxations from different "
                      "starts, MD snapshots) into distinct structures, with their motif from CNA. Two frames are the "
                      "same structure when their fingerprints differ less than the threshold (0 = identical, 1 = "
                      "unrelated); homotops of alloys differ in the element-resolved distances.")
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
        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(4)
        self.threshold.setRange(0.0001, 1.0)
        self.threshold.setSingleStep(0.005)
        self.threshold.setValue(0.02)
        form.addRow("Similarity threshold", self.threshold)
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0.0, 20.0)
        self.cutoff.setDecimals(3)
        self.cutoff.setValue(window.suggested.get("cutoff", 3.0))
        self.cutoff.setToolTip("Neighbour cutoff of the CNA used for the motif (0: no motif)")
        form.addRow("CNA cutoff for motifs (Å)", self.cutoff)
        self.pipeline = QCheckBox("Use the output of the pipeline (slower; default: the frames as read)")
        form.addRow(self.pipeline)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.run)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def run(self):
        w = self.window
        indices = list(range(self.start.value(), self.stop.value() + 1, self.step.value()))
        if len(indices) < 1:
            return
        progress = QProgressDialog("Reading frames…", "Cancel", 0, len(indices), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        mods = w.pipeline.snapshot()
        frames, energies = [], []
        first = None
        for k, i in enumerate(indices):
            if progress.wasCanceled():
                return
            progress.setValue(k)
            QApplication.processEvents()
            frame = w.pipeline.evaluate(i, mods)[0] if self.pipeline.isChecked() else w.pipeline.source.get_frame(i)
            if first is None:
                first = frame
            frames.append((frame.elements, frame.positions))
            energies.append(frame.attributes.get("Energy (eV)"))
        progress.setLabelText("Comparing…")
        QApplication.processEvents()
        use_e = all(e is not None for e in energies)
        pbc = first.box is not None and any(first.pbc)
        try:
            # cluster motifs (ico, deca, fcc) are not defined for periodic systems
            self.result = compare.find_isomers(frames, indices, self.threshold.value(),
                                               energies if use_e else None,
                                               None if pbc else (self.cutoff.value() or None))
        except Exception as err:
            progress.close()
            QMessageBox.critical(self, "Find isomers", f"{type(err).__name__}: {err}")
            return
        progress.close()
        self.energy_name = "Energy (eV)" if use_e else None
        self.accept()


class MeltingDialog(QDialog):
    """Melting analysis of a heating run (trajectory with temperatures, e.g. an ML-potential or LAMMPS ramp)."""

    def __init__(self, window):
        super().__init__(window)
        from PySide6.QtWidgets import QComboBox
        self.window = window
        self.result = None
        self.setWindowTitle("Melting analysis")
        form = QFormLayout(self)
        info = QLabel("For blocks of consecutive frames of a heating run: mean temperature and energy (caloric curve "
                      "and heat capacity), Lindemann index and fraction of solid-like atoms (q6 bonds). The melting "
                      "temperature is estimated from the heat capacity peak, the Lindemann jump and the 50% solid "
                      "crossing.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        form.addRow(info)
        attrs = set()
        source = window.pipeline.source
        for i in sorted({0, source.n_frames // 2, source.n_frames - 1}):       # e.g. a minimization comes first
            attrs |= set(source.get_frame(i).attributes)
        attrs = sorted(attrs)
        self.temperature = QComboBox()
        self.temperature.addItems(attrs)
        for name in ("Temperature (K)", "temperature", "Target temperature (K)", "target"):
            if name in attrs:
                self.temperature.setCurrentText(name)
                break
        form.addRow("Temperature attribute", self.temperature)
        self.energy = QComboBox()
        self.energy.addItems(["(none)"] + attrs)
        if "Energy (eV)" in attrs:
            self.energy.setCurrentText("Energy (eV)")
        form.addRow("Energy attribute", self.energy)
        self.block = QSpinBox()
        self.block.setRange(2, 100000)
        self.block.setValue(max(2, min(20, window.pipeline.n_frames // 15)))
        form.addRow("Frames per block", self.block)
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0.5, 20)
        self.cutoff.setDecimals(3)
        self.cutoff.setValue(window.suggested.get("cutoff", 3.0))
        form.addRow("Neighbour cutoff (Å)", self.cutoff)
        self.method = QComboBox()
        self.method.addItems(["CNA patterns", "q6 bonds"])
        self.method.setToolTip("CNA patterns: recognized environments (clusters and crystals); q6 bonds: bulk "
                               "crystals only")
        form.addRow("Solid-like atoms by", self.method)
        self.min_bonds = QSpinBox()
        self.min_bonds.setRange(1, 14)
        self.min_bonds.setValue(7)
        form.addRow("Min q6 connections (solid)", self.min_bonds)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.run)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def run(self):
        from snow.descriptors.melting import analyse_heating_run
        w = self.window
        source = w.pipeline.source
        n = source.n_frames
        progress = QProgressDialog("Reading frames…", "Cancel", 0, n, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        t_name, e_name = self.temperature.currentText(), self.energy.currentText()
        temps, energies, movie = [], [], []
        for i in range(n):
            if progress.wasCanceled():
                return
            if i % 20 == 0:
                progress.setValue(i)
                QApplication.processEvents()
            f = source.get_frame(i)
            temps.append(f.attributes.get(t_name, float("nan")))
            energies.append(f.attributes.get(e_name, float("nan")) if e_name != "(none)" else float("nan"))
            movie.append(f.positions)
        progress.setLabelText("Analysing…")
        QApplication.processEvents()
        try:
            from snow.descriptors.cnap_library import CNAPLibrary
            method = "cna" if self.method.currentIndex() == 0 else "q6"
            self.result = analyse_heating_run(temps, None if e_name == "(none)" else energies, movie,
                                              self.cutoff.value(), self.block.value(), self.min_bonds.value(),
                                              method=method, extra=CNAPLibrary().extra())
        except Exception as err:
            progress.close()
            QMessageBox.critical(self, "Melting analysis", f"{type(err).__name__}: {err}")
            return
        progress.close()
        self.accept()


class ArrheniusDialog(QDialog):
    """Rates at several temperatures (typed, or taken from the 'Diffusion & hops' modifier of the current run)
    fitted with rate = A exp(-Ea / kB T)."""

    def __init__(self, window):
        super().__init__(window)
        from PySide6.QtWidgets import QPushButton, QTableWidget, QVBoxLayout
        from snow.gui.app.results_panel import _figure_widget
        self.window = window
        self.setWindowTitle("Arrhenius fit")
        self.resize(760, 520)
        layout = QVBoxLayout(self)
        info = QLabel("Enter one rate (e.g. hops per ps from the 'Diffusion & hops' modifier, or diffusion "
                      "coefficients) per temperature, or add the current trajectory. The fit gives the activation "
                      "energy Ea and the prefactor A of rate = A exp(-Ea / kB T).")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        body = QHBoxLayout()
        layout.addLayout(body, 1)
        left = QVBoxLayout()
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["T (K)", "Rate"])
        self.table.horizontalHeader().setStretchLastSection(True)
        left.addWidget(self.table, 1)
        row = QHBoxLayout()
        for text, slot in (("Add row", lambda: self.table.insertRow(self.table.rowCount())),
                           ("Add current run", self.add_current), ("Remove row", self.remove_row),
                           ("Fit", self.fit)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        left.addLayout(row)
        self.result = QLabel()
        self.result.setWordWrap(True)
        left.addWidget(self.result)
        body.addLayout(left, 1)
        self.fig, canvas = _figure_widget(4, 3)
        body.addWidget(canvas, 1)
        self.canvas = canvas

    def _set_row(self, r, t, rate):
        from PySide6.QtWidgets import QTableWidgetItem
        self.table.setItem(r, 0, QTableWidgetItem(f"{t:.6g}"))
        self.table.setItem(r, 1, QTableWidgetItem(f"{rate:.6g}"))

    def add_current(self):
        w = self.window
        f = w.output
        if f is None:
            return
        rate = next((f.attributes[k] for k in ("Hop rate per hopping atom (1/ps)", "Hop rate (1/ps)")
                     if k in f.attributes), None)
        if rate is None:
            QMessageBox.information(self, "Arrhenius fit", "Add a 'Diffusion & hops' modifier with times (ps) first.")
            return
        source = w.pipeline.source
        temps = [source.get_frame(i).attributes.get("Temperature (K)") for i in range(source.n_frames)]
        temps = [t for t in temps if t is not None]
        if not temps:
            QMessageBox.information(self, "Arrhenius fit", "The frames have no 'Temperature (K)': type it in the "
                                                           "table.")
            temps = [0.0]
        r = self.table.rowCount()
        self.table.insertRow(r)
        self._set_row(r, float(sum(temps) / len(temps)), float(rate))

    def remove_row(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows or [self.table.rowCount() - 1]:
            if r >= 0:
                self.table.removeRow(r)

    def values(self):
        out = []
        for r in range(self.table.rowCount()):
            try:
                out.append((float(self.table.item(r, 0).text()), float(self.table.item(r, 1).text())))
            except (AttributeError, ValueError):
                continue
        return out

    def fit(self):
        import numpy as np
        from snow.descriptors.diffusion import KB_EV, arrhenius
        from snow.gui.app import theme
        from snow.gui.app.results_panel import _style_axes
        data = self.values()
        try:
            ea, a, r2 = arrhenius([d[0] for d in data], [d[1] for d in data])
        except ValueError as err:
            self.result.setText(f"⚠ {err}")
            return
        self.ea, self.prefactor = ea, a
        self.result.setText(f"Ea = {ea:.4f} eV, A = {a:.4g} (units of the rates), R² = {r2:.4f}")
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        t = np.array([d[0] for d in data])
        rate = np.array([d[1] for d in data])
        x = 1 / (KB_EV * t)
        ax.plot(x, np.log(rate), "o", color=theme.current().accent)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, np.log(a) - ea * xs, "-", color=theme.current().muted)
        ax.set_xlabel("1 / kB T (1/eV)")
        ax.set_ylabel("ln(rate)")
        _style_axes(ax)
        self.canvas.draw_idle()
