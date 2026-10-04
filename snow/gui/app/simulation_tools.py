"""Comparison with experiments (ranking frames by agreement with an XRD, SAXS or PDF pattern) and simulated
microscopy images (HAADF-STEM, HRTEM, AFM) of the structure seen along the current view direction."""

import os

import numpy as np
from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar,
                               QProgressDialog, QPushButton, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme

KINDS = ["XRD (2θ in degrees)", "XRD / WAXS (q in 1/Å)", "SAXS (q in 1/Å)", "PDF G(r) (r in Å)"]


def _spin(value, lo, hi, step, decimals=3, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    return w


class ExperimentFitDialog(QDialog):
    """Compute the pattern of several frames and rank them by Rwp against an experimental pattern."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.result = None
        self.store = QSettings("pySNOW", "snow-gui")
        self.setWindowTitle("Compare with an experimental pattern")
        form = QFormLayout(self)
        info = QLabel("Computes the pattern of every chosen frame (e.g. MD snapshots, basin-hopping minima, "
                      "isomers or different models loaded as a trajectory), fits scale and background to the "
                      "experiment and ranks the frames by the weighted profile R factor Rwp.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        form.addRow(info)
        row = QHBoxLayout()
        self.path = QLineEdit(self.store.value("fit/path", ""))
        browse = QPushButton()
        browse.setIcon(icons.icon("open"))
        browse.clicked.connect(self._browse)
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        form.addRow("Experimental data (x, y)", row)
        self.kind = QComboBox()
        self.kind.addItems(KINDS)
        self.kind.setCurrentText(self.store.value("fit/kind", KINDS[0]))
        form.addRow("Data", self.kind)
        self.radiation = QComboBox()
        self.radiation.addItems(["X-ray", "neutron"])
        form.addRow("Radiation", self.radiation)
        self.wavelength = _spin(float(self.store.value("fit/wavelength", 1.54056)), 0.01, 20, 0.01, 5, " Å")
        form.addRow("Wavelength (2θ data)", self.wavelength)
        self.fwhm = _spin(0.1, 0, 5, 0.01, 3)
        form.addRow("Instrumental FWHM (x units)", self.fwhm)
        self.dw = _spin(0.5, 0, 20, 0.1, 3, " Å²")
        form.addRow("Debye-Waller B", self.dw)
        self.crystallite = _spin(4.0, 0, 100, 0.5, 2, " nm")
        form.addRow("Crystallite (periodic cells)", self.crystallite)
        self.background = QSpinBox()
        self.background.setRange(-1, 6)
        self.background.setValue(2)
        form.addRow("Background polynomial degree", self.background)
        self.weights = QComboBox()
        self.weights.addItems(["none", "poisson"])
        form.addRow("Weights", self.weights)
        n = window.pipeline.n_frames
        rng = QHBoxLayout()
        self.start, self.stop, self.step = QSpinBox(), QSpinBox(), QSpinBox()
        for w in (self.start, self.stop):
            w.setRange(0, max(n - 1, 0))
        self.stop.setValue(max(n - 1, 0))
        self.step.setRange(1, max(n, 1))
        self.step.setValue(max(1, n // 50))
        for label, w in (("from", self.start), ("to", self.stop), ("every", self.step)):
            rng.addWidget(QLabel(label))
            rng.addWidget(w)
        form.addRow("Frames", rng)
        self.use_pipeline = QCheckBox("Frames after the pipeline (e.g. with deleted solvent)")
        form.addRow(self.use_pipeline)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.run)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Experimental pattern", os.path.dirname(self.path.text()) or
                                              self.window._last_dir(),
                                              "Data (*.xy *.xye *.dat *.txt *.csv *.chi *.gr *.fq);;All files (*)")
        if path:
            self.path.setText(path)

    def compute(self, frame, x):
        """Pattern of a frame on the grid x of the experiment's kind."""
        from snow.descriptors import scattering as sc
        from snow.gui.core.modifiers import _scattering_atoms
        elements, coords = _scattering_atoms(frame, self.crystallite.value())
        rad = "xray" if self.radiation.currentIndex() == 0 else "neutron"
        kind = self.kind.currentIndex()
        if kind == 0:
            return sc.powder_pattern(elements, coords, x, self.wavelength.value(), rad, self.dw.value(), True,
                                     self.fwhm.value())
        if kind in (1, 2):
            y = sc.debye_intensity(elements, coords, x, rad, self.dw.value())
            return sc.instrumental_broadening(x, y, self.fwhm.value())
        q = np.arange(0.5, 25.0, 0.02)
        return sc.total_scattering(elements, coords, q, x, rad, False, self.dw.value())[2]

    def run(self):
        from snow.descriptors.scattering import fit_pattern, load_pattern
        w = self.window
        try:
            x_exp, y_exp = load_pattern(self.path.text().strip())
        except Exception as err:
            QMessageBox.critical(self, "Experimental data", str(err))
            return
        for key, value in (("path", self.path.text()), ("kind", self.kind.currentText()),
                           ("wavelength", self.wavelength.value())):
            self.store.setValue(f"fit/{key}", value)
        dx = np.median(np.diff(x_exp))
        x = np.arange(x_exp.min(), x_exp.max() + dx / 2, dx / 2)          # uniform grid for the broadening
        if self.kind.currentIndex() == 3:
            x = x[x > 0]
        indices = list(range(self.start.value(), self.stop.value() + 1, self.step.value()))
        progress = QProgressDialog("Computing patterns…", "Cancel", 0, len(indices), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        mods = w.pipeline.snapshot()
        rows = []
        try:
            for k, i in enumerate(indices):
                if progress.wasCanceled():
                    return
                progress.setValue(k)
                progress.setLabelText(f"Frame {i} ({k + 1}/{len(indices)})")
                QApplication.processEvents()
                frame = w.pipeline.evaluate(i, mods)[0] if self.use_pipeline.isChecked() else \
                    w.pipeline.source.get_frame(i)
                y = self.compute(frame, x)
                if self.kind.currentIndex() == 2:              # SAXS: compare on a log scale
                    fit = fit_pattern(x_exp, np.log10(np.maximum(y_exp, 1e-30)), x, np.log10(np.maximum(y, 1e-30)),
                                      background=0)
                else:
                    fit = fit_pattern(x_exp, y_exp, x, y, self.background.value(), self.weights.currentText())
                rows.append((i, fit, frame.attributes.get("Energy (eV)")))
        except Exception as err:
            QMessageBox.critical(self, "Compare with experiment", f"{type(err).__name__}: {err}")
            return
        finally:
            progress.close()
        rows.sort(key=lambda r: r[1]["Rwp"])
        self.result = {"rows": rows, "kind": self.kind.currentText(), "path": self.path.text()}
        self.accept()


class ExperimentFitPanel(QWidget):
    def __init__(self, window, result, parent=None):
        super().__init__(parent)
        from snow.gui.app.results_panel import ResultsTable, _figure_widget, _style_axes
        self.window, self.result = window, result
        layout = QHBoxLayout(self)
        rows = [[i, fit["Rwp"], fit["scale"], e] for i, fit, e in result["rows"]]
        self.table = ResultsTable("Agreement with experiment",
                                  f"{os.path.basename(result['path'])} ({result['kind']}): frames sorted by Rwp. "
                                  "Select a row to see its fit, double click to show the frame.",
                                  ["Frame", "Rwp", "Scale", "Energy (eV)"], rows,
                                  ["{:.0f}", "{:.4f}", "{:.4g}", "{:.4f}"])
        layout.addWidget(self.table, 1)
        self.fig, self.canvas = _figure_widget(5, 3.2)
        layout.addWidget(self.canvas, 1)
        self._style = _style_axes
        self.table.table.itemSelectionChanged.connect(self._plot)
        self.table.rowActivated.connect(lambda r: window.anim.slider.setValue(result["rows"][r][0]))
        self.table.table.selectRow(0)
        self._plot()

    def _plot(self):
        r = max(self.table.selected_row(), 0)
        if not self.result["rows"]:
            return
        i, fit, _ = self.result["rows"][r]
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.plot(fit["x"], fit["y"], ".", ms=2, color=theme.current().muted, label="experiment")
        ax.plot(fit["x"], fit["fit"], "-", color=theme.current().accent, lw=1.2, label=f"frame {i}")
        offset = fit["y"].min() - 0.1 * np.ptp(fit["y"])
        ax.plot(fit["x"], fit["difference"] + offset, "-", color="#e0a030", lw=0.8, label="difference")
        ax.set_title(f"Rwp = {fit['Rwp']:.4f}")
        ax.legend(fontsize=8)
        self._style(ax)
        self.canvas.draw_idle()


# ---------------------------------------------------------------------------------------------
# Microscopy
# ---------------------------------------------------------------------------------------------

MODES = ["HAADF-STEM", "HRTEM", "AFM topography", "AFM force (constant height)", "AFM Δf (constant height)"]


class _MicroscopySignals(QObject):
    progress = Signal(float)
    done = Signal(object)
    failed = Signal(str)


class MicroscopyDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        from snow.gui.app.results_panel import _figure_widget
        self.window = window
        self.image = None
        self.setWindowTitle("Simulated microscopy image")
        self.resize(1100, 640)
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        layout.addLayout(left)
        info = QLabel("The structure on screen is seen along the current view direction (rotate the viewport to "
                      "choose the zone axis). STEM: incoherent Z^n contrast; HRTEM: multislice with the objective "
                      "lens transfer function; AFM: hard-sphere topography or a rigid Lennard-Jones probe at "
                      "constant height (no tip relaxation).")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        left.addWidget(info)
        form = QFormLayout()
        left.addLayout(form)
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        form.addRow("Image", self.mode)
        self.pixel = _spin(0.08, 0.01, 2.0, 0.01, 3, " Å")
        form.addRow("Pixel size", self.pixel)
        self.pages = QStackedWidget()
        left.addWidget(self.pages)
        # STEM
        page, f = QWidget(), QFormLayout()
        page.setLayout(f)
        self.probe = _spin(0.8, 0.05, 10, 0.05, 2, " Å")
        self.exponent = _spin(1.7, 1.0, 2.0, 0.05, 2)
        f.addRow("Probe FWHM", self.probe)
        f.addRow("Z exponent n", self.exponent)
        self.pages.addWidget(page)
        # HRTEM
        page, f = QWidget(), QFormLayout()
        page.setLayout(f)
        self.kv = _spin(300, 20, 1000, 20, 0, " kV")
        self.defocus = _spin(0, -5000, 5000, 10, 1, " Å")
        self.defocus.setSpecialValueText("Scherzer")
        self.defocus.setRange(-5000.1, 5000)
        self.defocus.setValue(-5000.1)
        self.cs = _spin(1.0, -5, 5, 0.1, 3, " mm")
        self.aperture = _spin(20, 1, 200, 1, 1, " mrad")
        self.spread = _spin(30, 0, 500, 5, 1, " Å")
        self.slice = _spin(2.0, 0.5, 10, 0.5, 2, " Å")
        for label, w in (("Voltage", self.kv), ("Defocus (− underfocus)", self.defocus), ("Cs", self.cs),
                         ("Objective aperture", self.aperture), ("Focal spread", self.spread),
                         ("Slice thickness", self.slice)):
            f.addRow(label, w)
        self.pages.addWidget(page)
        # AFM topography
        page, f = QWidget(), QFormLayout()
        page.setLayout(f)
        self.tip = _spin(1.0, 0.0, 50, 0.5, 2, " Å")
        f.addRow("Tip radius", self.tip)
        self.pages.addWidget(page)
        # AFM LJ (force and df share the page)
        page, f = QWidget(), QFormLayout()
        page.setLayout(f)
        self.height = _spin(3.5, 0.5, 20, 0.1, 2, " Å")
        self.probe_r = _spin(1.66, 0.5, 4, 0.05, 2, " Å")
        self.eps = _spin(0.01, 0.0001, 1, 0.005, 4, " eV")
        self.amplitude = _spin(0.5, 0.0, 10, 0.1, 2, " Å")
        for label, w in (("Height above the top atom", self.height), ("Probe radius (O of CO: 1.66)", self.probe_r),
                         ("Well depth ε", self.eps), ("Oscillation amplitude (Δf)", self.amplitude)):
            f.addRow(label, w)
        self.pages.addWidget(page)
        self.colormap = QComboBox()
        self.colormap.addItems(["gray", "afmhot", "viridis", "inferno", "bone"])
        form2 = QFormLayout()
        form2.addRow("Colormap", self.colormap)
        left.addLayout(form2)
        left.addStretch(1)
        row = QHBoxLayout()
        self.compute_button = compute = QPushButton("Compute")
        compute.setIcon(icons.icon("play", color="#ffffff"))
        compute.setProperty("accent", True)
        compute.clicked.connect(self.compute)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setIcon(icons.icon("stop"))
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        save = QPushButton("Save image…")
        save.setIcon(icons.icon("save"))
        save.clicked.connect(self.save)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        for b in (compute, self.cancel_button, save, close):
            row.addWidget(b)
        left.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        left.addWidget(self.progress)
        self._signals = _MicroscopySignals()
        self._signals.progress.connect(lambda f: self.progress.setValue(int(100 * f)))
        self._signals.done.connect(self._computed)
        self._signals.failed.connect(self._compute_failed)
        self._cancel = None
        self._thread = None
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        left.addWidget(self.status)
        self.fig, self.canvas = _figure_widget(6, 6)
        layout.addWidget(self.canvas, 2)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.colormap.currentTextChanged.connect(lambda _t: self._draw())
        self._mode_changed()

    def _mode_changed(self, *args):
        m = self.mode.currentIndex()
        self.pages.setCurrentIndex(min(m, 3))
        self.colormap.setCurrentText("gray" if m < 2 else "afmhot")
        self.pixel.setValue({0: 0.1, 1: 0.08}.get(m, 0.1))

    def _coords(self):
        from snow.descriptors.microscopy import view_coordinates
        cam = self.window.viewport.plotter.camera
        frame = self.window.output
        return frame.elements, view_coordinates(frame.positions, cam.GetPosition(), cam.GetFocalPoint(),
                                                cam.GetViewUp())

    def compute(self):
        """Compute the image in a background thread (large structures take seconds to minutes): progress bar,
        Cancel, and the window stays responsive."""
        import threading
        import time
        from snow.descriptors import microscopy as mc
        if self.window.output is None or (self._thread is not None and self._thread.is_alive()):
            return
        elements, xyz = self._coords()
        m = self.mode.currentIndex()
        pixel = self.pixel.value()
        if m == 0:
            args = (self.probe.value(), self.exponent.value())
        elif m == 1:
            args = (self.kv.value(), None if self.defocus.value() < -5000 else self.defocus.value(), self.cs.value(),
                    self.aperture.value(), self.slice.value(), pixel, self.spread.value())
        elif m == 2:
            args = (self.tip.value(), pixel)
        else:
            args = (self.height.value(), self.probe_r.value(), self.eps.value(), self.amplitude.value(), pixel)
        cancel = threading.Event()
        self._cancel = cancel
        signals = self._signals

        def progress(fraction):
            signals.progress.emit(fraction)
            return cancel.is_set()

        def work():
            t0 = time.time()
            try:
                if m == 0:
                    img, ext = mc.stem_haadf(elements, xyz, pixel, *args)
                    label = "HAADF intensity (a.u.)"
                elif m == 1:
                    img, ext, par = mc.hrtem(elements, xyz, *args, progress=progress)
                    label = f"Intensity (defocus {par['defocus']:.0f} Å)"
                elif m == 2:
                    img, ext = mc.afm_topography(elements, xyz, *args, progress=progress)
                    label = "Height (Å)"
                else:
                    fz, df, ext = mc.afm_lennard_jones(elements, xyz, *args, progress=progress)
                    img, label = (fz, "F_z (eV/Å)") if m == 3 else (df, "−dF_z/dz (eV/Å², Δf-like)")
            except mc.Cancelled:
                signals.failed.emit("Cancelled")
                return
            except MemoryError:
                signals.failed.emit("Not enough memory: use a larger pixel or a smaller structure/region")
                return
            except Exception as err:
                signals.failed.emit(f"{type(err).__name__}: {err}")
                return
            signals.done.emit((img, ext, label, m, time.time() - t0))

        self.compute_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.progress.setVisible(m != 0)
        self.status.setText(f"Computing {MODES[m]} for {len(xyz):,} atoms…")
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def cancel(self):
        if self._cancel is not None:
            self._cancel.set()
            self.status.setText("Cancelling…")

    def _finish_run(self):
        self.compute_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress.setVisible(False)

    def _computed(self, result):
        img, ext, label, m, seconds = result
        self._finish_run()
        self.image, self.extent, self.label = img, ext, label
        self.status.setText(f"{MODES[m]}: {img.shape[1]} × {img.shape[0]} pixels, {seconds:.1f} s")
        self._draw()

    def _compute_failed(self, message):
        self._finish_run()
        self.status.setText(message if message == "Cancelled" else f"⚠ {message}")

    def done(self, result):
        self.cancel()                         # stop a running computation when the dialog closes
        super().done(result)

    def _draw(self):
        from snow.gui.app.results_panel import _style_axes
        if self.image is None:
            return
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        x0, x1, y0, y1 = self.extent
        clim = None
        if self.mode.currentIndex() >= 2:       # AFM: colours from the particle, not the empty background
            values = self.image[self.image > self.image.min()] if self.mode.currentIndex() == 2 else self.image
            if values.size:
                clim = tuple(np.percentile(values, [2, 98]))
        im = ax.imshow(self.image, origin="lower", extent=(x0, x1, y0, y1), cmap=self.colormap.currentText(),
                       interpolation="bilinear", clim=clim)
        ax.set_xlabel("x (Å)")
        ax.set_ylabel("y (Å)")
        ax.set_aspect("equal")
        bar = self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label(self.label)
        _style_axes(ax)
        self.canvas.draw_idle()

    def save(self):
        if self.image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save image", os.path.join(self.window._last_dir(),
                                                                              "simulated.png"),
                                              "PNG with axes (*.png);;Raw image (*.tif *.tiff);;NumPy (*.npy)")
        if not path:
            return
        if path.endswith(".npy"):
            np.save(path, self.image)
        elif path.endswith((".tif", ".tiff")):
            from PIL import Image
            img = self.image - self.image.min()
            img = (65535 * img / (img.max() or 1)).astype(np.uint16)
            Image.fromarray(img[::-1]).save(path)
        else:
            self.fig.savefig(path, dpi=200)
        self.status.setText(f"Saved {path}")
