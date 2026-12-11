"""Results panel of orbital-projected band structures and band unfolding (fatbands.json + fatbands.npz of the GPAW
fat-bands run or of the QE 'fatbands' task, snow.electronic.fatbands): fat bands with the weights of the chosen
elements / orbitals / atoms as marker sizes or as a color scale, and the unfolded spectral function A(k, E)."""

import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.results_panel import _figure_widget, _spin, _style_axes, ask_save_figure


def _ticks(ax, ticks, x):
    """Vertical lines and labels at the special points (labels at the same distance joined: X|U)."""
    pos, names = [], []
    for value, label in ticks:
        if pos and abs(pos[-1] - value) < 1e-6:
            if label != names[-1]:
                names[-1] = f"{names[-1]}|{label}"
            continue
        pos.append(value)
        names.append(label)
    for p in pos:
        ax.axvline(p, color="0.5", lw=0.6)
    ax.set_xticks(pos)
    ax.set_xticklabels(names)
    ax.set_xlim(float(np.min(x)), float(np.max(x)))


def _buttons(layout, items):
    row = QHBoxLayout()
    row.addStretch(1)
    for label, slot in items:
        b = QPushButton(icons.icon("save"), label)
        b.clicked.connect(slot)
        row.addWidget(b)
    layout.addLayout(row)
    return row


class FatBandsTab(QWidget):
    def __init__(self, window, fat, directory):
        super().__init__()
        self.window, self.fat, self.directory = window, fat, directory
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)
        left = QWidget()
        form = QFormLayout(left)
        self.group = QComboBox()
        self.group.addItems(["element", "element+l", "l", "atom", "atom+l"])
        self.group.setCurrentText("element+l")
        form.addRow("Projections by", self.group)
        self.items = QListWidget()
        form.addRow(self.items)
        self.only_selected = QCheckBox("Only the selected / picked atoms")
        self.only_selected.setToolTip("Atoms of the structure on screen (same order as in the calculation)")
        form.addRow(self.only_selected)
        self.style = QComboBox()
        self.style.addItems(["markers sized by weight", "color scale (first checked group)"])
        form.addRow("Show", self.style)
        self.scale = _spin(0.1, 50.0, 4.0, 0.5, 1)
        self.scale.setToolTip("Marker size (or color range) relative to the weights")
        form.addRow("Scale", self.scale)
        self.normalize = QCheckBox("Weights as fractions of the projected total")
        self.normalize.setToolTip("Divide by the sum of all the projections of each state (the PAW sphere or Löwdin "
                                  "weights do not add up to 1)")
        form.addRow(self.normalize)
        self.reference = QComboBox()
        self.reference.addItems(["E − E_F", "absolute"])
        if fat.fermi is None:
            self.reference.setCurrentText("absolute")
        form.addRow("Energy", self.reference)
        self.emin = _spin(-1e4, 1e4, -10.0, 0.5)
        self.emax = _spin(-1e4, 1e4, 5.0, 0.5)
        if fat.fermi is None:
            self.emin.setValue(float(fat.energies.min()))
            self.emax.setValue(float(fat.energies.max()))
        form.addRow("E from", self.emin)
        form.addRow("to", self.emax)
        self.spin = QComboBox()
        self.spin.addItems(["up", "down"] if fat.energies.shape[2] == 2 else ["—"])
        form.addRow("Spin", self.spin)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setProperty("muted", True)
        form.addRow(self.info)
        split.addWidget(left)
        self.fig, self.canvas = _figure_widget(6.5, 4.2)
        split.addWidget(self.canvas)
        split.setSizes([280, 720])
        _buttons(layout, [("Save figure…", self.save_figure), ("Export CSV…", self.export)])
        self.group.currentTextChanged.connect(self._fill_items)
        for w in (self.style, self.reference, self.spin):
            w.currentIndexChanged.connect(self._plot)
        for w in (self.scale, self.emin, self.emax):
            w.valueChanged.connect(self._plot)
        for w in (self.only_selected, self.normalize):
            w.toggled.connect(self._plot)
        self.items.itemChanged.connect(lambda _i: self._plot())
        self._fill_items()

    def _atoms(self):
        if not self.only_selected.isChecked() or self.window is None:
            return None
        w = self.window
        frame = getattr(w, "output", None)
        picked = list(getattr(getattr(w, "viewport", None), "picks", []) or [])
        sel = []
        if frame is not None and "Selection" in frame.properties:
            sel = np.flatnonzero(np.asarray(frame.properties["Selection"]).astype(bool)).tolist()
        return set(sel) | set(picked)

    def curves(self):
        """{label: (n_k, n_b) weights} of the checked groups for the chosen spin."""
        groups = self.fat.grouped(self.group.currentText(), self._atoms())
        s = max(0, self.spin.currentIndex())
        total = self.fat.weights[:, :, s, :].sum(axis=-1)
        out = {}
        for r in range(self.items.count()):
            it = self.items.item(r)
            if it.checkState() == Qt.Checked and it.text() in groups:
                w = groups[it.text()][:, :, s]
                if self.normalize.isChecked():
                    w = np.where(total > 1e-12, w / np.maximum(total, 1e-12), 0.0)
                out[it.text()] = w
        return out

    def _fill_items(self, *args):
        groups = self.fat.grouped(self.group.currentText())
        self.items.blockSignals(True)
        self.items.clear()
        for name in groups:
            it = QListWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            self.items.addItem(it)
        self.items.blockSignals(False)
        self._plot()

    def _shift(self):
        return self.fat.fermi if self.reference.currentText() == "E − E_F" and self.fat.fermi is not None else 0.0

    def _plot(self, *args):
        from matplotlib.collections import LineCollection
        fat = self.fat
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        s = max(0, self.spin.currentIndex())
        shift = self._shift()
        x = fat.x
        e = fat.energies[:, :, s] - shift
        for b in range(e.shape[1]):
            ax.plot(x, e[:, b], color="0.55", lw=0.7, zorder=1)
        curves = self.curves()
        scale = self.scale.value()
        if self.style.currentIndex() == 0:
            for k, (name, w) in enumerate(curves.items()):
                sizes = 10.0 * scale * np.clip(w, 0, None)
                xx = np.repeat(x[:, None], e.shape[1], axis=1)
                ax.scatter(xx.ravel(), e.ravel(), s=sizes.ravel(), color=f"C{k % 10}", alpha=0.55, lw=0,
                           label=name, zorder=2)
        elif curves:
            name, w = next(iter(curves.items()))
            vmax = max(float(np.nanmax(w)) * min(1.0, 4.0 / scale), 1e-9)
            for b in range(e.shape[1]):
                pts = np.stack([x, e[:, b]], axis=1)
                segs = np.stack([pts[:-1], pts[1:]], axis=1)
                lc = LineCollection(segs, cmap="plasma", norm=None, linewidths=2.2, zorder=2)
                lc.set_array(0.5 * (w[:-1, b] + w[1:, b]))
                lc.set_clim(0, vmax)
                ax.add_collection(lc)
            bar = fig.colorbar(lc, ax=ax, shrink=0.85)
            bar.set_label(f"{name} weight", color=theme.current().text)
            bar.ax.tick_params(colors=theme.current().text)
        _ticks(ax, fat.ticks, x)
        if fat.fermi is not None:
            ax.axhline(fat.fermi - shift, color=theme.current().accent, lw=0.8, ls="--")
        ax.set_ylim(self.emin.value(), self.emax.value())
        ax.set_ylabel("E − E_F (eV)" if shift else "E (eV)")
        if curves and self.style.currentIndex() == 0:
            legend = ax.legend(fontsize=7, frameon=False, ncol=2, markerscale=1.5, loc="upper right")
            for t in legend.get_texts():
                t.set_color(theme.current().text)
        _style_axes(ax)
        self.info.setText(f"{len(x)} k-points, {e.shape[1]} bands, {len(fat.proj_atom)} projections (atom, l)"
                          + (", spin polarized" if fat.energies.shape[2] == 2 else "")
                          + (f", E_F = {fat.fermi:.4f} eV" if fat.fermi is not None else ""))
        self.canvas.draw_idle()

    def save_figure(self):
        ask_save_figure(self, self.fig, os.path.join(self.directory, "fatbands.png"))

    def export(self, path=None):
        out = path or QFileDialog.getSaveFileName(self, "Export fat bands",
                                                  os.path.join(self.directory, "fatbands.csv"), "CSV (*.csv)")[0]
        if not out:
            return
        s = max(0, self.spin.currentIndex())
        curves = self.curves()
        nk, nb = self.fat.energies.shape[:2]
        rows = []
        for b in range(nb):
            for k in range(nk):
                rows.append([self.fat.x[k], b + 1, self.fat.energies[k, b, s]] + [w[k, b] for w in curves.values()])
        np.savetxt(out, np.array(rows), delimiter=",", comments="",
                   header=",".join(["k distance", "band", "E (eV)"] + list(curves)))


class UnfoldedTab(QWidget):
    def __init__(self, unfolded, directory, results):
        super().__init__()
        self.unf, self.directory, self.results = unfolded, directory, results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.width = _spin(0.005, 2.0, 0.1, 0.02, 3, " eV")
        self.width.setToolTip("Broadening (FWHM) of the spectral function")
        self.shape = QComboBox()
        self.shape.addItems(["lorentzian", "gaussian"])
        self.cmap = QComboBox()
        self.cmap.addItems(["Blues", "magma_r", "viridis", "inferno", "gray_r"])
        self.emin = _spin(-1e4, 1e4, -10.0, 0.5)
        self.emax = _spin(-1e4, 1e4, 5.0, 0.5)
        self.points = QCheckBox("Weights as points")
        for label, w in (("Width", self.width), ("", self.shape), ("Colormap", self.cmap), ("E from", self.emin),
                         ("to", self.emax), ("", self.points)):
            if label:
                row.addWidget(QLabel(label))
            row.addWidget(w)
        row.addStretch(1)
        layout.addLayout(row)
        m = results.get("supercell_matrix")
        info = QLabel(f"Supercell bands unfolded onto the primitive cell (M = {m}), path "
                      f"{results.get('unfold_path', '')}: A(k, E) = Σ_m P_m(k) δ(E − ε_m), energies relative to "
                      "the Fermi level. Weights 1: a band of the primitive cell; small: folded or broken by the "
                      "disorder.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        self.fig, self.canvas = _figure_widget(6.5, 4.2)
        layout.addWidget(self.canvas, 1)
        _buttons(layout, [("Save figure…", self.save_figure), ("Export A(k, E) CSV…", self.export)])
        for w in (self.width, self.emin, self.emax):
            w.valueChanged.connect(self._plot)
        for w in (self.shape, self.cmap):
            w.currentIndexChanged.connect(self._plot)
        self.points.toggled.connect(self._plot)
        self._plot()

    def spectral(self):
        from snow.electronic.fatbands import spectral_function
        shift = self.unf.fermi or 0.0
        grid = np.linspace(self.emin.value(), self.emax.value(), 600)
        return grid, spectral_function(self.unf, grid + shift, self.width.value(), self.shape.currentText())

    def _plot(self, *args):
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        x = self.unf.x
        shift = self.unf.fermi or 0.0
        if self.points.isChecked():
            xx = np.repeat(x[:, None], self.unf.energies.shape[1], axis=1)
            ax.scatter(xx.ravel(), (self.unf.energies - shift).ravel(), s=25 * self.unf.weights.ravel(),
                       color=theme.current().accent, lw=0)
        else:
            grid, a = self.spectral()
            ax.pcolormesh(x, grid, a.T, cmap=self.cmap.currentText(), shading="nearest",
                          vmax=np.percentile(a, 99.5) or None)
        _ticks(ax, self.unf.ticks, x)
        ax.axhline(0.0, color="0.5", lw=0.8, ls="--")
        ax.set_ylim(self.emin.value(), self.emax.value())
        ax.set_ylabel("E − E_F (eV)")
        _style_axes(ax)
        self.canvas.draw_idle()

    def save_figure(self):
        ask_save_figure(self, self.fig, os.path.join(self.directory, "unfolded.png"))

    def export(self, path=None):
        out = path or QFileDialog.getSaveFileName(self, "Export the spectral function",
                                                  os.path.join(self.directory, "unfolded.csv"), "CSV (*.csv)")[0]
        if not out:
            return
        grid, a = self.spectral()
        k, e = np.meshgrid(self.unf.x, grid, indexing="ij")
        np.savetxt(out, np.column_stack([k.ravel(), e.ravel(), a.ravel()]), delimiter=",",
                   header="k distance,E - E_F (eV),A(k E) (1/eV)", comments="")


class FatBandsPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        from snow.electronic.fatbands import load
        self.window, self.results, self.path = window, results, path
        directory = os.path.dirname(os.path.abspath(path))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel("Fat bands" + (" and band unfolding" if results.get("supercell_matrix") else ""))
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        steps = results.get("steps")
        text = (" → ".join(f"{s['name']} {'✓' if s['ok'] else '✗'}" for s in steps) + ". " if steps else "") + \
            f"{results.get('method', '')}" + (f", {results['xc']}" if results.get("xc") else "") + \
            (f", {results['mode']}" if results.get("mode") else "") + f". {directory}"
        info = QLabel(text)
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        fat, unf = load(results, directory)
        self.tabs = tabs
        if fat is not None:
            tabs.addTab(FatBandsTab(window, fat, directory), "Fat bands")
        if unf is not None:
            tabs.addTab(UnfoldedTab(unf, directory, results), "Unfolded bands")
        if not tabs.count():
            tabs.addTab(QLabel("No projections in the results (see the run outputs)."), "Results")


def make_panel(window, data, path):
    return "Fat bands", FatBandsPanel(window, data, path)
