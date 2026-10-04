"""Data inspector panels for electronic structure: (projected) density of states with d-band centre, and band
structures with the band gap."""

import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSplitter, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.results_panel import _figure_widget, _style_axes


def _spin(lo, hi, value, step=0.1, decimals=2, special=None):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    if special:
        w.setSpecialValueText(special)
    w.setValue(value)
    return w


def _smooth(energy, y, sigma):
    """Extra Gaussian broadening (eV) of a DOS sampled on a uniform grid."""
    if sigma <= 0 or len(energy) < 3:
        return y
    de = energy[1] - energy[0]
    half = int(4 * sigma / de) + 1
    x = np.arange(-half, half + 1) * de
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    if y.ndim == 1:
        return np.convolve(y, kernel, mode="same")
    return np.stack([np.convolve(y[:, s], kernel, mode="same") for s in range(y.shape[1])], 1)


class _Panel(QWidget):
    def _buttons(self, layout, export):
        row = QHBoxLayout()
        row.addStretch(1)
        for text, slot, icon in (("Save figure…", self._save_figure, "save"), ("Export CSV…", export, "save")):
            b = QPushButton(icons.icon(icon), text)
            b.clicked.connect(slot)
            row.addWidget(b)
        layout.addLayout(row)

    def _save_figure(self):
        out, _ = QFileDialog.getSaveFileName(self, "Save figure", os.path.join(self.directory, self.figure_name),
                                             "Images (*.png *.pdf *.svg)")
        if out:
            self.fig.savefig(out, dpi=200)


class DosPanel(_Panel):
    figure_name = "dos.png"

    def __init__(self, window, dos):
        super().__init__()
        self.window, self.dos = window, dos
        self.directory = os.path.dirname(dos.source) if dos.source else os.getcwd()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel("Density of states")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        info = QLabel(f"{os.path.basename(dos.source)} — {len(dos.projections)} projection(s), "
                      + ("spin polarized" if dos.spin else "spin unpolarized")
                      + (f", E_F = {dos.fermi:.4f} eV" if dos.fermi is not None else ", Fermi energy unknown"))
        info.setProperty("muted", True)
        info.setWordWrap(True)
        layout.addWidget(info)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)
        left = QWidget()
        form = QFormLayout(left)
        self.group = QComboBox()
        self.group.addItems(["element", "element+orbital", "orbital", "atom"])
        self.group.setCurrentText("element+orbital")
        form.addRow("Projections by", self.group)
        self.items = QListWidget()
        form.addRow(self.items)
        self.total = QCheckBox("Total DOS")
        self.total.setChecked(True)
        form.addRow(self.total)
        self.only_selected = QCheckBox("Only the selected / picked atoms")
        self.only_selected.setToolTip("Atoms of the structure on screen (same order as in the calculation)")
        form.addRow(self.only_selected)
        self.reference = QComboBox()
        self.reference.addItems(["E − E_F", "absolute"])
        if dos.fermi is None:
            self.reference.setCurrentText("absolute")
        form.addRow("Energy", self.reference)
        self.fermi = _spin(-1e4, 1e4, dos.fermi if dos.fermi is not None else 0.0, 0.01, 4)
        form.addRow("Fermi energy (eV)", self.fermi)
        lo, hi = (-10.0, 5.0) if dos.fermi is not None else (float(dos.energy.min()), float(dos.energy.max()))
        self.emin = _spin(-1e4, 1e4, lo)
        self.emax = _spin(-1e4, 1e4, hi)
        form.addRow("Window from", self.emin)
        form.addRow("to", self.emax)
        self.spin_mode = QComboBox()
        self.spin_mode.addItems(["up / down mirrored", "sum"])
        self.spin_mode.setEnabled(dos.spin)
        form.addRow("Spin", self.spin_mode)
        self.sigma = _spin(0, 2, 0.0, 0.02, 3, special="none")
        form.addRow("Extra smearing σ (eV)", self.sigma)
        self.fill = QCheckBox("Fill the projections")
        self.fill.setChecked(True)
        form.addRow(self.fill)
        self.moments = QLabel()
        self.moments.setWordWrap(True)
        self.moments.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow(self.moments)
        split.addWidget(left)
        self.fig, self.canvas = _figure_widget(6, 3.4)
        split.addWidget(self.canvas)
        split.setSizes([280, 700])
        self._buttons(layout, self._export)
        for w in (self.group,):
            w.currentTextChanged.connect(self._fill_items)
        for w in (self.reference, self.spin_mode):
            w.currentTextChanged.connect(self._plot)
        for w in (self.fermi, self.emin, self.emax, self.sigma):
            w.valueChanged.connect(self._plot)
        for w in (self.total, self.only_selected, self.fill):
            w.toggled.connect(self._plot)
        self.items.itemChanged.connect(lambda _i: self._plot())
        self._fill_items()

    def _atoms(self):
        if not self.only_selected.isChecked():
            return None
        w = self.window
        frame = getattr(w, "output", None)
        picked = list(getattr(w.viewport, "picks", []) or [])
        sel = []
        if frame is not None and "Selection" in frame.properties:
            sel = np.flatnonzero(np.asarray(frame.properties["Selection"]).astype(bool)).tolist()
        atoms = sorted(set(sel) | set(picked))
        return {a + 1 for a in atoms} if atoms else set()

    def curves(self):
        """{label: (n_e, n_spin)} of the checked projections (and the total)."""
        groups = self.dos.grouped(self.group.currentText(), self._atoms())
        out = {}
        if self.total.isChecked():
            out["Total"] = self.dos.total
        for r in range(self.items.count()):
            it = self.items.item(r)
            if it.checkState() == Qt.Checked and it.text() in groups:
                out[it.text()] = groups[it.text()]
        return out

    def _fill_items(self, *args):
        groups = self.dos.grouped(self.group.currentText())
        self.items.blockSignals(True)
        self.items.clear()
        for name in groups:
            it = QListWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            self.items.addItem(it)
        self.items.blockSignals(False)
        self._plot()

    def _plot(self, *args):
        from snow.electronic.dos import band_moments
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        ef = self.fermi.value()
        shift = ef if self.reference.currentText() == "E − E_F" else 0.0
        e = self.dos.energy - shift
        mirrored = self.dos.spin and self.spin_mode.currentText().startswith("up")
        sigma = self.sigma.value()
        lines = []
        for k, (name, y) in enumerate(self.curves().items()):
            y = _smooth(self.dos.energy, np.asarray(y, float), sigma)
            color = "0.45" if name == "Total" else f"C{(k - 1) % 10}"
            fill = self.fill.isChecked() and name != "Total"
            if mirrored and y.shape[1] == 2:
                up, dn = np.abs(y[:, 0]), -np.abs(y[:, 1])
                ax.plot(e, up, color=color, lw=1.1, label=name)
                ax.plot(e, dn, color=color, lw=1.1)
                if fill:
                    ax.fill_between(e, 0, up, color=color, alpha=0.25, lw=0)
                    ax.fill_between(e, 0, dn, color=color, alpha=0.25, lw=0)
            else:
                yy = np.abs(y).sum(1)
                ax.plot(e, yy, color=color, lw=1.1, label=name)
                if fill:
                    ax.fill_between(e, 0, yy, color=color, alpha=0.25, lw=0)
            lines.append(name)
        if mirrored:
            ax.axhline(0, color="0.5", lw=0.6)
        if self.dos.fermi is not None or shift:
            ax.axvline(ef - shift, color=theme.current().accent, lw=1, ls="--", label="E_F")
        ax.set_xlim(self.emin.value(), self.emax.value())
        ax.set_xlabel("E − E_F (eV)" if shift else "E (eV)")
        ax.set_ylabel("DOS (states/eV)")
        if lines:
            legend = ax.legend(fontsize=7, frameon=False, ncol=2)
            for text in legend.get_texts():
                text.set_color(theme.current().text)
        _style_axes(ax)
        self.canvas.draw_idle()
        # band centres of the projections (d-band centre for the d orbitals)
        rows = []
        for name, y in self.curves().items():
            if name == "Total":
                continue
            c_all, w_all, n_all = band_moments(self.dos.energy, y)
            c_occ, _w, n_occ = band_moments(self.dos.energy, y, emax=ef)
            rows.append(f"<b>{name}</b>: centre {c_all - ef:+.3f} eV (occupied {c_occ - ef:+.3f}), width "
                        f"{w_all:.3f} eV, {n_occ:.2f} of {n_all:.2f} states occupied")
        self.moments.setText("Band centres relative to E_F:<br>" + "<br>".join(rows) if rows else "")

    def _export(self):
        out, _ = QFileDialog.getSaveFileName(self, "Export DOS", os.path.join(self.directory, "dos.csv"),
                                             "CSV (*.csv)")
        if not out:
            return
        curves = self.curves()
        cols, names = [self.dos.energy], ["E (eV)"]
        for name, y in curves.items():
            for s in range(y.shape[1]):
                cols.append(y[:, s])
                names.append(name + ("" if y.shape[1] == 1 else (" up" if s == 0 else " down")))
        np.savetxt(out, np.column_stack(cols), delimiter=",", header=",".join(names), comments="")


class BandsPanel(_Panel):
    figure_name = "bands.png"

    def __init__(self, window, bands, labels=None):
        """labels: {k index: label} of the special points when the path is known (e.g. from the workflow)."""
        super().__init__()
        self.window, self.bands = window, bands
        self.known = {int(k): v for k, v in (labels or {}).items() if int(k) < len(bands.distances)}
        self.directory = os.path.dirname(bands.source) if bands.source else os.getcwd()
        self.dos = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel("Band structure")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setProperty("muted", True)
        layout.addWidget(self.info)
        row = QHBoxLayout()
        special = sorted(self.known) if self.known else bands.special_points()
        self.special = special
        self.labels = QLineEdit(" ".join(self.known[k] for k in special) if self.known else
                                " ".join("Γ" if k == 0 else "·" for k in special))
        self.labels.setToolTip("Labels of the special points (path ends, kinks and jumps) separated by spaces; "
                               "G or Gamma is written Γ")
        row.addWidget(QLabel("Labels"))
        row.addWidget(self.labels, 1)
        self.reference = QComboBox()
        self.reference.addItems(["E − E_F", "E − VBM", "absolute"])
        row.addWidget(self.reference)
        self.emin = _spin(-1e4, 1e4, -12.0)
        self.emax = _spin(-1e4, 1e4, 6.0)
        row.addWidget(QLabel("E from"))
        row.addWidget(self.emin)
        row.addWidget(QLabel("to"))
        row.addWidget(self.emax)
        add_dos = QPushButton("Add DOS…")
        add_dos.setToolTip("Show a density of states (projwfc.x, DOSCAR) next to the bands")
        add_dos.clicked.connect(self._add_dos)
        row.addWidget(add_dos)
        layout.addLayout(row)
        self.fig, self.canvas = _figure_widget(7, 3.6)
        layout.addWidget(self.canvas, 1)
        self._buttons(layout, self._export)
        self.labels.editingFinished.connect(self._plot)
        self.reference.currentTextChanged.connect(self._plot)
        for w in (self.emin, self.emax):
            w.valueChanged.connect(self._plot)
        g = bands.gap()
        if g and not g["metal"]:
            self.reference.setCurrentText("E − VBM")      # insulators: the scf E_F may lie below the VBM
        elif bands.fermi is None:
            self.reference.setCurrentText("absolute")
        self._plot()

    def _shift(self):
        g = self.bands.gap()
        mode = self.reference.currentText()
        if mode == "E − E_F" and self.bands.fermi is not None:
            return self.bands.fermi
        if mode == "E − VBM" and g:
            return g["vbm"]
        return 0.0

    def _add_dos(self):
        from snow.electronic.dos import read_dos
        path, _ = QFileDialog.getOpenFileName(self, "Density of states", self.directory,
                                              "DOS (*.pdos_tot DOSCAR*);;All files (*)")
        if path:
            self.dos = read_dos(path, self.bands.fermi)
            self._plot()

    def _plot(self, *args):
        b = self.bands
        fig = self.fig
        fig.clear()
        if self.dos is not None:
            gs = fig.add_gridspec(1, 2, width_ratios=[3, 1])
            ax, ax_dos = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        else:
            ax, ax_dos = fig.add_subplot(111), None
        shift = self._shift()
        x = b.distances
        segments = np.split(np.arange(len(x)), b.breaks)
        colors = [theme.current().accent, "#e0703a"]
        for s in range(b.energies.shape[2]):
            for seg in segments:
                ax.plot(x[seg], b.energies[seg, :, s] - shift, color=colors[s], lw=1.1,
                        label=(["spin up", "spin down"][s] if b.energies.shape[2] == 2 and seg is segments[0] else
                               None))
        special = self.special
        texts = [t.replace("Gamma", "Γ").replace("G", "Γ") if t in ("G", "Gamma") else t
                 for t in self.labels.text().split()]
        ticks, names = [], []
        for k, idx in enumerate(special):
            pos = x[idx]
            if ticks and abs(ticks[-1] - pos) < 1e-9:          # a jump: both labels on the same tick
                if k < len(texts) and texts[k] != "·":
                    names[-1] = f"{names[-1]}|{texts[k]}"
                continue
            ticks.append(pos)
            names.append(texts[k] if k < len(texts) and texts[k] != "·" else "")
            ax.axvline(pos, color="0.5", lw=0.6)
        ax.set_xticks(ticks)
        ax.set_xticklabels(names)
        ax.set_xlim(x.min(), x.max())
        ref = self.reference.currentText()
        if b.fermi is not None and ref != "E − VBM":
            ax.axhline(b.fermi - shift, color="0.5", lw=0.8, ls="--")
        g = b.gap()
        text = f"{os.path.basename(b.source)}: {len(x)} k-points, {b.energies.shape[1]} bands" + \
            (", spin polarized" if b.energies.shape[2] == 2 else "") + \
            (f", E_F = {b.fermi:.4f} eV" if b.fermi is not None else "")
        if g:
            if g["metal"]:
                text += " — metallic (bands cross the Fermi level)"
            else:
                text += (f" — {'direct' if g['direct'] else 'indirect'} gap {g['gap']:.3f} eV (VBM {g['vbm']:.3f}, "
                         f"CBM {g['cbm']:.3f} eV)")
                ax.plot([x[g["k_vbm"]]], [g["vbm"] - shift], "o", color="#3fbf7f", ms=6)
                ax.plot([x[g["k_cbm"]]], [g["cbm"] - shift], "o", color="#ef6a5a", ms=6)
        self.info.setText(text)
        ax.set_ylim(self.emin.value(), self.emax.value())
        ax.set_ylabel({"E − E_F": "E − E_F (eV)", "E − VBM": "E − VBM (eV)"}.get(ref, "E (eV)")
                      if shift else "E (eV)")
        _style_axes(ax)
        if ax_dos is not None:
            d = self.dos
            y = np.abs(d.total).sum(1)
            ax_dos.plot(y, d.energy - shift, color="0.45", lw=1)
            for k, (name, yy) in enumerate(d.grouped("element+orbital").items()):
                ax_dos.plot(np.abs(yy).sum(1), d.energy - shift, lw=1, color=f"C{k}", label=name)
            ax_dos.set_ylim(ax.get_ylim())
            ax_dos.set_yticklabels([])
            ax_dos.set_xlabel("DOS")
            legend = ax_dos.legend(fontsize=6, frameon=False)
            for t in legend.get_texts():
                t.set_color(theme.current().text)
            _style_axes(ax_dos)
        self.canvas.draw_idle()

    def _export(self):
        out, _ = QFileDialog.getSaveFileName(self, "Export bands", os.path.join(self.directory, "bands.csv"),
                                             "CSV (*.csv)")
        if not out:
            return
        b = self.bands
        cols = [b.distances] + [b.energies[:, i, s] for s in range(b.energies.shape[2])
                                for i in range(b.energies.shape[1])]
        names = ["k distance"] + [f"band {i + 1}" + ("" if b.energies.shape[2] == 1 else f" spin {s + 1}")
                                  for s in range(b.energies.shape[2]) for i in range(b.energies.shape[1])]
        np.savetxt(out, np.column_stack(cols), delimiter=",", header=",".join(names), comments="")
