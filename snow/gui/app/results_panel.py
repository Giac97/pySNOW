"""Panels of the data inspector showing results of runs and analyses: vibrational modes (animated in the viewport),
IR spectrum and thermochemistry, phonon bands and DOS, adsorption energies, NEB summary, isomer clusters, xTB
electronic properties (charges, Fukui indices, bond orders, orbitals, UV/Vis) and ML training sets."""

import os
import re

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QPushButton, QScrollArea,
                               QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme


class _Item(QTableWidgetItem):
    """Table item sorting numerically when both values are numbers (the text is formatted)."""

    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if a is not None and b is not None:
            return a < b
        return self.text() < other.text()      # (QTableWidgetItem.__lt__ would call this method again)


def _item(value, fmt="{:.4f}"):
    text = value if isinstance(value, str) else ("–" if value is None else fmt.format(value))
    item = _Item(text)
    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    if not isinstance(value, str) and value is not None:
        item.setData(Qt.UserRole, float(value))
        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return item


class ResultsTable(QWidget):
    """Title, summary, a table and a row of buttons; `rowActivated(row)` on double click."""

    rowActivated = Signal(int)

    def __init__(self, title, summary, columns, rows, formats=None, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel(title)
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        self.summary = QLabel(summary)
        self.summary.setWordWrap(True)
        self.summary.setProperty("muted", True)
        layout.addWidget(self.summary)
        self.body = QHBoxLayout()
        layout.addLayout(self.body, 1)
        self.table = QTableWidget(len(rows), len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        formats = formats or [None] * len(columns)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                self.table.setItem(r, c, _item(value, formats[c] or "{:.4f}"))
        self.table.cellDoubleClicked.connect(lambda r, _c: self.rowActivated.emit(r))
        self.body.addWidget(self.table, 1)
        self.buttons = QHBoxLayout()
        self.buttons.addStretch(1)
        layout.addLayout(self.buttons)

    def add_button(self, text, slot, icon=None, tip=""):
        b = QPushButton(text)
        if icon:
            b.setIcon(icons.icon(icon))
        b.setToolTip(tip)
        b.clicked.connect(slot)
        self.buttons.insertWidget(self.buttons.count() - 1, b)
        return b

    def selected_row(self):
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1


def _figure_widget(width=5, height=3.2):
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    t = theme.current()
    fig = Figure(figsize=(width, height), layout="constrained")
    fig.patch.set_facecolor(t.surface)
    canvas = FigureCanvasQTAgg(fig)
    canvas.setMinimumHeight(int(90 * height))
    return fig, canvas


def ask_save_figure(parent, fig, default_path, dpi=200, **savefig_kwargs):
    """Ask for an image file (PNG, PDF or SVG; `default_path` proposed) and save the matplotlib figure there."""
    out, _ = QFileDialog.getSaveFileName(parent, "Save figure", default_path, "Images (*.png *.pdf *.svg)")
    if out:
        fig.savefig(out, dpi=dpi, **savefig_kwargs)


def _spin(lo, hi, value, step, decimals=2, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    return w


def _style_axes(ax):
    t = theme.current()
    fg = t.text
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_color(fg)
    ax.tick_params(colors=fg)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.title.set_color(fg)


# ---------------------------------------------------------------------------------------------
# Vibrations
# ---------------------------------------------------------------------------------------------

class VibrationsPanel(ResultsTable):
    def __init__(self, window, results, path):
        freqs = results["frequencies_cm"]
        energies = results["energies_eV"]
        n_rigid = 6 if not any(results.get("pbc") or []) and len(results["indices"]) == len(results["elements"]) \
            else 0
        order = np.argsort(np.abs(freqs))
        rigid = set(order[:n_rigid].tolist()) if n_rigid else set()
        ir = results.get("ir_intensities_km_mol")
        raman = results.get("raman_activities_A4_amu")
        depol = results.get("depolarization_ratios")
        rows = []
        for k, (f, e) in enumerate(zip(freqs, energies)):
            note = "imaginary" if f < -10 else ""
            if k in rigid:
                note = "translation/rotation"
            rows.append([k, f, 1000 * e] + ([ir[k]] if ir else []) + ([raman[k], depol[k]] if raman else [])
                        + [note])
        imaginary = sum(f < -10 for f in freqs)
        summary = (f"{len(freqs)} modes of {len(results['indices'])} atom(s); zero-point energy "
                   f"{results['zpe_eV']:.4f} eV; {imaginary} imaginary mode(s) (shown as negative frequencies)"
                   + (": not a minimum, relax further" if imaginary else "")
                   + ". Double click a mode to animate it in the viewport.")
        columns = (["Mode", "Frequency (cm⁻¹)", "Energy (meV)"] + (["IR (km/mol)"] if ir else [])
                   + (["Raman (Å⁴/amu)", "Depol. ratio"] if raman else []) + ["Note"])
        super().__init__("Vibrational modes", summary, columns, rows,
                         ["{:.0f}", "{:.1f}", "{:.2f}"] + (["{:.2f}"] if ir else [])
                         + (["{:.2f}", "{:.2f}"] if raman else []) + [None])
        self.window, self.results, self.path = window, results, path
        self.rigid = rigid
        keep = [k for k, f in enumerate(freqs) if f > 10 and k not in rigid]
        self.real = np.array([freqs[k] for k in keep])
        self.ir = np.array([ir[k] for k in keep]) if ir else None
        self.raman = np.array([raman[k] for k in keep]) if raman else None
        side_tabs = QTabWidget()
        spectrum = QWidget()
        side = QVBoxLayout(spectrum)
        side.setContentsMargins(0, 0, 0, 0)
        if len(self.real):
            self.fig, canvas = _figure_widget(4, 2.6)
            side.addWidget(canvas, 1)
            row = QHBoxLayout()
            self.width = QDoubleSpinBox()
            self.width.setRange(1.0, 500.0)
            self.width.setValue(max(10.0, round(0.01 * self.real.max())))
            self.width.setSuffix(" cm⁻¹")
            self.width.setToolTip("Line width (FWHM) of the broadened spectrum")
            self.width.valueChanged.connect(self._plot)
            self.kind = QComboBox()
            self.kind.addItems([k for k, v in (("IR", self.ir), ("Raman", self.raman)) if v is not None]
                               or ["Modes"])
            self.kind.setToolTip("Raman: activities (xTB, qualitative intensities); IR: intensities")
            self.kind.currentTextChanged.connect(self._plot)
            row.addWidget(self.kind)
            row.addWidget(QLabel("Width"))
            row.addWidget(self.width)
            row.addStretch(1)
            side.addLayout(row)
            self._plot()
            side_tabs.addTab(spectrum, " / ".join(k for k, v in (("IR", self.ir), ("Raman", self.raman))
                                                  if v is not None) + " spectrum" if self.ir is not None
                             or self.raman is not None else "Spectrum")
        side_tabs.addTab(self._thermo_box(), "Thermochemistry")
        self.body.addWidget(side_tabs, 1)
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(0.05, 3.0)
        self.amplitude.setSingleStep(0.05)
        self.amplitude.setValue(0.4)
        self.amplitude.setSuffix(" Å")
        self.amplitude.setToolTip("Largest displacement of an atom in the animation")
        self.frames = QSpinBox()
        self.frames.setRange(4, 200)
        self.frames.setValue(24)
        self.frames.setToolTip("Frames per period")
        for label, w in (("Amplitude", self.amplitude), ("Frames", self.frames)):
            self.buttons.insertWidget(self.buttons.count() - 1, QLabel(label))
            self.buttons.insertWidget(self.buttons.count() - 1, w)
        self.add_button("Animate", lambda: self.animate(max(self.selected_row(), 0)), "play")
        self.add_button("Save mode (xyz movie)…", self.save_mode, "save")
        self.add_button("Back to the structure", self.back, "first")
        self.rowActivated.connect(self.animate)

    def _plot(self, *args):
        from snow.descriptors.vibrational import broadened_spectrum, lorentzian_spectrum
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        accent = theme.current().accent
        grid = np.linspace(0, self.real.max() * 1.15, 1200)
        kind = self.kind.currentText()
        if kind in ("IR", "Raman"):
            values = self.ir if kind == "IR" else self.raman
            ax.plot(grid, lorentzian_spectrum(self.real, grid, self.width.value(), values), color=accent)
            ax.vlines(self.real, 0, values, color=accent, lw=0.8, alpha=0.6)
            ax.set_ylabel("IR intensity (km/mol)" if kind == "IR" else "Raman activity (Å⁴/amu)")
            ax.set_title("IR spectrum" if kind == "IR" else "Raman spectrum (activities)")
            if kind == "IR":
                ax.invert_xaxis()
        else:
            ax.fill_between(grid, broadened_spectrum(self.real, grid, self.width.value()), alpha=0.3, color=accent)
            ax.vlines(self.real, 0, ax.get_ylim()[1] * 0.15, color=accent, lw=0.8)
            ax.set_yticks([])
            ax.set_title("Vibrational spectrum (modes broadened)")
        ax.set_xlabel("Wavenumber (cm⁻¹)")
        _style_axes(ax)
        fig.canvas.draw_idle()

    def _masses(self):
        if self.results.get("masses"):
            return np.asarray(self.results["masses"], float)
        from snow.misc.constants import mass
        return np.array([mass[e] for e in self.results["elements"]], float)

    def _thermo_box(self):
        from snow.descriptors.vibrational import rotor_geometry
        box = QWidget()
        form = QFormLayout(box)
        form.setContentsMargins(0, 4, 0, 0)
        note = QLabel("Rigid rotor / harmonic oscillator; translations, rotations and imaginary modes excluded")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        form.addRow(note)
        gas = not any(self.results.get("pbc") or []) and len(self.results["indices"]) == len(self.results["elements"])
        self.geometry = QComboBox()
        self.geometry.addItems(["harmonic", "nonlinear", "linear", "monatomic"])
        self.geometry.setCurrentText(rotor_geometry(self._masses(), self.results["positions"]) if gas
                                     else "harmonic")
        self.geometry.setToolTip("harmonic: vibrations only (adsorbates, solids, frozen clusters); nonlinear / "
                                 "linear: ideal gas molecule (translations and rotations added)")
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 5000.0)
        self.temperature.setValue(298.15)
        self.temperature.setSuffix(" K")
        self.pressure = QDoubleSpinBox()
        self.pressure.setRange(1e-6, 1e4)
        self.pressure.setDecimals(4)
        self.pressure.setValue(1.0)
        self.pressure.setSuffix(" bar")
        self.symmetry = QSpinBox()
        self.symmetry.setRange(1, 60)
        self.symmetry.setToolTip("Rotational symmetry number σ: 1 (C1), 2 (H2O, C2v), 3 (NH3), 12 (CH4, benzene)")
        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.0, 10.0)
        self.spin.setSingleStep(0.5)
        self.spin.setToolTip("Total spin S (0 closed shell, 0.5 doublet, 1 triplet)")
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0.0, 500.0)
        self.cutoff.setValue(50.0)
        self.cutoff.setSuffix(" cm⁻¹")
        self.cutoff.setToolTip("Quasi-RRHO: softer modes are raised to this value (0: plain harmonic). Soft modes "
                               "otherwise dominate the entropy with large errors")
        for label, w in (("Model", self.geometry), ("Temperature", self.temperature), ("Pressure", self.pressure),
                         ("Symmetry number σ", self.symmetry), ("Spin S", self.spin), ("Low-mode cutoff", self.cutoff)):
            form.addRow(label, w)
            (w.currentTextChanged if isinstance(w, QComboBox) else w.valueChanged).connect(self._thermo)
        self.thermo_label = QLabel()
        self.thermo_label.setWordWrap(True)
        self.thermo_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow(self.thermo_label)
        self._thermo()
        return box

    def thermo(self):
        """Thermochemistry for the current settings (dict of snow.descriptors.vibrational.thermochemistry)."""
        from snow.descriptors.vibrational import thermochemistry
        energies = np.asarray(self.results["energies_eV"], float)
        keep = [k for k, f in enumerate(self.results["frequencies_cm"]) if f > 10 and k not in self.rigid]
        return thermochemistry(energies[keep], self.temperature.value(), self.results.get("energy_eV", 0.0),
                               self.geometry.currentText(), self._masses(), self.results["positions"],
                               self.symmetry.value(), self.spin.value(), self.pressure.value() * 1e5,
                               self.cutoff.value())

    def _thermo(self, *args):
        t = self.thermo()
        corr = t["enthalpy"] - t["potential_energy"]
        self.thermo_label.setText(
            f"ZPE {t['zpe']:.4f} eV · H − E {corr:.4f} eV · S {1000 * t['entropy']:.4f} meV/K · "
            f"TS {t['ts']:.4f} eV<br><b>G − E = {t['free_energy'] - t['potential_energy']:.4f} eV</b>"
            f" (G = {t['free_energy']:.5f} eV)")

    def _frames(self, mode):
        from snow.gui.core.frame import Frame
        from snow.gui.core.ase_tasks import mode_frames
        elements, positions, vec = mode_frames(self.results, mode, self.amplitude.value(), self.frames.value())
        cell = self.results.get("cell")
        out = []
        for pos in positions:
            f = Frame(np.array(elements), pos, box=None if cell is None else np.asarray(cell, float),
                      pbc=tuple(self.results.get("pbc") or (False, False, False)),
                      properties={"Mode displacement": vec})
            f.attributes["Mode"] = mode
            f.attributes["Frequency (cm-1)"] = float(self.results["frequencies_cm"][mode])
            out.append(f)
        return out

    def animate(self, mode):
        from snow.gui.core.io import MemorySource
        if mode < 0:
            return
        w = self.window
        source = MemorySource(self._frames(mode), self.path, f"mode {mode}")
        w._set_source(source)
        w.anim.loop.setChecked(True)
        w.anim.play.setChecked(True)
        w.statusBar().showMessage(f"Mode {mode}: {self.results['frequencies_cm'][mode]:.1f} cm⁻¹", 8000)
        w.inspector.setCurrentWidget(self)

    def save_mode(self):
        from snow.gui.core.io import write_frame_xyz
        mode = max(self.selected_row(), 0)
        path, _ = QFileDialog.getSaveFileName(self, "Save mode", os.path.join(os.path.dirname(self.path),
                                                                             f"mode_{mode}.xyz"), "XYZ (*.xyz)")
        if path:
            for k, f in enumerate(self._frames(mode)):
                write_frame_xyz(path, f, mode="w" if k == 0 else "a")

    def back(self):
        self.window.anim.play.setChecked(False)
        directory = os.path.dirname(self.path)
        for name in ("vib.extxyz",):
            if os.path.exists(os.path.join(directory, name)):
                self.window.open_file(os.path.join(directory, name))
                self.window.anim.slider.setValue(0)
                return


class PhononsPanel(QScrollArea):
    def __init__(self, results, path, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        inner = QWidget()
        self.setWidget(inner)
        layout = QVBoxLayout(inner)
        heading = QLabel("Phonons")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        low = results.get("min_meV", 0.0)
        info = QLabel(f"Lowest phonon energy {low:.3f} meV: " + ("dynamically stable" if low > -0.5 else
                                                                 "imaginary modes (dynamically unstable)") +
                      f". {os.path.dirname(path)}")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        fig, canvas = _figure_widget(7, 3.6)
        gs = fig.add_gridspec(1, 2, width_ratios=[3, 1])
        ax, ax_dos = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        x = np.asarray(results["x"])
        bands = np.asarray(results["bands_meV"])
        color = theme.current().accent
        ax.plot(x, bands, color=color, lw=1.2)
        for xs in results["special_x"]:
            ax.axvline(xs, color="0.5", lw=0.6)
        ax.axhline(0, color="0.5", lw=0.6, ls="--")
        ax.set_xticks(results["special_x"])
        ax.set_xticklabels(["Γ" if lab == "G" else lab for lab in results["labels"]])
        ax.set_xlim(x.min(), x.max())
        ax.set_ylabel("Energy (meV)")
        ax_dos.plot(results["dos"], results["dos_meV"], color=color, lw=1.2)
        ax_dos.fill_betweenx(results["dos_meV"], 0, results["dos"], color=color, alpha=0.25)
        ax_dos.set_ylim(ax.get_ylim())
        ax_dos.set_yticklabels([])
        ax_dos.set_xticks([])
        ax_dos.set_xlabel("DOS")
        for a in (ax, ax_dos):
            _style_axes(a)
        layout.addWidget(canvas, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        save = QPushButton("Save figure…")
        save.setIcon(icons.icon("save"))
        save.clicked.connect(lambda: self._save(fig, path))
        row.addWidget(save)
        layout.addLayout(row)

    def _save(self, fig, path):
        out, _ = QFileDialog.getSaveFileName(self, "Save figure", os.path.join(os.path.dirname(path), "phonons.png"),
                                             "Images (*.png *.pdf *.svg)")
        if out:
            fig.savefig(out, dpi=200)


# ---------------------------------------------------------------------------------------------
# Adsorption, NEB, isomers
# ---------------------------------------------------------------------------------------------

class AdsorptionPanel(ResultsTable):
    def __init__(self, window, results, path):
        configs = sorted(results["configs"], key=lambda c: c["e_ads"])
        rows = [[c["config"], c["site"], " ".join(map(str, c["site_atoms"])), c["e_ads"], c["energy"],
                 c["anchor_shift"], "moved" if c["anchor_shift"] > 1.0 else ""] for c in configs]
        best = configs[0] if configs else None
        summary = (f"E_ads = E(configuration) − E(substrate) − E(molecule); E(substrate) = "
                   f"{results.get('e_substrate', float('nan')):.4f} eV, E(molecule) = "
                   f"{results.get('e_molecule', float('nan')):.4f} eV." +
                   (f" Most stable: configuration {best['config']} ({best['site']}), {best['e_ads']:.3f} eV." if best
                    else "") + " 'moved': the adsorbate left its starting site (> 1 Å). Double click to show the "
                               "relaxed configuration.")
        super().__init__("Adsorption energies", summary,
                         ["Config", "Site", "Site atoms", "E_ads (eV)", "E (eV)", "Anchor shift (Å)", "Note"], rows,
                         ["{:.0f}", None, None, "{:.4f}", "{:.4f}", "{:.2f}", None])
        self.window, self.path, self.configs = window, path, configs
        self.rowActivated.connect(self.show_config)
        self.add_button("Show relaxed configurations", lambda: self.show_config(-1), "open")

    def show_config(self, row):
        relaxed = os.path.join(os.path.dirname(self.path), "configs_relaxed.extxyz")
        if not os.path.exists(relaxed):
            return
        if self.window.open_file(relaxed) and row >= 0:
            self.window.anim.slider.setValue(self.configs[row]["config"] - 1)
        self.window.inspector.setCurrentWidget(self)


class NebPanel(ResultsTable):
    def __init__(self, window, results, path):
        e = np.asarray(results["energies"], float)
        rel = e - e[0]
        rows = [[k, rel[k], "saddle" if k == results["saddle_image"] else ""] for k in range(len(e))]
        summary = (f"Barrier: forward {results['barrier_forward']:.4f} eV, backward {results['barrier_backward']:.4f} "
                   f"eV; reaction energy {results['reaction_energy']:.4f} eV. Double click an image to show it.")
        super().__init__("Nudged elastic band", summary, ["Image", "E − E(initial) (eV)", "Note"], rows,
                         ["{:.0f}", "{:.4f}", None])
        fig, canvas = _figure_widget(4, 2.6)
        ax = fig.add_subplot(111)
        ax.plot(np.arange(len(e)), rel, "o-", color=theme.current().accent)
        ax.set_xlabel("Image")
        ax.set_ylabel("E − E₀ (eV)")
        _style_axes(ax)
        self.body.addWidget(canvas, 1)
        self.window, self.path = window, path
        self.rowActivated.connect(self.show_image)

    def show_image(self, row):
        band = os.path.join(os.path.dirname(self.path), "neb_band.extxyz")
        w = self.window
        if w.pipeline.source is None or os.path.abspath(w.pipeline.source.path) != os.path.abspath(band):
            if not os.path.exists(band) or not w.open_file(band):
                return
        w.anim.slider.setValue(row)
        w.inspector.setCurrentWidget(self)


class IsomersPanel(ResultsTable):
    def __init__(self, window, clusters, energy_name=None):
        rows = [[k, len(c.frames), c.representative, c.energy, c.motif,
                 ", ".join(map(str, c.frames[:12])) + (" …" if len(c.frames) > 12 else "")]
                for k, c in enumerate(clusters)]
        summary = (f"{len(clusters)} distinct structure(s)" + (f", sorted by {energy_name}" if energy_name else "") +
                   ". The representative is the lowest energy frame of each group (or its most typical frame). "
                   "Double click to show it.")
        super().__init__("Isomers", summary, ["Group", "Frames", "Representative", "Energy (eV)", "Motif",
                                              "Members"], rows, ["{:.0f}", "{:.0f}", "{:.0f}", "{:.4f}", None, None])
        self.window, self.clusters = window, clusters
        self.rowActivated.connect(lambda r: self.window.anim.slider.setValue(self.clusters[r].representative))
        self.add_button("Export representatives (extended XYZ)…", self.export, "save")

    def export(self):
        from snow.gui.core.io import write_frame_xyz
        w = self.window
        path, _ = QFileDialog.getSaveFileName(self, "Export isomers", os.path.join(w._last_dir(), "isomers.xyz"),
                                              "Extended XYZ (*.xyz)")
        if not path:
            return
        mods = w.pipeline.snapshot()
        for k, c in enumerate(self.clusters):
            frame, _ = w.pipeline.evaluate(c.representative, mods)
            frame.attributes["Isomer group"] = k
            write_frame_xyz(path, frame, mode="w" if k == 0 else "a")
        w.statusBar().showMessage(f"{len(self.clusters)} isomers written to {path}", 6000)


# ---------------------------------------------------------------------------------------------
# Porous materials: adsorption isotherm, framework stability
# ---------------------------------------------------------------------------------------------

_ISO_UNITS = {"mol/kg": "mol_kg", "cm³ STP/g": "cm3stp_g", "cm³ STP/cm³": "cm3stp_cm3",
              "molecules/cell": "molecules_per_cell"}


class IsothermPanel(ResultsTable):
    """Table and plot of a GCMC isotherm, with the reference isotherms of the database record if available."""

    def __init__(self, window, results, path):
        import json
        iso = results["isotherm"]
        st = results.get("settings", {})
        rows = [[r["pressure_bar"], r["molecules_per_cell"], r.get("error_per_cell"), r["mol_kg"], r["cm3stp_g"],
                 r["cm3stp_cm3"], r.get("qst_kj_mol"), r.get("fugacity_coefficient")] for r in iso]
        summary = (f"{st.get('adsorbate', '')} at {st.get('temperature', 0):g} K, {st.get('cycles', 0)} cycles "
                   f"(+{st.get('equilibration', 0)} equilibration) per pressure; absolute loading. "
                   f"Framework density {results.get('density_g_cm3', float('nan')):.3f} g/cm³. "
                   f"{os.path.dirname(path)}")
        super().__init__("Adsorption isotherm (GCMC)", summary,
                         ["P (bar)", "Molecules/cell", "± (block)", "mol/kg", "cm³ STP/g", "cm³ STP/cm³",
                          "Qst (kJ/mol)", "φ"], rows,
                         ["{:g}", "{:.3f}", "{:.3f}", "{:.4f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.4f}"])
        self.iso, self.path = iso, path
        self.refs = []
        ref_path = os.path.join(os.path.dirname(path), "reference_isotherms.json")
        if os.path.isfile(ref_path):
            try:
                with open(ref_path) as f:
                    self.refs = json.load(f)
            except (OSError, ValueError):
                self.refs = []
        right = QVBoxLayout()
        row = QHBoxLayout()
        from PySide6.QtWidgets import QCheckBox, QComboBox
        self.units = QComboBox()
        self.units.addItems(list(_ISO_UNITS))
        known = [u for u, k in _ISO_UNITS.items() if any(r.get("key") == k for r in self.refs)]
        if known:
            self.units.setCurrentText(known[0])
        self.log_p = QCheckBox("log P")
        row.addWidget(QLabel("Loading"))
        row.addWidget(self.units)
        row.addWidget(self.log_p)
        row.addStretch(1)
        right.addLayout(row)
        self.fig, canvas = _figure_widget(4.5, 3.0)
        self.canvas = canvas
        right.addWidget(canvas, 1)
        self.body.addLayout(right, 1)
        self.units.currentTextChanged.connect(self._plot)
        self.log_p.toggled.connect(self._plot)
        self.add_button("Save figure…", self._save, "save")
        self.add_button("Export CSV…", self._export, "save")
        if self.refs:
            self.summary.setText(self.summary.text() + f" Reference: {len(self.refs)} isotherm(s) of the database "
                                                       "record (same gas and temperature).")
        self._plot()

    def _plot(self):
        key = _ISO_UNITS[self.units.currentText()]
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        p = [r["pressure_bar"] for r in self.iso]
        q = [r[key] for r in self.iso]
        err = None
        if key == "molecules_per_cell":
            err = [r.get("error_per_cell") or 0 for r in self.iso]
        elif key == "mol_kg" and self.iso and self.iso[0]["molecules_per_cell"]:
            f = self.iso[0]["mol_kg"] / self.iso[0]["molecules_per_cell"]
            err = [(r.get("error_per_cell") or 0) * f for r in self.iso]
        ax.errorbar(p, q, yerr=err, fmt="o-", color=theme.current().accent, label="pySNOW GCMC", capsize=2)
        for k, ref in enumerate(r for r in self.refs if r.get("key") == key):
            ax.plot(ref["pressure_bar"], ref["loading"], "s--", mfc="none", label=ref["label"][:48])
        if self.log_p.isChecked():
            ax.set_xscale("log")
        ax.set_xlabel("Pressure (bar)")
        ax.set_ylabel(f"Loading ({self.units.currentText()})")
        legend = ax.legend(fontsize=7, frameon=False)
        for text in legend.get_texts():
            text.set_color(theme.current().text)
        _style_axes(ax)
        self.canvas.draw_idle()

    def _save(self):
        out, _ = QFileDialog.getSaveFileName(self, "Save figure", os.path.join(os.path.dirname(self.path),
                                                                               "isotherm.png"),
                                             "Images (*.png *.pdf *.svg)")
        if out:
            self.fig.savefig(out, dpi=200)

    def _export(self):
        out, _ = QFileDialog.getSaveFileName(self, "Export isotherm", os.path.join(os.path.dirname(self.path),
                                                                                   "isotherm.csv"), "CSV (*.csv)")
        if out:
            keys = ["pressure_bar", "molecules_per_cell", "error_per_cell", "mol_kg", "cm3stp_g", "cm3stp_cm3",
                    "qst_kj_mol", "fugacity_coefficient"]
            with open(out, "w") as f:
                f.write(",".join(keys) + "\n")
                for r in self.iso:
                    f.write(",".join("" if r.get(k) is None else f"{r[k]:.6g}" for k in keys) + "\n")


class StabilityPanel(ResultsTable):
    """Cell before/after relaxation, displacements and the equation of state."""

    def __init__(self, window, results, path):
        r = results
        ci, cr = r.get("cell_initial", [None] * 6), r.get("cell_relaxed", [None] * 6)
        names = ["a (Å)", "b (Å)", "c (Å)", "α (°)", "β (°)", "γ (°)"]
        rows = [[n, x, y, (y - x) / x * 100 if x and y is not None else None] for n, x, y in zip(names, ci, cr)]
        rows.append(["Volume (Å³)", r.get("volume_initial"), r.get("volume_relaxed"),
                     (r["volume_relaxed"] / r["volume_initial"] - 1) * 100 if r.get("volume_initial") else None])
        dv = rows[-1][3]
        verdict = ""
        if dv is not None:
            verdict = ("stable (small change on relaxation)" if abs(dv) < 3 else
                       "significant change: check the structure" if abs(dv) < 10 else
                       "large change: the framework may collapse or be poorly described by the potential")
        b = r.get("bulk_modulus_GPa")
        summary = (f"Volume change on relaxation {dv:+.2f} % — {verdict}. " if dv is not None else "") + \
            (f"Largest atomic displacement {r['max_fractional_displacement_A']:.2f} Å. "
             if "max_fractional_displacement_A" in r else "") + \
            (f"Bulk modulus {b:.2f} GPa (V0 = {r['v0']:.1f} Å³)" + (" — soft framework (< 5 GPa)" if b < 5 else "")
             + ". " if b is not None else "") + "Relaxed structure: relaxed.cif."
        super().__init__("Framework stability", summary, ["Quantity", "Initial", "Relaxed", "Change (%)"], rows,
                         [None, "{:.4f}", "{:.4f}", "{:+.2f}"])
        self.path, self.window = path, window
        if r.get("volumes"):
            fig, canvas = _figure_widget(4, 2.8)
            ax = fig.add_subplot(111)
            v, e = np.asarray(r["volumes"]), np.asarray(r["energies"])
            ax.plot(v, e - e.min(), "o", color=theme.current().accent, label="computed")
            if "v0" in r:
                from ase.eos import birchmurnaghan
                vv = np.linspace(v.min(), v.max(), 200)
                b0 = r["bulk_modulus_GPa"] / 160.21766208          # eV/Å³
                ee = birchmurnaghan(vv, r["e0"], b0, r.get("bulk_modulus_derivative", 4.0), r["v0"])
                ax.plot(vv, ee - e.min(), "-", color="0.5", lw=1, label="Birch-Murnaghan")
            ax.set_xlabel("Volume (Å³)")
            ax.set_ylabel("E − E_min (eV)")
            _style_axes(ax)
            self.body.addWidget(canvas, 1)
        relaxed = os.path.join(os.path.dirname(path), "relaxed.cif")
        if os.path.exists(relaxed):
            self.add_button("Open relaxed structure", lambda: window.open_file(relaxed), "open")


class ConvergencePanel(ResultsTable):
    """Convergence scan: differences to the most converged run, tolerances and the suggested value."""

    NAMES = {"ecutwfc": "ecutwfc (Ry)", "kpoints": "k-point spacing (1/Å)", "degauss": "degauss (Ry)"}

    def __init__(self, window, results, path):
        st = results["settings"]
        an = results.get("analysis", {})
        rows_an = {r["label"]: r for r in an.get("rows", [])}
        rows = []
        for p in results["points"]:
            r = rows_an.get(p["label"], {})
            rows.append([p["label"], p.get("energy"), r.get("dE_meV_atom"), p.get("max_force"),
                         r.get("dF_meV_A"), p.get("pressure"), r.get("dP_kbar"), p.get("wall"),
                         "✓" if r.get("converged") else ("" if r else "failed")])
        sug = an.get("suggested")
        param = results["parameter"]
        summary = (f"Reference: the most converged run ({an.get('reference', '–')}). Tolerances "
                   f"{st['energy_tol']:g} meV/atom" + (f", {st['force_tol']:g} meV/Å" if st["force_tol"] else "")
                   + (f", {st['pressure_tol']:g} kbar" if st["pressure_tol"] else "") + ". "
                   + (f"Suggested {param}: {sug['label']}." if sug else
                      "Not converged within the tolerances: extend the scan."))
        super().__init__("Convergence test", summary,
                         ["Value", "E (eV)", "ΔE (meV/atom)", "Fmax (eV/Å)", "ΔF (meV/Å)", "P (kbar)", "ΔP (kbar)",
                          "Time (s)", "OK"], rows,
                         [None, "{:.5f}", "{:.3f}", "{:.4f}", "{:.2f}", "{:.2f}", "{:.3f}", "{:.1f}", None])
        self.results = results
        fig, canvas = _figure_widget(5, 3.2)
        rows_sorted = an.get("rows", [])[:-1]          # the reference itself has no difference
        x = [r["value"] for r in rows_sorted]
        ax = fig.add_subplot(111)
        for key, tol, label, color in (("dE_meV_atom", st["energy_tol"], "energy", "C0"),
                                       ("dF_meV_A", st["force_tol"], "forces", "C1"),
                                       ("dP_kbar", st["pressure_tol"], "pressure", "C2")):
            pts = [(xx, r[key] / tol) for xx, r in zip(x, rows_sorted) if tol and r.get(key) is not None]
            if pts:
                ax.semilogy([p[0] for p in pts], [max(p[1], 1e-3) for p in pts], "o-", color=color,
                            label=f"{label} (tol. {tol:g})")
        ax.axhline(1.0, color="0.5", ls="--", lw=1, label="tolerance")
        if sug:
            ax.axvline(sug["value"], color=theme.current().accent, lw=1.2, label=f"suggested {sug['label']}")
        ax.set_xlabel(self.NAMES.get(param, param))
        ax.set_ylabel("difference / tolerance")
        if param in ("kpoints", "degauss"):
            ax.invert_xaxis()                          # from coarse to fine, left to right
        legend = ax.legend(fontsize=7, frameon=False)
        for text in legend.get_texts():
            text.set_color(theme.current().text)
        _style_axes(ax)
        self.body.addWidget(canvas, 1)


class ElectronicResultsPanel(QWidget):
    """Results of the electronic structure workflow: step summary, band structure and DOS side by side in tabs."""

    def __init__(self, window, results, path):
        super().__init__()
        from PySide6.QtWidgets import QTabWidget
        from snow.electronic.bands import read_bands
        from snow.electronic.dos import read_dos
        from snow.gui.app.electronic_panels import BandsPanel, DosPanel
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        directory = os.path.dirname(path)
        steps = results.get("steps", [])
        text = " → ".join(f"{s['name']} {'✓' if s['ok'] else '✗'} ({s['seconds']:.0f} s)" for s in steps)
        fermi = results.get("fermi")
        info = QLabel(f"{text}. {directory}" + (f". E_F = {fermi:.4f} eV (nscf)" if fermi is not None else "")
                      + (f"; relaxed structure in {results['relaxed_output']}" if results.get("relaxed_output")
                         else ""))
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        if results.get("bands"):
            bands = read_bands(results["bands"])
            if fermi is not None:
                bands.fermi = fermi
            tabs.addTab(BandsPanel(window, bands, results.get("labels")), "Bands")
        if results.get("pdos"):
            dos = read_dos(results["pdos"], fermi)
            tabs.addTab(DosPanel(window, dos), "DOS")
            if tabs.count() == 2:
                tabs.widget(0).dos = dos
                tabs.widget(0)._plot()
        if results.get("relaxed_output"):
            b = QPushButton(icons.icon("open"), "Open the relaxation")
            b.clicked.connect(lambda: window.open_file(os.path.join(directory, results["relaxed_output"])))
            layout.addWidget(b)
        if not tabs.count():
            tabs.addTab(QLabel("No DOS or bands were computed (see the step outputs)."), "Results")


def _regc_panel(window, data, path):
    from snow.gui.app.regc_panel import RegcPanel
    return RegcPanel(window, data, path)


def _qe_task_panel(window, data, path):
    from snow.gui.app.qe_task_panel import QETaskPanel
    return QETaskPanel(window, data, path)


def _qe_task_title(data):
    from snow.gui.app.qe_task_panel import QETaskPanel
    return QETaskPanel.title(data)


def results_panel(window, path):
    """(title, panel) for a results JSON file written by a pySNOW script."""
    from snow.gui.core.ase_tasks import load_results
    data = load_results(path)
    kind = data["pysnow_results"]
    if isinstance(kind, str) and kind in PANELS:
        title, factory = PANELS[kind]

        def make_panel(window, data, path):
            return (title(data) if callable(title) else title), factory(window, data, path)
    else:
        # other kinds: a module snow/gui/app/results_<kind>.py with make_panel(window, data, path) -> (title, widget)
        import importlib
        make_panel = None
        if re.fullmatch(r"[a-z0-9_]+", str(kind)):
            try:
                make_panel = importlib.import_module(f"snow.gui.app.results_{kind}").make_panel
            except ModuleNotFoundError as err:
                if err.name != f"snow.gui.app.results_{kind}":
                    raise
        if make_panel is None:
            raise ValueError(f"Unknown results '{kind}'")
    try:
        return make_panel(window, data, path)
    except (OSError, KeyError, ValueError) as err:
        if any(not st.get("ok", True) for st in data.get("steps", [])):     # a failed step: say which
            return "Run failed", FailedRunPanel(data, path, err)
        raise


def qe_error(output_path):
    """The error message of a Quantum ESPRESSO output (between the %%%% lines), or ''."""
    try:
        with open(output_path, errors="replace") as f:
            text = f.read()
    except OSError:
        return ""
    m = re.search(r"%{20,}\s*\n(.*?)\n\s*%{20,}", text, re.S)
    return " ".join(m.group(1).split()) if m else ""


class FailedRunPanel(QWidget):
    """Results of a workflow whose steps did not all succeed: the steps, the error of the failed one and what is
    missing, instead of a traceback."""

    def __init__(self, data, path, err=None, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        heading = QLabel(f"{data.get('task') or data.get('pysnow_results')}: the run did not finish")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        directory = data.get("directory") or os.path.dirname(path)
        lines = []
        for st in data.get("steps", []):
            line = f"{'✓' if st.get('ok') else '✗'} {st.get('name')} ({st.get('seconds', 0):.0f} s)"
            if not st.get("ok"):
                out = os.path.join(directory, st.get("output", ""))
                message = qe_error(out)
                line += f": {message or 'see ' + os.path.basename(out)}"
            lines.append(line)
        text = QLabel("\n".join(lines) + (f"\n\nNo results to show ({err})." if err else ""))
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(text)
        hint = QLabel(f"Run folder: {directory}")
        hint.setProperty("muted", True)
        hint.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(hint)
        layout.addStretch(1)


class MeltingPanel(QScrollArea):
    def __init__(self, result, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        inner = QWidget()
        self.setWidget(inner)
        layout = QVBoxLayout(inner)
        heading = QLabel("Melting analysis")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        est = result["estimates"]
        info = QLabel("Melting temperature: " + ("; ".join(f"{k}: {v:.0f} K" for k, v in est.items()) or "–") +
                      (f". Energy jump at the transition ≈ {result['caloric']['jump']:.3f} eV."
                       if "caloric" in result and np.isfinite(result["caloric"]["jump"]) else ""))
        info.setWordWrap(True)
        layout.addWidget(info)
        fig, canvas = _figure_widget(9, 3.2)
        axes = fig.subplots(1, 3)
        color = theme.current().accent
        t = result["T"]
        if "caloric" in result:
            c = result["caloric"]
            axes[0].plot(c["T"], c["E"], "o-", ms=3, color=color)
            twin = axes[0].twinx()
            twin.plot(c["T"], c["C"], "-", color="#e0a030")
            twin.set_ylabel("C = dE/dT (eV/K)")
            _style_axes(twin)
            axes[0].set_ylabel("E (eV)")
        axes[0].set_title("Caloric curve")
        axes[1].plot(t, result["lindemann"], "o-", ms=3, color=color)
        axes[1].set_title("Lindemann index")
        axes[2].plot(t, result["solid"], "o-", ms=3, color=color)
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].set_title("Solid fraction")
        for ax in axes:
            ax.set_xlabel("T (K)")
            for value in est.values():
                ax.axvline(value, color="0.5", lw=0.8, ls="--")
            _style_axes(ax)
        layout.addWidget(canvas, 1)


# ---------------------------------------------------------------------------------------------
# xTB electronic properties
# ---------------------------------------------------------------------------------------------

def _table(columns, rows, formats):
    table = QTableWidget(len(rows), len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().setVisible(False)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.setItem(r, c, _item(value, formats[c] or "{:.4f}"))
    table.setSortingEnabled(True)
    table.sortItems(0, Qt.AscendingOrder)
    return table


class XtbPropertiesPanel(QWidget):
    """Charges, Fukui indices, bond orders, orbital levels and UV/Vis spectrum of an xTB properties run."""

    PROPERTIES = {"Charge (xTB)": ("charges", "coolwarm"), "Fukui f+": ("fukui_plus", "viridis"),
                  "Fukui f-": ("fukui_minus", "viridis"), "Fukui f0": ("fukui_zero", "viridis"),
                  "Wiberg valence": ("valence", "viridis")}

    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel(f"xTB electronic properties ({r['method']})")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        state = f"charge {r['charge']:+d}, {r['uhf']} unpaired electron(s)" + \
            (f", {r['solvation'][1]} ({r['solvation'][0].upper()})" if r.get("solvation") else ", vacuum")
        parts = [state, f"E = {r['energy_eV']:.6f} eV", f"dipole {r['dipole_debye']:.3f} D"]
        if r.get("gap_eV") is not None:
            parts.append(f"HOMO {r['homo_eV']:.3f} eV, LUMO {r['lumo_eV']:.3f} eV, gap {r['gap_eV']:.3f} eV")
        if r.get("ip_eV") is not None:
            parts.append(f"vertical IP {r['ip_eV']:.3f} eV, EA {r['ea_eV']:.3f} eV, hardness η {r['hardness_eV']:.3f}"
                         " eV" + (f", electrophilicity ω {r['electrophilicity_eV']:.3f} eV"
                                  if r.get("electrophilicity_eV") is not None else ""))
        summary = QLabel("; ".join(parts) + ".")
        summary.setWordWrap(True)
        summary.setProperty("muted", True)
        summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(summary)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        self.tabs = tabs
        # atoms
        available = [name for name, (key, _) in self.PROPERTIES.items() if r.get(key)]
        columns = ["Atom", "Element"] + available
        rows = [[k, el] + [r[self.PROPERTIES[name][0]][k] for name in available]
                for k, el in enumerate(r["elements"])]
        self.atoms_table = _table(columns, rows, ["{:.0f}", None] + ["{:.4f}"] * len(available))
        tabs.addTab(self.atoms_table, "Atoms")
        if r.get("bonds") is not None:
            el = r["elements"]
            rows = sorted(([i, j, f"{el[i]}–{el[j]}", order] for i, j, order in r["bonds"]), key=lambda x: -x[3])
            tabs.addTab(_table(["Atom i", "Atom j", "Bond", "Wiberg order"], rows,
                               ["{:.0f}", "{:.0f}", None, "{:.3f}"]), "Bonds")
        if r.get("orbital_energies_eV"):
            fig, canvas = _figure_widget(4, 3)
            self._plot_orbitals(fig)
            tabs.addTab(canvas, "Orbitals")
        uv = r.get("uvvis")
        if uv:
            self.spectra = ExcitationSpectraWidget(uv, "sTDA-xTB", path, window=window)
            tabs.addTab(self.spectra, "UV/Vis · ECD" if self.spectra.has_ecd else "UV/Vis")
        buttons = QHBoxLayout()
        buttons.addWidget(QLabel("Color the atoms by"))
        self.color_by = QComboBox()
        self.color_by.addItems(available)
        buttons.addWidget(self.color_by)
        show = QPushButton(icons.icon("atom"), "Show")
        show.setToolTip("Open the computed structure with these values as atom properties and add a Color coding "
                        "modifier (the values are also available to every other modifier)")
        show.clicked.connect(lambda: self.show_property(self.color_by.currentText()))
        buttons.addWidget(show)
        buttons.addStretch(1)
        layout.addLayout(buttons)

    def frame(self):
        """The computed structure with the per-atom results as properties."""
        from snow.gui.core.frame import Frame
        r = self.results
        cell = r.get("cell")
        props = {name: np.asarray(r[key], float) for name, (key, _) in self.PROPERTIES.items() if r.get(key)}
        frame = Frame(np.array(r["elements"]), np.asarray(r["positions"], float),
                      box=None if cell is None else np.asarray(cell, float),
                      pbc=tuple(r.get("pbc") or (False, False, False)), properties=props)
        for key, name in (("energy_eV", "Energy (eV)"), ("gap_eV", "HOMO-LUMO gap (eV)"),
                          ("dipole_debye", "Dipole (D)"), ("ip_eV", "IP (eV)"), ("ea_eV", "EA (eV)")):
            if r.get(key) is not None:
                frame.attributes[name] = float(r[key])
        return frame

    def show_property(self, name):
        from snow.gui.core.io import MemorySource
        w = self.window
        w._set_source(MemorySource([self.frame()], self.path, "xTB properties"))
        w.color_atoms_by(name, self.PROPERTIES[name][1])
        w.inspector.setCurrentWidget(self)

    def _plot_orbitals(self, fig):
        r = self.results
        eps = np.asarray(r["orbital_energies_eV"], float)
        occ = np.asarray(r["orbital_occupations"], float)
        full = 2.0 if occ.max() > 1.0 + 1e-6 else 1.0
        homo, lumo = r.get("homo_eV"), r.get("lumo_eV")
        ax = fig.add_subplot(111)
        window = (homo - 10 if homo is not None else eps.min(), (lumo + 8) if lumo is not None else eps.max())
        shown = (eps >= window[0]) & (eps <= window[1])
        t = theme.current()
        for e, o in zip(eps[shown], occ[shown]):
            ax.hlines(e, 0.1, 0.9, color=t.accent if o > 0.5 * full else "#e0a030", lw=1.4)
        if homo is not None and lumo is not None:
            ax.annotate("", xy=(0.95, lumo), xytext=(0.95, homo), arrowprops={"arrowstyle": "<->", "color": t.text})
            ax.text(0.97, 0.5 * (homo + lumo), f"{lumo - homo:.2f} eV", va="center", color=t.text)
        ax.set_xlim(0, 1.25)
        ax.set_xticks([])
        ax.set_ylabel("Orbital energy (eV)")
        ax.set_title("Occupied (blue) and virtual orbitals")
        _style_axes(ax)


class ExcitationSpectraWidget(QWidget):
    """UV/Vis absorption and ECD of a 'uvvis' block (excitation energies, oscillator and rotatory strengths) from
    sTDA-xTB or LR-TDDFT: broadened spectra with sticks, table of the transitions, export with a choice of units."""

    def __init__(self, uv, method, path, parent=None, window=None):
        super().__init__(parent)
        from snow.gui.core.xtb_tasks import ABS_UNITS, ECD_UNITS, X_UNITS
        self.uv, self.method, self.path, self.window = uv, method, path, window
        pl = QVBoxLayout(self)
        self.fig, canvas = _figure_widget(5, 3)
        pl.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.width = QDoubleSpinBox()
        self.width.setRange(0.02, 2.0)
        self.width.setSingleStep(0.05)
        self.width.setValue(0.3)
        self.width.setSuffix(" eV")
        self.width.setToolTip("Gaussian broadening (FWHM)")
        self.axis = QComboBox()
        self.axis.addItems(list(X_UNITS))
        self.abs_unit = QComboBox()
        self.abs_unit.addItems(list(ABS_UNITS))
        self.abs_unit.setToolTip("Absorption: molar absorption coefficient, cross section per molecule, oscillator "
                                 "strength per eV or normalized")
        self.ecd_unit = QComboBox()
        self.ecd_unit.addItems(list(ECD_UNITS))
        self.ecd_unit.setToolTip("ECD: Δε, molar ellipticity [θ] = 3298.2 Δε or normalized")
        self.continuous = bool(uv.get("continuous"))         # real-time TDDFT: spectra, no transitions
        rotatory = uv.get("R_per_eV") if self.continuous else uv.get("rotatory_strengths")
        self.has_ecd = bool(rotatory) and max(abs(x) for x in rotatory) > 1e-6
        if self.continuous:
            from snow.gui.core.xtb_tasks import stored_fwhm
            minimum = round(stored_fwhm(uv) + 0.005, 2)
            self.width.setMinimum(minimum)
            self.width.setValue(max(minimum, 0.3))
            self.width.setToolTip(f"Gaussian broadening (FWHM); the run already broadened by {minimum:.2f} eV")
        self.kind = QComboBox()
        self.kind.addItems(["UV/Vis + ECD", "UV/Vis", "ECD"] if self.has_ecd else ["UV/Vis"])
        self.kind.setToolTip("ECD: electronic circular dichroism of chiral molecules (rotatory strengths, "
                             "velocity gauge)" if self.has_ecd else "No ECD: the molecule is not chiral (all "
                             "rotatory strengths vanish)")
        self.mirror = QCheckBox("Other enantiomer")
        self.mirror.setToolTip("The mirror image has the opposite rotatory strengths: ECD × −1")
        self.mirror.setVisible(self.has_ecd)
        self.ecd_unit.setVisible(self.has_ecd)
        export = QPushButton(icons.icon("save"), "Export…")
        export.setToolTip("Broadened spectra in the units shown (CSV or text) and the transitions in "
                          "<name>_transitions")
        export.clicked.connect(self.export)
        figure = QPushButton(icons.icon("save"), "Figure…")
        figure.clicked.connect(self.save_figure)
        for w in (QLabel("Show"), self.kind, QLabel("Width"), self.width, QLabel("Axis"), self.axis, self.abs_unit,
                  self.ecd_unit, self.mirror):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(export)
        row.addWidget(figure)
        pl.addLayout(row)
        for signal in (self.width.valueChanged, self.axis.currentTextChanged, self.kind.currentTextChanged,
                       self.mirror.toggled, self.abs_unit.currentTextChanged, self.ecd_unit.currentTextChanged):
            signal.connect(self.plot)
        if self.continuous:
            note = QLabel(f"Real-time propagation: the spectrum comes from the Fourier transform of the "
                          f"time-dependent dipole{' and magnetic' if self.has_ecd else ''} moment (no discrete "
                          "transitions). Features narrower than about 4.1 eV·fs / propagation time are not "
                          "resolved.")
            note.setWordWrap(True)
            note.setProperty("muted", True)
            pl.addWidget(note)
        else:
            columns = ["State", "Energy (eV)", "λ (nm)", "Oscillator strength"]
            values = [uv["energies_eV"], uv["wavelengths_nm"], uv["f_osc"]]
            formats = ["{:.0f}", "{:.3f}", "{:.1f}", "{:.4f}"]
            if rotatory:
                columns.append("R (10⁻⁴⁰ cgs)")
                values.append(rotatory)
                formats.append("{:.3f}")
            rows = [[k + 1] + list(v) for k, v in enumerate(zip(*values))]
            transitions = uv.get("transitions") or []
            analysis = {a["state"]: a for a in uv.get("analysis") or []}
            if transitions:
                columns.append("Main transitions")
                formats.append(None)
                for k, row in enumerate(rows):
                    pairs = transitions[k] if k < len(transitions) else []
                    row.append(", ".join(f"{lab} {w:.0f} %" for lab, w in pairs if w >= 5))
            if analysis:
                columns += ["d_CT (Å)", "Overlap"]
                formats += [None, None]
                for k, row in enumerate(rows):
                    a = analysis.get(k + 1)
                    row += [f"{a['d_ct']:.2f}" if a else "", f"{a['overlap']:.2f}" if a else ""]
            self.table = _table(columns, rows, formats)
            pl.addWidget(self.table, 1)
            if analysis:
                buttons = QHBoxLayout()
                self.density_buttons = []
                for name, text, tip in (("hole", "Hole", "Where the electron leaves (occupied orbitals)"),
                                        ("electron", "Electron", "Where the electron goes (empty orbitals)"),
                                        ("difference", "Electron − hole", "Density change on excitation")):
                    b = QPushButton(icons.icon("atom"), text)
                    b.setToolTip(tip + " of the selected state, as an isosurface")
                    b.clicked.connect(lambda _=False, n=name: self._show_density(n))
                    buttons.addWidget(b)
                    self.density_buttons.append(b)
                hint = QLabel("d_CT: distance between the hole and electron centroids (charge transfer if ≳ 2 Å); "
                              "overlap: 1 local, 0 complete charge transfer.")
                hint.setWordWrap(True)
                hint.setProperty("muted", True)
                buttons.addWidget(hint, 1)
                pl.addLayout(buttons)
                self.table.currentCellChanged.connect(lambda *a: self._density_buttons())
                self._density_buttons()
        self.plot()

    def _selected_analysis(self):
        row = self.table.currentRow() if hasattr(self, "table") else -1
        state = int(self.table.item(row, 0).text()) if row >= 0 else 1
        return next((a for a in self.uv.get("analysis") or [] if a["state"] == state), None)

    def _density_buttons(self):
        a = self._selected_analysis()
        for b in getattr(self, "density_buttons", []):
            b.setEnabled(a is not None and self.window is not None)

    def _show_density(self, name):
        a = self._selected_analysis()
        if a is None or self.window is None or not a.get(name):
            return
        path = os.path.join(os.path.dirname(self.path), a[name])
        if self.window.open_file(path):
            try:
                self.window.add_modifier_by_name("VolumeIsosurface")
            except Exception:
                pass

    def options(self):
        from snow.gui.core.xtb_tasks import X_UNITS
        return {"width_ev": self.width.value(), "x_unit": X_UNITS[self.axis.currentText()],
                "abs_unit": self.abs_unit.currentText(), "ecd_unit": self.ecd_unit.currentText(),
                "mirror": self.mirror.isChecked()}

    def plot(self, *args):
        from snow.gui.core.xtb_tasks import energy_to, excitation_spectra
        uv, fig = self.uv, self.fig
        fig.clear()
        panels = [k for k in ("UV/Vis", "ECD") if k in self.kind.currentText()]
        axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
        options = self.options()
        x, absorption, ecd = excitation_spectra(uv, **options)
        sticks = None if self.continuous else energy_to(options["x_unit"], uv["energies_eV"])
        accent = theme.current().accent
        for ax, panel in zip(axes, panels):
            if self.continuous:
                ax.plot(x, absorption if panel == "UV/Vis" else ecd, color=accent)
                ax.set_ylabel(options["abs_unit"] if panel == "UV/Vis" else options["ecd_unit"])
                if panel == "ECD":
                    ax.axhline(0, color=theme.current().muted, lw=0.6)
                    lim = np.abs(ax.get_ylim()).max()
                    ax.set_ylim(-lim, lim)
                _style_axes(ax)
                continue
            twin = ax.twinx()
            if panel == "UV/Vis":
                f = np.asarray(uv["f_osc"], float)
                ax.plot(x, absorption, color=accent)
                twin.vlines(sticks, 0, f, color="#e0a030", lw=1.0)
                twin.set_ylim(0, max(f.max() * 1.15, 1e-3))
                twin.set_ylabel("f")
                ax.set_ylabel(options["abs_unit"])
            else:
                r = np.asarray(uv["rotatory_strengths"], float) * (-1 if options["mirror"] else 1)
                ax.plot(x, ecd, color=accent)
                ax.axhline(0, color=theme.current().muted, lw=0.6)
                twin.vlines(sticks, 0, r, color="#e0a030", lw=1.0)
                limit = max(np.abs(r).max() * 1.15, 1e-3)
                twin.set_ylim(-limit, limit)
                twin.set_ylabel("R (10⁻⁴⁰ cgs)")
                ax.set_ylabel(options["ecd_unit"])
                lim = np.abs(ax.get_ylim()).max()
                ax.set_ylim(-lim, lim)              # zero of the curve and of the sticks aligned
            for a in (ax, twin):
                _style_axes(a)
        axes[-1].set_xlabel(self.axis.currentText())
        axes[0].set_title(" and ".join({"UV/Vis": "UV/Vis absorption", "ECD": "ECD"}[p] for p in panels)
                          + f" ({self.method})")
        fig.canvas.draw_idle()

    def export(self):
        from snow.gui.core.xtb_tasks import export_spectra
        out, _ = QFileDialog.getSaveFileName(self, "Export spectra", os.path.join(os.path.dirname(self.path),
                                                                                  "spectra.csv"),
                                             "CSV (*.csv);;Text (*.dat *.txt)")
        if out:
            export_spectra(out, self.uv, self.method, **self.options())

    def save_figure(self):
        out, _ = QFileDialog.getSaveFileName(self, "Save figure", os.path.join(os.path.dirname(self.path),
                                                                               "spectra.png"),
                                             "Images (*.png *.svg *.pdf)")
        if out:
            self.fig.savefig(out, dpi=300, bbox_inches="tight")


class UvVisPanel(QWidget):
    """UV/Vis absorption and ECD of an LR-TDDFT run (uvvis.json)."""

    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel(f"UV/Vis and ECD spectra ({r.get('method', 'TDDFPT')})")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        uv = r["uvvis"]
        e = uv["energies_eV"]
        if r.get("task") == "optics":            # Quantum ESPRESSO TDDFPT (snow.electronic.qe_tasks)
            st = r.get("settings", {})
            text = (f"Quantum ESPRESSO {st.get('method', 'TDDFPT')}: "
                    + (f"{len(e)} excitations" if not uv.get("continuous") else
                       f"Liouville-Lanczos spectrum ({st.get('itermax')} iterations, extrapolated)")
                    + f"; broadening {st.get('broadening', 0):g} eV in the run.")
        elif uv.get("continuous"):
            text = (f"Real-time propagation: {r['total_fs']:g} fs per kick ({', '.join(uv['directions'])}), "
                    f"time step {r['dt_as']:g} as, LCAO {r['basis']} basis, grid h = {r['h']:g} Å, charge "
                    f"{r['charge']:+d}.")
        else:
            text = (f"{len(e)} excited states" + (f" from {min(e):.2f} to {max(e):.2f} eV" if e else "")
                    + f"; Kohn-Sham transitions up to {r['energy_range_eV']:g} eV, grid h = {r['h']:g} Å, "
                    f"charge {r['charge']:+d}.")
        summary = QLabel(text + " Semilocal functionals underestimate charge-transfer and Rydberg excitations.")
        summary.setWordWrap(True)
        summary.setProperty("muted", True)
        layout.addWidget(summary)
        label = ("TDDFPT (QE)" if r.get("task") == "optics" else
                 f"{'RT' if uv.get('continuous') else 'LR'}-TDDFT {r.get('xc', '')}")
        self.spectra = ExcitationSpectraWidget(uv, label, path, window=window)
        layout.addWidget(self.spectra, 1)


class ExcitedStatePanel(QWidget):
    """Excited-state relaxation (ΔSCF): energy diagram of the four points (ground and excited state at both
    geometries), absorption, emission, Stokes shift, reorganization energies, geometry changes."""

    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        hole = f"HOMO−{r['hole']}" if r["hole"] else "HOMO"
        particle = f"LUMO+{r['particle']}" if r["particle"] else "LUMO"
        transition = f"{hole} → {particle}"
        heading = QLabel(f"Excited state: {r['state']} ({transition}, GPAW ΔSCF {r['xc']})")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        nm = lambda e: f"{1239.84198 / e:.1f} nm" if e > 0 else "—"          # noqa: E731
        rows = [["Vertical absorption", r["absorption_eV"], nm(r["absorption_eV"])],
                ["Vertical emission", r["emission_eV"], nm(r["emission_eV"])],
                ["Adiabatic (0-0, no zero-point)", r["adiabatic_eV"], nm(r["adiabatic_eV"])],
                ["Stokes shift", r["stokes_shift_eV"], f"{r['stokes_shift_eV'] * 8065.54:.0f} cm⁻¹"],
                ["Reorganization, ground state", r["reorganization_ground_eV"], ""],
                ["Reorganization, excited state", r["reorganization_excited_eV"], ""]]
        body = QHBoxLayout()
        body.addWidget(_table(["Quantity", "eV", ""], rows, [None, "{:.4f}", None]), 1)
        self.fig, canvas = _figure_widget(4, 3.2)
        self._diagram()
        body.addWidget(canvas, 1)
        layout.addLayout(body, 1)
        g0 = np.asarray(r["ground_positions"], float)
        g1 = np.asarray(r["excited_positions"], float)
        changes = self._bond_changes(g0, g1)
        if changes:
            layout.addWidget(QLabel("Largest bond length changes on excitation:"))
            layout.addWidget(_table(["Bond", "Ground (Å)", "Excited (Å)", "Δ (Å)"], changes,
                                    [None, "{:.3f}", "{:.3f}", "{:+.3f}"]), 1)
        row = QHBoxLayout()
        show = QPushButton(icons.icon("atom"), "Show both geometries")
        show.setToolTip("Two frames: the ground-state and the excited-state minimum")
        show.clicked.connect(self._show)
        row.addWidget(show)
        row.addStretch(1)
        layout.addLayout(row)

    def _diagram(self):
        r = self.results
        e0 = r["e_ground_at_ground"]
        levels = {"S0 @ S0": 0.0, "S0 @ S*": r["e_ground_at_excited"] - e0,
                  "S* @ S0": r["e_excited_at_ground"] - e0, "S* @ S*": r["e_excited_at_excited"] - e0}
        ax = self.fig.add_subplot(111)
        t = theme.current()
        xs = {"S0 @ S0": 0, "S* @ S0": 0, "S0 @ S*": 1, "S* @ S*": 1}
        for name, e in levels.items():
            x = xs[name]
            ax.hlines(e, x - 0.3, x + 0.3, color=t.accent if "S*" in name.split(" @ ")[0] else t.text, lw=2)
            ax.text(x + 0.33, e, name, va="center", fontsize=7, color=t.text)
        ax.annotate("", xy=(-0.1, levels["S* @ S0"]), xytext=(-0.1, 0),
                    arrowprops={"arrowstyle": "->", "color": "#4c9be8"})
        ax.annotate("", xy=(1.1, levels["S0 @ S*"]), xytext=(1.1, levels["S* @ S*"]),
                    arrowprops={"arrowstyle": "->", "color": "#e45f9c"})
        ax.text(-0.15, levels["S* @ S0"] / 2, f"abs\n{r['absorption_eV']:.2f}", ha="right", fontsize=7,
                color="#4c9be8")
        ax.text(1.15, (levels["S0 @ S*"] + levels["S* @ S*"]) / 2, f"em\n{r['emission_eV']:.2f}", fontsize=7,
                color="#e45f9c")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["ground-state\ngeometry", "excited-state\ngeometry"], fontsize=7)
        ax.set_xlim(-0.8, 1.9)
        ax.set_ylabel("E − E(S0 minimum) (eV)")
        _style_axes(ax)

    def _bond_changes(self, g0, g1, cutoff=1.9, n=8):
        el = self.results["elements"]
        out = []
        for i in range(len(g0)):
            for j in range(i + 1, len(g0)):
                d0, d1 = np.linalg.norm(g0[i] - g0[j]), np.linalg.norm(g1[i] - g1[j])
                if min(d0, d1) < cutoff:
                    out.append([f"{el[i]}{i}–{el[j]}{j}", d0, d1, d1 - d0])
        return sorted(out, key=lambda r: -abs(r[3]))[:n]

    def _show(self):
        from snow.gui.core.frame import Frame
        from snow.gui.core.io import MemorySource
        r = self.results
        frames = []
        for key, energy, name in (("ground_positions", r["e_ground_at_ground"], "ground state"),
                                  ("excited_positions", r["e_excited_at_excited"], "excited state")):
            f = Frame(np.array(r["elements"]), np.asarray(r[key], float))
            f.attributes["Energy (eV)"] = energy
            f.attributes["State"] = name
            frames.append(f)
        self.window._set_source(MemorySource(frames, self.path, "ground and excited state"))
        self.window.inspector.setCurrentWidget(self)


class ConformerSpectraPanel(QWidget):
    """Weighted average of the spectra of conformers (conformers.json): energies, weights, conformers included;
    the averaged spectrum updates when the temperature, the weighting or the selection changes."""

    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        from snow.gui.core import conformers as C
        self.C = C
        self.window, self.results, self.path = window, results, path
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel(f"Conformer-averaged spectra ({results.get('method') or 'spectra'})")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        row = QHBoxLayout()
        self.weighting = QComboBox()
        self.weighting.addItems(C.WEIGHTINGS)
        self.weighting.setCurrentText(results.get("weighting", C.WEIGHTINGS[0]))
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(1, 5000)
        self.temperature.setDecimals(1)
        self.temperature.setSuffix(" K")
        self.temperature.setValue(float(results.get("temperature", 298.15)))
        for w in (QLabel("Weights"), self.weighting, QLabel("at"), self.temperature):
            row.addWidget(w)
        row.addStretch(1)
        layout.addLayout(row)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setProperty("muted", True)
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Use", "Conformer", "ΔE (kJ/mol)", "Weight (%)", "Spectrum"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setMaximumHeight(200)
        self.table.cellDoubleClicked.connect(self._show_conformer)
        layout.addWidget(self.table)
        self.spectra_holder = QVBoxLayout()
        layout.addLayout(self.spectra_holder, 1)
        self.spectra = None
        self._fill()
        self.weighting.currentTextChanged.connect(self._update)
        self.temperature.valueChanged.connect(self._update)
        self._update()

    def _entries(self):
        return self.results["conformers"]

    def _fill(self):
        entries = self._entries()
        self.table.setRowCount(len(entries))
        self._checks = []
        for r, e in enumerate(entries):
            check = QCheckBox()
            check.setChecked(e.get("uvvis") is not None)
            check.setEnabled(e.get("uvvis") is not None)
            check.toggled.connect(self._update)
            self._checks.append(check)
            self.table.setCellWidget(r, 0, check)
            self.table.setItem(r, 1, _item(e.get("label") or f"{r + 1}"))
            self.table.setItem(r, 4, _item("yes" if e.get("uvvis") else "— (skipped)"))

    def _update(self, *args):
        C = self.C
        entries = self._entries()
        energies = [e.get("energy_eV") if e.get("energy_eV") is not None else 0.0 for e in entries]
        include = [c.isChecked() for c in self._checks]
        boltzmann = self.weighting.currentText().startswith("Boltzmann")
        if boltzmann and any(e.get("energy_eV") is None for e in entries):
            self.weighting.blockSignals(True)
            self.weighting.setCurrentText(C.WEIGHTINGS[1])
            self.weighting.blockSignals(False)
            boltzmann = False
        self.temperature.setEnabled(boltzmann)
        w = C.weights(energies, self.temperature.value(), "Boltzmann" if boltzmann else "equal", include)
        lowest = min(energies, default=0.0)            # ΔE from the lowest conformer, included or not
        for r, (e, x) in enumerate(zip(energies, w)):
            self.table.setItem(r, 2, _item((e - lowest) * C.KJ_MOL_PER_EV, "{:.2f}"))
            self.table.setItem(r, 3, _item(100 * x, "{:.1f}"))
        n_used = int(np.sum(w > 0))
        effective = 1.0 / np.sum(w ** 2) if n_used else 0
        self.summary.setText(f"{n_used} of {len(entries)} conformers in the average; effective number "
                             f"{effective:.1f}" + (f"; Boltzmann weights at {self.temperature.value():g} K"
                                                  if boltzmann else "; equal weights")
                             + ". Double-click a conformer to show its structure.")
        if self.spectra is not None:
            self.spectra.setParent(None)
            self.spectra.deleteLater()
            self.spectra = None
        try:
            uv = C.average_uvvis([e.get("uvvis") for e in entries], w)
        except ValueError as err:
            label = QLabel(f"⚠ {err}")
            self.spectra_holder.addWidget(label)
            self.spectra = label
            return
        self.spectra = ExcitationSpectraWidget(uv, f"{self.results.get('method', '')}, {n_used} conformers",
                                               self.path)
        self.spectra_holder.addWidget(self.spectra)

    def _show_conformer(self, row, col):
        e = self._entries()[row]
        if not e.get("elements") or not e.get("positions"):
            return
        from snow.gui.core.frame import Frame
        from snow.gui.core.io import MemorySource
        frame = Frame(np.array(e["elements"]), np.asarray(e["positions"], float))
        if e.get("energy_eV") is not None:
            frame.attributes["Energy (eV)"] = float(e["energy_eV"])
        self.window._set_source(MemorySource([frame], self.path, e.get("label") or "conformer"))
        self.window.inspector.setCurrentWidget(self)


# ---------------------------------------------------------------------------------------------
# Training data for machine-learning potentials
# ---------------------------------------------------------------------------------------------

class DatasetPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        from snow.gui.core.xtb_tasks import mace_command
        self.window, self.results, self.path = window, results, path
        directory = os.path.dirname(path)
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel("Training data for machine-learning potentials")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        kinds = ", ".join(f"{v} {k}" for k, v in r["kinds"].items())
        info = QLabel(f"{r['n_train']} training and {r['n_valid']} validation configurations ({kinds}), labelled with "
                      f"{r['calculator']}; elements {', '.join(r['elements'])}; largest force {r['max_force']:.2f} "
                      f"eV/Å. Files in {directory}.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        if r["energy_per_atom_eV"]:
            fig, canvas = _figure_widget(8, 2.8)
            ax1, ax2 = fig.subplots(1, 2)
            temps = np.asarray(r["temperature_of_config"], float)
            sc = ax1.scatter(np.arange(len(temps)), r["energy_per_atom_eV"], c=temps, s=8, cmap="plasma")
            fig.colorbar(sc, ax=ax1, label="T (K)")
            ax1.set_xlabel("Configuration")
            ax1.set_ylabel("Energy per atom (eV)")
            edges = np.asarray(r["force_norms_edges"], float)
            if len(edges):
                ax2.bar(0.5 * (edges[1:] + edges[:-1]), r["force_norms_hist"], width=np.diff(edges),
                        color=theme.current().accent)
            ax2.set_xlabel("|F| per atom (eV/Å)")
            ax2.set_ylabel("Count")
            for ax in (ax1, ax2):
                _style_axes(ax)
            layout.addWidget(canvas, 1)
        caption = QLabel("Fine-tune a MACE foundation model on it (MACE installed from Tools → Install simulation codes "
                         "and tools):")
        caption.setWordWrap(True)
        layout.addWidget(caption)
        self.command = QPlainTextEdit(mace_command(r, directory))
        self.command.setReadOnly(True)
        self.command.setMaximumHeight(150)
        layout.addWidget(self.command)
        buttons = QHBoxLayout()
        copy = QPushButton(icons.icon("copy"), "Copy the command")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(self.command.toPlainText()))
        open_train = QPushButton(icons.icon("open"), "Open the training set")
        open_train.clicked.connect(lambda: window.open_file(os.path.join(directory, r["train_file"])))
        for b in (copy, open_train):
            buttons.addWidget(b)
        buttons.addStretch(1)
        layout.addLayout(buttons)


# ---------------------------------------------------------------------------------------------
# EXAFS and XPS
# ---------------------------------------------------------------------------------------------

def read_chi_file(path):
    """(k, χ) of a measured EXAFS file: the first two numeric columns (Athena .chik, larch exports, k χ text)."""
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            parts = line.replace(",", " ").split()
            try:
                values = [float(x) for x in parts[:2]]
            except ValueError:
                continue
            if len(values) == 2:
                rows.append(values)
    if len(rows) < 10:
        raise ValueError(f"No k, χ columns found in {path}")
    data = np.array(rows)
    return data[:, 0], data[:, 1]


class ExafsPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        self.experiment = None
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel(f"EXAFS: {r['element']} {r['edge']} edge ({r['program']})")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        info = QLabel(f"Average of {r['n_sites']} absorbers from {r['n_frames']} frame(s); paths up to {r['rpath']:g} Å"
                      f"{', self-consistent potentials' if r.get('scf') else ''}. The band is the spread (±1σ) "
                      "between absorbers. |χ(R)| is not phase corrected: peaks appear ~0.3-0.5 Å below the "
                      "distances.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        self.fig, canvas = _figure_widget(8, 3.2)
        layout.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.kweight = QSpinBox()
        self.kweight.setRange(0, 3)
        self.kweight.setValue(2)
        self.kmin, self.kmax, self.dk = QDoubleSpinBox(), QDoubleSpinBox(), QDoubleSpinBox()
        k_end = float(r["k"][-1])
        for w, value, top in ((self.kmin, 3.0, k_end), (self.kmax, min(12.0, k_end), k_end), (self.dk, 1.0, 5.0)):
            w.setRange(0.0, top)
            w.setSingleStep(0.5)
            w.setValue(value)
            w.setSuffix(" Å⁻¹")
        for label, w in (("k-weight", self.kweight), ("k from", self.kmin), ("to", self.kmax),
                         ("window dk", self.dk)):
            row.addWidget(QLabel(label))
            row.addWidget(w)
            (w.valueChanged).connect(self._plot)
        load = QPushButton(icons.icon("open"), "Experiment…")
        load.setToolTip("Overlay a measured χ(k) (two columns: k, χ; e.g. an Athena .chik export)")
        load.clicked.connect(self.load_experiment)
        row.addWidget(load)
        row.addStretch(1)
        layout.addLayout(row)
        self._plot()

    def load_experiment(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Measured χ(k)", os.path.dirname(self.path),
                                                  "χ(k) files (*.chik *.chi *.dat *.txt *.xy);;All files (*)")
        if path:
            self.experiment = (os.path.basename(path),) + read_chi_file(path)
            self._plot()

    def _plot(self, *args):
        from snow.descriptors.exafs import chi_r, hanning_window
        r = self.results
        k, chi, std = (np.asarray(r[key], float) for key in ("k", "chi", "chi_std"))
        w = self.kweight.value()
        kmin, kmax, dk = self.kmin.value(), self.kmax.value(), self.dk.value()
        fig = self.fig
        fig.clear()
        ax1, ax2 = fig.subplots(1, 2)
        accent = theme.current().accent
        kw = k ** w
        ax1.fill_between(k, (chi - std) * kw, (chi + std) * kw, color=accent, alpha=0.2, lw=0)
        ax1.plot(k, chi * kw, color=accent, label="simulation")
        window = hanning_window(k, kmin, kmax, dk)
        scale = max(np.abs(chi * kw).max(), 1e-12)
        ax1.plot(k, window * scale, color=theme.current().muted, lw=0.8, ls="--")
        R, mag, _, _ = chi_r(k, chi, w, kmin, kmax, dk)
        ax2.plot(R, mag, color=accent, label="simulation")
        if self.experiment is not None:
            name, ke, ce = self.experiment
            ax1.plot(ke, ce * ke ** w, color="#e0a030", lw=1.0, label=name)
            Re, me, _, _ = chi_r(ke, ce, w, kmin, kmax, dk)
            ax2.plot(Re, me, color="#e0a030", lw=1.0, label=name)
            ax1.legend(fontsize=8)
        ax1.set_xlabel("k (Å⁻¹)")
        ax1.set_ylabel({0: "χ(k)", 1: "kχ(k) (Å⁻¹)", 2: "k²χ(k) (Å⁻²)", 3: "k³χ(k) (Å⁻³)"}[w])
        ax2.set_xlabel("R (Å)")
        ax2.set_ylabel(f"|χ(R)| (Å⁻{w + 1})")
        for ax in (ax1, ax2):
            _style_axes(ax)
        fig.canvas.draw_idle()


class XpsPanel(ResultsTable):
    def __init__(self, window, results, path):
        r = results
        sites = r["sites"]
        rows = [[s["atom"], len(s["equivalent"]), s["delta_scf_eV"], s.get("shift_eV", 0.0)] for s in sites]
        summary = (f"{r['element']} {r['level']} core-level shifts by ΔSCF (GPAW {r['xc']}, {r['hole']}), relative to "
                   f"the lowest; {len(sites)} inequivalent site(s). Positive: higher binding energy. Double click a "
                   "site to select its atoms.")
        super().__init__("XPS core-level shifts", summary, ["Atom", "Equivalent atoms", "E(hole) − E (eV)",
                                                           "Shift (eV)"], rows, ["{:.0f}", "{:.0f}", "{:.4f}",
                                                                                   "{:.3f}"])
        self.window, self.results, self.path = window, results, path
        side = QVBoxLayout()
        self.fig, canvas = _figure_widget(4, 2.6)
        side.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.width = QDoubleSpinBox()
        self.width.setRange(0.05, 3.0)
        self.width.setSingleStep(0.05)
        self.width.setValue(0.4)
        self.width.setSuffix(" eV")
        self.width.setToolTip("Gaussian broadening (FWHM): instrumental and lifetime width")
        self.width.valueChanged.connect(self._plot)
        row.addWidget(QLabel("Width"))
        row.addWidget(self.width)
        row.addStretch(1)
        side.addLayout(row)
        self.body.addLayout(side, 1)
        self.add_button("Color the atoms by shift", self.show_shifts, "atom")
        self.rowActivated.connect(self.select_site)
        self._plot()

    def shifts_per_atom(self):
        values = np.full(len(self.results["elements"]), np.nan)
        for s in self.results["sites"]:
            values[s["equivalent"]] = s.get("shift_eV", 0.0)
        return values

    def show_shifts(self):
        from snow.gui.core.frame import Frame
        from snow.gui.core.io import MemorySource
        r = self.results
        cell = r.get("cell")
        frame = Frame(np.array(r["elements"]), np.asarray(r["positions"], float),
                      box=None if cell is None else np.asarray(cell, float),
                      pbc=tuple(r.get("pbc") or (False, False, False)), properties={"XPS shift": self.shifts_per_atom()})
        self.window._set_source(MemorySource([frame], self.path, "XPS"))
        self.window.color_atoms_by("XPS shift", "plasma")
        self.window.inspector.setCurrentWidget(self)

    def select_site(self, row):
        atoms = self.results["sites"][row]["equivalent"]
        self.window.statusBar().showMessage(f"Site of atom {atoms[0]}: atoms {', '.join(map(str, atoms))}", 8000)

    def _plot(self, *args):
        from snow.gui.core.spectro_tasks import xps_spectrum
        sites = self.results["sites"]
        shifts = np.array([s.get("shift_eV", 0.0) for s in sites])
        weights = np.array([len(s["equivalent"]) for s in sites], float)
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        width = self.width.value()
        grid = np.linspace(shifts.min() - 3 * width, shifts.max() + 3 * width, 800)
        accent = theme.current().accent
        ax.plot(grid, xps_spectrum(shifts, weights, grid, width), color=accent)
        ax.vlines(shifts, 0, weights, color="#e0a030", lw=1.0)
        ax.invert_xaxis()                          # binding energy increases to the left, as in XPS plots
        ax.set_xlabel("Binding energy shift (eV)")
        ax.set_ylabel("Intensity (atoms)")
        ax.set_title(f"{self.results['element']} {self.results['level']}")
        _style_axes(ax)
        fig.canvas.draw_idle()


# panels of the "pysnow_results" kinds (results_panel): kind -> (title or title(data),
# factory(window, data, path) -> widget); the other kinds have a module results_<kind>.py
PANELS = {
    "vibrations": ("Vibrations", VibrationsPanel),
    "phonons": ("Phonons", lambda window, data, path: PhononsPanel(data, path)),
    "adsorption": ("Adsorption", AdsorptionPanel),
    "neb": ("NEB", NebPanel),
    "isotherm": ("Isotherm", IsothermPanel),
    "eos": ("Stability", StabilityPanel),
    "convergence": ("Convergence", ConvergencePanel),
    "electronic": ("Electronic structure", ElectronicResultsPanel),
    "xtb_properties": ("xTB properties", XtbPropertiesPanel),
    "dataset": ("ML dataset", DatasetPanel),
    "exafs": ("EXAFS", ExafsPanel),
    "xps": ("XPS", XpsPanel),
    "uvvis": ("UV/Vis · ECD", UvVisPanel),
    "conformers": ("Conformer spectra", ConformerSpectraPanel),
    "regc": ("Surface phase diagram", _regc_panel),
    "excited_state": ("Excited state", ExcitedStatePanel),
    "qe_task": (_qe_task_title, _qe_task_panel),
}
