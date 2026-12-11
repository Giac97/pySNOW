"""Results panel of the effective masses of the QE task 'effective_mass' (snow.electronic.qe_analysis_tasks,
snow.electronic.effective_mass): the band edges, the bands on lines through them and the parabolic, Kane
(non-parabolic) and finite-difference masses, refitted live with the energy window of the panel."""

import os

import numpy as np
from PySide6.QtWidgets import (QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QSplitter,
                               QVBoxLayout, QWidget)
from PySide6.QtCore import Qt

from snow.electronic.effective_mass import HBAR2_2ME, analyze
from snow.gui.app import icons, theme
from snow.gui.app.qe_task_panel import muted, run_header
from snow.gui.app.results_panel import ResultsTable, _figure_widget, _style_axes

COLUMNS = ["Edge", "Direction", "Band", "m* parabolic", "m* Kane", "α Kane (1/eV)", "m* finite diff.", "Points",
           "rms (meV)", "Note"]
FORMATS = [None, None, None, "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.0f}", "{:.2f}", None]


class EffectiveMassPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        run_header(layout, "Effective masses (Quantum ESPRESSO)", r, path)
        edges = r.get("edges") or {}
        text = ""
        if edges:
            def k(e):
                return "(" + ", ".join(f"{x:.3f}" for x in e["k_frac"]) + ")"
            text += (f"Gap along the path {r.get('gap', float('nan')):.3f} eV; VBM {edges['vbm']['energy']:.3f} eV at "
                     f"k = {k(edges['vbm'])}, CBM {edges['cbm']['energy']:.3f} eV at k = {k(edges['cbm'])} "
                     "(fractional, reciprocal cell). ")
        text += ("Masses in mₑ; holes positive. Directions are Cartesian unit vectors through the edge; degenerate "
                 "bands at the edge (heavy/light holes) are fitted separately. The edges are located on the path "
                 "only: a band edge off the path is missed. Semilocal functionals underestimate the gap and the "
                 "masses of narrow-gap semiconductors.")
        layout.addWidget(muted(text))
        row = QHBoxLayout()
        row.addWidget(QLabel("Fit window from the edge"))
        self.window_spin = QDoubleSpinBox()
        self.window_spin.setRange(1.0, 2000.0)
        self.window_spin.setDecimals(0)
        self.window_spin.setSingleStep(10.0)
        self.window_spin.setSuffix(" meV")
        self.window_spin.setValue(float(r.get("window_meV", 50.0)))
        self.window_spin.valueChanged.connect(self.refit)
        row.addWidget(self.window_spin)
        row.addStretch(1)
        if r.get("bands"):
            bands = QPushButton(icons.icon("chart"), "Band structure")
            bands.setToolTip("The bands along the path where the edges were located")
            bands.clicked.connect(lambda: self.window.show_bands(r["bands"]))
            row.addWidget(bands)
        export = QPushButton(icons.icon("save"), "Export CSV…")
        export.clicked.connect(self.export)
        row.addWidget(export)
        layout.addLayout(row)
        split = QSplitter(Qt.Vertical)
        layout.addWidget(split, 1)
        self.table = ResultsTable("Fits", "", COLUMNS, [], FORMATS)
        self.table.table.setSortingEnabled(False)
        split.addWidget(self.table)
        holder = QWidget()
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(0, 0, 0, 0)
        self.fig, canvas = _figure_widget(6, 3.0)
        hl.addWidget(canvas)
        split.addWidget(holder)
        self.table.table.itemSelectionChanged.connect(self.plot)
        self.buttons = self.table.buttons
        self.rows = []
        self.refit()

    def refit(self, *args):
        lines = self.results.get("lines") or []
        self.rows = analyze(lines, self.window_spin.value()) if lines else []
        t = self.table.table
        from snow.gui.app.results_panel import _item
        t.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            note = "" if r["curvature_ok"] else "wrong curvature (not an extremum along this line)"
            if abs(r.get("edge_offset", 0.0)) > 0.3 * abs(r["t_range"][1] - r["t_range"][0] or 1):
                note = (note + "; " if note else "") + "edge off the line centre"
            values = [r["edge"].upper(), r["direction"], r["band"], r.get("m_parabolic"), r.get("m_kane"),
                      r.get("alpha"), r.get("m_fd"), r["n_points"], r["rms_meV"], note]
            for c, (v, fmt) in enumerate(zip(values, FORMATS)):
                t.setItem(i, c, _item(v, fmt or "{:.4f}"))
        if self.rows and not t.selectionModel().selectedRows():
            t.selectRow(0)
        self.plot()

    def plot(self, *args):
        fig = self.fig
        fig.clear()
        sel = self.table.selected_row()
        if not self.rows or sel < 0:
            fig.canvas.draw_idle()
            return
        r = self.rows[sel]
        line = next(ln for ln in self.results["lines"] if ln["name"] == r["line"])
        t = theme.current()
        ax = fig.add_subplot(111)
        tt = np.asarray(line["t"])
        e0 = None
        for label, energies in line["bands"].items():
            e = np.asarray(energies)
            e0 = e[len(e) // 2] if e0 is None else e0
            ax.plot(tt, (e - e0) * 1000, "o", ms=3, color=t.accent if label == r["band"] else t.muted,
                    label=label)
        e = np.asarray(line["bands"][r["band"]])
        c0, b1, a2 = r["coef"]
        tf = np.linspace(tt.min(), tt.max(), 200)
        ax.plot(tf, (np.polyval([a2, b1, c0], tf) - e0) * 1000, "-", color="#e0a030", lw=1,
                label=f"parabola m* = {r['m_parabolic']:.3f}" if r.get("m_parabolic") else "parabola")
        if r.get("m_kane") and r.get("alpha") is not None:
            sign = 1 if r["edge"] == "cbm" else -1
            m, alpha = r["m_kane"], r["alpha"]
            k2 = tf ** 2 * HBAR2_2ME / m
            with np.errstate(invalid="ignore"):
                eps = (-1 + np.sqrt(1 + 4 * alpha * k2)) / (2 * alpha) if abs(alpha) > 1e-9 else k2
            ec = e[len(e) // 2]
            ax.plot(tf, (ec + sign * eps - e0) * 1000, "--", color="#50a060", lw=1, label=f"Kane m* = {m:.3f}")
        w = self.window_spin.value()
        ax.axhspan(-w if r["edge"] == "vbm" else 0, 0 if r["edge"] == "vbm" else w, color=t.muted, alpha=0.1)
        ax.set_xlabel(f"k along {r['direction']} (1/Å)")
        ax.set_ylabel("E − E(edge) (meV)")
        span = max(3 * w, 50)
        ax.set_ylim(-span if r["edge"] == "vbm" else -0.3 * span, 0.3 * span if r["edge"] == "vbm" else span)
        legend = ax.legend(fontsize=7, frameon=False)
        for text in legend.get_texts():
            text.set_color(t.text)
        _style_axes(ax)
        fig.canvas.draw_idle()

    def export(self, path=None):
        out = path or QFileDialog.getSaveFileName(self, "Export", os.path.join(os.path.dirname(self.path),
                                                                              "effective_masses.csv"),
                                                  "CSV (*.csv)")[0]
        if not out:
            return
        with open(out, "w") as f:
            f.write("edge,direction,band,m_parabolic,m_kane,alpha_per_eV,m_fd,points,window_meV\n")
            for r in self.rows:
                f.write(",".join(str(x if x is not None else "") for x in
                                 (r["edge"], r["direction"], r["band"], r.get("m_parabolic"), r.get("m_kane"),
                                  r.get("alpha"), r.get("m_fd"), r["n_points"], self.window_spin.value())) + "\n")


def make_panel(window, data, path):
    return "Effective masses", EffectiveMassPanel(window, data, path)
