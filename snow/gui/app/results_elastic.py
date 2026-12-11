"""Results panel of the elastic constants of the QE task 'elastic' (snow.electronic.qe_analysis_tasks,
snow.electronic.elastic): the 6×6 stiffness matrix C_ij (GPa), the Voigt-Reuss-Hill moduli, the Born stability
criteria and the stress-strain fits of every applied strain."""

import os

import numpy as np
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QTabWidget, QVBoxLayout,
                               QWidget)

from snow.electronic.elastic import LABELS
from snow.gui.app import icons, theme
from snow.gui.app.qe_task_panel import muted, run_header
from snow.gui.app.results_panel import _figure_widget, _style_axes, _table


class ElasticPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        run_header(layout, "Elastic constants (Quantum ESPRESSO, stress-strain)", r, path)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        c = np.asarray(r.get("C"), float) if r.get("C") is not None else None
        settings = r.get("settings", {})
        sym = r.get("symmetry", "general")
        summary = (f"Symmetry: {sym}; strains up to ±{settings.get('max_strain', 1.0):g} %, ions "
                   f"{'relaxed' if settings.get('relax') else 'fixed (clamped-ion constants)'}. ")
        page = QWidget()
        pl = QVBoxLayout(page)
        if c is not None:
            rows = [[f"{i + 1} ({LABELS[i]})", *c[i]] for i in range(6)]
            table = _table(["", "1", "2", "3", "4", "5", "6"], rows, [None] + ["{:.1f}"] * 6)
            table.setSortingEnabled(False)
            table.horizontalHeader().setStretchLastSection(False)
            pl.addWidget(QLabel("C_ij (GPa), Voigt notation"))
            pl.addWidget(table)
            m = r.get("moduli", {})
            mrows = [["Bulk modulus K", m.get("K_V"), m.get("K_R"), m.get("K_H")],
                     ["Shear modulus G", m.get("G_V"), m.get("G_R"), m.get("G_H")]]
            mt = _table(["Modulus (GPa)", "Voigt", "Reuss", "Hill"], mrows, [None, "{:.1f}", "{:.1f}", "{:.1f}"])
            mt.setSortingEnabled(False)
            mt.horizontalHeader().setStretchLastSection(False)
            mt.setMaximumHeight(90)
            pl.addWidget(mt)
            pl.addStretch(1)
            stable = all(ok for _n, _v, ok in r.get("stability", []))
            crit = "; ".join(f"{name}: {value:.1f} {'✓' if ok else '✗'}" for name, value, ok in r.get("stability", []))
            summary += (f"Young's modulus E = {m.get('E_H', float('nan')):.1f} GPa, Poisson ratio "
                        f"ν = {m.get('nu_H', float('nan')):.3f}, Pugh K/G = {m.get('pugh_ratio', float('nan')):.2f}"
                        f" ({'ductile' if m.get('pugh_ratio', 0) > 1.75 else 'brittle'} by Pugh's criterion). "
                        f"Born stability: {'mechanically stable' if stable else 'UNSTABLE'} ({crit}).")
            if sym == "cubic":
                a = 2 * c[3, 3] / (c[0, 0] - c[0, 1]) if c[0, 0] != c[0, 1] else float("nan")
                summary += f" Zener anisotropy 2C44/(C11 − C12) = {a:.2f}."
        else:
            pl.addWidget(QLabel("Not enough points for the constants yet."))
        tabs.addTab(page, "Constants")
        layout.insertWidget(2, muted(summary + " Constants in the Cartesian frame of the cell; stresses of pw.x "
                                     "(kbar → GPa, tension positive)."))
        fits = r.get("fits") or {}
        if fits:
            fpage = QWidget()
            fl = QVBoxLayout(fpage)
            self.fig, canvas = _figure_widget(6, 3.2)
            fl.addWidget(canvas, 1)
            row = QHBoxLayout()
            self.strain = QComboBox()
            for j in sorted(fits, key=int):
                self.strain.addItem(f"ε{int(j) + 1} ({LABELS[int(j)]})", j)
            row.addWidget(QLabel("Applied strain"))
            row.addWidget(self.strain)
            row.addStretch(1)
            fl.addLayout(row)
            self.strain.currentIndexChanged.connect(self.plot)
            tabs.addTab(fpage, "Stress-strain fits")
            self.plot()
        row = QHBoxLayout()
        export = QPushButton(icons.icon("save"), "Export C (CSV)…")
        export.clicked.connect(self.export)
        export.setEnabled(c is not None)
        row.addWidget(export)
        row.addStretch(1)
        layout.addLayout(row)
        self.buttons = row

    def plot(self, *args):
        fits = self.results["fits"]
        j = self.strain.currentData()
        f = fits[j]
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        x = np.asarray(f["strains"]) * 100
        y = np.asarray(f["stresses"])
        slopes = self.results["slopes"][j]
        colors = ["C0", "C1", "C2", "C3", "C4", "C5"]
        xx = np.linspace(x.min(), x.max(), 20)
        for i in range(6):
            if np.max(np.abs(y[:, i])) < 1e-3 and abs(slopes[i]) < 1:
                continue
            ax.plot(x, y[:, i], "o", color=colors[i], ms=4, label=f"σ{i + 1} ({LABELS[i]}): "
                                                                   f"dσ/dε = {slopes[i]:.1f} GPa")
            ax.plot(xx, slopes[i] * xx / 100 + f["intercepts"][i], "-", color=colors[i], lw=1)
        ax.axhline(0, color=theme.current().muted, lw=0.5)
        ax.set_xlabel(f"strain ε{int(j) + 1} (%)")
        ax.set_ylabel("stress (GPa)")
        legend = ax.legend(fontsize=7, frameon=False)
        for text in legend.get_texts():
            text.set_color(theme.current().text)
        _style_axes(ax)
        fig.canvas.draw_idle()

    def export(self, path=None):
        out = path or QFileDialog.getSaveFileName(self, "Export", os.path.join(os.path.dirname(self.path),
                                                                              "elastic_constants.csv"),
                                                  "CSV (*.csv)")[0]
        if out:
            np.savetxt(out, np.asarray(self.results["C"]), delimiter=",", fmt="%.3f",
                       header="C_ij (GPa), Voigt order xx yy zz yz xz xy", comments="# ")


def make_panel(window, data, path):
    return "Elastic constants", ElasticPanel(window, data, path)
