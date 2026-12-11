"""Results panel of the charge density difference of the QE task 'density_difference'
(snow.electronic.qe_analysis_tasks, snow.electronic.bonding): Δρ = ρ(AB) − ρ(A) − ρ(B) shown as ± isosurfaces in
the viewport, its planar average along an axis and the charge displacement curve Δq(z) = ∫ Δρ̄ dz."""

import os

import numpy as np
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from snow.gui.app import icons, theme
from snow.gui.app.qe_task_panel import muted, open_isosurface, run_header
from snow.gui.app.results_panel import _figure_widget, _style_axes


class DensityDifferencePanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        self.directory = os.path.dirname(os.path.abspath(path))
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        run_header(layout, "Charge density difference Δρ = ρ(AB) − ρ(A) − ρ(B)", r, path)
        frag = r.get("fragment") or []
        elements = r.get("elements", [])
        formula = {}
        for i in frag:
            formula[elements[i]] = formula.get(elements[i], 0) + 1
        text = (f"Fragment A: {len(frag)} atoms ({' '.join(f'{el}{n}' for el, n in formula.items())}), B: the "
                f"other {len(elements) - len(frag)}; the three densities on the same FFT grid "
                f"{' × '.join(map(str, r.get('fft_grid', []))) or ''}. ")
        if r.get("max") is not None:
            text += (f"Δρ from {r['min']:.4f} to {r['max']:.4f} e/Å³; displaced charge ½∫|Δρ| = "
                     f"{r['abs_integral']:.3f} e (net {r.get('net', 0):+.4f} e). ")
        if r.get("interaction_energy") is not None:
            text += (f"E(AB) − E(A) − E(B) = {r['interaction_energy']:.3f} eV (fragments frozen in the geometry of "
                     "AB, no basis-set issue with plane waves). ")
        text += "Red/blue isosurfaces: accumulation/depletion of electrons."
        layout.addWidget(muted(text))
        self.fig, canvas = _figure_widget(6, 3.0)
        layout.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.level = QDoubleSpinBox()
        self.level.setRange(1e-5, 10.0)
        self.level.setDecimals(4)
        self.level.setSingleStep(0.001)
        vmax = max(abs(r.get("max", 0.01)), abs(r.get("min", 0.01)))
        self.level.setValue(round(max(1e-4, 0.1 * vmax), 4))
        self.level.setSuffix(" e/Å³")
        row.addWidget(QLabel("Isovalue ±"))
        row.addWidget(self.level)
        show = QPushButton(icons.icon("open"), "Show Δρ (± isosurfaces)")
        show.clicked.connect(self.show_cube)
        show.setEnabled(bool(r.get("cube")))
        row.addWidget(show)
        row.addStretch(1)
        layout.addLayout(row)
        self.buttons = row
        self.plot()

    def show_cube(self):
        mod = open_isosurface(self.window, os.path.join(self.directory, self.results["cube"]), "both (±)",
                              self.level.value(), "absolute")
        if mod is not None:
            mod.values["color"] = "#d04040"
            mod.values["color_neg"] = "#3f8fe0"
            self.window._schedule_evaluation()

    def plot(self):
        r = self.results
        fig = self.fig
        fig.clear()
        if not r.get("x"):
            fig.canvas.draw_idle()
            return
        t = theme.current()
        ax = fig.add_subplot(111)
        x = np.asarray(r["x"])
        ax.plot(x, r["planar"], color=t.accent, lw=1.2, label="Δρ planar integral (e/Å)")
        ax.axhline(0, color=t.muted, lw=0.6)
        ax2 = ax.twinx()
        ax2.plot(x, r["displacement"], color="#e0a030", lw=1.0, ls="--", label="Δq(z) (e)")
        ax2.set_ylabel("charge displacement Δq (e)")
        ax.set_xlabel(f"along {r.get('axis', 'z')} (Å)")
        ax.set_ylabel("∫∫ Δρ dx dy (e/Å)")
        lines = ax.get_lines()[:1] + ax2.get_lines()[:1]
        legend = ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7, frameon=False)
        for text in legend.get_texts():
            text.set_color(t.text)
        _style_axes(ax)
        _style_axes(ax2)
        fig.canvas.draw_idle()


def make_panel(window, data, path):
    return "Density difference", DensityDifferencePanel(window, data, path)
