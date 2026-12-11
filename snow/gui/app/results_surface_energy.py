"""Results panel of the surface energy of the QE task 'surface_energy' (snow.electronic.qe_analysis_tasks,
snow.electronic.surfaces): slab energies against the thickness with the Fiorentini-Methfessel linear fit, and γ of
every slab with the bulk reference and with the fitted bulk energy."""

import os

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from snow.gui.app import icons, theme
from snow.gui.app.qe_task_panel import muted, run_header
from snow.gui.app.results_panel import _figure_widget, _style_axes, _table


class SurfaceEnergyPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        self.directory = os.path.dirname(os.path.abspath(path))
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        miller = r.get("miller")
        title = "Surface energy" + (f" of ({''.join(str(i) for i in miller)})" if miller else "")
        run_header(layout, f"{title} (Quantum ESPRESSO)", r, path)
        s = r.get("surface") or {}
        pts = {p.get("layers"): p for p in r.get("points", []) if p.get("kind") == "slab"}
        rows = [[row["layers"], pts.get(row["layers"], {}).get("n_atoms"), row["energy"], row.get("gamma"),
                 row.get("gamma_J"), row.get("gamma_fitref_J")] for row in s.get("rows", [])]
        table = _table(["Layers", "Atoms", "E (eV)", "γ bulk ref. (eV/Å²)", "γ bulk ref. (J/m²)",
                        "γ fitted bulk (J/m²)"], rows,
                       ["{:.0f}", "{:.0f}", "{:.5f}", "{:.5f}", "{:.4f}", "{:.4f}"])
        table.setMaximumHeight(150)
        layout.addWidget(table)
        text = ""
        if "gamma_fit" in s:
            text += (f"Linear fit E(N) = 2Aγ + Nε (Fiorentini-Methfessel): γ = {s['gamma_fit_J']:.3f} J/m² "
                     f"({s['gamma_fit']:.4f} eV/Å²), ε = {s['fit_bulk_per_layer']:.5f} eV per layer"
                     + (f", rms {s['fit_rms_meV']:.1f} meV" if "fit_rms_meV" in s else "") + ". ")
        if s.get("bulk_per_layer") is not None:
            text += f"Bulk reference: {s['bulk_per_layer']:.5f} eV per layer"
            if "fit_bulk_per_layer" in s:
                text += (f" (fit − reference = {1000 * (s['fit_bulk_per_layer'] - s['bulk_per_layer']):+.2f} meV per "
                         "layer: a nonzero difference makes γ with the bulk reference drift linearly with N)")
            text += ". "
        text += (f"Area A = {s.get('area', 0):.3f} Å², both faces equivalent (symmetric slabs); the same in-plane "
                 f"k-point density ({r.get('settings', {}).get('k_spacing', '?')} 1/Å) for every structure.")
        if r.get("settings", {}).get("relax"):
            text += " Relaxed slabs: γ includes the surface relaxation of both faces."
        layout.addWidget(muted(text))
        self.fig, canvas = _figure_widget(6, 3.0)
        layout.addWidget(canvas, 1)
        row = QHBoxLayout()
        b = QPushButton(icons.icon("open"), "Open the thickest slab")
        b.clicked.connect(self.open_slab)
        b.setEnabled(bool(pts))
        row.addWidget(b)
        row.addStretch(1)
        layout.addLayout(row)
        self.buttons = row
        self.plot()

    def plot(self):
        s = self.results.get("surface") or {}
        fig = self.fig
        fig.clear()
        t = theme.current()
        rows = s.get("rows", [])
        if not rows:
            fig.canvas.draw_idle()
            return
        n = np.array([r["layers"] for r in rows], float)
        e = np.array([r["energy"] for r in rows], float)
        ax1, ax2 = fig.subplots(1, 2)
        eps = s.get("fit_bulk_per_layer", s.get("bulk_per_layer", 0.0))
        ax1.plot(n, e - n * eps, "o", color=t.text, ms=4, label="E − N ε(fit)")
        if "fit_bulk_per_layer" in s:
            ax1.axhline(s["fit_intercept"], color=t.accent, lw=1, label=f"2Aγ: γ = {s['gamma_fit_J']:.3f} J/m²")
        if s.get("bulk_per_layer") is not None:
            ax1.plot(n, e - n * s["bulk_per_layer"], "s", color="#e0a030", ms=4, label="E − N ε(bulk ref.)")
        ax1.set_ylabel("E − N ε (eV)")
        ax1.set_xlabel("layers N")
        legend = ax1.legend(fontsize=7, frameon=False)
        for text in legend.get_texts():
            text.set_color(t.text)
        if any("gamma_J" in r for r in rows):
            ax2.plot(n, [r.get("gamma_J", np.nan) for r in rows], "o-", color="#e0a030", ms=4, label="bulk reference")
        if any("gamma_fitref_J" in r for r in rows):
            ax2.plot(n, [r.get("gamma_fitref_J", np.nan) for r in rows], "s-", color="#50a060", ms=4,
                     label="fitted bulk")
        if "gamma_fit_J" in s:
            ax2.axhline(s["gamma_fit_J"], color=t.accent, ls=":", lw=1, label="linear fit")
        ax2.set_xlabel("layers N")
        ax2.set_ylabel("γ (J/m²)")
        legend = ax2.legend(fontsize=7, frameon=False)
        for text in legend.get_texts():
            text.set_color(t.text)
        _style_axes(ax1)
        _style_axes(ax2)
        fig.canvas.draw_idle()

    def open_slab(self):
        slabs = [p for p in self.results.get("points", []) if p.get("kind") == "slab"]
        if slabs:
            thickest = max(slabs, key=lambda p: p["layers"])
            self.window.open_file(os.path.join(self.directory, thickest["output"]))


def make_panel(window, data, path):
    return "Surface energy", SurfaceEnergyPanel(window, data, path)
