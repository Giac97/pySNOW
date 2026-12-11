"""Results panel of the equation of state of the QE task 'eos' (snow.electronic.qe_analysis_tasks): the energies at
the scaled volumes with the Birch-Murnaghan, Vinet and Murnaghan fits and their residuals, the pressure P(V), the
equilibrium volume, lattice parameters and bulk modulus of every fit, and the structure at the equilibrium volume."""

import os

import numpy as np
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from snow.electronic.eos import scale_cell
from snow.gui.app import icons, theme
from snow.gui.app.qe_task_panel import muted, results_frame, run_header, show_frame
from snow.gui.app.results_panel import _figure_widget, _style_axes, _table

COLORS = {"Birch-Murnaghan": None, "Vinet": "#e0a030", "Murnaghan": "#50a060"}


class EosPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        run_header(layout, "Equation of state (Quantum ESPRESSO)", r, path)
        self.points = sorted((p for p in r.get("points", []) if p.get("energy") is not None),
                             key=lambda p: p["volume"])
        self.fits = {k: f for k, f in (r.get("fits") or {}).items() if isinstance(f, dict) and "v0" in f}
        n_atoms = len(r.get("elements", [])) or 1
        cell = np.asarray(r.get("cell"), float)
        v_ref = abs(np.linalg.det(cell)) if cell.size == 9 else None
        lengths = np.linalg.norm(cell, axis=1) if cell.size == 9 else None
        rows = []
        for name, f in self.fits.items():
            s = (f["v0"] / v_ref) ** (1 / 3) if v_ref else None
            rows.append([name, f["v0"], f["v0"] / n_atoms, *(lengths * s if s else [None] * 3), f["e0"], f["b0"],
                         f["bp"], f["rms_meV"]])
        table = _table(["Fit", "V₀ (Å³)", "V₀/atom (Å³)", "a (Å)", "b (Å)", "c (Å)", "E₀ (eV)", "B₀ (GPa)", "B₀'",
                        "rms (meV)"], rows,
                       [None, "{:.3f}", "{:.3f}", "{:.4f}", "{:.4f}", "{:.4f}", "{:.5f}", "{:.1f}", "{:.2f}", "{:.3f}"])
        table.setMaximumHeight(130)
        layout.addWidget(table)
        relax = r.get("settings", {}).get("relax")
        text = (f"{len(self.points)} volumes, {'relaxed' if relax else 'fixed'} internal coordinates, the same "
                "k-point grid and cutoffs at every volume. Lattice parameters: the computed cell scaled "
                "isotropically to V₀.")
        pressures = [p.get("pressure") for p in self.points]
        if self.fits and all(p is not None for p in pressures):
            best = self.fits.get("Birch-Murnaghan") or next(iter(self.fits.values()))
            p_at_v0 = float(np.interp(best["v0"], [p["volume"] for p in self.points], pressures))
            text += (f" Pressure of pw.x at V₀: {p_at_v0:+.2f} GPa"
                     + (" — not ≈ 0: Pulay stress, raise ecutwfc/ecutrho for stresses (the E(V) fit itself is "
                        "less affected)" if abs(p_at_v0) > 0.5 else " (consistent)") + ".")
        if any("error" in f for f in (r.get("fits") or {}).values() if isinstance(f, dict)):
            text += " Some fits failed (too few or too scattered points)."
        layout.addWidget(muted(text))
        self.fig, canvas = _figure_widget(6, 3.4)
        layout.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.model = QComboBox()
        self.model.addItems(list(self.fits) or ["–"])
        row.addWidget(QLabel("Fit"))
        row.addWidget(self.model)
        apply = QPushButton(icons.icon("open"), "Open the equilibrium structure")
        apply.setToolTip("The structure scaled to V₀ of the chosen fit, as a new frame")
        apply.clicked.connect(self.open_equilibrium)
        apply.setEnabled(bool(self.fits))
        row.addWidget(apply)
        export = QPushButton(icons.icon("save"), "Export CSV…")
        export.clicked.connect(self.export)
        row.addWidget(export)
        row.addStretch(1)
        layout.addLayout(row)
        self.buttons = row
        self.model.currentTextChanged.connect(self.plot)
        self.plot()

    def plot(self, *args):
        fig = self.fig
        fig.clear()
        if not self.points:
            fig.canvas.draw_idle()
            return
        from snow.electronic.eos import evaluate
        t = theme.current()
        v = np.array([p["volume"] for p in self.points])
        e = np.array([p["energy"] for p in self.points])
        e_min = e.min()
        has_p = all(p.get("pressure") is not None for p in self.points)
        gs = fig.add_gridspec(2, 2 if has_p else 1, height_ratios=[3, 1])
        ax = fig.add_subplot(gs[0, 0])
        res = fig.add_subplot(gs[1, 0], sharex=ax)
        ax.plot(v, e - e_min, "o", color=t.text, ms=4, label="pw.x", zorder=3)
        vv = np.linspace(v.min(), v.max(), 200)
        for name, f in self.fits.items():
            color = COLORS.get(name) or t.accent
            lw = 1.8 if name == self.model.currentText() else 1.0
            ax.plot(vv, evaluate(name, vv, f) - e_min, color=color, lw=lw, label=f"{name}: B₀ = {f['b0']:.1f} GPa")
            res.plot(v, f["residuals"], "o-", color=color, ms=3, lw=0.8)
        chosen = self.fits.get(self.model.currentText())
        if chosen:
            ax.axvline(chosen["v0"], color=t.muted, ls=":", lw=1)
        ax.set_ylabel("E − E_min (eV)")
        legend = ax.legend(fontsize=7, frameon=False)
        for text in legend.get_texts():
            text.set_color(t.text)
        res.axhline(0, color=t.muted, lw=0.6)
        res.set_xlabel("Volume (Å³)")
        res.set_ylabel("residual (meV)")
        _style_axes(ax)
        _style_axes(res)
        if has_p:
            axp = fig.add_subplot(gs[:, 1])
            axp.plot(v, [p["pressure"] for p in self.points], "o-", color=t.accent, ms=4)
            axp.axhline(0, color=t.muted, lw=0.6)
            if chosen:
                axp.axvline(chosen["v0"], color=t.muted, ls=":", lw=1)
            axp.set_xlabel("Volume (Å³)")
            axp.set_ylabel("P from the stress (GPa)")
            _style_axes(axp)
        fig.canvas.draw_idle()

    def equilibrium_frame(self, model=None):
        f = self.fits[model or self.model.currentText()]
        r = self.results
        cell = np.asarray(r["cell"], float)
        frame = results_frame(r, *scale_cell(cell, r["positions"], f["v0"] / abs(np.linalg.det(cell))))
        frame.attributes["Energy (eV)"] = f["e0"]
        frame.attributes["Bulk modulus (GPa)"] = f["b0"]
        return frame

    def open_equilibrium(self):
        if not self.fits:
            return
        show_frame(self.window, self.equilibrium_frame(), self.path, f"Equilibrium volume ({self.model.currentText()})",
                   self)

    def export(self, path=None):
        out = path or QFileDialog.getSaveFileName(self, "Export", os.path.join(os.path.dirname(self.path),
                                                                              "eos.csv"), "CSV (*.csv)")[0]
        if not out:
            return
        with open(out, "w") as f:
            f.write("volume_A3,energy_eV,pressure_GPa\n")
            for p in self.points:
                f.write(f"{p['volume']:.6f},{p['energy']:.8f},{p.get('pressure') if p.get('pressure') is not None else ''}\n")


def make_panel(window, data, path):
    return "Equation of state", EosPanel(window, data, path)
