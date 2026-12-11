"""Results panel of the work function of a slab (QE task 'workfunction', snow.electronic.qe_analysis_tasks,
snow.electronic.surfaces): the planar and macroscopic averages of the electrostatic potential (bare + Hartree)
along the surface normal, the Fermi level, the vacuum levels on both sides and the dipole-correction region."""

import os

import numpy as np
from PySide6.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from snow.gui.app import icons, theme
from snow.gui.app.qe_task_panel import muted, run_header
from snow.gui.app.results_panel import _figure_widget, _style_axes


class WorkFunctionPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        self.directory = os.path.dirname(os.path.abspath(path))
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        run_header(layout, "Work function (Quantum ESPRESSO)", r, path)
        wf = r.get("workfunction") or {}
        geo = r.get("geometry") or {}
        dip = r.get("dipole")
        lines = []
        if wf.get("phi_top") is not None:
            if dip and wf.get("phi_bottom") is not None and abs(wf["phi_top"] - wf["phi_bottom"]) > 0.02:
                lines.append(f"Φ(top) = {wf['phi_top']:.3f} eV, Φ(bottom) = {wf['phi_bottom']:.3f} eV "
                             f"(dipole step {wf.get('dipole_step', 0):+.3f} eV across the slab)")
            else:
                lines.append(f"Φ = {wf['phi']:.3f} eV")
        text = ("; ".join(lines) + ". " if lines else "No work function (no vacuum level or Fermi level). ")
        if wf.get("fermi") is not None:
            text += (f"E_F = {wf['fermi']:.3f} eV; vacuum levels {wf.get('vacuum_top', float('nan')):.3f} (top), "
                     f"{wf.get('vacuum_bottom', float('nan')):.3f} eV (bottom). ")
        text += (f"Normal along {r.get('profile', {}).get('axis', '?')}, {geo.get('vacuum', 0):.1f} Å of vacuum, "
                 f"{len(geo.get('layers', []))} atomic layers"
                 + (f" ({geo['spacing']:.2f} Å apart: window of the macroscopic average)" if geo.get("spacing")
                    else "") + ". "
                 + ("Dipole correction (sawtooth) in the shaded region: the vacuum levels are taken in the halves of "
                    "the vacuum next to it. " if dip else
                    "No dipole correction: valid for symmetric slabs only. ")
                 + "Converge Φ with the vacuum and the slab thickness.")
        layout.addWidget(muted(text))
        self.fig, canvas = _figure_widget(6, 3.4)
        layout.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.macro = QCheckBox("Macroscopic average")
        self.macro.setChecked(True)
        self.macro.toggled.connect(self.plot)
        row.addWidget(self.macro)
        if r.get("cube"):
            b = QPushButton(icons.icon("open"), "Open the potential (cube)")
            b.clicked.connect(lambda: self.window.open_file(os.path.join(self.directory, r["cube"])))
            row.addWidget(b)
        export = QPushButton(icons.icon("save"), "Export CSV…")
        export.clicked.connect(self.export)
        row.addWidget(export)
        row.addStretch(1)
        layout.addLayout(row)
        self.buttons = row
        self.plot()

    def plot(self, *args):
        r = self.results
        fig = self.fig
        fig.clear()
        prof = r.get("profile")
        if not prof:
            fig.canvas.draw_idle()
            return
        t = theme.current()
        ax = fig.add_subplot(111)
        x, v = np.asarray(prof["x"]), np.asarray(prof["v"])
        ax.plot(x, v, color=t.accent, lw=1.2, label="planar average")
        if self.macro.isChecked() and prof.get("macroscopic"):
            ax.plot(x, prof["macroscopic"], color="#50a060", lw=1.2, label="macroscopic average")
        wf = r.get("workfunction") or {}
        geo = r.get("geometry") or {}
        length = geo.get("length") or (x[-1] + (x[1] - x[0]))
        if wf.get("fermi") is not None:
            ax.axhline(wf["fermi"], color="#e0a030", ls="--", lw=1, label=f"E_F = {wf['fermi']:.2f} eV")
        for key, name in (("vacuum_top", "top"), ("vacuum_bottom", "bottom")):
            if wf.get(key) is not None and (key == "vacuum_top" or r.get("dipole")):
                phi = wf.get(f"phi_{name}")
                ax.axhline(wf[key], color=t.muted, ls=":", lw=1,
                           label=f"vacuum ({name})" + (f": Φ = {phi:.2f} eV" if phi is not None else ""))
        dip = r.get("dipole")
        if dip:
            a, b = dip["emaxpos"] * length, (dip["emaxpos"] + dip["eopreg"]) * length
            ax.axvspan(a, min(b, length), color=t.muted, alpha=0.15, lw=0)
            if b > length:                     # the saw-tooth region wraps around the cell
                ax.axvspan(0, b - length, color=t.muted, alpha=0.15, lw=0)
        for z in r.get("z_atoms", []):
            ax.axvline(np.mod(z, 1.0) * length, color=t.muted, lw=0.3, alpha=0.5, ymax=0.06)
        ax.set_xlim(0, length)
        ax.set_xlabel(f"along {prof.get('axis', 'c')} (Å)")
        ax.set_ylabel("V (eV)")
        legend = ax.legend(fontsize=7, frameon=False, loc="lower right")
        for text in legend.get_texts():
            text.set_color(t.text)
        _style_axes(ax)
        fig.canvas.draw_idle()

    def export(self, path=None):
        out = path or QFileDialog.getSaveFileName(self, "Export", os.path.join(self.directory, "potential.csv"),
                                                  "CSV (*.csv)")[0]
        if out:
            p = self.results["profile"]
            np.savetxt(out, np.column_stack([p["x"], p["v"], p["macroscopic"]]), delimiter=",",
                       header="z_A,V_planar_eV,V_macroscopic_eV", comments="")


def make_panel(window, data, path):
    return "Work function", WorkFunctionPanel(window, data, path)
