"""Overview of a simulation run (pw.x, SIESTA, GPAW, LAMMPS): status, energy/force/SCF plots, table of steps."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QLabel, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from snow.gui.app import theme

COLUMNS = ["Step", "Energy (eV)", "ΔE (meV)", "Max F (eV/Å)", "P (kbar)", "M (μB)", "T (K)", "SCF it.", "SCF"]


def _fmt(v, spec):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


class RunPanel(QWidget):
    stepSelected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.output = None
        self.current = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        layout.addWidget(self.summary)

        splitter = QSplitter(Qt.Horizontal)
        self.figure = Figure(figsize=(8, 3), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        splitter.addWidget(self.canvas)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.cellClicked.connect(lambda row, col: self.stepSelected.emit(row))
        splitter.addWidget(self.table)
        splitter.setSizes([700, 500])
        layout.addWidget(splitter, 1)

    # --- data ----------------------------------------------------------------------------------

    def set_output(self, output):
        self.output = output
        steps = output.steps
        e0 = steps[0].energy
        self.table.setRowCount(len(steps))
        for r, st in enumerate(steps):
            de = None if st.energy is None or e0 is None else 1000 * (st.energy - e0)
            values = [str(r), _fmt(st.energy, ".6f"), _fmt(de, ".2f"), _fmt(st.max_force(), ".4f"),
                      _fmt(st.pressure, ".2f"), _fmt(st.magnetization, ".2f"), _fmt(st.temperature, ".1f"),
                      str(st.n_scf) if st.n_scf else "",
                      "✓" if st.scf_converged else "✗" if st.scf_converged is False else ""]
            for c, v in enumerate(values):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == 8 and st.scf_converged is False:
                    item.setForeground(Qt.red)
                self.table.setItem(r, c, item)
        self._update_summary()
        self.set_current(min(self.current, len(steps) - 1))

    def _update_summary(self):
        t = theme.current()
        out = self.output
        steps = out.steps
        last = steps[-1]
        status_color = {"done": t.success, "error": t.danger}.get(out.status, t.accent)
        status = {"done": "finished", "error": "stopped with an error", "running": "running / incomplete"}[out.status]
        parts = [f"<b>{out.code} {out.calculation}</b> {('v' + out.version) if out.version else ''} — "
                 f"<span style='color:{status_color}'><b>{status}</b></span> — {len(steps)} step(s)"]
        if last.energy is not None:
            parts.append(f"final E = {last.energy:.6f} eV")
            if len(steps) > 1 and steps[0].energy is not None:
                de = last.energy - steps[0].energy
                parts.append(f"ΔE = {de:.3f} eV" if abs(de) >= 1 else f"ΔE = {1000 * de:.2f} meV")
        if last.max_force() is not None:
            parts.append(f"max force = {last.max_force():.4f} eV/Å")
        if last.pressure is not None:
            parts.append(f"P = {last.pressure:.2f} kbar")
        if out.wall_time:
            parts.append(f"wall time {out.wall_time}")
        html = " · ".join(parts)
        notes = list(out.messages)
        if out.pending_scf:
            notes.append(f"SCF of the next step in progress: {len(out.pending_scf)} iteration(s), "
                         f"accuracy {out.pending_scf[-1][1]:.2e} eV")
        if notes:
            html += f"<br><span style='color:{t.muted}'>" + " · ".join(notes) + "</span>"
        if out.error:
            html += f"<br><span style='color:{t.danger}'>Error: {out.error}</span>"
        self.summary.setText(html)

    def set_current(self, index):
        if self.output is None or not self.output.steps:
            return
        self.current = max(0, min(index, len(self.output.steps) - 1))
        self.table.blockSignals(True)
        self.table.selectRow(self.current)
        self.table.blockSignals(False)
        self._plot()

    # --- plots ---------------------------------------------------------------------------------

    def _plot(self):
        t = theme.current()
        steps = self.output.steps
        x = np.arange(len(steps))
        self.figure.clear()
        axes = self.figure.subplots(1, 3)
        energies = np.array([s.energy if s.energy is not None else np.nan for s in steps])
        ax = axes[0]
        if np.isfinite(energies).any():
            rel = energies - energies[np.isfinite(energies)][0]
            scale, unit = (1000, "meV") if np.nanmax(np.abs(rel)) < 1 else (1, "eV")
            ax.plot(x, scale * rel, "-o", ms=3, color=t.accent)
            ax.plot([self.current], [scale * rel[self.current]], "o", ms=8, mfc="none", mec=t.danger, mew=2)
            ax.set_ylabel(f"E − E₀ ({unit})")
        ax.set_xlabel("Ionic step")
        ax.set_title("Energy", fontsize=9)

        ax = axes[1]
        md = self.output.calculation in ("md", "vc-md") or (
            any(st.temperature for st in steps) and self.output.calculation != "minimize")
        if md:
            temps = np.array([s.temperature if s.temperature is not None else np.nan for s in steps])
            ax.plot(x, temps, "-o", ms=3, color="#e45f9c")
            ax.set_ylabel("Temperature (K)")
            ax.set_title("Temperature", fontsize=9)
            current = temps[self.current]
        else:
            forces = np.array([s.max_force() if s.max_force() is not None else np.nan for s in steps])
            if np.isfinite(forces).any() and np.nanmax(forces) > 0:
                ax.semilogy(x, np.where(forces > 0, forces, np.nan), "-o", ms=3, color="#f0a030")
            ax.set_ylabel("Max force (eV/Å)")
            ax.set_title("Forces", fontsize=9)
            current = forces[self.current]
        if np.isfinite(current) and current > 0:
            ax.plot([self.current], [current], "o", ms=8, mfc="none", mec=t.danger, mew=2)
        ax.set_xlabel("Ionic step")

        ax = axes[2]
        step = steps[self.current]
        if step.scf_accuracy:
            it = np.arange(1, len(step.scf_accuracy) + 1)
            ax.semilogy(it, step.scf_accuracy, "-o", ms=3, color=t.success if step.scf_converged else t.danger)
        else:
            ax.text(0.5, 0.5, "no SCF data" if self.output.scf_label else "classical potential: no SCF",
                    ha="center", va="center", transform=ax.transAxes, color=t.muted)
        ax.set_xlabel("SCF iteration")
        ax.set_ylabel(self.output.scf_label or "SCF")
        ax.set_title(f"SCF of step {self.current}" + ("" if step.scf_converged is not False else " (not converged)"),
                     fontsize=9)
        for a in axes[:2]:
            a.axvline(self.current, color=t.muted, lw=0.8, ls="--")
        theme.style_axes(self.figure, axes)
        self.canvas.draw_idle()

    def _on_click(self, event):
        if self.output is None or event.inaxes is None or event.xdata is None:
            return
        if event.inaxes in self.figure.axes[:2]:
            self.stepSelected.emit(int(round(min(max(event.xdata, 0), len(self.output.steps) - 1))))

    def refresh_style(self):
        if self.output is not None:
            self._update_summary()
            self._plot()


QERunPanel = RunPanel  # backwards compatible name
