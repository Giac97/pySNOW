"""Results of a Green-Kubo thermal conductivity analysis (thermal.json, snow.gui.core.thermal_tasks): heat current
autocorrelation, running integral κ(t) per direction with the plateau window, and the convergence of κ with the
simulation time and over independent runs."""

import os

import numpy as np
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QTabWidget,
                               QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.results_panel import _figure_widget, _style_axes, _table, ask_save_figure

COLORS = {"x": "#e45756", "y": "#54a24b", "z": "#4c78a8"}
RUN_COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#eeca3b", "#b279a2", "#ff9da6", "#9d755d"]


def make_panel(window, data, path):
    return "Thermal conductivity", ThermalPanel(window, data, path)


def _pm(value, err, fmt="{:.3g}"):
    return fmt.format(value) + ("" if not np.isfinite(err) else " ± " + fmt.format(err))


class ThermalPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.r, self.path = window, results, path
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel("Thermal conductivity (Green-Kubo)")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        n_runs = len(r["runs"])
        info = QLabel(f"{n_runs} run(s) at T = {r['temperature']:.1f} K, V = {r['volume']:.1f} Å³, heat flux every "
                      f"{r['dt_sample_ps'] * 1000:g} fs, correlation up to {r['lag_ps'][-1]:g} ps "
                      f"({'flux series' if r['runs'][0]['kind'] != 'correlate' else 'fix ave/correlate'}). "
                      "κ is the mean of the running integral over the plateau window (lattice/ionic contribution "
                      "only: electrons are not in classical MD).")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        row = QHBoxLayout()
        t_last = float(r["lag_ps"][-1])
        self.t_min, self.t_max = QDoubleSpinBox(), QDoubleSpinBox()
        for w, v in ((self.t_min, r["plateau"][0]), (self.t_max, r["plateau"][1])):
            w.setDecimals(3)
            w.setRange(0.0, t_last)
            w.setSingleStep(max(round(t_last / 100, 3), 0.001))
            w.setSuffix(" ps")
            w.setValue(v)
            w.valueChanged.connect(self.refresh)
        row.addWidget(QLabel("Plateau from"))
        row.addWidget(self.t_min)
        row.addWidget(QLabel("to"))
        row.addWidget(self.t_max)
        self.normalized = QCheckBox("Normalized HCACF")
        self.normalized.setChecked(True)
        self.normalized.toggled.connect(self.refresh)
        row.addWidget(self.normalized)
        self.each_run = QCheckBox("Show every run")
        self.each_run.setChecked(n_runs > 1)
        self.each_run.setEnabled(n_runs > 1)
        self.each_run.toggled.connect(self.refresh)
        row.addWidget(self.each_run)
        row.addStretch(1)
        layout.addLayout(row)
        self.result = QLabel()
        self.result.setWordWrap(True)
        layout.addWidget(self.result)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.fig, self.canvas = _figure_widget(9, 3.4)
        self.tabs.addTab(self.canvas, "HCACF and κ(t)")
        self.conv_fig, self.conv_canvas = _figure_widget(9, 3.4)
        self.tabs.addTab(self.conv_canvas, "Convergence")
        self.table_box = QWidget()
        QVBoxLayout(self.table_box).setContentsMargins(0, 0, 0, 0)
        self.tabs.addTab(self.table_box, "Runs")
        self.buttons = QHBoxLayout()
        for text, icon, slot in (("Export CSV…", "save", self.export), ("Save figure…", "render", self.save_figure),
                                 ("Save plateau", "save", self.save_plateau)):
            b = QPushButton(text)
            b.setIcon(icons.icon(icon))
            b.clicked.connect(slot)
            self.buttons.addWidget(b)
        self.buttons.addStretch(1)
        layout.addLayout(self.buttons)
        self.refresh()

    def summary(self):
        from snow.descriptors.green_kubo import kappa_summary
        a, b = self.t_min.value(), self.t_max.value()
        if b <= a:
            b = float(self.r["lag_ps"][-1])
        return kappa_summary(self.r, a, b)

    def refresh(self, *args):
        s = self.summary()
        self.s = s
        k, e = s["kappa"], s["kappa_err"]
        self.result.setText("κ (W/m/K): " + ", ".join(f"{c} {_pm(k[i], e[i])}" for i, c in enumerate("xyz")) +
                            f";  average <b>{_pm(s['kappa_avg'], s['kappa_avg_err'])}</b>  ({s['error_from']})")
        self._plot(s)
        self._plot_convergence(s)
        self._fill_table(s)

    def _plot(self, s):
        r = self.r
        t = np.asarray(r["lag_ps"], float)
        fg = theme.current()
        self.fig.clear()
        ax1, ax2 = self.fig.subplots(1, 2)
        c = np.mean([np.asarray(run["hcacf"], float) for run in r["runs"]], axis=0)
        for i, comp in enumerate("xyz"):
            y = c[:, i] / c[0, i] if self.normalized.isChecked() and c[0, i] else c[:, i]
            ax1.plot(t, y, lw=1, color=COLORS[comp], label=comp)
        ax1.axhline(0, color=fg.muted, lw=0.6)
        ax1.set_xlabel("t (ps)")
        ax1.set_ylabel("C(t) / C(0)" if self.normalized.isChecked() else "<J(0)J(t)> V² ((eV Å/ps)²)")
        ax1.set_title("Heat current autocorrelation")
        ax1.legend(frameon=False, labelcolor=fg.text)
        if self.each_run.isChecked():
            for run in s["runs"]:
                ax2.plot(t, run["kappa_t"].mean(axis=1), lw=0.6, color=fg.muted, alpha=0.6)
        for i, comp in enumerate("xyz"):
            ax2.plot(t, s["kappa_t"][:, i], lw=1, color=COLORS[comp], label=comp)
        ax2.plot(t, s["kappa_t"].mean(axis=1), lw=2, color=fg.accent, label="average")
        if len(s["runs"]) > 1:
            avg = np.array([run["kappa_t"].mean(axis=1) for run in s["runs"]])
            err = avg.std(axis=0, ddof=1) / np.sqrt(len(avg))
            m = avg.mean(axis=0)
            ax2.fill_between(t, m - err, m + err, color=fg.accent, alpha=0.2, lw=0)
        ax2.axvspan(self.t_min.value(), self.t_max.value(), color=fg.muted, alpha=0.15, lw=0)
        ax2.axhline(s["kappa_avg"], color=fg.accent, lw=0.8, ls="--")
        ax2.set_xlabel("correlation time (ps)")
        ax2.set_ylabel("κ (W/m/K)")
        ax2.set_title("Running integral")
        ax2.legend(frameon=False, labelcolor=fg.text)
        for ax in (ax1, ax2):
            _style_axes(ax)
        self.canvas.draw_idle()

    def _plot_convergence(self, s):
        fg = theme.current()
        self.conv_fig.clear()
        ax1, ax2 = self.conv_fig.subplots(1, 2)
        for k, run in enumerate(s["runs"]):
            if run["convergence"]:
                tt = [c[0] for c in run["convergence"]]
                kk = [np.mean(c[1]) for c in run["convergence"]]
                color = fg.accent if len(s["runs"]) == 1 else RUN_COLORS[k % len(RUN_COLORS)]
                ax1.plot(tt, kk, "o-", ms=3, lw=1, color=color, label=f"run {k + 1}")
        ax1.axhline(s["kappa_avg"], color=fg.muted, lw=0.8, ls="--")
        ax1.set_xlabel("simulation time used (ps)")
        ax1.set_ylabel("κ average (W/m/K)")
        ax1.set_title("Convergence with the run length")
        if len(s["runs"]) > 1:
            ax1.legend(frameon=False, labelcolor=fg.text, fontsize=7)
        values = np.array([run["kappa"].mean() for run in s["runs"]])
        n = np.arange(1, len(values) + 1)
        cum = np.cumsum(values) / n
        ax2.plot(n, values, "o", color=fg.muted, label="run")
        ax2.plot(n, cum, "o-", color=fg.accent, label="cumulative mean")
        if len(values) > 1:
            err = np.array([values[:m].std(ddof=1) / np.sqrt(m) if m > 1 else np.nan for m in n])
            ax2.fill_between(n, cum - err, cum + err, color=fg.accent, alpha=0.2, lw=0)
        from matplotlib.ticker import MaxNLocator
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.set_xlabel("runs")
        ax2.set_ylabel("κ average (W/m/K)")
        ax2.set_title("Average over independent runs")
        ax2.legend(frameon=False, labelcolor=fg.text, fontsize=7)
        for ax in (ax1, ax2):
            _style_axes(ax)
        self.conv_canvas.draw_idle()

    def _fill_table(self, s):
        layout = self.table_box.layout()
        while layout.count():
            w = layout.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        rows = []
        for k, (run, res) in enumerate(zip(self.r["runs"], s["runs"]), 1):
            rows.append([k, os.path.basename(run["file"]), run["temperature"], float(res["kappa"][0]),
                         float(res["kappa"][1]), float(res["kappa"][2]), float(res["kappa"].mean()),
                         int(run["n_samples"])])
        layout.addWidget(_table(["Run", "File", "T (K)", "κx", "κy", "κz", "κ avg (W/m/K)", "Samples"], rows,
                                ["{:d}", None, "{:.1f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:d}"]))

    def export(self):
        from snow.gui.core.thermal_tasks import export_csv
        out, _ = QFileDialog.getSaveFileName(self, "Export κ(t)", os.path.join(os.path.dirname(self.path),
                                                                               "thermal_conductivity.csv"),
                                             "CSV (*.csv)")
        if out:
            export_csv(self.r, self.s, out)

    def save_figure(self):
        fig = self.conv_fig if self.tabs.currentIndex() == 1 else self.fig
        ask_save_figure(self, fig, os.path.join(os.path.dirname(self.path), "thermal_conductivity.png"), dpi=300,
                        bbox_inches="tight")

    def save_plateau(self):
        """Store the plateau window and κ in the results file (shown again when reopened)."""
        from snow.gui.core.thermal_tasks import save
        self.r["plateau"] = [self.t_min.value(), self.t_max.value()]
        s = self.s
        self.r["kappa_W_mK"] = {"x": float(s["kappa"][0]), "y": float(s["kappa"][1]), "z": float(s["kappa"][2]),
                                "average": s["kappa_avg"], "average_err": s["kappa_avg_err"]}
        save(self.r, self.path)
