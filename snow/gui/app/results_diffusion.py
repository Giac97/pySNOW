"""Results of a diffusion analysis (diffusion.json, snow.gui.core.diffusion_tasks): MSD per species and direction
with the fit window, diffusion coefficients with error bars, VACF and vibrational DOS, and the Arrhenius fit of
D(T) over this run and other runs (results files or trajectories added here)."""

import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
                               QInputDialog, QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from snow.descriptors.diffusion import A2PS_TO_CM2S, DIRECTIONS, KB_EV
from snow.gui.app import icons, theme
from snow.gui.app.results_panel import _figure_widget, _style_axes, _table, ask_save_figure
from snow.gui.core import diffusion_tasks as dt

COLORS = {"x": "#e45756", "y": "#54a24b", "z": "#4c78a8", "xy": "#f58518", "xyz": None}
FREQ_UNITS = {"THz": 1.0, "cm⁻¹": 33.35641, "meV": 4.135667}


def make_panel(window, data, path):
    return "Diffusion", DiffusionPanel(window, data, path)


def _pm(v, e, fmt="{:.4g}"):
    if v is None or not np.isfinite(v):
        return "–"
    return fmt.format(v) + ("" if e is None or not np.isfinite(e) else " ± " + fmt.format(e))


class DiffusionPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.r, self.path = window, results, path
        r = results
        self._loaded = {}                    # results files of the other runs of the Arrhenius fit
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel("Diffusion")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        t = f"T = {r['temperature']:.0f} K, " if r.get("temperature") else ""
        text = (f"{r['n_frames']} frames every {r['frame_dt_ps']:g} ps ({r['n_frames'] * r['frame_dt_ps']:g} ps), "
                f"{t}{r['n_atoms']} atoms; unwrapped with {r['unwrap']}"
                + (", centre-of-mass drift removed" if r.get("remove_drift") else "")
                + ". MSD averaged over every time origin; "
                + (f"error bars from {r['n_blocks']} independent blocks" if r.get("n_blocks")
                   else "error bars from the regression"))
        if r.get("source"):
            text += f". Source: {os.path.basename(r['source'])}"
        info = QLabel(text + ".")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        for w in r.get("warnings", []):
            warn = QLabel("⚠ " + w)
            warn.setWordWrap(True)
            theme.set_status(warn, "danger")
            layout.addWidget(warn)
        row = QHBoxLayout()
        lag = float(r["lag_ps"][-1])
        self.t_min, self.t_max = QDoubleSpinBox(), QDoubleSpinBox()
        for w, v in ((self.t_min, r["fit"][0]), (self.t_max, r["fit"][1])):
            w.setDecimals(3)
            w.setRange(0.0, lag)
            w.setSingleStep(max(round(lag / 50, 3), 0.001))
            w.setSuffix(" ps")
            w.setValue(v)
            w.valueChanged.connect(self.refit)
        row.addWidget(QLabel("Fit MSD from"))
        row.addWidget(self.t_min)
        row.addWidget(QLabel("to"))
        row.addWidget(self.t_max)
        row.addWidget(QLabel("Group"))
        self.group = QComboBox()
        self.group.addItems(r["groups"])
        self.group.currentIndexChanged.connect(self.redraw)
        row.addWidget(self.group)
        self.dirs = {}
        for d in DIRECTIONS:
            box = QCheckBox(d)
            box.setChecked(d in ("x", "y", "z", "xyz"))
            box.toggled.connect(self.redraw)
            self.dirs[d] = box
            row.addWidget(box)
        self.log = QCheckBox("log-log")
        self.log.toggled.connect(self.redraw)
        row.addWidget(self.log)
        row.addStretch(1)
        layout.addLayout(row)
        self.result = QLabel()
        self.result.setWordWrap(True)
        layout.addWidget(self.result)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.msd_fig, self.msd_canvas = _figure_widget(9, 3.4)
        self.tabs.addTab(self.msd_canvas, "MSD")
        self.table_box = QWidget()
        QVBoxLayout(self.table_box).setContentsMargins(0, 0, 0, 0)
        self.tabs.addTab(self.table_box, "Coefficients")
        if r.get("vacf"):
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 0, 0, 0)
            units = QHBoxLayout()
            units.addWidget(QLabel(f"VACF from the {r['vacf']['source']}. Frequency in"))
            self.freq_unit = QComboBox()
            self.freq_unit.addItems(list(FREQ_UNITS))
            self.freq_unit.currentIndexChanged.connect(self.redraw)
            units.addWidget(self.freq_unit)
            units.addStretch(1)
            v.addLayout(units)
            self.vacf_fig, self.vacf_canvas = _figure_widget(9, 3.2)
            v.addWidget(self.vacf_canvas, 1)
            self.tabs.addTab(box, "VACF && DOS")
        self.tabs.addTab(self._arrhenius_tab(), "Arrhenius")
        self.buttons = QHBoxLayout()
        for text, icon, slot in (("Export CSV…", "save", self.export), ("Save figure…", "render", self.save_figure),
                                 ("Save", "save", self.save)):
            b = QPushButton(text)
            b.setIcon(icons.icon(icon))
            b.clicked.connect(slot)
            self.buttons.addWidget(b)
        self.buttons.addStretch(1)
        layout.addLayout(self.buttons)
        self.refit()

    # --- fits ------------------------------------------------------------------------------------

    def window_ps(self):
        a, b = self.t_min.value(), self.t_max.value()
        return (a, b) if b > a else (a, float(self.r["lag_ps"][-1]))

    def refit(self, *args):
        self.D = dt.fit_all(self.r, *self.window_ps())
        self.redraw()
        self._fill_table()
        self.fit_arrhenius()

    def redraw(self, *args):
        g = self.group.currentText()
        d = self.D[g]["xyz"]
        text = f"D ({g}, 3D) = {_pm(d['D'], d['err'])} Å²/ps = {_pm(d['D'] * A2PS_TO_CM2S, d['err'] * A2PS_TO_CM2S)}" \
               " cm²/s"
        dxy = self.D[g]["xy"]
        text += f";  in plane (xy): {_pm(dxy['D'], dxy['err'])} Å²/ps"
        v = self.r.get("vacf")
        if v and g in v["D"]:
            text += f";  from the VACF: {v['D'][g]:.4g} Å²/ps"
        self.result.setText(text)
        self._plot_msd(g)
        if v:
            self._plot_vacf(g)

    def _plot_msd(self, g):
        fg = theme.current()
        t = np.asarray(self.r["lag_ps"], float)
        self.msd_fig.clear()
        ax1, ax2 = self.msd_fig.subplots(1, 2)
        a, b = self.window_ps()
        for d, box in self.dirs.items():
            if not box.isChecked():
                continue
            color = COLORS[d] or fg.accent
            y = np.asarray(self.r["msd"][g][d], float)
            ax1.plot(t, y, lw=1.5 if d == "xyz" else 1, color=color, label=d)
            fit = self.D[g][d]
            if np.isfinite(fit["D"]):
                tt = np.array([a, b])
                ax1.plot(tt, 2 * len(DIRECTIONS[d]) * fit["D"] * tt + fit["intercept"], "--", lw=0.8, color=color)
            # local slope: D(t) = d MSD / dt / 2d
            if len(t) > 2:
                ax2.plot(t[1:], np.diff(y) / np.diff(t) / (2 * len(DIRECTIONS[d])), lw=0.8, color=color, label=d)
                if np.isfinite(fit["D"]):
                    ax2.axhline(fit["D"], color=color, lw=0.6, ls="--")
        for ax in (ax1, ax2):
            ax.axvspan(a, b, color=fg.muted, alpha=0.15, lw=0)
            ax.set_xlabel("lag time (ps)")
            _style_axes(ax)
        if self.log.isChecked():
            ax1.set_xscale("log")
            ax1.set_yscale("log")
            ax2.set_xscale("log")
        ax1.set_ylabel("MSD (Å²)")
        ax1.set_title(f"Mean squared displacement: {g}")
        ax1.legend(frameon=False, labelcolor=fg.text, fontsize=8)
        ax2.set_ylabel("d MSD/dt / 2d (Å²/ps)")
        ax2.set_title("Local slope (choose the window where it is flat)")
        self.msd_canvas.draw_idle()

    def _plot_vacf(self, g):
        fg = theme.current()
        v = self.r["vacf"]
        self.vacf_fig.clear()
        ax1, ax2 = self.vacf_fig.subplots(1, 2)
        ax1.plot(v["lag_ps"], v["C"][g], lw=1, color=fg.accent)
        ax1.axhline(0, color=fg.muted, lw=0.6)
        ax1.set_xlabel("t (ps)")
        ax1.set_ylabel("<v(0)·v(t)> / <v²>")
        ax1.set_title(f"Velocity autocorrelation: {g}")
        unit = self.freq_unit.currentText()
        f = np.asarray(v["freq_THz"], float) * FREQ_UNITS[unit]
        spec = np.asarray(v["vdos"][g], float) / FREQ_UNITS[unit]
        cut = np.flatnonzero(spec > 1e-3 * spec.max())
        ax2.plot(f, spec, lw=1, color=fg.accent)
        ax2.fill_between(f, 0, spec, color=fg.accent, alpha=0.2, lw=0)
        if len(cut):
            ax2.set_xlim(0, min(f[-1], 1.3 * f[cut[-1]]))
        ax2.set_xlabel(f"frequency ({unit})")
        ax2.set_ylabel("VDOS (normalized)")
        ax2.set_title("Vibrational density of states")
        for ax in (ax1, ax2):
            _style_axes(ax)
        self.vacf_canvas.draw_idle()

    def _fill_table(self):
        layout = self.table_box.layout()
        while layout.count():
            w = layout.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        rows = []
        v = self.r.get("vacf") or {}
        for g in self.r["groups"]:
            for d, f in self.D[g].items():
                rows.append([g, d, self.r["counts"].get(g, 0), f["D"], f["err"], f["D"] * A2PS_TO_CM2S,
                             f["err"] * A2PS_TO_CM2S, f["err_from"], f["n"],
                             v.get("D", {}).get(g) if d == "xyz" else None])
        layout.addWidget(_table(["Group", "Direction", "Atoms", "D (Å²/ps)", "± err", "D (cm²/s)", "± err (cm²/s)",
                                 "Error from", "Fit points", "D VACF (Å²/ps)"], rows,
                                [None, None, "{:d}", "{:.5g}", "{:.2g}", "{:.4e}", "{:.2e}", None, "{:d}", "{:.5g}"]))

    # --- Arrhenius ------------------------------------------------------------------------------

    def _arrhenius_tab(self):
        box = QWidget()
        layout = QHBoxLayout(box)
        left = QVBoxLayout()
        info = QLabel("D(T) = D0 exp(-Ea / kB T) over this run and other runs: add their results files "
                      "(*_diffusion.json) or trajectories (analysed with the settings of this run). The "
                      "temperatures can be edited. Weighted by the error bars when all runs have one.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        left.addWidget(info)
        choose = QHBoxLayout()
        self.arr_group = QComboBox()
        self.arr_group.addItems(self.r["groups"])
        self.arr_dir = QComboBox()
        self.arr_dir.addItems(list(DIRECTIONS))
        self.arr_dir.setCurrentText("xyz")
        for label, w in (("Group", self.arr_group), ("Direction", self.arr_dir)):
            choose.addWidget(QLabel(label))
            choose.addWidget(w)
            w.currentIndexChanged.connect(self.fit_arrhenius)
        self.same_window = QCheckBox("Same fit window for all runs")
        self.same_window.setChecked(True)
        self.same_window.setToolTip("Refit the MSD of every run in the window above (otherwise: the window saved "
                                    "with each run)")
        self.same_window.toggled.connect(self.fit_arrhenius)
        choose.addWidget(self.same_window)
        choose.addStretch(1)
        left.addLayout(choose)
        self.arr_table = QTableWidget(0, 4)
        self.arr_table.setHorizontalHeaderLabels(["Run", "T (K)", "D (Å²/ps)", "± err"])
        self.arr_table.horizontalHeader().setStretchLastSection(True)
        self.arr_table.itemChanged.connect(self._temperature_edited)
        left.addWidget(self.arr_table, 1)
        buttons = QHBoxLayout()
        for text, slot in (("Add results…", self.add_results), ("Add trajectories…", self.add_trajectories),
                           ("Remove", self.remove_runs)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch(1)
        left.addLayout(buttons)
        self.arr_result = QLabel()
        self.arr_result.setWordWrap(True)
        left.addWidget(self.arr_result)
        layout.addLayout(left, 1)
        self.arr_fig, self.arr_canvas = _figure_widget(4.5, 3.2)
        layout.addWidget(self.arr_canvas, 1)
        self.entries = [{"label": "this run", "path": "", "T": self.r.get("temperature")}] + \
            [e for e in self.r.get("arrhenius", []) if e.get("path") != os.path.abspath(self.path)]
        return box

    def _results_of(self, entry):
        if not entry["path"]:
            return self.r
        if entry["path"] not in self._loaded:
            from snow.gui.core.ase_tasks import load_results
            self._loaded[entry["path"]] = load_results(entry["path"])
        return self._loaded[entry["path"]]

    def _entry_d(self, entry):
        g, d = self.arr_group.currentText(), self.arr_dir.currentText()
        if not entry["path"]:
            fits = self.D
        else:
            try:
                res = self._results_of(entry)
            except (OSError, ValueError) as err:
                entry["error"] = str(err)
                return None
            fits = dt.fit_all(res, *self.window_ps()) if self.same_window.isChecked() else res["D"]
        f = fits.get(g, {}).get(d)
        return None if f is None else (f["D"], f["err"])

    def fit_arrhenius(self, *args):
        if not hasattr(self, "arr_table"):
            return
        rows = []
        self.arr_table.blockSignals(True)
        self.arr_table.setRowCount(len(self.entries))
        for k, e in enumerate(self.entries):
            de = self._entry_d(e)
            rows.append(None if de is None else (e.get("T"), de[0], de[1]))
            values = [e["label"], "" if not e.get("T") else f"{e['T']:.1f}",
                      "–" if de is None else f"{de[0]:.5g}", "–" if de is None else f"{de[1]:.2g}"]
            for c, text in enumerate(values):
                item = QTableWidgetItem(text)
                if c != 1:
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.arr_table.setItem(k, c, item)
        self.arr_table.blockSignals(False)
        entries = [{"T": r[0], "D": {"g": {"d": {"D": r[1], "err": r[2]}}}} for r in rows if r is not None]
        fg = theme.current()
        self.arr_fig.clear()
        ax = self.arr_fig.add_subplot(111)
        _style_axes(ax)
        try:
            fit = dt.arrhenius(entries, "g", "d")
        except ValueError as err:
            self.arr_result.setText(str(err))
            self.arrhenius_fit = None
            self.arr_canvas.draw_idle()
            return
        self.arrhenius_fit = fit
        t, d, e = (np.asarray(fit[k], float) for k in ("T", "D", "err"))
        x = 1000.0 / t
        yerr = np.where(np.isfinite(e), e / d, 0.0)
        ax.errorbar(x, np.log(d), yerr=yerr, fmt="o", color=fg.accent, ms=4, capsize=2)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, np.log(fit["A"]) - fit["Ea"] * xs / (1000.0 * KB_EV), "-", color=fg.muted)
        ax.set_xlabel("1000 / T (1/K)")
        ax.set_ylabel("ln D (Å²/ps)")
        ax.set_title(f"Arrhenius: {self.arr_group.currentText()}, {self.arr_dir.currentText()}")
        self.arr_result.setText(f"Ea = {_pm(fit['Ea'], fit['Ea_err'])} eV,  D0 = {_pm(fit['A'], fit['A_err'])} "
                                f"Å²/ps = {_pm(fit['A'] * A2PS_TO_CM2S, fit['A_err'] * A2PS_TO_CM2S)} cm²/s,  "
                                f"R² = {fit['r2']:.4f} ({fit['n']} runs)")
        self.arr_canvas.draw_idle()

    def _temperature_edited(self, item):
        if item.column() != 1:
            return
        try:
            self.entries[item.row()]["T"] = float(item.text())
        except ValueError:
            self.entries[item.row()]["T"] = None
        self.fit_arrhenius()

    def add_results(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Diffusion results of other runs",
                                                os.path.dirname(self.path), "Diffusion results (*diffusion*.json "
                                                                            "*.json)")
        from snow.gui.core.ase_tasks import load_results
        for p in paths:
            try:
                res = load_results(p)
            except (OSError, ValueError) as err:
                QMessageBox.warning(self, "Arrhenius", f"{p}: {err}")
                continue
            if res.get("pysnow_results") != "diffusion":
                QMessageBox.warning(self, "Arrhenius", f"{os.path.basename(p)} is not a diffusion analysis")
                continue
            self._add_entry(p, res)
        self.fit_arrhenius()

    def _add_entry(self, path, res):
        path = os.path.abspath(path)
        if path == os.path.abspath(self.path) or any(e["path"] == path for e in self.entries):
            return
        self._loaded[path] = res
        label = os.path.basename(os.path.dirname(res.get("source") or path)) or os.path.basename(path)
        self.entries.append({"label": label, "path": path, "T": res.get("temperature")})

    def add_trajectories(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Trajectories of other runs",
                                                os.path.dirname(self.r.get("source") or self.path),
                                                "Trajectories (*.lammpstrj *.dump *.xyz *.extxyz *.traj *)")
        settings = dict(self.r.get("settings", {}))
        step = (self.r.get("frames") or [0, 0, 1])[2]
        for p in paths:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                try:
                    res = dt.analyse_path(p, settings, step=step)
                except ValueError as err:
                    if "time" not in str(err).lower():
                        raise
                    QApplication.restoreOverrideCursor()
                    value, ok = QInputDialog.getDouble(self, "Time between frames",
                                                       f"{os.path.basename(p)}: time between frames (ps)",
                                                       self.r["frame_dt_ps"] / step, 1e-6, 1e6, 5)
                    if not ok:
                        continue
                    QApplication.setOverrideCursor(Qt.WaitCursor)
                    res = dt.analyse_path(p, settings, frame_dt=value, step=step)
            except Exception as err:
                QApplication.restoreOverrideCursor()
                QMessageBox.warning(self, "Arrhenius", f"{os.path.basename(p)}: {type(err).__name__}: {err}")
                continue
            QApplication.restoreOverrideCursor()
            if not res.get("temperature"):
                value, ok = QInputDialog.getDouble(self, "Temperature", f"{os.path.basename(p)}: temperature (K)",
                                                   self.r.get("temperature") or 300.0, 0.1, 1e5, 1)
                res["temperature"] = value if ok else None
            out = self._results_path_for(p)
            dt.save(res, out)
            self._add_entry(out, res)
        self.fit_arrhenius()

    @staticmethod
    def _results_path_for(trajectory):
        from snow.gui.app.execution_page import run_parent_for
        d = os.path.dirname(os.path.abspath(trajectory))
        if not os.access(d, os.W_OK):
            d = run_parent_for(trajectory)
            os.makedirs(d, exist_ok=True)
        return os.path.join(d, os.path.splitext(os.path.basename(trajectory))[0] + "_" + dt.RESULTS_NAME)

    def remove_runs(self):
        rows = sorted({i.row() for i in self.arr_table.selectedIndexes()}, reverse=True)
        for r in rows:
            if r > 0:                              # this run stays
                self.entries.pop(r)
        self.fit_arrhenius()

    # --- export ---------------------------------------------------------------------------------

    def _store(self):
        self.r["fit"] = list(self.window_ps())
        self.r["D"] = self.D
        self.r["arrhenius"] = [{"label": e["label"], "path": e["path"], "T": e.get("T")}
                               for e in self.entries[1:]]
        if self.entries[0].get("T"):
            self.r["temperature"] = self.entries[0]["T"]
        if self.arrhenius_fit:
            self.r["arrhenius_fit"] = {"group": self.arr_group.currentText(), "direction": self.arr_dir.currentText(),
                                       **{k: self.arrhenius_fit[k] for k in ("Ea", "Ea_err", "A", "A_err", "r2")}}

    def save(self):
        """Store the fit window, the coefficients and the runs of the Arrhenius fit in the results file."""
        self._store()
        dt.save(self.r, self.path)

    def export(self):
        out, _ = QFileDialog.getSaveFileName(self, "Export CSV (base name)",
                                             os.path.splitext(self.path)[0] + ".csv", "CSV (*.csv)")
        if not out:
            return
        self._store()
        export = dict(self.r)
        export["arrhenius"] = []
        for e in self.entries:
            de = {g: {d: {"D": f["D"], "err": f["err"]} for d, f in dirs.items()}
                  for g, dirs in (self.D if not e["path"] else
                                  (dt.fit_all(self._results_of(e), *self.window_ps()) if self.same_window.isChecked()
                                   else self._results_of(e)["D"])).items()}
            export["arrhenius"].append({"label": e["label"], "T": e.get("T"), "D": de})
        written = dt.export_csv(export, os.path.splitext(out)[0])
        if self.window is not None:
            self.window.statusBar().showMessage("Written " + ", ".join(os.path.basename(p) for p in written), 8000)

    def save_figure(self):
        figs = {0: self.msd_fig}
        if self.r.get("vacf"):
            figs[2] = self.vacf_fig
        figs[self.tabs.count() - 1] = self.arr_fig
        fig = figs.get(self.tabs.currentIndex(), self.msd_fig)
        ask_save_figure(self, fig, os.path.splitext(self.path)[0] + ".png", dpi=300, bbox_inches="tight")
