"""Results panel of simulated STM images (stm.json of the GPAW STM run or of the QE 'stm' task): the LDOS grids of
the biases turned into constant-current or constant-height images (snow.electronic.stm), repeated, blurred, with a
line profile picked on the image; PNG and CSV export."""

import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.results_panel import _figure_widget, _spin, _style_axes, ask_save_figure

COLORMAPS = ["afmhot", "gray", "copper", "viridis", "inferno", "cividis", "YlOrBr_r"]
MODES = ["constant current", "constant height"]


class StmPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        self.directory = os.path.dirname(os.path.abspath(path))
        self._grids = {}
        self.points = []              # picked line-profile ends (in-plane Å)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel("Simulated STM (Tersoff-Hamann)")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        r = results
        text = (f"{r.get('method', 'Tersoff-Hamann')}" + (f", {r['xc']}" if r.get("xc") else "")
                + (f", {r['mode']}" if r.get("mode") else "")
                + (f"; E_F = {r['fermi']:.4f} eV" if r.get("fermi") is not None else "")
                + f". {len(r.get('ldos', []))} bias(es). Click two points on the image for a line profile. "
                + self.directory)
        for w in r.get("warnings") or []:
            text += f"<br>⚠ {w}"
        info = QLabel(text)
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)
        left = QWidget()
        form = QFormLayout(left)
        self.bias = QComboBox()
        for entry in r.get("ldos", []):
            self.bias.addItem(f"{entry['bias']:+.2f} V" + (f" ({entry['states']} states)" if "states" in entry
                                                          else ""), entry)
        form.addRow("Sample bias", self.bias)
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        form.addRow("Image", self.mode)
        self.height = _spin(0.5, 30.0, 3.0, 0.25, 2, " Å")
        self.height.setToolTip("Tip height above the topmost atom: the plane of the constant-height image, and the "
                               "height where the average LDOS gives the current setpoint")
        form.addRow("Tip height", self.height)
        self.setpoint_mode = QComboBox()
        self.setpoint_mode.addItems(["average LDOS at the tip height", "value"])
        form.addRow("Current setpoint", self.setpoint_mode)
        self.setpoint = QLineEdit()
        self.setpoint.setToolTip("LDOS (e/Å³ in the bias window) at which the tip stops")
        form.addRow("Setpoint value", self.setpoint)
        self.relative = QCheckBox("Heights relative to the topmost atom")
        self.relative.setChecked(True)
        form.addRow(self.relative)
        row = QHBoxLayout()
        self.rep_a, self.rep_b = QSpinBox(), QSpinBox()
        for s in (self.rep_a, self.rep_b):
            s.setRange(1, 12)
            s.setValue(3)
            row.addWidget(s)
        form.addRow("Repeat (a × b)", row)
        self.sigma = _spin(0.0, 3.0, 0.0, 0.05, 2, " Å")
        self.sigma.setToolTip("Gaussian blur (finite tip size); 0: none")
        form.addRow("Blur σ", self.sigma)
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        form.addRow("Colormap", self.cmap)
        self.contrast = _spin(0.0, 20.0, 1.0, 0.5, 1, " %")
        self.contrast.setToolTip("Clip this percentage of the darkest and brightest pixels (contrast)")
        form.addRow("Clip", self.contrast)
        self.atoms = QCheckBox("Show the surface atoms")
        self.atoms.setChecked(True)
        form.addRow(self.atoms)
        self.line = QLineEdit()
        self.line.setPlaceholderText("x1 y1 x2 y2 (Å)")
        self.line.setToolTip("Ends of the line profile; or click two points on the image")
        form.addRow("Profile line", self.line)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow(self.summary)
        split.addWidget(left)
        self.fig, self.canvas = _figure_widget(6, 5.5)
        split.addWidget(self.canvas)
        split.setSizes([300, 700])
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        for label, slot in (("Save figure…", self.save_figure), ("Export image CSV…", self.export_image),
                            ("Export profile CSV…", self.export_profile)):
            b = QPushButton(icons.icon("save"), label)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        layout.addLayout(buttons)
        self.buttons = buttons
        for w in (self.bias, self.mode, self.setpoint_mode, self.cmap):
            w.currentIndexChanged.connect(self._plot)
        for w in (self.height, self.sigma, self.contrast):
            w.valueChanged.connect(self._plot)
        for w in (self.rep_a, self.rep_b):
            w.valueChanged.connect(self._plot)
        for w in (self.relative, self.atoms):
            w.toggled.connect(self._plot)
        self.setpoint.editingFinished.connect(self._plot)
        self.line.editingFinished.connect(self._line_edited)
        self.canvas.mpl_connect("button_press_event", self._clicked)
        self._plot()

    # --- data -------------------------------------------------------------------------------

    def grid(self):
        from snow.electronic.stm import read_ldos
        entry = self.bias.currentData()
        if entry is None:
            raise ValueError("No LDOS in the results")
        path = entry["path"] if os.path.isabs(entry["path"]) else os.path.join(self.directory, entry["path"])
        if path not in self._grids:
            self._grids[path] = read_ldos(path, int(self.results.get("axis", 2)), entry["bias"])
        return self._grids[path]

    def image(self):
        """(image of the cell, description, colorbar label, top-atom height, grid, in-plane atoms, atom heights)."""
        from snow.electronic.stm import blur, constant_current, constant_height, default_heights
        grid, _vf, atoms, heights = self.grid()
        top, start = default_heights(grid, heights)
        self._warning = ""
        z = top + self.height.value()
        if self.mode.currentText() == "constant height":
            img = constant_height(grid, z)
            label, text = "LDOS (e/Å³)", f"constant height {self.height.value():.2f} Å above the top atom"
        else:
            if self.setpoint_mode.currentIndex() == 0:
                setpoint = grid.average(z)
                self.setpoint.setText(f"{setpoint:.4e}")
            else:
                try:
                    setpoint = float(self.setpoint.text())
                except ValueError:
                    setpoint = grid.average(z)
            img = constant_current(grid, setpoint, start)
            self._warning = ""
            if np.all(img >= start - grid.dz):
                self._warning = "⚠ The setpoint is reached at the start of the scan (vacuum middle): raise it. "
            elif np.any(img <= grid.z[0]):
                self._warning = "⚠ The setpoint is not reached in some columns: lower it. "
            if self.relative.isChecked():
                img = img - top
            label = "tip height above the top atom (Å)" if self.relative.isChecked() else "tip height (Å)"
            text = f"constant current, setpoint {setpoint:.3e} e/Å³"
        return blur(img, grid.lateral, self.sigma.value()), text, label, top, grid, atoms, heights

    # --- plot -------------------------------------------------------------------------------

    def _plot(self, *args):
        from snow.electronic.stm import line_profile, tiled
        fig = self.fig
        fig.clear()
        try:
            img, text, label, top, grid, atoms, heights = self.image()
        except Exception as err:
            self.summary.setText(f"⚠ {type(err).__name__}: {err}")
            self.canvas.draw_idle()
            return
        self._current = (img, grid, label)
        has_line = len(self.points) == 2
        if has_line:
            gs = fig.add_gridspec(2, 1, height_ratios=[3, 1])
            ax, ax_line = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        else:
            ax, ax_line = fig.add_subplot(111), None
        repeat = (self.rep_a.value(), self.rep_b.value())
        x, y, z = tiled(grid, img, repeat)
        clip = self.contrast.value()
        lo, hi = (np.nanpercentile(z, clip), np.nanpercentile(z, 100 - clip)) if clip > 0 else (np.nanmin(z),
                                                                                              np.nanmax(z))
        if hi <= lo:
            hi = lo + 1e-12
        mesh = ax.pcolormesh(x, y, z, cmap=self.cmap.currentText(), shading="gouraud", vmin=lo, vmax=hi)
        bar = fig.colorbar(mesh, ax=ax, shrink=0.8)
        bar.set_label(label, color=theme.current().text)
        bar.ax.tick_params(colors=theme.current().text)
        if self.atoms.isChecked() and atoms is not None:
            surface = heights >= top - 1.0
            cell = grid.cell
            frac = ((atoms[surface] - grid.origin) @ np.linalg.inv(cell)) % 1.0     # wrapped into the cell
            inside = grid.origin + frac @ cell
            for i in range(repeat[0]):
                for j in range(repeat[1]):
                    p = inside + i * cell[0] + j * cell[1]
                    ax.plot(p[:, 0], p[:, 1], "o", ms=4, mfc="none", mec="#5fa8ff", mew=0.8)
            ax.set_xlim(x.min(), x.max())
            ax.set_ylim(y.min(), y.max())
        ax.set_aspect("equal")
        ax.set_xlabel("x (Å)")
        ax.set_ylabel("y (Å)")
        ax.set_title(f"{self.bias.currentText().split(' (')[0]}, {text}", fontsize=9)
        _style_axes(ax)
        summary = (f"Grid {grid.data.shape[0]} × {grid.data.shape[1]} × {grid.data.shape[2]}, cell "
                   f"{np.linalg.norm(grid.cell[0]):.3f} × {np.linalg.norm(grid.cell[1]):.3f} Å; top atom at "
                   f"z = {top:.3f} Å. Image range {np.nanmin(img):.4g} … {np.nanmax(img):.4g}"
                   + (f" (corrugation {np.nanmax(img) - np.nanmin(img):.3f} Å)" if "height" in label else ""))
        if has_line:
            p1, p2 = self.points
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "-", color="#3fbf7f", lw=1.2)
            d, values = line_profile(grid, img, p1, p2, 300)
            ax_line.plot(d, values, color=theme.current().accent, lw=1.2)
            ax_line.set_xlabel("distance along the line (Å)")
            ax_line.set_ylabel(label.split(" (")[0], fontsize=8)
            _style_axes(ax_line)
            self._profile = (d, values)
            summary += f". Profile: {d[-1]:.3f} Å, range {values.max() - values.min():.4g}"
        else:
            self._profile = None
        self.summary.setText(self._warning + summary)
        self.canvas.draw_idle()

    def _clicked(self, event):
        if event.inaxes is None or event.xdata is None or event.button != 1:
            return
        if len(self.points) >= 2:
            self.points = []
        self.points.append((float(event.xdata), float(event.ydata)))
        if len(self.points) == 2:
            (a, b), (c, d) = self.points
            self.line.setText(f"{a:.3f} {b:.3f} {c:.3f} {d:.3f}")
            self._plot()

    def _line_edited(self):
        try:
            v = [float(x) for x in self.line.text().replace(",", " ").split()]
        except ValueError:
            return
        self.points = [(v[0], v[1]), (v[2], v[3])] if len(v) == 4 else []
        self._plot()

    # --- export -----------------------------------------------------------------------------

    def save_figure(self):
        ask_save_figure(self, self.fig, os.path.join(self.directory, "stm.png"), dpi=250)

    def export_image(self, path=None):
        from snow.electronic.stm import tiled
        out = path or QFileDialog.getSaveFileName(self, "Export STM image", os.path.join(self.directory,
                                                                                       "stm_image.csv"),
                                                  "CSV (*.csv)")[0]
        if not out:
            return
        img, grid, label = self._current
        x, y, z = tiled(grid, img, (self.rep_a.value(), self.rep_b.value()))
        np.savetxt(out, np.column_stack([x.ravel(), y.ravel(), z.ravel()]), delimiter=",",
                   header=f"x (Å),y (Å),{label}", comments="")

    def export_profile(self, path=None):
        if self._profile is None:
            self.summary.setText("Pick a line on the image first (two clicks)")
            return
        out = path or QFileDialog.getSaveFileName(self, "Export line profile",
                                                  os.path.join(self.directory, "stm_profile.csv"), "CSV (*.csv)")[0]
        if out:
            np.savetxt(out, np.column_stack(self._profile), delimiter=",",
                       header=f"distance (Å),{self._current[2]}", comments="")


def make_panel(window, data, path):
    return "STM", StmPanel(window, data, path)
