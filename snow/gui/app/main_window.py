"""Main window of the pySNOW GUI: viewport, pipeline editor, data inspector and animation controls."""

import json
import os
import sys

import numpy as np
from PySide6.QtCore import QFileSystemWatcher, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QDialog, QDialogButtonBox, QDockWidget, QDoubleSpinBox,
                               QStackedWidget,
                               QFileDialog, QFormLayout, QInputDialog, QLineEdit,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton, QProgressDialog,
                               QScrollArea, QSizePolicy, QSlider, QSpinBox, QTabWidget, QToolButton, QVBoxLayout, QWidget, QComboBox,
                               QApplication)
from scipy.spatial import cKDTree

from snow.gui.app import icons, theme
from snow.gui.app.data_inspector import DataInspector
from snow.gui.app.lammps_live import LiveRunPanel, RunProcess, command_text
from snow.gui.app.pipeline_panel import PipelinePanel
from snow.gui.app.povray_dialog import PovRayDialog
from snow.gui.app.build_dialogs import ASEBuildDialog, IcosahedronDialog, save_built
from snow.gui.app.analysis_dialogs import ArrheniusDialog, IsomersDialog, MeltingDialog
from snow.gui.app.ase_dialog import (AdsorptionDialog, AseRunDialog, DatasetDialog, NebDialog, VibrationsDialog,
                                    XtbPropertiesDialog)
from snow.gui.app.porous_dialogs import StabilityDialog
from snow.gui.app.code_dialogs import GpawDialog, LammpsDialog, SiestaDialog
from snow.gui.app.console import make_console
from snow.gui.app.movie_dialog import MovieDialog
from snow.gui.app.qe_dialog import QEInputDialog
from snow.gui.app.qe_run_panel import RunPanel
from snow.gui.app.viewport import RenderSettings, Viewport
from snow.gui.app.workers import Evaluator, TimeSeriesRunner
from snow.gui.core import modifiers as M
from snow.gui.core import history as H
from snow.gui.core.io import FILE_FILTER, open_source, write_frame_xyz
from snow.gui.core.pipeline import Pipeline

TEMPLATES = {
    "Structure identification (CN + CNA)": lambda c: [
        M.CoordinationNumber(cutoff=c), M.CommonNeighbourAnalysis(cutoff=c),
        M.ColorCoding(property="CNA pattern", colormap="tab20", auto_range=False, vmin=0, vmax=19)],
    "Surface sites and GCN": lambda c: [
        M.CoordinationNumber(cutoff=c), M.GeneralizedCoordination(cutoff=c, surface_cn=12),
        M.AdsorptionSites(site="bridge", cutoff=c), M.ColorCoding(property="aGCN", colormap="coolwarm")],
    "Order and strain": lambda c: [
        M.Steinhardt(cutoff=c), M.Strain(cutoff=c), M.ColorCoding(property="Strain (%)", colormap="RdBu_r")],
    "Distributions and SAXS": lambda c: [M.PDDF(), M.RadialDistributionCOM(), M.SAXS()],
    "Shape descriptors": lambda c: [M.ShapeDescriptors()],
    "Alloy chemical ordering (LAE)": lambda c: [
        M.LocalEnvironment(cutoff=c), M.RadialDistributionCOM(), M.ColorCoding(property="Hetero bonds")],
}


LAYOUT_VERSION = 4       # bump when the docks change, so that older saved layouts are ignored


def _fmt_value(v):
    v = np.asarray(v).item() if np.ndim(v) == 0 else v
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def estimate_nn_distance(positions):
    """Typical nearest-neighbour distance (median over atoms)."""
    if len(positions) < 2:
        return None
    sample = positions if len(positions) <= 20000 else positions[np.random.default_rng(0).choice(len(positions), 20000)]
    d, _ = cKDTree(positions).query(sample, k=2)
    return float(np.median(d[:, 1]))


FONT_KEY = "layout/font_offset"      # interface font: offset (pt) from the system font
DEFAULT_FONT_OFFSET = -1.0           # a smaller font by default
INSPECTOR_COLLAPSED_KEY = "layout/inspector_collapsed"


class CollapsibleTitle(QWidget):
    """Title bar of a dock with a ▲/▼ button that hides its contents (only the bar stays) or shows them again."""

    toggled = Signal(bool)          # True: collapsed

    def __init__(self, title, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 4, 2)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight: 600;")
        self.note = QLabel()
        self.note.setProperty("muted", True)
        self.button = QToolButton()
        self.button.setAutoRaise(True)
        self.button.clicked.connect(lambda: self.set_collapsed(not self.collapsed, emit=True))
        layout.addWidget(self.title)
        layout.addWidget(self.note, 1)
        layout.addWidget(self.button)
        self.collapsed = False
        self.set_collapsed(False)

    def set_collapsed(self, collapsed, emit=False):
        self.collapsed = bool(collapsed)
        self.button.setText("▲" if self.collapsed else "▼")
        self.button.setToolTip("Show the panel" if self.collapsed else "Minimize the panel")
        if not self.collapsed:
            self.set_note("")
        if emit:
            self.toggled.emit(self.collapsed)

    def set_note(self, text):
        self.note.setText(f"   {text}" if text else "")
        t = theme.current()
        self.button.setStyleSheet(f"color: {t.accent_fg}; font-weight: 700;" if text else "")

    def mouseDoubleClickEvent(self, event):
        self.set_collapsed(not self.collapsed, emit=True)


class ColorButton(QPushButton):
    """Swatch button choosing a color."""

    changed = Signal(str)

    def __init__(self, color, parent=None):
        super().__init__(parent)
        self.setFixedSize(46, 26)
        self.set_color(color)
        self.clicked.connect(self._choose)

    def color(self):
        return self._color

    def set_color(self, color):
        self._color = color
        self.setToolTip(color)
        self.setStyleSheet(f"QPushButton {{ background: {color}; border-radius: 6px; padding: 0; }}")

    def _choose(self):
        c = QColorDialog.getColor(QColor(self._color), self)
        if c.isValid():
            self.set_color(c.name())
            self.changed.emit(c.name())


class DisplaySettingsPanel(QWidget):
    def __init__(self, viewport: Viewport, parent=None):
        super().__init__(parent)
        self.viewport = viewport
        s = viewport.settings
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        def section(title):
            label = QLabel(title)
            label.setProperty("heading", True)
            layout.addWidget(label)
            form = QFormLayout()
            form.setRowWrapPolicy(QFormLayout.WrapLongRows)
            form.setContentsMargins(4, 0, 0, 6)
            layout.addLayout(form)
            return form

        def spin(value, lo, hi, step, decimals=2):
            w = QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setDecimals(decimals)
            w.setValue(value)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self._apply)
            return w

        def check(text, value):
            w = QCheckBox(text)
            w.setChecked(value)
            w.toggled.connect(self._apply)
            return w

        form = section("Rendering")
        self.mode = QComboBox()
        self.mode.addItems(["Fast (sphere impostors)", "High quality (PBR)"])
        self.mode.setToolTip("PBR draws real sphere meshes with physically based materials: slower for large systems")
        self.mode.currentIndexChanged.connect(self._apply)
        form.addRow("Mode", self.mode)
        self.metallic = spin(s.metallic, 0.0, 1.0, 0.05)
        form.addRow("Metallic (metals)", self.metallic)
        self.roughness = spin(s.roughness, 0.02, 1.0, 0.05)
        form.addRow("Roughness", self.roughness)
        self.environment = check("Environment lighting (studio)", s.environment)
        form.addRow(self.environment)
        self.ssao = check("Screen-space ambient occlusion", s.ssao)
        form.addRow(self.ssao)
        self.shadows = check("Shadows", s.shadows)
        self.shadows.setToolTip("Atoms cast shadows on each other (High quality mode)")
        form.addRow(self.shadows)
        occlusion = QHBoxLayout()
        self.occlusion = check("Ambient occlusion (per atom)", s.occlusion)
        self.occlusion.setToolTip("Darken the atoms that see little of the sky (buried, in pores and steps): shows "
                                  "the shape of surfaces in every mode, with any number of atoms (computed once per "
                                  "frame: ~3 s for 2e5 atoms)")
        self.occlusion_strength = spin(s.occlusion_strength, 0.0, 1.0, 0.05)
        self.occlusion_strength.setToolTip("Darkening of fully buried atoms")
        occlusion.addWidget(self.occlusion)
        occlusion.addWidget(self.occlusion_strength)
        form.addRow(occlusion)
        self.outlines = check("Outlines", s.outlines)
        self.outlines.setToolTip("Dark silhouettes where the depth changes (eye-dome lighting); best with the Fast "
                                 "mode (it darkens the High quality mode)")
        form.addRow(self.outlines)
        self.antialiasing = QComboBox()
        for key, text in (("fxaa", "Fast (FXAA)"), ("ssaa", "Supersampling (SSAA, best)")):
            self.antialiasing.addItem(text, key)
        self.antialiasing.setCurrentIndex(max(0, self.antialiasing.findData(s.antialiasing)))
        self.antialiasing.setToolTip("Smooth edges; supersampling renders more pixels (slower with many atoms)")
        self.antialiasing.currentIndexChanged.connect(self._apply)
        form.addRow("Anti-aliasing", self.antialiasing)

        form = section("Atoms and bonds")
        self.radius = spin(s.radius_scale, 0.05, 5.0, 0.05)
        form.addRow("Radius scale", self.radius)
        self.selection = check("Highlight selected atoms (red)", s.show_selection)
        form.addRow(self.selection)
        self.bonds = check("Show bonds", s.show_bonds)
        form.addRow(self.bonds)
        self.bond_cutoff = spin(s.bond_cutoff, 0.1, 20.0, 0.05, 3)
        form.addRow("Bond cutoff (Å)", self.bond_cutoff)
        self.bond_width = spin(s.bond_width, 0.5, 30.0, 0.5, 1)
        form.addRow("Bond width (px)", self.bond_width)

        form = section("Overlays")
        self.cell = check("Simulation cell", s.show_cell)
        form.addRow(self.cell)
        self.sites = check("Adsorption sites", s.show_sites)
        form.addRow(self.sites)
        self.site_radius = spin(s.site_radius, 0.05, 3.0, 0.05)
        form.addRow("Site radius (Å)", self.site_radius)
        self.site_cmap = QComboBox()
        self.site_cmap.addItems(M.COLORMAPS)
        self.site_cmap.setCurrentText(s.site_colormap)
        self.site_cmap.currentTextChanged.connect(self._apply)
        form.addRow("Site colormap", self.site_cmap)
        self.legend = check("Element legend", s.show_legend)
        form.addRow(self.legend)
        self.forces = check("Force arrows (when forces are available)", s.show_forces)
        form.addRow(self.forces)
        self.force_scale = spin(s.force_scale, 0.01, 100.0, 0.1)
        self.force_scale.setToolTip("Arrow length in Å per eV/Å of force")
        form.addRow("Force scale (Å per eV/Å)", self.force_scale)
        self.axes = check("Axes", s.show_axes)
        form.addRow(self.axes)
        self.scale_bar = check("Scale bar", s.show_scale_bar)
        self.scale_bar.setToolTip("Length in the plane of the rotation centre; exact everywhere with the "
                                  "orthographic projection")
        form.addRow(self.scale_bar)
        self.scale_bar_pos = QComboBox()
        self.scale_bar_pos.addItems(["lower right", "lower left", "upper left", "upper right"])
        self.scale_bar_pos.setCurrentText(s.scale_bar_position)
        self.scale_bar_pos.currentTextChanged.connect(self._apply)
        form.addRow("Scale bar position", self.scale_bar_pos)
        self.scale_bar_style = QComboBox()
        self.scale_bar_style.addItems(["line", "rectangle", "filled"])
        self.scale_bar_style.setCurrentText(s.scale_bar_style)
        self.scale_bar_style.setToolTip("line: line with ticks; rectangle: outlined bar with alternately filled "
                                        "subdivisions (map style); filled: solid bar, subdivisions as gaps")
        self.scale_bar_style.currentTextChanged.connect(self._apply)
        form.addRow("Scale bar style", self.scale_bar_style)
        self.scale_bar_length = spin(s.scale_bar_length, 0.0, 1e5, 1.0, 2)
        self.scale_bar_length.setSpecialValueText("auto")
        self.scale_bar_length.setSuffix(" Å")
        self.scale_bar_length.setToolTip("Length of the bar; auto: a round length about a fifth of the view")
        form.addRow("Scale bar length", self.scale_bar_length)
        self.scale_bar_divisions = QSpinBox()
        self.scale_bar_divisions.setRange(1, 20)
        self.scale_bar_divisions.setValue(s.scale_bar_divisions)
        self.scale_bar_divisions.valueChanged.connect(self._apply)
        form.addRow("Subintervals", self.scale_bar_divisions)
        self.scale_bar_division_labels = check("Label every subinterval", s.scale_bar_division_labels)
        form.addRow(self.scale_bar_division_labels)
        self.scale_bar_thickness = spin(s.scale_bar_thickness, 0.5, 30.0, 0.5, 1)
        self.scale_bar_thickness.setSuffix(" px")
        form.addRow("Scale bar thickness", self.scale_bar_thickness)
        self.scale_bar_units = QComboBox()
        self.scale_bar_units.addItems(["auto", "Å", "nm"])
        self.scale_bar_units.setCurrentText(s.scale_bar_units)
        self.scale_bar_units.currentTextChanged.connect(self._apply)
        form.addRow("Scale bar units", self.scale_bar_units)
        self.scale_bar_font = spin(s.scale_bar_font_size, 6.0, 72.0, 1.0, 0)
        self.scale_bar_font.setSuffix(" px")
        form.addRow("Scale bar text size", self.scale_bar_font)
        bar_color = QHBoxLayout()
        self.scale_bar_auto_color = check("Automatic", not s.scale_bar_color)
        self.scale_bar_color = ColorButton(s.scale_bar_color or "#ffffff")
        self.scale_bar_color.changed.connect(self._apply)
        bar_color.addWidget(self.scale_bar_auto_color)
        bar_color.addWidget(self.scale_bar_color)
        bar_color.addStretch(1)
        form.addRow("Scale bar color", bar_color)
        self._bar_widgets = [self.scale_bar_pos, self.scale_bar_style, self.scale_bar_length,
                             self.scale_bar_divisions, self.scale_bar_division_labels, self.scale_bar_thickness,
                             self.scale_bar_units, self.scale_bar_font, self.scale_bar_auto_color,
                             self.scale_bar_color]

        form = section("Camera and background")
        from snow.gui.core.geometry import ROTATION_CENTERS
        self.center_mode = QComboBox()
        for key, text in ROTATION_CENTERS.items():
            self.center_mode.addItem(text, key)
        self.center_mode.setCurrentIndex(list(ROTATION_CENTERS).index(s.rotation_center))
        self.center_mode.setToolTip("Point the view rotates and zooms around; followed during playback (e.g. a "
                                    "diffusing atom or the center of mass). Also from the right-click menu.")
        self.center_mode.currentIndexChanged.connect(self._apply)
        form.addRow("Rotation center", self.center_mode)
        self.center_atom = QSpinBox()
        self.center_atom.setRange(0, 10 ** 8)
        self.center_atom.setValue(s.rotation_atom)
        self.center_atom.valueChanged.connect(self._apply)
        form.addRow("Atom index", self.center_atom)
        self.center_point = QLineEdit(" ".join(f"{x:g}" for x in s.rotation_point))
        self.center_point.setToolTip("x y z (Å)")
        self.center_point.editingFinished.connect(self._apply)
        form.addRow("Point (x y z, Å)", self.center_point)
        self.center_marker = check("Show the rotation center", s.center_marker)
        form.addRow(self.center_marker)
        self.parallel = check("Orthographic projection", s.parallel_projection)
        form.addRow(self.parallel)
        self.gradient = check("Gradient background", s.gradient)
        form.addRow(self.gradient)
        swatches = QHBoxLayout()
        self.bg = ColorButton(s.background)
        self.bg_top = ColorButton(s.background_top)
        for w, tip in ((self.bg, "Bottom"), (self.bg_top, "Top")):
            w.changed.connect(self._apply)
            swatches.addWidget(QLabel(tip))
            swatches.addWidget(w)
        swatches.addStretch(1)
        form.addRow("Colors", swatches)
        layout.addStretch(1)
        for w in (self.metallic, self.roughness, self.environment, self.ssao, self.shadows):
            w.setEnabled(False)

    def load_settings(self, s: RenderSettings):
        """Show `s` in the widgets (e.g. from a session) and apply it."""
        widgets = [self.mode, self.metallic, self.roughness, self.environment, self.ssao, self.shadows, self.occlusion,
                   self.occlusion_strength, self.outlines, self.antialiasing, self.radius, self.selection,
                   self.bonds, self.bond_cutoff, self.bond_width, self.cell, self.sites, self.site_radius,
                   self.site_cmap, self.legend, self.forces, self.force_scale, self.axes, self.parallel, self.gradient,
                   self.scale_bar, self.center_mode, self.center_atom, self.center_point,
                   self.center_marker] + self._bar_widgets
        for w in widgets:
            w.blockSignals(True)
        self.mode.setCurrentIndex(1 if s.render_mode == "pbr" else 0)
        for w, v in ((self.metallic, s.metallic), (self.roughness, s.roughness), (self.radius, s.radius_scale),
                     (self.bond_cutoff, s.bond_cutoff), (self.bond_width, s.bond_width),
                     (self.site_radius, s.site_radius), (self.force_scale, s.force_scale),
                     (self.occlusion_strength, s.occlusion_strength)):
            w.setValue(v)
        self.antialiasing.setCurrentIndex(max(0, self.antialiasing.findData(s.antialiasing)))
        for w, v in ((self.environment, s.environment), (self.ssao, s.ssao), (self.shadows, s.shadows),
                     (self.occlusion, s.occlusion), (self.outlines, s.outlines), (self.selection, s.show_selection),
                     (self.bonds, s.show_bonds), (self.cell, s.show_cell), (self.sites, s.show_sites),
                     (self.legend, s.show_legend), (self.forces, s.show_forces), (self.axes, s.show_axes),
                     (self.parallel, s.parallel_projection), (self.gradient, s.gradient),
                     (self.scale_bar, s.show_scale_bar)):
            w.setChecked(v)
        self.site_cmap.setCurrentText(s.site_colormap)
        self.scale_bar_pos.setCurrentText(s.scale_bar_position)
        self.scale_bar_style.setCurrentText(s.scale_bar_style)
        self.scale_bar_length.setValue(s.scale_bar_length)
        self.scale_bar_divisions.setValue(s.scale_bar_divisions)
        self.scale_bar_division_labels.setChecked(s.scale_bar_division_labels)
        self.scale_bar_thickness.setValue(s.scale_bar_thickness)
        self.scale_bar_units.setCurrentText(s.scale_bar_units)
        self.scale_bar_font.setValue(s.scale_bar_font_size)
        self.scale_bar_auto_color.setChecked(not s.scale_bar_color)
        from snow.gui.core.geometry import ROTATION_CENTERS
        self.center_mode.setCurrentIndex(list(ROTATION_CENTERS).index(s.rotation_center)
                                         if s.rotation_center in ROTATION_CENTERS else 0)
        self.center_atom.setValue(int(s.rotation_atom))
        self.center_point.setText(" ".join(f"{x:g}" for x in s.rotation_point))
        self.center_marker.setChecked(s.center_marker)
        if s.scale_bar_color:
            self.scale_bar_color.set_color(s.scale_bar_color)
        for w in widgets:
            w.blockSignals(False)
        self.bg.set_color(s.background)
        self.bg_top.set_color(s.background_top)
        self._apply()

    def _point(self):
        try:
            values = [float(x) for x in self.center_point.text().replace(",", " ").split()]
        except ValueError:
            values = []
        return tuple(values) if len(values) == 3 else (0.0, 0.0, 0.0)

    def set_rotation_center(self, mode, atom=None, point=None, marker=None):
        """Change the rotation center from outside (context menu), through the widgets."""
        from snow.gui.core.geometry import ROTATION_CENTERS
        for w in (self.center_mode, self.center_atom, self.center_point, self.center_marker):
            w.blockSignals(True)
        self.center_mode.setCurrentIndex(list(ROTATION_CENTERS).index(mode))
        if atom is not None:
            self.center_atom.setValue(int(atom))
        if point is not None:
            self.center_point.setText(" ".join(f"{x:.4f}" for x in point))
        if marker is not None:
            self.center_marker.setChecked(bool(marker))
        for w in (self.center_mode, self.center_atom, self.center_point, self.center_marker):
            w.blockSignals(False)
        self._apply()

    def _set_settings(self, settings):
        self.viewport.set_settings(settings)
        window = self.window()
        for view in getattr(getattr(window, "view_area", None), "extras", []):
            view.viewport.set_settings(settings)

    def set_bond_cutoff(self, value):
        self.bond_cutoff.blockSignals(True)
        self.bond_cutoff.setValue(value)
        self.bond_cutoff.blockSignals(False)
        self.viewport.settings.bond_cutoff = value

    def set_background(self, bottom, top):
        self.bg.set_color(bottom)
        self.bg_top.set_color(top)
        self._apply()

    def _apply(self, *args):
        self._set_settings(RenderSettings(
            radius_scale=self.radius.value(), show_bonds=self.bonds.isChecked(), bond_cutoff=self.bond_cutoff.value(),
            bond_width=self.bond_width.value(), show_cell=self.cell.isChecked(), show_sites=self.sites.isChecked(),
            site_radius=self.site_radius.value(), site_colormap=self.site_cmap.currentText(),
            show_selection=self.selection.isChecked(), show_legend=self.legend.isChecked(),
            show_axes=self.axes.isChecked(), parallel_projection=self.parallel.isChecked(),
            show_forces=self.forces.isChecked(), force_scale=self.force_scale.value(),
            background=self.bg.color(), background_top=self.bg_top.color(), gradient=self.gradient.isChecked(),
            render_mode="pbr" if self.mode.currentIndex() == 1 else "fast", metallic=self.metallic.value(),
            roughness=self.roughness.value(), environment=self.environment.isChecked(), ssao=self.ssao.isChecked(),
            shadows=self.shadows.isChecked(), occlusion=self.occlusion.isChecked(),
            occlusion_strength=self.occlusion_strength.value(), outlines=self.outlines.isChecked(),
            antialiasing=self.antialiasing.currentData() or "fxaa",
            show_scale_bar=self.scale_bar.isChecked(), scale_bar_position=self.scale_bar_pos.currentText(),
            scale_bar_length=self.scale_bar_length.value(), scale_bar_divisions=self.scale_bar_divisions.value(),
            scale_bar_style=self.scale_bar_style.currentText(), scale_bar_thickness=self.scale_bar_thickness.value(),
            scale_bar_units=self.scale_bar_units.currentText(),
            scale_bar_division_labels=self.scale_bar_division_labels.isChecked(),
            scale_bar_font_size=self.scale_bar_font.value(),
            scale_bar_color="" if self.scale_bar_auto_color.isChecked() else self.scale_bar_color.color(),
            rotation_center=self.center_mode.currentData(), rotation_atom=self.center_atom.value(),
            rotation_point=self._point(), center_marker=self.center_marker.isChecked()))
        mode = self.center_mode.currentData()
        self.center_atom.setEnabled(mode == "atom")
        self.center_point.setEnabled(mode == "point")
        for w in self._bar_widgets:
            w.setEnabled(self.scale_bar.isChecked())
        self.scale_bar_color.setEnabled(self.scale_bar.isChecked() and not self.scale_bar_auto_color.isChecked())
        self.scale_bar_division_labels.setEnabled(self.scale_bar.isChecked()
                                                  and self.scale_bar_divisions.value() > 1)
        pbr = self.mode.currentIndex() == 1
        for w in (self.metallic, self.roughness, self.environment, self.ssao, self.shadows):
            w.setEnabled(pbr)
        self.occlusion_strength.setEnabled(self.occlusion.isChecked())
        self.bg_top.setEnabled(self.gradient.isChecked())


class AnimationBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)
        self.first = self._button("first", "First frame")
        self.prev = self._button("prev", "Previous frame")
        self.play = self._button("play", "Play / pause")
        self.play.setCheckable(True)
        self.next = self._button("next", "Next frame")
        self.last = self._button("last", "Last frame")
        for b in (self.first, self.prev, self.play, self.next, self.last):
            layout.addWidget(b)
        layout.addSpacing(8)
        self.slider = QSlider(Qt.Horizontal)
        layout.addWidget(self.slider, 1)
        layout.addSpacing(8)
        frame_label = QLabel("Frame")
        frame_label.setProperty("muted", True)
        layout.addWidget(frame_label)
        self.spin = QSpinBox()
        layout.addWidget(self.spin)
        self.total = QLabel("/ 0")
        self.total.setProperty("muted", True)
        layout.addWidget(self.total)
        layout.addSpacing(8)
        fps_label = QLabel("fps")
        fps_label.setProperty("muted", True)
        layout.addWidget(fps_label)
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(10)
        layout.addWidget(self.fps)
        self.loop = QCheckBox("Loop")
        self.loop.setChecked(True)
        layout.addWidget(self.loop)
        self.slider.valueChanged.connect(self.spin.setValue)
        self.spin.valueChanged.connect(self.slider.setValue)
        self.play.toggled.connect(lambda on: self.refresh_icons())
        self.set_count(0)

    def _button(self, icon_name, tip):
        b = QToolButton()
        b.setProperty("icon_name", icon_name)
        b.setIcon(icons.icon(icon_name))
        b.setIconSize(QSize(18, 18))
        b.setToolTip(tip)
        return b

    def refresh_icons(self):
        for b in (self.first, self.prev, self.next, self.last):
            b.setIcon(icons.icon(b.property("icon_name")))
        self.play.setIcon(icons.icon("pause" if self.play.isChecked() else "play"))

    def set_count(self, n, value=0):
        for w in (self.slider, self.spin):
            w.blockSignals(True)
            w.setRange(0, max(n - 1, 0))
            w.setValue(value)
            w.blockSignals(False)
        self.total.setText(f"/ {max(n - 1, 0)}")
        self.setEnabled(n > 1)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SnobbyClobby")
        self.resize(1500, 950)
        self.settings_store = QSettings("pySNOW", "snow-gui")
        self.pipeline = Pipeline()
        self.current_frame_index = 0
        self.output = None
        self.steps = []
        self.suggested = {}
        self._reset_camera = True
        self._picked = -1
        self._pending_picks = None
        self.console = None
        self.camera_path = None          # keyframes of the movie camera path (saved in sessions)
        self.movie_tracks = None         # animated modifier parameters of the movie (saved in sessions)
        self.history = H.History(H.pipeline_state([]))
        self._restoring = False

        from snow.gui.core import components
        components.activate()            # programs installed by pySNOW are found (PATH)
        self.viewport = Viewport()
        self.viewport.atomPicked.connect(self._on_atom_picked)
        self.viewport.picksChanged.connect(self._on_picks_changed)
        self.viewport.atomsDragged.connect(self._on_atoms_dragged)
        self.viewport.contextRequested.connect(self.viewport_context_menu)
        self.anim = AnimationBar()
        viewer = QWidget()
        cl = QVBoxLayout(viewer)
        cl.setContentsMargins(0, 6, 0, 0)
        cl.setSpacing(4)
        from snow.gui.app.views import ViewArea
        from snow.gui.app.welcome import WelcomePage
        self.view_area = ViewArea(self, self.viewport)
        cl.addWidget(self.view_area, 1)
        cl.addWidget(self.anim)
        self.welcome = WelcomePage(list(TEMPLATES))
        self.welcome.openFile.connect(lambda path, kind: self.open_session(path) if kind == "session"
                                      else self.open_file(path))
        self.welcome.action.connect(self._welcome_action)
        self.welcome.example.connect(self.open_example)
        self.welcome.template.connect(self.load_template)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.welcome)
        self.stack.addWidget(viewer)
        # all pages stay visible, the current one on top: the 3D viewport is never hidden, so that its OpenGL
        # render window is created at start (a hidden VTK widget does not initialize its render window)
        from PySide6.QtWidgets import QStackedLayout
        self.stack.layout().setStackingMode(QStackedLayout.StackAll)
        self.stack.currentChanged.connect(lambda i: self.welcome.setVisible(i == 0))
        self.setCentralWidget(self.stack)
        self._pending_template = None
        self.drop_overlay = QLabel(self.stack)
        self.drop_overlay.setAlignment(Qt.AlignCenter)
        self.drop_overlay.setWordWrap(True)
        self.drop_overlay.hide()

        self.panel = PipelinePanel(self.pipeline)
        self.panel.pipelineChanged.connect(self._schedule_evaluation)
        self.panel.currentChanged.connect(self._on_current_modifier)
        self.panel.modifierAdded.connect(self._apply_suggestions)
        self.display = DisplaySettingsPanel(self.viewport)
        display_scroll = QScrollArea()
        display_scroll.setWidgetResizable(True)
        display_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        display_scroll.setWidget(self.display)
        self.setDockOptions(QMainWindow.AnimatedDocks | QMainWindow.AllowNestedDocks | QMainWindow.AllowTabbedDocks)
        self.setTabPosition(Qt.AllDockWidgetAreas, QTabWidget.North)
        movable = QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable
        left = QDockWidget("Pipeline", self)
        left.setObjectName("pipeline_dock")
        left.setWidget(self.panel)
        left.setFeatures(movable)
        self.addDockWidget(Qt.LeftDockWidgetArea, left)
        display_dock = QDockWidget("Display", self)
        display_dock.setObjectName("display_dock")
        display_dock.setWidget(display_scroll)
        display_dock.setFeatures(movable)
        self.addDockWidget(Qt.LeftDockWidgetArea, display_dock)
        self.tabifyDockWidget(left, display_dock)
        left.raise_()

        self.inspector = DataInspector()
        self.inspector.atomSelected.connect(self._on_row_selected)
        self.inspector.computeTimeSeries.connect(self.compute_time_series)
        self.inspector.cancelTimeSeries.connect(lambda: self.series.cancel())
        self.inspector.frameRequested.connect(lambda i: self.anim.slider.setValue(i))
        self._setup_inspector_tabs()
        bottom = QDockWidget("Data inspector", self)
        bottom.setObjectName("inspector_dock")
        bottom.setWidget(self.inspector)
        bottom.setFeatures(movable)
        self.addDockWidget(Qt.BottomDockWidgetArea, bottom)
        self.console_dock = QDockWidget("Python console", self)
        self.console_dock.setObjectName("console_dock")
        self.console_dock.setFeatures(movable)
        self.console_dock.setWidget(QLabel("  The console starts when this panel is shown."))
        self.addDockWidget(Qt.BottomDockWidgetArea, self.console_dock)
        self.console_dock.hide()
        self.console_dock.visibilityChanged.connect(lambda visible: visible and self._ensure_console())
        bottom.raise_()
        self.resizeDocks([left], [380], Qt.Horizontal)
        self.resizeDocks([bottom], [300], Qt.Vertical)
        from snow.gui.app.project_panel import HistoryPanel, ProjectPanel
        self.project_panel = ProjectPanel(self)
        project_dock = QDockWidget("Project", self)
        project_dock.setObjectName("project_dock")
        project_dock.setWidget(self.project_panel)
        project_dock.setFeatures(movable)
        self.addDockWidget(Qt.LeftDockWidgetArea, project_dock)
        self.tabifyDockWidget(display_dock, project_dock)
        self.history_panel = HistoryPanel(self)
        history_dock = QDockWidget("History", self)
        history_dock.setObjectName("history_dock")
        history_dock.setWidget(self.history_panel)
        history_dock.setFeatures(movable)
        self.addDockWidget(Qt.LeftDockWidgetArea, history_dock)
        self.tabifyDockWidget(project_dock, history_dock)
        left.raise_()
        self.docks = {"Pipeline": left, "Display": display_dock, "Project": project_dock, "History": history_dock,
                      "Data inspector": bottom, "Python console": self.console_dock}
        self.inspector_title = CollapsibleTitle("Data inspector")
        bottom.setTitleBarWidget(self.inspector_title)
        self.inspector_title.toggled.connect(self.set_inspector_collapsed)
        self._fixed_inspector_tabs = {self.inspector.tabText(i) for i in range(self.inspector.count())}
        self.inspector.currentChanged.connect(self._inspector_tab_shown)
        self._inspector_height = 300
        self._title_timer = QTimer(self)
        self._title_timer.setSingleShot(True)
        self._title_timer.setInterval(0)
        self._title_timer.timeout.connect(self._update_dock_titles)
        for dock in self.docks.values():
            dock.dockLocationChanged.connect(lambda *_: self._title_timer.start())
            dock.topLevelChanged.connect(lambda *_: self._title_timer.start())
            dock.visibilityChanged.connect(lambda *_: self._title_timer.start())

        self.qe_panel = RunPanel()
        self.qe_panel.stepSelected.connect(lambda i: self.anim.slider.setValue(i))
        self.watcher = QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(lambda _path: self._qe_reload_timer.start())
        self._qe_reload_timer = QTimer(self)
        self._qe_reload_timer.setSingleShot(True)
        self._qe_reload_timer.setInterval(1000)
        self._qe_reload_timer.timeout.connect(self._reload_qe_output)
        self.live_panel = None
        self.live_process = None
        self.live_run = None
        self.live_source = None
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(1000)
        self._live_timer.timeout.connect(self._live_tick)

        self.evaluator = Evaluator(self.pipeline, self)
        self.evaluator.resultReady.connect(self._on_result)
        self.evaluator.failed.connect(self._on_eval_failed)
        self.evaluator.busyChanged.connect(self._on_busy)
        self.evaluator.stepStarted.connect(self._on_step_started)
        self.series = TimeSeriesRunner(self.pipeline, self)
        self.series.progress.connect(self.inspector.time_series_progress)
        self.series.finished.connect(self._on_series_done)
        self.series.failed.connect(self._on_series_failed)

        self._eval_timer = QTimer(self)
        self._eval_timer.setSingleShot(True)
        self._eval_timer.setInterval(150)
        self._eval_timer.timeout.connect(self._evaluate_now)
        self._history_timer = QTimer(self)
        self._history_timer.setSingleShot(True)
        self._history_timer.setInterval(400)     # changes within 0.4 s (e.g. typing) are one undo step
        self._history_timer.timeout.connect(self._record_history)
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._advance_frame)

        self.anim.slider.valueChanged.connect(self._on_frame_changed)
        self.anim.first.clicked.connect(lambda: self.anim.slider.setValue(0))
        self.anim.last.clicked.connect(lambda: self.anim.slider.setValue(self.anim.slider.maximum()))
        self.anim.prev.clicked.connect(lambda: self.anim.slider.setValue(self.anim.slider.value() - 1))
        self.anim.next.clicked.connect(lambda: self.anim.slider.setValue(self.anim.slider.value() + 1))
        self.anim.play.toggled.connect(self._on_play)

        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setMaximumWidth(120)
        self.busy.setVisible(False)
        self.statusBar().addPermanentWidget(self.busy)
        self.pick_label = QLabel()
        self.statusBar().addPermanentWidget(self.pick_label)

        self._build_menus()
        self.apply_theme(self.settings_store.value("theme", "dark"))
        self.setAcceptDrops(True)
        self._default_layout = self.saveState(LAYOUT_VERSION)
        self.restore_layout()
        self.show_start_page()
        self.statusBar().showMessage("Open a structure (File → Open, or drop a file here) to start.")

    # --- menus ---------------------------------------------------------------------------------

    def _action(self, menu, text, slot, shortcut=None, tip=None):
        a = QAction(text, self)
        a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if tip:
            a.setStatusTip(tip)
        menu.addAction(a)
        return a

    def _build_menus(self):
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._action(f, "&Open structure / trajectory…", self.open_dialog, "Ctrl+O")
        self.recent_menu = f.addMenu("Open recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        f.addSeparator()
        self._action(f, "Open session…", self.open_session_dialog, "Ctrl+Shift+O",
                     "Restore data file, pipeline, frame, camera and display settings")
        self._action(f, "Save session…", self.save_session_dialog, "Ctrl+Shift+S")
        self._action(f, "Export session as a Jupyter notebook…", self.export_notebook_dialog,
                     tip="Data file, pipeline, tables, structure and time series in a notebook (pySNOW core)")
        f.addSeparator()
        self._action(f, "Load pipeline…", self.load_pipeline_dialog, "Ctrl+L")
        self._action(f, "&Save pipeline…", self.save_pipeline_dialog, "Ctrl+S")
        self._action(f, "Export pipeline as Python script…", self.export_script_dialog, "Ctrl+E")
        f.addSeparator()
        self._action(f, "Export current frame (extended XYZ)…", self.export_frame_dialog)
        self._action(f, "Export all frames (extended XYZ)…", self.export_trajectory_dialog)
        self._action(f, "Export current frame (CIF, P1)…", self.export_cif_dialog,
                     tip="Periodic structure as a P1 CIF (with the 'Charge' property as partial charges)")
        self._action(f, "Save image…", self.screenshot_dialog, "Ctrl+P")
        self._action(f, "Render image (POV-Ray / Tachyon)…", self.povray_dialog, "Ctrl+R")
        self._action(f, "Export movie…", self.movie_dialog, "Ctrl+Shift+V")
        self._action(f, "Path-traced render (Blender / glTF / OSPRay)…", self.blender_dialog,
                     tip="Blender Cycles scene script (+ render in the background), glTF/OBJ export, OSPRay")
        self._action(f, "Export figure (panels)…", self.figure_dialog, "Ctrl+Shift+F",
                     "Several frames or views in one image, with panel letters and captions")
        self._action(f, "Import from an open database (MOFX-DB, COD)…", self.database_dialog, "Ctrl+Shift+D")
        self._action(f, "Import from OPTIMADE databases (Materials Project, OQMD, NOMAD…)…", self.optimade_dialog,
                     tip="Search any OPTIMADE provider by elements, formula, sites, band gap, stability")
        f.addSeparator()
        self.build_menu = f.addMenu("Build structure")
        for text, slot in (("Icosahedral shells (Canestrari et al.)…", self.icosahedron_dialog),
                           ("Cluster (ASE)…", lambda: self.ase_build_dialog("cluster")),
                           ("Surface slab (ASE)…", lambda: self.ase_build_dialog("surface")),
                           ("Bulk crystal (ASE)…", lambda: self.ase_build_dialog("bulk")),
                           ("Molecule (SMILES / PubChem)…", lambda: self.ase_build_dialog("molecule")),
                           ("Solvate the structure (explicit solvent)…", self.solvate_dialog),
                           ("Interface / heterostructure (lattice matching)…", self.interface_dialog),
                           ("Supported cluster on a slab…", lambda: self.interface_dialog("cluster")),
                           ("Make periodic at the borders (PBC enforcer)…", self.pbc_enforce_dialog)):
            self._action(self.build_menu, text, slot)
        self.inputs_menu = f.addMenu("Generate input files")
        groups = (
            ("Quantum mechanics (DFT)", "atom", (
                ("Quantum ESPRESSO (pw.x)…", self.qe_dialog, "Ctrl+Shift+E"),
                ("SIESTA (.fdf)…", lambda: self.code_dialog(SiestaDialog), None),
                ("GPAW (Python script)…", lambda: self.code_dialog(GpawDialog), None))),
            ("Classical & ML potentials", "cube", (
                ("LAMMPS (input + data)…", lambda: self.code_dialog(LammpsDialog), None),
                ("ML potentials / ASE: MD, relaxations, protocols (MACE, UMA, GRACE…)…",
                 lambda: self.code_dialog(AseRunDialog), "Ctrl+Shift+M"),
                ("xTB electronic properties: charges, Fukui, bond orders, UV/Vis…",
                 lambda: self.code_dialog(XtbPropertiesDialog), None))),
            ("Workflows", "layers", (
                ("Electronic structure: relax → DOS + bands (QE)…", self.electronic_workflow_dialog, None),
                ("QE tasks: densities, optics, phonons, Hubbard U, Wannier, orderings…", lambda: self.qe_task_dialog(), None),
                ("QE nudged elastic band (neb.x)…", self.qe_neb_dialog, None),
                ("Convergence test: cutoff, k-points, smearing (QE)…", self.convergence_dialog, None),
                ("NEB: minimum energy path (ML potentials)…", lambda: self.code_dialog(NebDialog), None),
                ("Vibrations, IR, thermochemistry / phonons (ML potentials, xTB)…",
                 lambda: self.code_dialog(VibrationsDialog), None),
                ("ML training data: MD sampling labelled by xTB (or any calculator)…",
                 lambda: self.code_dialog(DatasetDialog), None),
                ("Adsorption energies on all sites (ML potentials)…", lambda: self.code_dialog(AdsorptionDialog),
                 None),
                ("Framework stability: cell relaxation + EOS (ML potentials)…",
                 lambda: self.code_dialog(StabilityDialog), None),
                ("GCMC adsorption isotherm (porous frameworks)…", self.gcmc_dialog, None))),
        )
        self.input_groups = {}
        for title, icon, entries in groups:
            sub = self.inputs_menu.addMenu(icons.icon(icon), title)
            self.input_groups[title] = sub
            for text, slot, key in entries:
                self._action(sub, text, slot, key)
        f.addSeparator()
        self._action(f, "&Quit", self.close, "Ctrl+Q")

        e = mb.addMenu("&Edit")
        self.undo_action = self._action(e, "Undo", self.undo, "Ctrl+Z")
        self.redo_action = self._action(e, "Redo", self.redo, "Ctrl+Shift+Z")
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        e.addSeparator()
        self.move_action = self._action(e, "Move mode (drag picked atoms)", self.toggle_move_mode, "Ctrl+M")
        self.move_action.setCheckable(True)
        self._action(e, "Delete picked atoms", self.delete_picked, "Shift+Del")
        self._action(e, "Move picked atoms…", self.move_picked_dialog, "Ctrl+Shift+G")
        self._action(e, "Change element of picked atoms…", self.change_element_dialog)
        self._action(e, "Add atom…", self.add_atom_dialog, "Ctrl+Shift+A")
        self._action(e, "Select picked atoms (Selection property)", self.select_picked)
        self._action(e, "Clear picks", lambda: self.viewport.set_picks([]), "Esc")
        e.addSeparator()
        hint = QAction("Click: pick · Ctrl/Shift+click: add to picks (2-4 atoms: distance, angle, dihedral)", self)
        hint.setEnabled(False)
        e.addAction(hint)
        self._update_undo_actions()

        tools = mb.addMenu("&Tools")
        self._action(tools, "Install simulation codes and tools (QE, LAMMPS, GPAW, ML potentials…)…",
                     self.components_dialog, tip="Codes installed by pySNOW in its own environment")
        tools.addSeparator()
        self._action(tools, "Find isomers in the trajectory…", self.isomers_dialog,
                     tip="Group frames into distinct structures (fingerprints, CNA motif)")
        self._action(tools, "Structure map (SOAP → PCA / t-SNE / UMAP, clusters)…", self.structure_map_dialog,
                     tip="2D map of the frames (or of the atoms of this frame), clustering and farthest-point sampling")
        self._action(tools, "RMSD to a reference frame (adds the modifier)", self.add_rmsd_modifier)
        self._action(tools, "Arrhenius fit of rates…", lambda: ArrheniusDialog(self).exec())
        self._action(tools, "Diffusion: MSD, VACF/vibrational DOS, Arrhenius…", self.diffusion_dialog,
                     tip="Windowed MSD per species and direction, D with error bars, VACF and VDOS, D(T) Arrhenius fits")
        tools.addSeparator()
        self._action(tools, "Compare with an experimental pattern (XRD, SAXS, PDF)…", self.experiment_fit_dialog)
        self._action(tools, "Simulated microscopy image (STEM, HRTEM, AFM)…", self.microscopy_dialog)
        self._action(tools, "Open results (vibrations, phonons, NEB, adsorption)…", self.open_results_dialog)
        self._action(tools, "Methods & citations report of a run…", lambda: self.report_dialog(),
                     tip="Methods paragraph, BibTeX of the codes and methods used, HTML/PDF report with figures")
        self._action(tools, "Analysis report (data, pipeline, plots, snapshots)…", self.pipeline_report_dialog,
                     tip="HTML/PDF report of the session: data source, modifiers and parameters, outputs with plots, "
                         "time series, snapshots, open results panels, references")
        self._action(tools, "Batch processing (pipeline on many files)…", lambda: self.batch_dialog(),
                     "Ctrl+Shift+B", "Apply the current pipeline to many files and collect the attributes in a table")
        tools.addSeparator()
        thermo = tools.addMenu("Thermodynamics")
        self._action(thermo, "Thermal conductivity (Green-Kubo) from heat flux files…", self.thermal_dialog,
                     tip="HCACF, running integral κ(t) and plateau from LAMMPS heat flux outputs")
        self._action(thermo, "Surface phase diagram: REGC MC/MD…",
                     lambda: self.spectro_dialog("regc"),
                     tip="Surface phase diagrams using Replica Exchange Gran Canonical + MBAR")
        self._action(thermo, "Melting analysis of a heating run…", self.melting_dialog,
                     tip="Caloric curve, Lindemann index and solid fraction vs temperature; melting temperature")
        spec = tools.addMenu("Spectroscopy")
        uv_vis = spec.addMenu("UV/VIS Spectroscopy")
        self._action(uv_vis, "UV/VIS and ECD Spectra (GPAW LR-TDDFT)", lambda: self.spectro_dialog("uvvis"), tip = "Absorption and ECD spectra from linear-response TDDFT")
        self._action(uv_vis, "UV/VIS and ECD Spectra (GPAW RT-TDDFT)", lambda: self.spectro_dialog("rt"), tip = "Absorption and ECD spectra from real-time (delta-kick) TDDFT")
        self._action(spec, "EXAFS from the trajectory (FEFF)…", lambda: self.spectro_dialog("exafs"),
                     tip="χ(k) and |χ(R)| averaged over absorbers and frames, with FEFF (xraylarch)")
        self._action(spec, "Excited-state relaxation and emission (GPAW ΔSCF)…",
                     lambda: self.spectro_dialog("excited"),
                     tip="S1/T1 geometry, absorption, emission, Stokes shift, reorganization energies")
        self._action(uv_vis, "Conformer-averaged UV/Vis and ECD (sTDA-xTB)…",
                     lambda: self.spectro_dialog("conformers"),
                     tip="Boltzmann (or equally) weighted spectra over conformers or MD snapshots")
        self._action(uv_vis, "Average the spectra of several runs…", self.combine_spectra_dialog,
                     tip="Weighted average of existing UV/Vis-ECD results (xTB properties, LR or RT-TDDFT)")
        electronic = tools.addMenu("Electronic structure")
        self._action(electronic, "XPS core-level shifts (GPAW ΔSCF)…", lambda: self.spectro_dialog("xps"))
        from snow.gui.app.electronic_dialogs import BaderDialog, FatBandsDialog, StmDialog
        for text, slot in (("STM images (GPAW, Tersoff-Hamann)…", lambda: self.code_dialog(StmDialog)),
                           ("STM images (QE pp.x)…", lambda: self.qe_task_dialog("stm")),
                           ("Fat bands and band unfolding (GPAW)…", lambda: self.code_dialog(FatBandsDialog)),
                           ("Fat bands (QE projwfc.x)…", lambda: self.qe_task_dialog("fatbands")),
                           ("Bader charges (GPAW all-electron density)…", lambda: self.code_dialog(BaderDialog)),
                           ("Bader charges (QE pp.x densities)…", lambda: self.qe_task_dialog("bader"))):
            self._action(electronic, text, slot)
        self._action(electronic, "Open DOS / projected DOS (projwfc.x, DOSCAR)…", self.open_dos_dialog,
                     tip="Total and projected density of states, d-band centre")
        self._action(electronic, "Open band structure (pw.x, bands.x .gnu, EIGENVAL)…", self.open_bands_dialog,
                     tip="Bands along the k-path with the band gap")
        self._action(electronic, "Bands of the open pw.x output", self.bands_of_source)
        self._action(electronic, "Workflow: DOS and bands from this structure (QE)…",
                     self.electronic_workflow_dialog,
                     tip="(relax) → scf → nscf → projwfc.x → bands, run live; results shown at the end")
        electronic.addSeparator()
        for text, name in (("Add isosurface", "VolumeIsosurface"), ("Add volume slice", "VolumeSlice"),
                           ("Add planar average (work function)", "PlanarAverage"),
                           ("Add density difference", "VolumeArithmetic"),
                           ("Add charge in atomic spheres", "SphereCharges"),
                           ("Add Bader charges", "BaderCharges")):
            self._action(electronic, text, lambda _=False, n=name: self.add_modifier_by_name(n))
        porous = tools.addMenu("Porous materials (MOFs, zeolites)")
        self._action(porous, "Import from an open database (MOFX-DB, COD)…", self.database_dialog)
        self._action(porous, "GCMC adsorption isotherm…", self.gcmc_dialog,
                     tip="Built-in grand canonical Monte Carlo (rigid framework), run live; RASPA2 input")
        self._action(porous, "Framework stability (ML relaxation + equation of state)…",
                     lambda: self.code_dialog(StabilityDialog))
        porous.addSeparator()
        for text, name in (("Add pore analysis", "PoreAnalysisModifier"), ("Add building blocks", "BuildingBlocks"),
                           ("Add framework checks", "FrameworkChecks"), ("Add solvent removal", "RemoveSolvent")):
            self._action(porous, text, lambda _=False, n=name: self.add_modifier_by_name(n))
        tools.addSeparator()
        self._action(tools, "CNA pattern library…", self.cnap_library_dialog,
                     tip="Name unidentified CNA environments so that they are recognized from now on")
        self._action(tools, "Name the CNA environment of the picked atom…", self.name_picked_environment)

        p = mb.addMenu("&Pipeline")
        t = p.addMenu("Load template")
        for name in TEMPLATES:
            self._action(t, name, lambda _=False, n=name: self.load_template(n))
        self._action(p, "Search and add a modifier…", self.panel.search.focus, "Ctrl+K")
        self._action(p, "Delete selected modifier", self.panel.delete_current, "Del")
        self._action(p, "Clear pipeline", self.clear_pipeline)
        self._action(p, "Re-evaluate (clear cache)", self.recompute, "F5")

        v = mb.addMenu("&View")
        for text, d, key in (("View along +x", "+x", "Ctrl+1"), ("View along -x", "-x", None),
                             ("View along +y", "+y", "Ctrl+2"), ("View along -y", "-y", None),
                             ("View along +z", "+z", "Ctrl+3"), ("View along -z", "-z", None),
                             ("Isometric", "iso", "Ctrl+4")):
            self._action(v, text, lambda _=False, d=d: self.viewport.view(d), key)
        self._action(v, "Zoom all", self.viewport.zoom_all, "Ctrl+0")
        v.addSeparator()
        split = v.addMenu("Split view")
        for text, name in (("Single view", "single"), ("Two side by side", "two side by side"),
                           ("Two stacked", "two stacked"), ("Four (2 × 2)", "four")):
            self._action(split, text, lambda _=False, n=name: self.view_area.set_layout(n))
        self._action(v, "Annotations (texts, labels, arrows)…", self.annotations_dialog, "Ctrl+Shift+L")
        self.presets_menu = v.addMenu("Display presets")
        self.presets_menu.aboutToShow.connect(self._fill_presets_menu)
        self.bookmarks_menu = v.addMenu("Camera bookmarks")
        self.bookmarks_menu.aboutToShow.connect(self._fill_bookmarks_menu)
        v.addSeparator()
        self._action(v, "Theme…", self.theme_dialog, tip="Presets and custom themes: colors, accent, font size, "
                     "corner radius, density")
        self._action(v, "Python console", self.show_console, "Ctrl+Shift+P")
        layout_menu = v.addMenu("Layout")
        for name, dock in self.docks.items():
            a = dock.toggleViewAction()
            a.setText(f"Show {name.lower()}")
            layout_menu.addAction(a)
        layout_menu.addSeparator()
        self._action(layout_menu, "Full screen", self.toggle_full_screen, "F11")
        self._action(layout_menu, "Maximize the data inspector (tables, plots, results)",
                     self.toggle_maximize_inspector, "Ctrl+F11")
        self._action(layout_menu, "Maximize the viewport (hide the panels)", self.toggle_maximize_viewport,
                     "Shift+F11")
        self._action(layout_menu, "Open the current inspector tab in its own window", self.pop_out_tab,
                     "Ctrl+Shift+F11")
        layout_menu.addSeparator()
        self._action(layout_menu, "Reset layout", self.reset_layout, tip="Panels back to their default places")
        self.compact_action = self._action(layout_menu, "Compact mode", self.set_compact,
                                           tip="Smaller toolbar (icons only) and tighter panels")
        self.compact_action.setCheckable(True)
        layout_menu.addSeparator()
        self._action(layout_menu, "Larger interface font", lambda: self.change_font_size(1), "Ctrl+Alt+=")
        self._action(layout_menu, "Smaller interface font", lambda: self.change_font_size(-1), "Ctrl+Alt+-")
        self._action(layout_menu, "Default interface font", lambda: self.change_font_size(0), "Ctrl+Alt+0")
        self.turntable_action = self._action(v, "Turntable (rotate continuously)", self.toggle_turntable,
                                             "Ctrl+Shift+R", "Rotate the view around the rotation center")
        self.turntable_action.setCheckable(True)
        self._action(v, "Start page", self.show_start_page, "Ctrl+Shift+H",
                     "Recent files, examples and templates")
        palette = self._action(v, "Command palette…", self.command_palette, "Ctrl+Shift+K",
                               "Search every command, modifier and recent file by name")
        palette.setShortcuts([QKeySequence("Ctrl+Shift+K"), QKeySequence("F1")])
        self._action(v, "Toggle dark / light theme", self.toggle_theme, "Ctrl+T")

        h = mb.addMenu("&Help")
        if sys.platform.startswith("linux"):
            self._action(h, "Add pySNOW to the application menu (launcher and icon)…", self.install_launcher,
                         tip="Launcher with the pySNOW icon, also shown in the dock and Alt+Tab")
        self._action(h, "Expression syntax", self.show_expression_help)
        self._action(h, "About", self.show_about)

        self.toolbar = tb = self.addToolBar("Main")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        for name, text, slot, tip in (("open", "Open", self.open_dialog, "Open a structure or trajectory (Ctrl+O)"),
                                      ("load", "Load pipeline", self.load_pipeline_dialog, "Load a pipeline (Ctrl+L)"),
                                      ("save", "Save pipeline", self.save_pipeline_dialog, "Save the pipeline (Ctrl+S)"),
                                      ("code", "Script", self.export_script_dialog,
                                       "Export the pipeline as a pySNOW Python script (Ctrl+E)")):
            self._tool_action(tb, name, text, slot, tip)
        tb.addSeparator()
        self._tool_action(tb, "camera", "Snapshot", self.screenshot_dialog, "Save the viewport as an image (Ctrl+P)")
        self._tool_action(tb, "render", "Render", self.povray_dialog,
                          "Render a high quality image with POV-Ray or Tachyon (Ctrl+R)")
        a = self._tool_action(tb, "film", "Movie", self.movie_dialog, "Export a movie of the trajectory")
        tb.widgetForAction(a).setToolButtonStyle(Qt.ToolButtonIconOnly)
        tb.addSeparator()
        for name, action, tip in (("undo", self.undo_action, "Undo (Ctrl+Z)"), ("redo", self.redo_action,
                                                                                "Redo (Ctrl+Shift+Z)"),
                                  ("move", self.move_action, "Move mode: drag the picked atoms (Ctrl+M)")):
            action.setIcon(icons.icon(name))
            action.setProperty("icon_name", name)
            action.setToolTip(tip)
            tb.addAction(action)
            tb.widgetForAction(action).setToolButtonStyle(Qt.ToolButtonIconOnly)
        tb.addSeparator()
        self.build_button = QToolButton()
        self.build_button.setText("Build")
        self.build_button.setIcon(icons.icon("cube"))
        self.build_button.setToolTip("Build icosahedra, clusters, surfaces and bulk crystals")
        self.build_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.build_button.setPopupMode(QToolButton.InstantPopup)
        self.build_button.setMenu(self.build_menu)
        tb.addWidget(self.build_button)
        self.inputs_button = QToolButton()
        self.inputs_button.setText("Inputs")
        self.inputs_button.setIcon(icons.icon("atom"))
        self.build_button.setIcon(icons.icon("cube"))
        for b in getattr(self, "_corner_buttons", []):
            b.setIcon(icons.icon(b.property("icon_name")))
        for sub, name in zip(getattr(self, "input_groups", {}).values(), ("atom", "cube", "layers")):
            sub.menuAction().setIcon(icons.icon(name))
        self.inputs_button.setProperty("icon_name", "atom")
        self.inputs_button.setToolTip("Generate input files for simulation codes from the configuration on screen")
        self.inputs_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.inputs_button.setPopupMode(QToolButton.InstantPopup)
        self.inputs_button.setMenu(self.inputs_menu)
        tb.addWidget(self.inputs_button)
        tb.addSeparator()
        for text, d in (("X", "+x"), ("Y", "+y"), ("Z", "+z")):
            a = QAction(text, self)
            a.setToolTip(f"View along +{text.lower()}")
            a.triggered.connect(lambda _=False, d=d: self.viewport.view(d))
            tb.addAction(a)
            tb.widgetForAction(a).setToolButtonStyle(Qt.ToolButtonTextOnly)
        a = self._tool_action(tb, "cube", "Iso", lambda: self.viewport.view("iso"), "Isometric view")
        tb.widgetForAction(a).setToolButtonStyle(Qt.ToolButtonIconOnly)
        a = self._tool_action(tb, "fit", "Zoom all", self.viewport.zoom_all, "Zoom to fit (Ctrl+0)")
        tb.widgetForAction(a).setToolButtonStyle(Qt.ToolButtonIconOnly)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.theme_action = self._tool_action(tb, "sun", "", self.toggle_theme, "Switch between dark and light theme")
        tb.widgetForAction(self.theme_action).setToolButtonStyle(Qt.ToolButtonIconOnly)
        self._update_theme_icon()

    def _tool_action(self, toolbar, icon_name, text, slot, tip):
        a = QAction(icons.icon(icon_name), text, self)
        a.setProperty("icon_name", icon_name)
        a.setToolTip(tip)
        a.triggered.connect(slot)
        toolbar.addAction(a)
        return a

    # --- theme ---------------------------------------------------------------------------------

    def apply_theme(self, name, save=True):
        """Apply a theme (preset or custom name, or a Theme being edited); save: remember it (and as the last
        dark or light theme, for the toolbar switch)."""
        t = theme.apply(QApplication.instance(), name)
        if save:
            self.settings_store.setValue("theme", t.name)
            self.settings_store.setValue(f"theme_last_{'dark' if t.dark else 'light'}", t.name)
        for a in self.toolbar.actions():
            if a.property("icon_name"):
                a.setIcon(icons.icon(a.property("icon_name")))
        self.inputs_button.setIcon(icons.icon("atom"))
        self.build_button.setIcon(icons.icon("cube"))
        self._update_theme_icon()
        self.anim.refresh_icons()
        self.panel.refresh_style()
        self.inspector.refresh_style()
        self.qe_panel.refresh_style()
        self.display.set_background(t.viewport_bottom, t.viewport_top)

    def toggle_theme(self):
        """Switch between the last dark and the last light theme used."""
        other = "light" if theme.current().dark else "dark"
        self.apply_theme(self.settings_store.value(f"theme_last_{other}", other))

    def theme_dialog(self):
        from snow.gui.app.theme_dialog import ThemeDialog
        ThemeDialog(self).exec()

    def _update_theme_icon(self):
        name = "sun" if theme.current().dark else "moon"
        self.theme_action.setProperty("icon_name", name)
        self.theme_action.setIcon(icons.icon(name))

    # --- loading -------------------------------------------------------------------------------

    def _run_parent(self):
        """Default parent folder of new runs: next to the structure file, or ~/pySNOW_runs for built, downloaded
        or temporary structures."""
        from snow.gui.app.execution_page import run_parent_for
        return run_parent_for(getattr(self.pipeline.source, "path", None))

    def _last_dir(self):
        return self.settings_store.value("last_dir", os.getcwd())

    def _remember_dir(self, path):
        self.settings_store.setValue("last_dir", os.path.dirname(os.path.abspath(path)))

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open structure", self._last_dir(), FILE_FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path, fmt="auto"):
        from snow.electronic.bands import is_bands_file
        from snow.electronic.dos import is_dos_file
        if fmt == "auto" and is_dos_file(path):
            return self.show_dos(path)
        if fmt == "auto" and is_bands_file(path):
            return self.show_bands(path)
        if path.lower().endswith(".json"):
            try:
                with open(path) as f:
                    if "pysnow_results" in json.load(f):
                        return self.show_results(path)
            except (OSError, ValueError, TypeError):
                pass
        self._remember_dir(path)
        try:
            self.statusBar().showMessage(f"Reading {path}…")
            source = open_source(path, fmt)
        except Exception as err:
            QMessageBox.critical(self, "Cannot open file", f"{path}\n\n{type(err).__name__}: {err}")
            return False
        self._set_source(source)
        self._add_recent(path, "file", fmt)
        return True

    def _set_source(self, source):
        self.stack.setCurrentIndex(1)
        self.anim.play.setChecked(False)
        self.pipeline.set_source(source)
        first = source.get_frame(0)
        d = estimate_nn_distance(first.positions)
        self.suggested = {}
        if d:
            cutoff = round(1.2 * d, 3)
            self.suggested = {"cutoff": cutoff, "nn_distance": round(d, 4)}
            self.display.set_bond_cutoff(cutoff)
        self.suggested["pbc"] = first.box is not None and any(first.pbc)
        self.setWindowTitle(f"pySNOW — {os.path.basename(source.path)}")
        info = (f"<b>{os.path.basename(source.path)}</b><br>{source.fmt}, {source.n_frames} frame(s), "
                f"{first.n_atoms} atoms<br>species: {', '.join(first.species())}")
        if first.box is not None:
            info += "<br>cell: " + " × ".join(f"{np.linalg.norm(v):.3f}" for v in first.box) + " Å, periodic: " + \
                (" ".join(a for a, p in zip("xyz", first.pbc) if p) or "none")
        if d:
            info += f"<br>nearest-neighbour distance ≈ {d:.3f} Å → suggested cutoff {1.2 * d:.3f} Å"
        self.panel.set_source_info(info)
        self.panel.refresh()
        self.anim.set_count(source.n_frames)
        self.current_frame_index = 0
        self._setup_qe_output(source)
        self._reset_camera = True
        self._picked = -1
        if self._pending_template:
            name, self._pending_template = self._pending_template, None
            self.load_template(name)
        self._evaluate_now()

    # --- Quantum ESPRESSO outputs ---------------------------------------------------------------

    def _setup_qe_output(self, source):
        if self.watcher.files():
            self.watcher.removePaths(self.watcher.files())
        index = self.inspector.indexOf(self.qe_panel)
        if not hasattr(source, "output"):
            if index >= 0:
                self.inspector.removeTab(index)
            return
        title = f"{source.output.code} run"
        if index < 0:
            self.inspector.insertTab(0, self.qe_panel, icons.icon("atom"), title)
        else:
            self.inspector.setTabText(index, title)
        self.qe_panel.current = 0
        self.qe_panel.set_output(source.output)
        self.inspector.setCurrentWidget(self.qe_panel)
        if source.watched_files:
            self.watcher.addPaths(source.watched_files)
        if source.output.status != "done" and source is not self.live_source:
            self.statusBar().showMessage(f"{source.output.code} output not finished: it is reloaded automatically "
                                         "when it changes", 8000)

    def _reload_qe_output(self):
        source = self.pipeline.source
        if source is None or not hasattr(source, "output"):
            return
        n_before = source.n_frames
        follow = self.current_frame_index >= n_before - 1
        try:
            source.reload()
        except Exception as err:  # the file may be in the middle of being written
            self.statusBar().showMessage(f"Could not re-read the output: {err}", 5000)
            return
        missing = [p for p in source.watched_files if p not in self.watcher.files() and os.path.exists(p)]
        if missing:  # some programs replace the files
            self.watcher.addPaths(missing)
        self.pipeline.clear_cache()
        n = source.n_frames
        index = n - 1 if follow else min(self.current_frame_index, n - 1)
        self.anim.set_count(n, index)
        self.current_frame_index = index
        self.qe_panel.set_output(source.output)
        self._evaluate_now()
        if n != n_before:
            self.statusBar().showMessage(f"{source.output.code} output updated: {n} step(s)", 5000)

    def _apply_suggestions(self, mod):
        """Preset neighbour cutoffs and reference distances of a new modifier from the loaded structure."""
        for p in mod.params:
            if p.suggest in self.suggested:
                mod.values[p.name] = self.suggested[p.suggest]

    def load_template(self, name):
        if self.pipeline.source is None:
            self._pending_template = name
            self.statusBar().showMessage(f"Template '{name}' will be applied to the next structure you open", 8000)
            return
        cutoff = self.suggested.get("cutoff", 3.0)
        mods = TEMPLATES[name](cutoff)
        for mod in mods:
            self._apply_suggestions(mod)
        self.pipeline.modifiers.extend(mods)
        self.panel.statuses = []
        self.panel.refresh(select=len(self.pipeline.modifiers) - 1)
        self._schedule_evaluation()

    def clear_pipeline(self):
        self.pipeline.modifiers.clear()
        self.panel.statuses = []
        self.panel.refresh(select=-1)
        self._schedule_evaluation()

    def recompute(self):
        self.pipeline.clear_cache()
        self._schedule_evaluation()

    # --- pipeline files ------------------------------------------------------------------------

    def save_pipeline_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save pipeline", os.path.join(self._last_dir(), "pipeline.json"),
                                              "Pipeline (*.json)")
        if path:
            self.pipeline.save(path)
            self.statusBar().showMessage(f"Pipeline saved to {path}", 5000)

    def load_pipeline_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load pipeline", self._last_dir(), "Pipeline (*.json)")
        if path:
            self.load_pipeline(path)

    def load_pipeline(self, path, with_source=None):
        try:
            loaded = Pipeline.load(path, load_source=False)
        except Exception as err:
            QMessageBox.critical(self, "Cannot load pipeline", f"{type(err).__name__}: {err}")
            return
        self.pipeline.modifiers[:] = loaded.modifiers
        self.panel.statuses = []
        with open(path) as f:
            src = json.load(f).get("source")
        if with_source is None and src and os.path.exists(src["path"]):
            if self.pipeline.source is None or QMessageBox.question(
                    self, "Load data", f"Also load the data file of the pipeline?\n{src['path']}") == QMessageBox.Yes:
                with_source = True
        if with_source and src:
            self.open_file(src["path"], src.get("format", "auto"))
        else:
            self.panel.refresh(select=0)
            self._schedule_evaluation()

    def export_notebook_dialog(self):
        from snow.gui.core.notebook import write_notebook
        if self.pipeline.source is None:
            QMessageBox.information(self, "Notebook", "Load a structure first.")
            return
        base = os.path.splitext(os.path.basename(self.pipeline.source.path))[0]
        path, _ = QFileDialog.getSaveFileName(self, "Export notebook", os.path.join(self._last_dir(),
                                                                                    f"{base}_analysis.ipynb"),
                                              "Jupyter notebook (*.ipynb)")
        if path:
            write_notebook(path, self.pipeline, self.current_frame_index, f"pySNOW analysis of {base}")
            self.statusBar().showMessage(f"Notebook written to {path}", 6000)

    def export_script_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Python script",
                                              os.path.join(self._last_dir(), "snow_analysis.py"), "Python (*.py)")
        if path:
            with open(path, "w") as f:
                f.write(self.pipeline.to_script())
            self.statusBar().showMessage(f"Script written to {path}", 5000)

    # --- export --------------------------------------------------------------------------------

    def export_frame_dialog(self):
        if self.output is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export frame", os.path.join(self._last_dir(), "frame.xyz"),
                                              "Extended XYZ (*.xyz)")
        if path:
            write_frame_xyz(path, self.output)
            self.statusBar().showMessage(f"Frame written to {path}", 5000)

    def export_cif_dialog(self):
        from snow.gui.core.io import write_frame_cif
        if self.output is None:
            return
        if self.output.box is None:
            QMessageBox.information(self, "Export CIF", "The structure has no cell.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CIF", os.path.join(self._last_dir(), "structure.cif"),
                                              "CIF (*.cif)")
        if path:
            write_frame_cif(path, self.output)
            self.statusBar().showMessage(f"CIF written to {path}", 5000)

    # --- electronic structure -------------------------------------------------------------------

    def _show_panel(self, title, panel):
        old = getattr(self, "_results_tabs", {}).get(title)
        if old is not None and self.inspector.indexOf(old) >= 0:
            self.inspector.removeTab(self.inspector.indexOf(old))
        self._results_tabs = getattr(self, "_results_tabs", {})
        self._results_tabs[title] = panel
        self.inspector.addTab(panel, icons.icon("chart"), title)
        self.inspector.setCurrentWidget(panel)
        self.docks["Data inspector"].show()
        self.docks["Data inspector"].raise_()
        return True

    def convergence_dialog(self):
        from snow.gui.app.convergence_dialog import ConvergenceDialog
        if self.output is None:
            QMessageBox.information(self, "Convergence test", "Load a structure first.")
            return
        dialog = ConvergenceDialog(self.output, self._run_parent(), self)
        dialog.exec()
        self._start_requested(dialog)

    def qe_task_dialog(self, task="post"):
        from snow.gui.app.qe_task_dialog import QETaskDialog
        if self.output is None:
            QMessageBox.information(self, "Quantum ESPRESSO", "Load a structure first.")
            return
        dialog = QETaskDialog(self.output, self._run_parent(), self, task)
        dialog.exec()
        self._start_requested(dialog)

    def qe_neb_dialog(self):
        from snow.gui.app.qe_neb_dialog import QENebDialog
        if self.output is None:
            QMessageBox.information(self, "Quantum ESPRESSO NEB", "Load the initial (and final) structures first.")
            return
        dialog = QENebDialog(self.output, self._run_parent(), self)
        dialog.exec()
        self._start_requested(dialog)

    def electronic_workflow_dialog(self):
        from snow.gui.app.workflow_dialog import ElectronicWorkflowDialog
        if self.output is None:
            QMessageBox.information(self, "Electronic structure", "Load a structure first.")
            return
        dialog = ElectronicWorkflowDialog(self.output, self._run_parent(), self)
        dialog.exec()
        self._start_requested(dialog)

    def show_dos(self, path):
        from snow.electronic.dos import read_dos
        from snow.gui.app.electronic_panels import DosPanel
        try:
            dos = read_dos(path)
        except Exception as err:
            QMessageBox.critical(self, "Density of states", f"{path}\n\n{type(err).__name__}: {err}")
            return False
        self._remember_dir(path)
        return self._show_panel("DOS", DosPanel(self, dos))

    def show_bands(self, path):
        from snow.electronic.bands import read_bands
        from snow.gui.app.electronic_panels import BandsPanel
        try:
            bands = read_bands(path)
        except Exception as err:
            QMessageBox.critical(self, "Band structure", f"{path}\n\n{type(err).__name__}: {err}")
            return False
        self._remember_dir(path)
        return self._show_panel("Bands", BandsPanel(self, bands))

    def open_dos_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Density of states", self._last_dir(),
                                              "DOS (*.pdos_tot *pdos_atm* DOSCAR*);;All files (*)")
        if path:
            self.show_dos(path)

    def open_bands_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Band structure", self._last_dir(),
                                              "Bands (*.out *.pwo *.gnu EIGENVAL*);;All files (*)")
        if path:
            self.show_bands(path)

    def bands_of_source(self):
        src = self.pipeline.source
        if src is None or getattr(src, "fmt", "") != "qe-out":
            QMessageBox.information(self, "Band structure", "Open a pw.x output first.")
            return
        self.show_bands(src.path)

    # --- porous materials ----------------------------------------------------------------------

    def database_dialog(self):
        from snow.gui.app.porous_dialogs import DatabaseDialog
        DatabaseDialog(self).exec()

    def gcmc_dialog(self):
        from snow.gui.app.porous_dialogs import GcmcDialog
        frame = self.output
        if frame is None or frame.box is None or not all(frame.pbc):
            QMessageBox.information(self, "GCMC", "Load a periodic framework first (e.g. a CIF).")
            return
        source = getattr(self.pipeline.source, "path", None)
        dialog = GcmcDialog(self, frame, source)
        dialog.exec()
        self._start_requested(dialog)

    def export_trajectory_dialog(self):
        if self.pipeline.source is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export trajectory", os.path.join(self._last_dir(), "movie.xyz"),
                                              "Extended XYZ (*.xyz)")
        if not path:
            return
        self.statusBar().showMessage("Exporting all frames…")
        mods = self.pipeline.snapshot()
        dlg = QProgressDialog("Exporting frames…", "Cancel", 0, self.pipeline.n_frames, self)
        dlg.setWindowModality(Qt.WindowModal)
        for i in range(self.pipeline.n_frames):
            if dlg.wasCanceled():
                break
            frame, _ = self.pipeline.evaluate(i, mods)
            write_frame_xyz(path, frame, mode="w" if i == 0 else "a")
            dlg.setValue(i + 1)
        dlg.close()
        self.statusBar().showMessage(f"Trajectory written to {path}", 5000)

    def screenshot_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save image", os.path.join(self._last_dir(), "snapshot.png"),
                                              "PNG (*.png)")
        if path:
            self.viewport.screenshot(path)
            self.statusBar().showMessage(f"Image saved to {path}", 5000)

    def povray_dialog(self):
        if self.output is None:
            QMessageBox.information(self, "Render image", "Load a structure first.")
            return
        PovRayDialog(self.viewport, self._last_dir(), self).exec()

    def icosahedron_dialog(self):
        dialog = IcosahedronDialog(self)
        dialog.built.connect(lambda frame, name: self._open_built(dialog, frame, name))
        dialog.exec()

    def ase_build_dialog(self, kind):
        dialog = ASEBuildDialog(kind, self)
        dialog.built.connect(lambda frame, name: self._open_built(dialog, frame, name))
        dialog.exec()

    def interface_dialog(self, mode="heterostructure"):
        from snow.gui.app.interface_dialogs import open_interface_dialog
        open_interface_dialog(self, mode)

    def pbc_enforce_dialog(self):
        from snow.gui.app.interface_dialogs import open_pbc_enforce_dialog
        open_pbc_enforce_dialog(self)

    def solvate_dialog(self):
        from snow.gui.app.solvate_dialog import SolvateDialog
        dialog = SolvateDialog(self.output, self)
        dialog.built.connect(lambda frame, name: self._open_built(dialog, frame, name))
        dialog.exec()

    def _open_built(self, dialog, frame, name):
        path = save_built(frame, name)
        if self.open_file(path):
            dialog.accept()
            self.statusBar().showMessage(f"Built {frame.n_atoms} atoms, saved as {path}", 8000)

    def code_dialog(self, cls):
        if self.output is None:
            QMessageBox.information(self, "Input files", "Load a structure first.")
            return
        dialog = cls(self.output, self._run_parent(), self)
        dialog.exec()
        self._start_requested(dialog)

    def _start_requested(self, dialog):
        request = getattr(dialog, "run_request", None)
        if request:
            self.start_live_run(**request)

    # --- simulations run from the GUI -----------------------------------------------------------

    def start_lammps_live(self, directory, argv, env, dump="trajectory.lammpstrj"):
        from snow.gui.core.lammps_run import LiveLammpsRun
        self.start_live_run(directory, argv, env, LiveLammpsRun(directory, dump))

    def start_live_run(self, directory, argv, env, run, code="LAMMPS", stop_files=None, stdin=None, stdout=None):
        """Start a simulation in `directory` and follow it in the viewport.

        `run` follows the output (LiveLammpsRun or runners.LiveOutput); `stop_files` are created for a clean stop;
        `stdin`/`stdout` are file names (in `directory`) for the standard input and a copy of the output."""
        from snow.gui.core.runners import STOP_FILE
        if self.live_process is not None and self.live_process.running:
            if QMessageBox.question(self, "A simulation is running", "A simulation started from pySNOW is still "
                                    "running. Kill it and start the new one?") != QMessageBox.Yes:
                return
            self.live_process.kill()
        try:
            process = RunProcess(argv, env, directory, self, stop_files=[STOP_FILE] if stop_files is None
                                 else stop_files, stdin_path=stdin, stdout_path=stdout)
        except OSError as err:
            QMessageBox.critical(self, f"Cannot start {code}", f"{' '.join(argv)}\n\n{err}")
            return
        self.live_process = process
        run.directory = directory       # the run folder (the followed file may be in a subfolder of it)
        self.live_run = run
        self.live_source = None
        if self.live_panel is None:
            self.live_panel = LiveRunPanel()
            self.live_panel.followChanged.connect(lambda on: on and self._live_tick())
        self.live_panel.attach(process, directory, command_text(argv) + (f" < {stdin}" if stdin else ""), code)
        if self.inspector.indexOf(self.live_panel) < 0:
            self.inspector.insertTab(0, self.live_panel, icons.icon("terminal"), f"{code} live")
        else:
            self.inspector.setTabText(self.inspector.indexOf(self.live_panel), f"{code} live")
        self.inspector.setCurrentWidget(self.live_panel)
        process.finished.connect(lambda code, p=process: self._live_finished(p, code))
        self._live_timer.start()
        self.statusBar().showMessage(f"{code} started in {directory}", 8000)
        if getattr(self, "project_panel", None) is not None:
            root = self.project_panel.root
            if not os.path.abspath(directory).startswith(root + os.sep):
                self.project_panel.set_root(os.path.dirname(os.path.abspath(directory)))
            else:
                self.project_panel.refresh()

    def _disable_structure_modifiers(self):
        disabled = [m for m in self.pipeline.modifiers if m.enabled and getattr(m, "modifies_structure", False)]
        for m in disabled:
            m.enabled = False
        if disabled:
            self.panel.refresh()
            self.statusBar().showMessage("Disabled (already applied to the simulated structure): "
                                         + ", ".join(m.title for m in disabled), 10000)

    def _live_tick(self):
        run, process = self.live_run, self.live_process
        if run is None:
            return
        if self.live_source is None:
            from snow.gui.core.io import LiveRunSource
            run.update()
            if run.output.steps:
                self.live_source = LiveRunSource(run)
                self._disable_structure_modifiers()
                self._set_source(self.live_source)
                self.inspector.setCurrentWidget(self.live_panel)
        elif self.pipeline.source is self.live_source:
            new = self.live_source.reload()
            n = self.live_source.n_frames
            follow = self.live_panel.follow.isChecked() and not self.anim.play.isChecked()
            shown = self.anim.slider.maximum() + 1
            if new or n != shown:
                replaces = getattr(run, "replaces_steps", False)      # e.g. NEB band: same images, updated
                index = n - 1 if follow and not replaces else min(self.current_frame_index, n - 1)
                self.anim.set_count(n, index)
                self.current_frame_index = index
                self.pipeline.clear_cache()      # thermo values may arrive after the frames
                self.qe_panel.set_output(self.live_source.output)
                if follow or replaces:
                    self._evaluate_now()
        else:
            run.update()     # another file was opened: keep reading the run, without showing it
        self.live_panel.update_status(run, process.proc.returncode if not process.running else None)

    def _live_finished(self, process, code):
        if process is not self.live_process:
            return
        self._live_timer.stop()
        if self.live_source is not None:
            self.live_source.finish(code)
        else:
            self.live_run.finish(code)
        self._live_tick()
        if self.live_source is not None and self.pipeline.source is self.live_source:
            self.qe_panel.set_output(self.live_source.output)
        self.live_panel.update_status(self.live_run, code)
        post = getattr(self.live_run, "post", None)
        if post is not None:
            try:
                post(self)
            except Exception as err:
                self.statusBar().showMessage(f"Results not shown: {err}", 10000)
        self.statusBar().showMessage(f"{self.live_panel.code} finished (exit code {code}): "
                                     f"{len(self.live_run.output.steps)} step(s) in {self.live_run.directory}", 10000)

    def qe_dialog(self):
        if self.output is None:
            QMessageBox.information(self, "Quantum ESPRESSO", "Load a structure first.")
            return
        dialog = QEInputDialog(self.output, self._run_parent(), self)
        dialog.exec()
        self._start_requested(dialog)

    # --- evaluation ----------------------------------------------------------------------------

    def _schedule_evaluation(self):
        if not self._restoring:
            self._history_timer.start()
        if self.pipeline.source is not None:
            self._eval_timer.start()

    def _evaluate_now(self):
        if self.pipeline.source is not None:
            self.evaluator.request(self.current_frame_index)

    def _on_result(self, index, frame, statuses, steps):
        if index != self.current_frame_index and not self.anim.play.isChecked():
            return
        self.output, self.steps = frame, steps
        self.viewport.show_frame(frame, reset_camera=self._reset_camera)
        self._refresh_extra_views()
        self._reset_camera = False
        self.inspector.set_frame(frame)
        if self.inspector.indexOf(self.qe_panel) >= 0:
            self.qe_panel.set_current(index)
        self.panel.set_statuses(statuses)
        self._on_current_modifier(self.panel.current_index())
        if self._pending_picks is not None:
            self.viewport.set_picks(self._pending_picks)
            self._pending_picks = None
        if 0 <= self._picked < frame.n_atoms:
            self._describe_atom(self._picked)
        if self.console is not None and hasattr(self.console, "refresh_namespace"):
            self.console.refresh_namespace()
        n_err = sum(not s.ok for s in statuses)
        self.statusBar().showMessage(
            f"Frame {index}: {frame.n_atoms} atoms" + (f" — {n_err} modifier(s) failed" if n_err else ""))
        if self.anim.play.isChecked():
            self._play_timer.start(int(1000 / self.anim.fps.value()))

    def _on_eval_failed(self, message):
        self.statusBar().showMessage("Evaluation failed")
        QMessageBox.critical(self, "Evaluation failed", message)

    def _on_busy(self, busy):
        self.busy.setVisible(busy)
        if not busy:
            self.busy.setRange(0, 0)
            self.busy.setFormat("")

    def _on_step_started(self, i, fraction):
        """Progress of the background evaluation: running badge on the step and status bar text."""
        self.panel.set_running(i, fraction)
        mods = self.pipeline.modifiers
        if 0 <= i < len(mods):
            if fraction > 0:
                self.busy.setRange(0, 100)
                self.busy.setValue(int(100 * fraction))
            else:
                self.busy.setRange(0, 0)
            self.statusBar().showMessage(f"Computing {mods[i].title}…")

    def _on_current_modifier(self, i):
        if 0 <= i < len(self.steps):
            self.panel.editor.set_input_frame(self.steps[i])

    # --- animation -----------------------------------------------------------------------------

    def _on_frame_changed(self, index):
        self.current_frame_index = index
        if not self.anim.play.isChecked():
            self._evaluate_now()

    def _on_play(self, playing):
        if playing:
            self._advance_frame()
        else:
            self._play_timer.stop()

    def _advance_frame(self):
        if not self.anim.play.isChecked():
            return
        n = self.pipeline.n_frames
        nxt = self.current_frame_index + 1
        if nxt >= n:
            if not self.anim.loop.isChecked():
                self.anim.play.setChecked(False)
                return
            nxt = 0
        self.anim.slider.blockSignals(True)
        self.anim.slider.setValue(nxt)
        self.anim.spin.blockSignals(True)
        self.anim.spin.setValue(nxt)
        self.anim.spin.blockSignals(False)
        self.anim.slider.blockSignals(False)
        self.current_frame_index = nxt
        self.evaluator.request(nxt)

    # --- undo / redo ---------------------------------------------------------------------------

    def _flush_history(self):
        """Record a pending (debounced) change now, so that the next action is a separate undo step."""
        if self._history_timer.isActive():
            self._history_timer.stop()
            self._record_history()

    def _record_history(self):
        if not self._restoring:
            new = H.pipeline_state(self.pipeline.modifiers)
            self.history.push(new, H.describe_change(self.history.current, new))
        self._update_undo_actions()

    def _update_undo_actions(self):
        self.undo_action.setEnabled(self.history.can_undo() or self._history_timer.isActive())
        self.redo_action.setEnabled(self.history.can_redo())
        if getattr(self, "history_panel", None) is not None:
            self.history_panel.refresh()

    def history_goto(self, node):
        """Restore any state of the history tree (another branch included)."""
        self._flush_history()
        self._restore_pipeline(self.history.goto(node))
        self._update_undo_actions()
        self.statusBar().showMessage("Pipeline restored from the history", 3000)

    def undo(self):
        self._flush_history()                   # record the last change before going back
        if self.history.can_undo():
            self._restore_pipeline(self.history.undo())
            self.statusBar().showMessage("Undo", 3000)

    def redo(self):
        if self.history.can_redo():
            self._restore_pipeline(self.history.redo())
            self.statusBar().showMessage("Redo", 3000)

    def _restore_pipeline(self, state):
        self._restoring = True
        try:
            selected = self.panel.current_index()
            self.pipeline.modifiers[:] = H.modifiers_from_state(state)
            self.panel.statuses = []
            self.panel.refresh(select=min(selected, len(self.pipeline.modifiers) - 1))
            self._schedule_evaluation()
        finally:
            self._restoring = False
        self._update_undo_actions()

    # --- interactive editing --------------------------------------------------------------------

    def _on_picks_changed(self, picks):
        from snow.gui.core.geometry import measure
        f = self.output
        if f is None or not picks:
            self.pick_label.setText("")
            return
        result = measure(f, picks) if len(picks) > 1 else None
        if result is not None:
            label, value, unit = result
            self.pick_label.setText(f"{label} = {value:.4f} {unit}")
        elif len(picks) > 4:
            self.pick_label.setText(f"{len(picks)} atoms picked")

    def _picks_or_warn(self, what):
        picks = self.viewport.picks
        if self.output is None or not picks:
            QMessageBox.information(self, what, "Pick atoms in the viewport first (click, Ctrl/Shift+click to "
                                                "pick several).")
            return None
        return picks

    def _edit_modifier(self):
        """The 'Edit atoms' modifier at the end of the pipeline (created if the last modifier is another one)."""
        mods = self.pipeline.modifiers
        if mods and isinstance(mods[-1], M.EditAtoms) and mods[-1].enabled:
            return mods[-1]
        mod = M.EditAtoms()
        mods.append(mod)
        return mod

    def add_edit(self, op, picks_after=None):
        """Append an edit operation (indices of the atoms on screen) and re-evaluate."""
        if self.pipeline.source is None:
            return
        self._flush_history()
        mod = self._edit_modifier()
        mod.values["operations"] = list(mod["operations"]) + [op]
        self.panel.statuses = []
        self.panel.refresh(select=len(self.pipeline.modifiers) - 1)
        self._pending_picks = picks_after
        self._schedule_evaluation()
        self._flush_history()                   # every edit is its own undo step
        self.statusBar().showMessage(M.describe_edit(op), 5000)

    def toggle_move_mode(self, on):
        on = bool(on)
        self.move_action.setChecked(on)
        self.viewport.set_move_mode(on)
        self.viewport.set_picks(self.viewport.picks)        # marker color
        self.statusBar().showMessage("Move mode: drag picked atoms (Ctrl/Shift+click picks several); Ctrl+M to "
                                     "rotate the camera again" if on else "Move mode off", 6000)

    def _on_atoms_dragged(self, atoms, vector):
        self.add_edit({"op": "move", "indices": list(atoms), "vector": [round(x, 6) for x in vector]},
                      picks_after=list(atoms))

    def delete_picked(self):
        picks = self._picks_or_warn("Delete atoms")
        if picks:
            self.add_edit({"op": "delete", "indices": sorted(picks)}, picks_after=[])

    def select_picked(self):
        picks = self._picks_or_warn("Select atoms")
        if picks:
            self.add_edit({"op": "select", "indices": sorted(picks)}, picks_after=picks)

    def change_element_dialog(self):
        picks = self._picks_or_warn("Change element")
        if not picks:
            return
        element, ok = QInputDialog.getText(self, "Change element", f"New element of {len(picks)} atom(s):",
                                           text=str(self.output.elements[picks[0]]))
        element = element.strip().capitalize()
        if ok and element:
            from snow.gui.core.elements import element_radii
            try:
                element_radii(np.array([element]))
            except Exception:
                QMessageBox.warning(self, "Change element", f"Unknown element '{element}'")
                return
            self.add_edit({"op": "element", "indices": sorted(picks), "element": element}, picks_after=picks)

    def _vector_dialog(self, title, text, default, element=None):
        """(vector, element) from a small form, or None."""
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        form = QFormLayout(dialog)
        form.addRow(QLabel(text))
        el = None
        if element is not None:
            el = QLineEdit(element)
            form.addRow("Element", el)
        spins = []
        for axis, value in zip("xyz", default):
            sp = QDoubleSpinBox()
            sp.setRange(-1e5, 1e5)
            sp.setDecimals(4)
            sp.setSingleStep(0.1)
            sp.setValue(float(value))
            sp.setSuffix(" Å")
            form.addRow(axis, sp)
            spins.append(sp)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.Accepted:
            return None
        return [sp.value() for sp in spins], (el.text().strip().capitalize() if el is not None else None)

    def move_picked_dialog(self):
        picks = self._picks_or_warn("Move atoms")
        if not picks:
            return
        result = self._vector_dialog("Move atoms", f"Displacement of {len(picks)} atom(s):", (0.0, 0.0, 0.0))
        if result and any(result[0]):
            self.add_edit({"op": "move", "indices": sorted(picks), "vector": result[0]}, picks_after=picks)

    def add_atom_dialog(self):
        f = self.output
        if f is None:
            return
        picks = self.viewport.picks
        d = self.suggested.get("nn_distance", 2.5)
        if picks:      # next to the picked atom, away from the centre of the structure
            p = f.positions[picks[-1]]
            out = p - f.positions.mean(axis=0)
            out = out / np.linalg.norm(out) if np.linalg.norm(out) > 1e-6 else np.array([0, 0, 1.0])
            default = p + d * out
            element = str(f.elements[picks[-1]])
        else:
            default = f.positions.mean(axis=0) if f.n_atoms else np.zeros(3)
            element = str(f.elements[0]) if f.n_atoms else "H"
        result = self._vector_dialog("Add atom", "Position of the new atom (Å):", default, element=element)
        if result is None or not result[1]:
            return
        from snow.gui.core.elements import element_radii
        try:
            element_radii(np.array([result[1]]))
        except Exception:
            QMessageBox.warning(self, "Add atom", f"Unknown element '{result[1]}'")
            return
        self.add_edit({"op": "add", "element": result[1], "position": [round(x, 6) for x in result[0]]},
                      picks_after=[f.n_atoms])

    # --- sessions -------------------------------------------------------------------------------

    def _camera_state(self):
        cam = self.viewport.plotter.camera
        return {"position": list(cam.position), "focal_point": list(cam.focal_point), "view_up": list(cam.up),
                "view_angle": cam.view_angle, "parallel_scale": cam.parallel_scale}

    def _apply_camera(self, state):
        cam = self.viewport.plotter.camera
        cam.position, cam.focal_point, cam.up = state["position"], state["focal_point"], state["view_up"]
        cam.view_angle = state.get("view_angle", cam.view_angle)
        cam.parallel_scale = state.get("parallel_scale", cam.parallel_scale)
        self.viewport._camera_initialized = True
        self.viewport.plotter.render()

    def save_session_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save session", os.path.join(self._last_dir(), "session.snow"),
                                              "pySNOW session (*.snow *.json)")
        if path:
            self.save_session(path)

    def save_session(self, path):
        from dataclasses import asdict
        data = H.session_dict(self.pipeline.source, self.pipeline.modifiers, self.current_frame_index,
                              self._camera_state(), asdict(self.viewport.settings), self.viewport.picks,
                              theme.current().name)
        data["bookmarks"] = self._bookmarks()
        data["annotations"] = list(self.viewport.annotations)
        if getattr(self, "camera_path", None) is not None and self.camera_path.keyframes:
            data["camera_path"] = self.camera_path.to_dict()
        if getattr(self, "movie_tracks", None):
            data["movie_tracks"] = self.movie_tracks
        H.save_session(path, data)
        self._add_recent(path, "session")
        self.statusBar().showMessage(f"Session saved to {path}", 5000)

    def open_session_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open session", self._last_dir(),
                                              "pySNOW session (*.snow *.json);;All files (*)")
        if path:
            self.open_session(path)

    def open_session(self, path):
        try:
            data = H.load_session(path)
        except Exception as err:
            QMessageBox.critical(self, "Cannot open session", f"{type(err).__name__}: {err}")
            return False
        src = data.get("source")
        if src and os.path.exists(src["path"]):
            if not self.open_file(src["path"], src.get("format", "auto")):
                return False
        elif src:
            QMessageBox.warning(self, "Open session", f"The data file of the session was not found:\n{src['path']}"
                                                      "\n\nOnly the pipeline and the settings are restored.")
        self._restoring = True
        try:
            from snow.gui.core.pipeline import Modifier
            self.pipeline.modifiers[:] = [Modifier.from_dict(d) for d in data.get("pipeline", [])]
            self.panel.statuses = []
            self.panel.refresh(select=len(self.pipeline.modifiers) - 1)
        finally:
            self._restoring = False
        self.history.reset(H.pipeline_state(self.pipeline.modifiers))
        self._update_undo_actions()
        render = data.get("render")
        if render:
            known = {k: v for k, v in render.items() if k in RenderSettings.__dataclass_fields__}
            self.display.load_settings(RenderSettings(**known))
        if self.pipeline.source is not None:
            index = min(int(data.get("frame", 0)), self.pipeline.n_frames - 1)
            self.anim.set_count(self.pipeline.n_frames, index)
            self.current_frame_index = index
        if data.get("camera"):
            self._apply_camera(data["camera"])
            self._reset_camera = False
        self._pending_picks = data.get("picks") or None
        self._evaluate_now()
        self._add_recent(path, "session")
        self.viewport.set_annotations(data.get("annotations", []))
        if data.get("camera_path"):
            from snow.gui.core.camera_path import CameraPath
            self.camera_path = CameraPath.from_dict(data["camera_path"])
        self.movie_tracks = data.get("movie_tracks")
        if data.get("bookmarks"):
            marks = self._bookmarks()
            marks.update(data["bookmarks"])
            self.settings_store.setValue("bookmarks", json.dumps(marks))
        self.statusBar().showMessage(f"Session {os.path.basename(path)} restored", 5000)
        return True

    # --- recent files, display presets, camera bookmarks ----------------------------------------

    def _refresh_extra_views(self):
        area = getattr(self, "view_area", None)
        if area is None or self.output is None:
            return
        for view in area.extras:
            if view.viewport.settings is not self.viewport.settings:
                view.viewport.set_settings(self.viewport.settings)
            view.show(self.output, self.current_frame_index)

    def remove_extra_view(self, view):
        self.view_area.remove(view)

    def annotations_dialog(self):
        from snow.gui.app.figure_dialogs import AnnotationsDialog
        AnnotationsDialog(self).exec()

    def figure_dialog(self):
        if self.output is None:
            QMessageBox.information(self, "Export figure", "Load a structure first.")
            return
        from snow.gui.app.figure_dialogs import FigureDialog
        self.anim.play.setChecked(False)
        FigureDialog(self).exec()

    def _recent(self):
        try:
            items = json.loads(self.settings_store.value("recent", "[]"))
        except (TypeError, ValueError):
            items = []
        return [i for i in items if isinstance(i, dict) and "path" in i]

    def _add_recent(self, path, kind, fmt="auto"):
        path = os.path.abspath(path)
        items = [i for i in self._recent() if i["path"] != path]
        items.insert(0, {"path": path, "kind": kind, "format": fmt})
        self.settings_store.setValue("recent", json.dumps(items[:15]))

    def _fill_recent_menu(self):
        menu = self.recent_menu
        menu.clear()
        items = self._recent()
        for k, item in enumerate(items):
            label = ("Session: " if item["kind"] == "session" else "") + os.path.basename(item["path"])
            a = QAction(f"{k + 1 if k < 9 else ' '}  {label}", self)
            a.setToolTip(item["path"])
            a.setStatusTip(item["path"])
            a.setEnabled(os.path.exists(item["path"]))
            a.triggered.connect(lambda _=False, i=item: self.open_session(i["path"]) if i["kind"] == "session"
                                else self.open_file(i["path"], i.get("format", "auto")))
            if k < 9:
                a.setShortcut(QKeySequence(f"Ctrl+Alt+{k + 1}"))
            menu.addAction(a)
        if not items:
            a = menu.addAction("No recent files")
            a.setEnabled(False)
        else:
            menu.addSeparator()
            menu.addAction("Clear the list", lambda: self.settings_store.setValue("recent", "[]"))

    BUILTIN_PRESETS = {
        "Publication (white, orthographic)": dict(background="#ffffff", background_top="#ffffff", gradient=False,
                                                  parallel_projection=True, show_axes=False, show_cell=False,
                                                  render_mode="pbr", show_legend=True, show_scale_bar=True,
                                                  scale_bar_style="rectangle", scale_bar_divisions=2),
        "Slide (dark gradient)": dict(background="#101318", background_top="#2a3140", gradient=True,
                                      parallel_projection=False, show_axes=False, render_mode="pbr",
                                      show_legend=True),
        "Paper (light, no overlays)": dict(background="#f4f5f7", background_top="#ffffff", gradient=True,
                                           show_axes=False, show_legend=False, show_cell=False, show_sites=False,
                                           show_forces=False, show_scale_bar=False),
        "Enhanced (occlusion, shadows)": dict(render_mode="pbr", environment=True, ssao=False, shadows=True,
                                              occlusion=True, occlusion_strength=0.7, outlines=False,
                                              antialiasing="ssaa"),
        "Enhanced, large systems (occlusion, outlines)": dict(render_mode="fast", occlusion=True,
                                                              occlusion_strength=0.7, outlines=True,
                                                              antialiasing="ssaa"),
        "Working (dark, all overlays)": dict(background="#101318", background_top="#2a3140", gradient=True,
                                             show_axes=True, show_legend=True, show_cell=True, show_sites=True,
                                             show_forces=True, render_mode="fast", occlusion=False,
                                             outlines=False, shadows=False, antialiasing="fxaa"),
    }

    def _user_presets(self):
        try:
            return json.loads(self.settings_store.value("display_presets", "{}"))
        except (TypeError, ValueError):
            return {}

    def _fill_presets_menu(self):
        menu = self.presets_menu
        menu.clear()
        for name in self.BUILTIN_PRESETS:
            menu.addAction(name, lambda n=name: self.apply_preset(n))
        user = self._user_presets()
        if user:
            menu.addSeparator()
            for name in sorted(user):
                menu.addAction(name, lambda n=name: self.apply_preset(n))
        menu.addSeparator()
        menu.addAction("Save current settings as preset…", self.save_preset)
        if user:
            delete = menu.addMenu("Delete preset")
            for name in sorted(user):
                delete.addAction(name, lambda n=name: self._delete_preset(n))

    def apply_preset(self, name):
        from dataclasses import asdict
        values = self.BUILTIN_PRESETS.get(name) or self._user_presets().get(name)
        if values is None:
            return
        current = asdict(self.viewport.settings)
        current.update({k: v for k, v in values.items() if k in current})
        self.display.load_settings(RenderSettings(**current))
        self.statusBar().showMessage(f"Display preset '{name}'", 4000)

    def save_preset(self):
        from dataclasses import asdict
        name, ok = QInputDialog.getText(self, "Save display preset", "Name of the preset:")
        if ok and name.strip():
            presets = self._user_presets()
            values = asdict(self.viewport.settings)
            values.pop("max_bonds", None)
            presets[name.strip()] = values
            self.settings_store.setValue("display_presets", json.dumps(presets))

    def _delete_preset(self, name):
        presets = self._user_presets()
        presets.pop(name, None)
        self.settings_store.setValue("display_presets", json.dumps(presets))

    def _bookmarks(self):
        try:
            return json.loads(self.settings_store.value("bookmarks", "{}"))
        except (TypeError, ValueError):
            return {}

    def _fill_bookmarks_menu(self):
        menu = self.bookmarks_menu
        menu.clear()
        marks = self._bookmarks()
        for k, name in enumerate(sorted(marks)):
            a = menu.addAction(name, lambda n=name: self.go_to_bookmark(n))
            if k < 9:
                a.setShortcut(QKeySequence(f"Ctrl+Shift+{k + 1}"))
        if marks:
            menu.addSeparator()
        menu.addAction("Add bookmark for the current view…", self.add_bookmark)
        if marks:
            delete = menu.addMenu("Delete bookmark")
            for name in sorted(marks):
                delete.addAction(name, lambda n=name: self._delete_bookmark(n))

    def add_bookmark(self, name=None):
        if not name:
            name, ok = QInputDialog.getText(self, "Camera bookmark", "Name of the view:")
            if not ok or not name.strip():
                return
        marks = self._bookmarks()
        state = self._camera_state()
        state["parallel"] = bool(self.viewport.plotter.camera.GetParallelProjection())
        marks[name.strip()] = state
        self.settings_store.setValue("bookmarks", json.dumps(marks))

    def go_to_bookmark(self, name):
        state = self._bookmarks().get(name)
        if state:
            self._apply_camera(state)
            self.statusBar().showMessage(f"View '{name}'", 3000)

    def _delete_bookmark(self, name):
        marks = self._bookmarks()
        marks.pop(name, None)
        self.settings_store.setValue("bookmarks", json.dumps(marks))

    # --- movie and console ----------------------------------------------------------------------

    def show_results(self, path):
        """Show a results file of a pySNOW script (vib.json, phonons.json, neb.json, adsorption.json)."""
        from snow.gui.app.results_panel import results_panel
        try:
            title, panel = results_panel(self, path)
        except Exception as err:
            QMessageBox.critical(self, "Cannot show results", f"{path}\n\n{type(err).__name__}: {err}")
            return False
        old = getattr(self, "_results_tabs", {}).get(title)
        if old is not None and self.inspector.indexOf(old) >= 0:
            self.inspector.removeTab(self.inspector.indexOf(old))
        self._results_tabs = getattr(self, "_results_tabs", {})
        self._results_tabs[title] = panel
        self._add_report_button(panel, os.path.dirname(os.path.abspath(path)))
        self.inspector.addTab(panel, icons.icon("chart"), title)
        self.inspector.setCurrentWidget(panel)
        return True

    def _add_report_button(self, panel, directory):
        """'Methods & citations' button at the bottom of a results panel."""
        button = QPushButton(icons.icon("file"), "Methods & citations…")
        button.setToolTip("Methods paragraph, references and an HTML/PDF report of this run")
        button.clicked.connect(lambda: self.report_dialog(directory, panel))
        buttons = getattr(panel, "buttons", None)
        if isinstance(buttons, QHBoxLayout):
            buttons.insertWidget(buttons.count() - 1, button)
            return
        layout = panel.widget().layout() if isinstance(panel, QScrollArea) and panel.widget() else panel.layout()
        if layout is not None:
            layout.addWidget(button)

    def spectro_dialog(self, kind):
        from snow.gui.app.spectro_dialogs import (ConformerSpectraDialog, ExafsDialog, ExcitedStateDialog,
                                                  RegcDialog, RtTddftDialog, UvVisDialog, XpsDialog)
        if self.output is None:
            QMessageBox.information(self, "Spectroscopy", "Load a structure or trajectory first.")
            return
        dialog = {"exafs": ExafsDialog, "xps": XpsDialog, "uvvis": UvVisDialog, "rt": RtTddftDialog,
                  "conformers": ConformerSpectraDialog, "excited": ExcitedStateDialog,
                  "regc": RegcDialog}[kind](self.output, self._run_parent(),
                                                                                    self)
        dialog.exec()
        self._start_requested(dialog)

    def report_dialog(self, directory=None, panel=None):
        """Methods & citations of a run folder: the results panel shown, the live run, or a folder chosen."""
        from snow.gui.app.report_dialog import ReportDialog
        if directory is None:
            current = self.inspector.currentWidget()
            if getattr(current, "path", None):
                directory, panel = os.path.dirname(os.path.abspath(current.path)), current
            elif self.live_run is not None and getattr(self.live_run, "directory", None):
                directory = self.live_run.directory
            else:
                directory = QFileDialog.getExistingDirectory(self, "Run folder", self._run_parent())
        if directory:
            ReportDialog(directory, panel, self).exec()

    def open_results_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open results", self._last_dir(),
                                              "pySNOW results (vib.json phonons.json neb.json adsorption.json props.json uvvis.json "
                                              "dataset.json regc.json thermal.json *_diffusion.json *.json)")
        if path:
            self.show_results(path)

    def combine_spectra_dialog(self):
        """Average the UV/Vis-ECD spectra of several result files (one conformer each) into conformers.json."""
        import json
        from snow.gui.core.conformers import combine_files
        paths, _ = QFileDialog.getOpenFileNames(self, "Spectra to average (one per conformer)", self._last_dir(),
                                                "Spectra (props.json uvvis.json *.json)")
        if not paths:
            return
        if len(paths) < 2:
            QMessageBox.information(self, "Average spectra", "Choose at least two result files.")
            return
        try:
            data = combine_files(paths)
        except (OSError, ValueError, KeyError) as err:
            QMessageBox.critical(self, "Average spectra", str(err))
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save the averaged spectra",
                                             os.path.join(os.path.dirname(os.path.dirname(paths[0])),
                                                          "conformers.json"), "pySNOW results (*.json)")
        if out:
            with open(out, "w") as f:
                json.dump(data, f)
            self.show_results(out)

    def isomers_dialog(self):
        if self.pipeline.source is None:
            QMessageBox.information(self, "Find isomers", "Load a trajectory first.")
            return
        dialog = IsomersDialog(self)
        if dialog.exec() and dialog.result is not None:
            from snow.gui.app.results_panel import IsomersPanel
            panel = IsomersPanel(self, dialog.result, dialog.energy_name)
            old = getattr(self, "_results_tabs", {}).get("Isomers")
            if old is not None and self.inspector.indexOf(old) >= 0:
                self.inspector.removeTab(self.inspector.indexOf(old))
            self._results_tabs = getattr(self, "_results_tabs", {})
            self._results_tabs["Isomers"] = panel
            self.inspector.addTab(panel, icons.icon("chart"), "Isomers")
            self.inspector.setCurrentWidget(panel)

    def cnap_library_dialog(self):
        from snow.gui.app.cnap_dialog import CNAPLibraryDialog
        CNAPLibraryDialog(self).exec()

    def name_picked_environment(self):
        from snow.gui.app.cnap_dialog import name_environment
        picks = self.viewport.picks
        f = self.output
        if f is None or not picks or "CNA environment" not in f.properties:
            QMessageBox.information(self, "Name a CNA pattern", "Add a 'Common neighbour analysis' modifier and pick "
                                                                "an atom in the viewport first.")
            return
        i = picks[-1]
        pid = int(np.asarray(f.properties["CNA pattern"])[i])
        env = str(np.asarray(f.properties["CNA environment"])[i])
        if pid != 0:
            QMessageBox.information(self, "Name a CNA pattern", f"Atom {i} ({env}) is already identified: ID {pid}.")
            return
        if name_environment(self, env) is not None:
            self.pipeline.clear_cache()
            self._evaluate_now()
            self.statusBar().showMessage(f"Pattern {env} added to your CNA library", 6000)

    def _add_results_tab(self, title, panel):
        old = getattr(self, "_results_tabs", {}).get(title)
        if old is not None and self.inspector.indexOf(old) >= 0:
            self.inspector.removeTab(self.inspector.indexOf(old))
        self._results_tabs = getattr(self, "_results_tabs", {})
        self._results_tabs[title] = panel
        self.inspector.addTab(panel, icons.icon("chart"), title)
        self.inspector.setCurrentWidget(panel)

    def melting_dialog(self):
        if self.pipeline.source is None or self.pipeline.n_frames < 6:
            QMessageBox.information(self, "Melting analysis", "Load the trajectory of a heating run first.")
            return
        dialog = MeltingDialog(self)
        if dialog.exec() and dialog.result is not None:
            from snow.gui.app.results_panel import MeltingPanel
            self._add_results_tab("Melting", MeltingPanel(dialog.result))

    def experiment_fit_dialog(self):
        if self.pipeline.source is None:
            QMessageBox.information(self, "Compare with experiment", "Load structures (a trajectory) first.")
            return
        from snow.gui.app.simulation_tools import ExperimentFitDialog, ExperimentFitPanel
        dialog = ExperimentFitDialog(self)
        if dialog.exec() and dialog.result is not None:
            self._add_results_tab("Experiment fit", ExperimentFitPanel(self, dialog.result))

    def microscopy_dialog(self):
        if self.output is None:
            QMessageBox.information(self, "Simulated microscopy", "Load a structure first.")
            return
        from snow.gui.app.simulation_tools import MicroscopyDialog
        MicroscopyDialog(self).exec()

    def color_atoms_by(self, prop, colormap="viridis"):
        """Color coding of the atoms by a property: the last Color coding modifier is retargeted, or one is added."""
        mod = next((m for m in reversed(self.pipeline.modifiers) if isinstance(m, M.ColorCoding)), None)
        if mod is None:
            mod = M.ColorCoding()
            self.pipeline.modifiers.append(mod)
        mod.values.update(property=prop, colormap=colormap, auto_range=True)
        self.panel.statuses = []
        self.panel.refresh(select=self.pipeline.modifiers.index(mod))
        self._schedule_evaluation()
        return mod

    def add_modifier_by_name(self, name):
        from snow.gui.core.pipeline import REGISTRY
        self.panel.add_modifier(REGISTRY[name]())

    def add_rmsd_modifier(self):
        mod = M.RMSDToReference(reference=0)
        self.pipeline.modifiers.append(mod)
        self.panel.statuses = []
        self.panel.refresh(select=len(self.pipeline.modifiers) - 1)
        self._schedule_evaluation()

    def movie_queue(self):
        """The queue of the movies exported in the background (created at the first one)."""
        if getattr(self, "_movie_queue", None) is None:
            from snow.gui.app.movie_queue import MovieQueue
            self._movie_queue = MovieQueue(self)
        return self._movie_queue

    def movie_dialog(self):
        if self.output is None:
            QMessageBox.information(self, "Export movie", "Load a structure or trajectory first.")
            return
        self.anim.play.setChecked(False)
        MovieDialog(self).exec()

    def _console_namespace(self):
        import snow
        from snow.gui.core.frame import Frame

        def evaluate(i):
            return self.pipeline.evaluate(int(i), self.pipeline.snapshot())[0]

        def add(modifier):
            self.pipeline.modifiers.append(modifier)
            self._apply_suggestions(modifier)
            self.panel.statuses = []
            self.panel.refresh(select=len(self.pipeline.modifiers) - 1)
            self._schedule_evaluation()
            return modifier

        return {"np": np, "snow": snow, "M": M, "Frame": Frame, "window": self, "pipeline": self.pipeline,
                "source": self.pipeline.source, "frame": self.output, "evaluate": evaluate,
                "goto": lambda i: self.anim.slider.setValue(int(i)), "show": self.viewport.show_frame,
                "picks": lambda: self.viewport.picks, "add": add}

    def optimade_dialog(self):
        from snow.gui.app.optimade_dialog import OptimadeDialog
        OptimadeDialog(self).exec()

    def structure_map_dialog(self):
        from snow.gui.app.structure_map import show_structure_map
        show_structure_map(self)

    def diffusion_dialog(self):
        from snow.gui.app.diffusion_dialog import diffusion_dialog
        diffusion_dialog(self)

    def thermal_dialog(self):
        from snow.gui.app.thermal_dialog import thermal_conductivity_dialog
        thermal_conductivity_dialog(self)

    def blender_dialog(self):
        from snow.gui.app.blender_dialog import blender_dialog
        blender_dialog(self)

    def pipeline_report_dialog(self):
        from snow.gui.app.report_dialog import pipeline_report_dialog
        pipeline_report_dialog(self)

    def command_palette(self):
        from snow.gui.app.command_palette import show_palette
        show_palette(self)

    def _ensure_console(self):
        if self.console is None:
            self.console = make_console(self._console_namespace)
            self.console_dock.setWidget(self.console)
        return self.console

    def show_console(self):
        inspector = self.docks["Data inspector"]
        if not self.console_dock.isVisible() and not self.console_dock.isFloating() and \
                self.dockWidgetArea(inspector) == self.dockWidgetArea(self.console_dock) and \
                self.console_dock not in self.tabifiedDockWidgets(inspector):
            self.tabifyDockWidget(inspector, self.console_dock)
        self.console_dock.show()
        self.console_dock.raise_()
        self._ensure_console()
        self.console.setFocus()
        if hasattr(self.console, "input"):
            self.console.input.setFocus()

    # --- viewport context menu -------------------------------------------------------------------

    def build_viewport_menu(self, index, point):
        """Right-click menu of the viewport for the atom `index` (-1: empty space at world `point`)."""
        from PySide6.QtGui import QActionGroup
        from PySide6.QtWidgets import QMenu
        from snow.gui.core.geometry import ROTATION_CENTERS
        menu = QMenu(self)
        frame = self.output
        vp = self.viewport
        disp = self.display
        if frame is not None and 0 <= index < frame.n_atoms:
            pos = np.array(frame.positions[index], float)
            extra = "".join(f" · {k} {_fmt_value(frame.properties[k][index])}" for k in ("CN", "CNA pattern")
                            if k in frame.properties)
            head = menu.addAction(f"Atom {index} — {frame.elements[index]}{extra}")
            head.setEnabled(False)
            menu.addAction(icons.icon("refresh"), "Rotate around this atom (follows it)",
                           lambda: disp.set_rotation_center("atom", atom=index))
            menu.addAction("Center the view on this atom (once)",
                           lambda: disp.set_rotation_center("point", point=pos))
            menu.addAction(icons.icon("fit"), "Zoom to this atom",
                           lambda: (vp.zoom_to([pos], margin=4.0), vp.set_focal_point(pos, animate=False)))
            menu.addSeparator()
            picked = index in vp.picks
            menu.addAction("Pick only this atom", lambda: vp.set_picks([index]))
            menu.addAction("Remove from the picks" if picked else "Add to the picks",
                           lambda: vp.set_picks([i for i in vp.picks if i != index] if picked
                                                else vp.picks + [index]))
            menu.addAction("Select this atom (Selection property)",
                           lambda: (vp.set_picks([index]), self.select_picked()))
            menu.addAction(icons.icon("copy"), "Copy its coordinates",
                           lambda: QApplication.clipboard().setText(" ".join(f"{x:.6f}" for x in pos)))
            menu.addAction(icons.icon("trash"), "Delete this atom",
                           lambda: (vp.set_picks([index]), self.delete_picked()))
        elif point is not None:
            p = np.asarray(point, float)
            menu.addAction(icons.icon("refresh"), "Rotate around this point",
                           lambda: disp.set_rotation_center("point", point=p))
        menu.addSeparator()
        sub = menu.addMenu("Rotation center")
        group = QActionGroup(sub)
        current = vp.settings.rotation_center
        has_sel = frame is not None and "Selection" in frame.properties and \
            bool(np.asarray(frame.properties["Selection"]).astype(bool).any())
        available = {"selection": has_sel, "picked": bool(vp.picks),
                     "cell": frame is not None and frame.box is not None, "atom": current == "atom",
                     "point": current == "point"}
        for key, text in ROTATION_CENTERS.items():
            if key == "atom":
                text = f"Atom {vp.settings.rotation_atom}"
            a = sub.addAction(text, lambda k=key: disp.set_rotation_center(k))
            a.setCheckable(True)
            a.setChecked(key == current)
            a.setEnabled(available.get(key, True))
            group.addAction(a)
        sub.addSeparator()
        marker = sub.addAction("Show the rotation center",
                               lambda: disp.set_rotation_center(vp.settings.rotation_center,
                                                                marker=not vp.settings.center_marker))
        marker.setCheckable(True)
        marker.setChecked(vp.settings.center_marker)
        view = menu.addMenu("View")
        view.addAction(icons.icon("fit"), "Zoom all", vp.zoom_all)
        if has_sel:
            sel = np.asarray(frame.properties["Selection"]).astype(bool)
            view.addAction("Zoom to the selected atoms", lambda: vp.zoom_to(frame.positions[sel]))
        if vp.picks and frame is not None:
            view.addAction("Zoom to the picked atoms", lambda: vp.zoom_to(frame.positions[vp.picks]))
        view.addSeparator()
        for text, d in (("Along +x", "+x"), ("Along -x", "-x"), ("Along +y", "+y"), ("Along -y", "-y"),
                        ("Along +z", "+z"), ("Along -z", "-z"), ("Isometric", "iso")):
            view.addAction(text, lambda d=d: vp.view(d))
        view.addSeparator()
        ortho = view.addAction("Orthographic projection", lambda: disp.parallel.toggle())
        ortho.setCheckable(True)
        ortho.setChecked(vp.settings.parallel_projection)
        return menu

    def viewport_context_menu(self, index, point):
        from PySide6.QtGui import QCursor
        self.build_viewport_menu(index, point).exec(QCursor.pos())

    # --- picking -------------------------------------------------------------------------------

    def _on_atom_picked(self, index):
        self._picked = index
        if index < 0:
            self.pick_label.setText("")
            return
        self._describe_atom(index)
        self.inspector.select_atom(index)

    def _on_row_selected(self, index):
        self._picked = index
        self.viewport.set_picked(index)
        self._describe_atom(index)

    def _describe_atom(self, i):
        f = self.output
        if f is None or i >= f.n_atoms:
            return
        parts = [f"Atom {i}: {f.elements[i]}", "pos (" + ", ".join(f"{x:.3f}" for x in f.positions[i]) + ")"]
        for k, v in f.properties.items():
            v = np.asarray(v)
            if k != "Color" and v.ndim == 1 and v.dtype.kind in "biuf":
                parts.append(f"{k}={v[i]:.4g}")
            elif v.ndim == 1 and v.dtype.kind == "U":
                parts.append(f"{k}={v[i]}")
        self.pick_label.setText("   ".join(parts))

    # --- time series ---------------------------------------------------------------------------

    def compute_time_series(self):
        if self.pipeline.source is None:
            return
        frames = range(0, self.pipeline.n_frames, self.inspector.ts_every.value())
        self.inspector.time_series_started(len(frames))
        self.series.start(frames)

    def _on_series_done(self, frames, attrs):
        self.inspector.set_time_series(frames, attrs)
        self.statusBar().showMessage("Time series computed", 5000)

    def _on_series_failed(self, message):
        self.inspector.time_series_failed()
        if message != "cancelled":
            QMessageBox.critical(self, "Time series failed", message)

    # --- misc ----------------------------------------------------------------------------------

    def install_launcher(self):
        from snow.gui import desktop
        if desktop.installed() and QMessageBox.question(
                self, "Application launcher", "pySNOW is already in the application menu. Install it again (e.g. "
                "for this Python environment), or remove it?", QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            if QMessageBox.question(self, "Application launcher", "Remove the launcher and the icons?") == \
                    QMessageBox.Yes:
                desktop.uninstall(log=lambda m: self.statusBar().showMessage(m, 8000))
            return
        lines = []
        try:
            desktop.install(log=lines.append)
        except Exception as err:
            QMessageBox.critical(self, "Application launcher", f"{type(err).__name__}: {err}")
            return
        QMessageBox.information(self, "Application launcher", "\n".join(lines) + "\n\nStart pySNOW from the "
                                "launcher (or restart it) to see its icon in the dock and Alt+Tab.")

    def show_expression_help(self):
        QMessageBox.information(self, "Expression syntax", (
            "Expressions are evaluated for every atom with numpy.\n\n"
            "Names: Element, X, Y, Z, Index, N and every per-atom property; spaces and symbols in property "
            "names become '_' (e.g. 'CNA pattern' → CNA_pattern, 'Strain (%)' → Strain____).\n\n"
            "Operators: + - * / ** < <= > >= == != and or not, chained comparisons (1 < CN < 9).\n"
            "Functions: abs sqrt exp log sin cos where minimum maximum clip isin …\n\n"
            "Examples:\n  CN < 9 and Element == \"Au\"\n  sqrt(X**2 + Y**2) < 5\n  isin(CNA_pattern, [3, 5, 13])"))

    def show_about(self):
        QMessageBox.about(self, "About pySNOW GUI", (
            "<b>pySNOW</b> — a Python Suite for the NanO-World<br><br>"
            "Graphical interface to build and apply analysis pipelines of pySNOW descriptors on atomistic "
            "structures and trajectories.<br><br>"
            "<a href='https://nanomlms.github.io/pySNOW_Docs/'>Documentation</a>"))

    def components_dialog(self, preselect=()):
        from snow.gui.app.components_dialog import open_installer
        if isinstance(preselect, bool):        # the 'checked' argument of a menu action
            preselect = ()
        open_installer(self, preselect)

    def batch_dialog(self, paths=()):
        from snow.gui.app.batch_dialog import BatchDialog
        dialog = BatchDialog(self, paths)
        dialog.show()
        self._batch = dialog

    # --- full screen, maximized panels and pop-out tabs -------------------------------------------

    def _setup_inspector_tabs(self):
        ins = self.inspector
        self._core_tabs = {ins.widget(i) for i in range(ins.count())}
        ins.setTabsClosable(True)
        ins.setMovable(True)
        ins.tabBar().setElideMode(Qt.ElideRight)
        ins.setUsesScrollButtons(True)
        from PySide6.QtWidgets import QTabBar
        for i in range(ins.count()):           # the standard tabs cannot be closed
            ins.tabBar().setTabButton(i, QTabBar.RightSide, None)
            ins.tabBar().setTabButton(i, QTabBar.LeftSide, None)
        ins.tabCloseRequested.connect(self._close_inspector_tab)
        ins.tabBarDoubleClicked.connect(lambda _i: self.toggle_maximize_inspector())
        corner = QWidget()
        row = QHBoxLayout(corner)
        row.setContentsMargins(0, 0, 4, 0)
        row.setSpacing(2)
        self._corner_buttons = []
        for name, tip, slot in (("popout", "Open this tab in its own window (full screen with F11) — Ctrl+Shift+F11",
                                 self.pop_out_tab),
                                ("maximize", "Maximize the data inspector over the window (Ctrl+F11; double click a "
                                             "tab)", self.toggle_maximize_inspector)):
            b = QToolButton()
            b.setIcon(icons.icon(name))
            b.setProperty("icon_name", name)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(slot)
            row.addWidget(b)
            self._corner_buttons.append(b)
        ins.setCornerWidget(corner, Qt.TopRightCorner)
        self._popouts = []
        self._maximized = None

    def _close_inspector_tab(self, index):
        ins = self.inspector
        widget = ins.widget(index)
        if widget in self._core_tabs:
            return
        if widget is self.live_panel and self.live_process is not None and self.live_process.running:
            self.statusBar().showMessage("The run is still going: stop it in its panel before closing", 6000)
            return
        ins.removeTab(index)
        tabs = getattr(self, "_results_tabs", {})
        for key in [k for k, v in tabs.items() if v is widget]:
            del tabs[key]

    def pop_out_tab(self, index=None):
        """Show an inspector tab in its own window (closing it puts the tab back)."""
        from snow.gui.app.popout import PopOutWindow
        ins = self.inspector
        index = ins.currentIndex() if index is None or index is False else index
        if index < 0:
            return
        widget, title, icon = ins.widget(index), ins.tabText(index), ins.tabIcon(index)
        ins.removeTab(index)
        win = PopOutWindow(widget, title, self)
        win._origin = (index, title, icon)
        win.closed.connect(self._return_tab)
        self._popouts.append(win)
        win.show()
        return win

    def _return_tab(self, win):
        if win not in self._popouts or win.content is None:
            return
        self._popouts.remove(win)
        index, title, icon = win._origin
        widget = win.take()
        index = min(index, self.inspector.count())
        self.inspector.insertTab(index, widget, icon, title)
        if widget in self._core_tabs:
            from PySide6.QtWidgets import QTabBar
            self.inspector.tabBar().setTabButton(index, QTabBar.RightSide, None)
        self.inspector.setCurrentIndex(index)

    def _maximize(self, keep):
        """Show only the docks in `keep` (and not the viewer if keep is not empty); call again to restore."""
        if self._maximized is not None:
            state, central_visible = self._maximized
            self._maximized = None
            self.centralWidget().setVisible(central_visible)
            self.restoreState(state, LAYOUT_VERSION)
            self.statusBar().showMessage("Layout restored", 2000)
            return False
        self._maximized = (self.saveState(LAYOUT_VERSION), self.centralWidget().isVisible())
        for name, dock in self.docks.items():
            if name in keep:
                dock.setFloating(False)
                dock.show()
                dock.raise_()
            else:
                dock.hide()
        self.centralWidget().setVisible(not keep)
        self.statusBar().showMessage("Maximized: press the same shortcut again to restore", 4000)
        return True

    def _update_dock_titles(self):
        """No title bar for docks shown as tabs (the tab names them) or in compact mode; floating docks keep it."""
        compact = getattr(self, "compact_action", None) is not None and self.compact_action.isChecked()
        for dock in self.docks.values():
            if dock is self.docks["Data inspector"]:      # keeps its collapsible title bar
                continue
            tabbed = any(d.isVisible() for d in self.tabifiedDockWidgets(dock))
            hide = not dock.isFloating() and (tabbed or compact)
            current = dock.titleBarWidget()
            if hide and current is None:
                empty = QWidget()
                empty.setFixedHeight(0)
                dock.setTitleBarWidget(empty)
            elif not hide and current is not None:
                dock.setTitleBarWidget(None)

    def set_inspector_collapsed(self, collapsed):
        """Minimize the data inspector / results dock to its title bar (▲ shows it again); remembered."""
        dock = self.docks["Data inspector"]
        collapsed = bool(collapsed)
        if collapsed and self.inspector.isVisible() and self.inspector.height() > 40:
            self._inspector_height = self.inspector.height() + self.inspector_title.sizeHint().height()
        self.inspector_title.set_collapsed(collapsed)
        self.inspector.setVisible(not collapsed)
        if collapsed:
            dock.setMaximumHeight(self.inspector_title.sizeHint().height() + 2)
        else:
            dock.setMaximumHeight(16777215)
            dock.show()
            QTimer.singleShot(0, lambda: self.resizeDocks([dock], [max(200, self._inspector_height)], Qt.Vertical))
        self.settings_store.setValue(INSPECTOR_COLLAPSED_KEY, collapsed)

    def _inspector_tab_shown(self, index):
        """A results/run panel was shown while the inspector is minimized: say so in its title bar."""
        if index < 0 or not self.inspector_title.collapsed:
            return
        name = self.inspector.tabText(index)
        if name not in self._fixed_inspector_tabs:
            self.inspector_title.set_note(f"{name} ready — ▲ to show")

    def toggle_maximize_inspector(self):
        if self._maximized is not None:
            result = self._maximize(())
            if getattr(self, "_collapsed_before_maximize", False):    # back to minimized, as before
                self.set_inspector_collapsed(True)
            self._collapsed_before_maximize = False
            return result
        self._collapsed_before_maximize = self.inspector_title.collapsed
        if self.inspector_title.collapsed:
            self.set_inspector_collapsed(False)
        return self._maximize(("Data inspector",))

    def toggle_maximize_viewport(self):
        return self._maximize(())          # all panels hidden (or restored)

    def toggle_turntable(self, on=None):
        """Continuous rotation of the view (on: True/False; None toggles)."""
        running = hasattr(self, "_turntable_timer") and self._turntable_timer.isActive()
        on = (not running) if on is None else bool(on)
        if not hasattr(self, "_turntable_timer"):
            self._turntable_timer = QTimer(self)
            self._turntable_timer.setInterval(30)
            self._turntable_timer.timeout.connect(self._turntable_step)
        self.turntable_action.setChecked(on)
        if on:
            self._turntable_timer.start()
        else:
            self._turntable_timer.stop()

    def _turntable_step(self):
        cam = self.viewport.plotter.camera
        cam.Azimuth(1.0)                 # around the view up through the focal point (the rotation center)
        self.viewport.plotter.render()

    def toggle_full_screen(self):
        if self.isFullScreen():
            self.showMaximized() if getattr(self, "_was_maximized", False) else self.showNormal()
        else:
            self._was_maximized = self.isMaximized()
            self.showFullScreen()

    # --- layout --------------------------------------------------------------------------------

    def restore_layout(self):
        """Window geometry, dock placement, compact mode and font size of the last session."""
        st = self.settings_store
        geometry, state = st.value("layout/geometry"), st.value("layout/state")
        if geometry is not None:
            self.restoreGeometry(geometry)
        if state is not None:
            self.restoreState(state, LAYOUT_VERSION)
        self.console_dock.setVisible(False)          # never start the console by itself
        self.set_inspector_collapsed(str(st.value(INSPECTOR_COLLAPSED_KEY, "true")).lower() == "true")
        compact = str(st.value("layout/compact", "false")).lower() == "true"
        self.compact_action.setChecked(compact)
        self.set_compact(compact)
        delta = float(st.value(FONT_KEY, DEFAULT_FONT_OFFSET))
        if delta:
            self.change_font_size(delta, absolute=True)

    def save_layout(self):
        if self._maximized is not None:          # save the normal layout, not the maximized one
            self._maximize(())
        st = self.settings_store
        st.setValue("layout/geometry", self.saveGeometry())
        st.setValue("layout/state", self.saveState(LAYOUT_VERSION))
        st.setValue("layout/compact", self.compact_action.isChecked())

    def reset_layout(self):
        self._maximized = None
        self.centralWidget().show()
        self.restoreState(self._default_layout, LAYOUT_VERSION)
        for name, dock in self.docks.items():
            dock.setFloating(False)
            dock.setVisible(name != "Python console")
        self.docks["Pipeline"].raise_()
        self.docks["Data inspector"].raise_()
        self.resizeDocks([self.docks["Pipeline"]], [380], Qt.Horizontal)
        self.resizeDocks([self.docks["Data inspector"]], [300], Qt.Vertical)
        self.set_inspector_collapsed(True)

    def set_compact(self, on):
        on = bool(on)
        self.toolbar.setIconSize(QSize(15, 15) if on else QSize(18, 18))
        self.toolbar.setToolButtonStyle(Qt.ToolButtonIconOnly if on else Qt.ToolButtonTextBesideIcon)
        margins = 1 if on else 4
        self.panel.layout().setContentsMargins(margins, margins, margins, margins)
        for child in self.panel.findChildren(QLabel):
            if child.text() == "Modifiers are applied from top to bottom":
                child.setVisible(not on)
        self.settings_store.setValue("layout/compact", on)
        self._update_dock_titles()

    def change_font_size(self, step, absolute=False):
        """Interface font: step +1/-1 point, 0 resets (to the default, a point below the system font); absolute:
        set the offset from the system font."""
        app = QApplication.instance()
        if app.property("snow_base_font_size") is None:      # the system font, before any offset (once per app)
            app.setProperty("snow_base_font_size", app.font().pointSizeF())
        self._base_font_size = float(app.property("snow_base_font_size"))
        current = float(self.settings_store.value(FONT_KEY, DEFAULT_FONT_OFFSET))
        delta = step if absolute else (DEFAULT_FONT_OFFSET if step == 0 else max(-4, min(10, current + step)))
        font = app.font()
        font.setPointSizeF(max(6.0, self._base_font_size + delta))
        app.setFont(font)                 # propagated to the widgets without a font of their own
        self.settings_store.setValue(FONT_KEY, delta)
        if not absolute:
            self.statusBar().showMessage(f"Interface font {font.pointSizeF():g} pt", 3000)

    # --- start page and drag & drop -------------------------------------------------------------

    def show_start_page(self):
        self.welcome.set_recent(self._recent())
        self.welcome.set_back_visible(self.pipeline.source is not None)
        self.stack.setCurrentIndex(0)
        self.welcome.show()
        self.welcome.raise_()

    def _welcome_action(self, key):
        if key == "back":
            self.stack.setCurrentIndex(1)
        elif key == "open":
            self.open_dialog()
        elif key == "session":
            self.open_session_dialog()
        elif key == "database":
            self.database_dialog()
        elif key == "build":
            from PySide6.QtGui import QCursor
            self.build_menu.exec(QCursor.pos())
        elif key == "palette":
            self.command_palette()
        elif key == "install":
            self.components_dialog()

    def open_example(self, k):
        from snow.gui.app.welcome import EXAMPLES
        from PySide6.QtWidgets import QApplication
        name, _desc, file_name, make, template = EXAMPLES[k]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if make is None:        # downloaded example
                from snow.porous import databases
                path = os.path.join(databases.download_dir(), "COD_2300380.cif")
                if not os.path.exists(path):
                    path = databases.download({"source": "COD", "id": "2300380", "name": "HKUST-1",
                                               "database": "COD"})
            else:
                path = save_built(make(), file_name)
        except Exception as err:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Example", f"Cannot build '{name}':\n{type(err).__name__}: {err}")
            return
        QApplication.restoreOverrideCursor()
        if self.open_file(path) and template and not self.pipeline.modifiers:
            self.load_template(template)

    @staticmethod
    def classify_drop(path):
        """What a dropped path is: 'folder', 'session', 'pipeline', 'results' or 'structure'."""
        if os.path.isdir(path):
            return "folder"
        low = path.lower()
        if low.endswith(".snow"):
            return "session"
        if low.endswith(".json"):
            try:
                with open(path) as f:
                    data = json.load(f)
            except (OSError, ValueError):
                return "structure"
            if isinstance(data, dict):
                if "pysnow_results" in data:
                    return "results"
                if "snow_gui_pipeline" in data:
                    return "pipeline"
                if "pipeline" in data and "camera" in data:
                    return "session"
        return "structure"

    def _drop_paths(self, event):
        return [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]

    def dragEnterEvent(self, event):
        paths = self._drop_paths(event)
        if not paths:
            return
        event.acceptProposedAction()
        kinds = [self.classify_drop(p) for p in paths]
        if len(paths) > 1 or kinds[0] == "folder":
            text = (f"Drop {len(paths)} items: open the first structure, or batch-process all of them with the "
                    "current pipeline" if len(paths) > 1 else
                    f"Drop the folder {os.path.basename(paths[0])}: batch-process its structures")
        else:
            verb = {"session": "Open the session", "pipeline": "Load the pipeline", "results": "Show the results",
                    "structure": "Open"}[kinds[0]]
            text = f"{verb}\n{os.path.basename(paths[0])}"
        t = theme.current()
        self.drop_overlay.setText(text)
        self.drop_overlay.setStyleSheet(f"background: rgba(20, 30, 50, 170); color: white; font-size: 16pt; "
                                        f"border: 3px dashed {t.accent}; border-radius: 16px; padding: 30px;")
        self.drop_overlay.setGeometry(self.stack.rect().adjusted(30, 30, -30, -30))
        self.drop_overlay.raise_()
        self.drop_overlay.show()

    def dragLeaveEvent(self, event):
        self.drop_overlay.hide()

    def dropEvent(self, event):
        self.drop_overlay.hide()
        paths = self._drop_paths(event)
        if not paths:
            return
        event.acceptProposedAction()
        self.open_paths(paths)

    def open_paths(self, paths):
        """Open dropped (or command line) paths by kind; several structures or a folder: batch processing."""
        kinds = [self.classify_drop(p) for p in paths]
        structures = [p for p, k in zip(paths, kinds) if k == "structure"]
        if len(paths) == 1 and kinds[0] != "folder":
            path, kind = paths[0], kinds[0]
            if kind == "session":
                return self.open_session(path)
            if kind == "pipeline":
                return self.load_pipeline(path)
            if kind == "results":
                return self.show_results(path)
            return self.open_file(path)
        for p, k in zip(paths, kinds):        # pipelines and sessions first, then the data
            if k == "pipeline":
                self.load_pipeline(p)
            elif k == "session":
                self.open_session(p)
            elif k == "results":
                self.show_results(p)
        folders = [p for p, k in zip(paths, kinds) if k == "folder"]
        if structures or folders:
            box = QMessageBox(self)
            box.setWindowTitle("Several structures")
            box.setText(f"{len(structures)} file(s)" + (f" and {len(folders)} folder(s)" if folders else "") +
                        " dropped.")
            batch = box.addButton("Batch-process with the current pipeline…", QMessageBox.AcceptRole)
            first = box.addButton("Open the first one", QMessageBox.ActionRole) if structures else None
            box.addButton(QMessageBox.Cancel)
            box.exec()
            if box.clickedButton() is batch:
                self.batch_dialog(structures + folders)
            elif first is not None and box.clickedButton() is first:
                self.open_file(structures[0])
        return True

    def closeEvent(self, event):
        if self.live_process is not None and self.live_process.running:
            answer = QMessageBox.question(self, "A simulation is running", "A simulation started from pySNOW is "
                                          "still running. Kill it and quit?")
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.live_process.kill()
        self._live_timer.stop()
        self.anim.play.setChecked(False)
        self.series.cancel()
        self.evaluator.wait()
        self.series.wait()
        self.save_layout()
        self._title_timer.stop()
        for dock in self.docks.values():
            for signal in (dock.dockLocationChanged, dock.topLevelChanged, dock.visibilityChanged):
                try:
                    signal.disconnect()
                except (RuntimeError, TypeError):
                    pass
        for win in list(self._popouts):
            win.close()
        for view in list(self.view_area.extras):
            view.viewport.close()
        self.viewport.close()
        super().closeEvent(event)
