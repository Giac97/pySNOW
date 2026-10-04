"""Additional viewports next to the main one: other directions of the same structure (optionally following the zoom
and centre of the main camera), or another file analysed with the same pipeline, for comparisons."""

import os

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from snow.gui.app import icons
from snow.gui.app.viewport import Viewport

DIRECTIONS = ["+z", "+x", "+y", "iso", "-x", "-y", "-z", "free"]


class ExtraView(QWidget):
    def __init__(self, window, direction="+z", parent=None):
        super().__init__(parent)
        self.window = window
        self.pipeline = None          # own pipeline for another file
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 0, 4, 0)
        self.direction = QComboBox()
        self.direction.addItems(DIRECTIONS)
        self.direction.setCurrentText(direction)
        self.direction.setToolTip("Viewing direction (free: rotate with the mouse)")
        self.follow = QCheckBox("follow zoom")
        self.follow.setChecked(True)
        self.follow.setToolTip("Same centre and zoom as the main viewport")
        self.source = QComboBox()
        self.source.addItems(["main pipeline", "other file…"])
        self.source.setToolTip("Show another structure analysed with the same pipeline (e.g. to compare)")
        self.label = QLabel()
        self.label.setProperty("muted", True)
        close = QToolButton()
        close.setIcon(icons.icon("close"))
        close.setToolTip("Close this view")
        close.clicked.connect(lambda: window.remove_extra_view(self))
        for w in (self.direction, self.follow, self.source):
            bar.addWidget(w)
        bar.addWidget(self.label, 1)
        bar.addWidget(close)
        layout.addLayout(bar)
        self.viewport = Viewport()
        self.viewport.set_settings(window.viewport.settings)
        layout.addWidget(self.viewport, 1)
        self.direction.currentTextChanged.connect(lambda _t: self.apply_direction())
        self.follow.toggled.connect(lambda _on: self.sync_camera())
        self.source.activated.connect(self._source_chosen)
        self._initialized = False

    # --- content -------------------------------------------------------------------------------

    def _source_chosen(self, index):
        if index == 0:
            self.pipeline = None
            self.label.setText("")
            self.window._refresh_extra_views()
            return
        from snow.gui.core.io import FILE_FILTER, open_source
        from snow.gui.core.pipeline import Pipeline
        path, _ = QFileDialog.getOpenFileName(self, "Structure to compare", self.window._last_dir(), FILE_FILTER)
        if not path:
            self.source.setCurrentIndex(0 if self.pipeline is None else 1)
            return
        try:
            self.pipeline = Pipeline(open_source(path), [m.clone() for m in self.window.pipeline.modifiers])
        except Exception as err:
            self.label.setText(f"⚠ {err}")
            return
        self.label.setText(os.path.basename(path))
        self.label.setToolTip(path)
        self.window._refresh_extra_views()

    def show(self, frame, index):
        """Show the main frame, or the corresponding frame of the other file."""
        if self.pipeline is not None:
            self.pipeline.modifiers = [m.clone() for m in self.window.pipeline.modifiers]
            i = min(index, self.pipeline.n_frames - 1)
            try:
                frame, _ = self.pipeline.evaluate(i, self.pipeline.snapshot())
            except Exception as err:
                self.label.setText(f"⚠ {err}")
                return
        self.viewport.annotations = self.window.viewport.annotations
        self.viewport.show_frame(frame, reset_camera=not self._initialized)
        if not self._initialized:
            self._initialized = True
            self.apply_direction()

    # --- camera --------------------------------------------------------------------------------

    def apply_direction(self):
        d = self.direction.currentText()
        if d != "free" and self.viewport.frame is not None:
            self.viewport.view(d)
        self.sync_camera()

    def sync_camera(self):
        """Centre and zoom of the main camera, own direction."""
        if not self.follow.isChecked() or self.viewport.frame is None:
            return
        main = self.window.viewport.plotter.camera
        cam = self.viewport.plotter.camera
        focal = np.array(main.GetFocalPoint())
        distance = np.linalg.norm(np.array(main.GetPosition()) - focal)
        direction = np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
        norm = np.linalg.norm(direction)
        if norm == 0:
            return
        cam.SetFocalPoint(*focal)
        cam.SetPosition(*(focal + direction / norm * distance))
        cam.SetViewAngle(main.GetViewAngle())
        cam.SetParallelScale(main.GetParallelScale())
        self.viewport.plotter.renderer.ResetCameraClippingRange()
        self.viewport.plotter.render()


class ViewArea(QWidget):
    """The main viewport and the extra views in a grid (layouts: single, two side by side, two stacked, 2×2)."""

    def __init__(self, window, main_viewport):
        super().__init__()
        from PySide6.QtWidgets import QGridLayout
        self.window = window
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
        self.main = main_viewport
        self.extras = []
        self.layout_name = "single"
        self.grid.addWidget(main_viewport, 0, 0)
        self._sync_timer = QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.setInterval(15)
        self._sync_timer.timeout.connect(self._sync_all)
        main_viewport.plotter.renderer.AddObserver("EndEvent", lambda *_: self._sync_timer.start()
                                                   if self.extras else None)

    def _sync_all(self):
        for v in self.extras:
            v.sync_camera()

    def set_layout(self, name):
        wanted = {"single": 0, "two side by side": 1, "two stacked": 1, "four": 3}[name]
        while len(self.extras) > wanted:
            self.remove(self.extras[-1], relayout=False)
        defaults = ["+z", "+x", "iso"]
        while len(self.extras) < wanted:
            view = ExtraView(self.window, defaults[len(self.extras) % 3])
            self.extras.append(view)
        self.layout_name = name
        self._relayout()
        self.window._refresh_extra_views()

    def remove(self, view, relayout=True):
        if view in self.extras:
            self.extras.remove(view)
            self.grid.removeWidget(view)
            view.viewport.close()
            view.setParent(None)
            view.deleteLater()
        if relayout:
            self.layout_name = {0: "single", 1: self.layout_name if self.layout_name.startswith("two")
                                else "two side by side"}.get(len(self.extras), "four")
            self._relayout()

    def _relayout(self):
        for w in [self.main] + self.extras:
            self.grid.removeWidget(w)
        if self.layout_name == "two stacked":
            positions = [(0, 0), (1, 0)]
        else:
            positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for w, (r, c) in zip([self.main] + self.extras, positions):
            self.grid.addWidget(w, r, c)
        for k in range(2):
            self.grid.setRowStretch(k, 1 if k == 0 or len(self.extras) > 1 or self.layout_name == "two stacked"
                                    else 0)
            self.grid.setColumnStretch(k, 1 if k == 0 or self.layout_name != "two stacked" and self.extras else 0)
