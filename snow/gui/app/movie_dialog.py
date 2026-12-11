"""Export a movie of the trajectory: viewport screenshots or POV-Ray / Tachyon frames, with a fixed camera, an orbit
around the rotation center or a camera path through keyframes.

Tabs: frames and camera (playback with interpolated sub-frames, time remapping, loops, holds), renderer (the
controls of the render dialog, test frame with a time estimate), effects (motion blur, depth of field, atom trails,
stereoscopic 3D, animated modifier parameters), overlays (text with frame attributes, plot inset, progress bar,
title card, fades) and output (encoders and quality, frames kept on disk to resume or re-encode).
The building blocks are in snow.gui.core.movie (encoding) and snow.gui.core.movie_fx (effects)."""

import json
import os
import shutil
import tempfile
import time

import numpy as np
from PySide6.QtCore import QRectF, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QMessageBox, QProgressDialog, QPushButton, QScrollArea,
                               QSpinBox, QTableWidget, QTabWidget, QVBoxLayout, QWidget)

from snow.gui.app import icons
from snow.gui.core import camera_path, movie, movie_fx

DEFAULT_OVERLAY = "Frame {Frame}"
POSITIONS = ["top left", "top right", "bottom left", "bottom right"]


def draw_overlay(png_path, text, position="top left", size=0.035, color="#ffffff"):
    """Write `text` (several lines allowed) on the image, with a translucent backing for legibility."""
    if not text.strip():
        return
    image = QImage(png_path)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.TextAntialiasing)
    font = QFont()
    font.setPixelSize(max(10, int(size * image.height())))
    painter.setFont(font)
    metrics = painter.fontMetrics()
    lines = text.splitlines()
    width = max(metrics.horizontalAdvance(line) for line in lines)
    height = metrics.height() * len(lines)
    pad = int(0.4 * metrics.height())
    x = pad * 2 if "left" in position else image.width() - width - 3 * pad
    y = pad * 2 if "top" in position else image.height() - height - 3 * pad
    back = QColor(0, 0, 0, 110) if QColor(color).lightness() > 128 else QColor(255, 255, 255, 140)
    painter.fillRect(QRectF(x - pad, y - pad, width + 2 * pad, height + 2 * pad), back)
    painter.setPen(QPen(QColor(color)))
    for k, line in enumerate(lines):
        painter.drawText(x, y + metrics.ascent() + k * metrics.height(), line)
    painter.end()
    image.save(png_path)


def _bool(value):
    return value in (True, "true", "1", 1)


def _row_widget(layout):
    """A widget holding a row layout (form rows that can be hidden)."""
    widget = QWidget()
    layout.setContentsMargins(0, 0, 0, 0)
    widget.setLayout(layout)
    return widget


def _row(*widgets, stretch=True):
    row = QHBoxLayout()
    for w in widgets:
        row.addWidget(QLabel(w) if isinstance(w, str) else w)
    if stretch:
        row.addStretch(1)
    return _row_widget(row)


def _spin(lo, hi, value, suffix="", decimals=None, step=None, tip=""):
    box = QDoubleSpinBox() if decimals is not None else QSpinBox()
    if decimals is not None:
        box.setDecimals(decimals)
    box.setRange(lo, hi)
    if step is not None:
        box.setSingleStep(step)
    box.setValue(value)
    if suffix:
        box.setSuffix(suffix)
    if tip:
        box.setToolTip(tip)
    return box


def _page():
    """Scrollable tab page with a form."""
    inner = QWidget()
    form = QFormLayout(inner)
    form.setRowWrapPolicy(QFormLayout.DontWrapRows)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(inner)
    return scroll, form


class MovieDialog(QDialog):
    """Frames are evaluated with the current pipeline, drawn with the current camera and display settings."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.setWindowTitle("Export movie")
        self.store = QSettings("pySNOW", "snow-gui")
        self.resize(760, 720)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._test_seconds = None
        self._extras = {}           # optional extras: key -> checkable group (all off when the dialog opens)

        page, form = _page()
        self._build_frames(form)
        self._build_camera(form)
        self.tabs.addTab(page, icons.icon("play"), "Frames && camera")
        page, form = _page()
        self._build_renderer(form)
        self.tabs.addTab(page, icons.icon("render"), "Renderer")
        page, form = _page()
        self._build_effects(form)
        self.tabs.addTab(page, icons.icon("atom"), "Effects && 3D")
        page, form = _page()
        self._build_overlays(form)
        self.tabs.addTab(page, icons.icon("chart"), "Overlays")
        page, form = _page()
        self._build_output(form)
        self.tabs.addTab(page, icons.icon("save"), "Output")

        bar = QHBoxLayout()
        self.extras_label = QLabel()
        self.extras_label.setTextFormat(Qt.RichText)
        self.extras_label.setWordWrap(True)
        self.all_off = QPushButton("All extras off")
        self.all_off.setToolTip("Switch off every effect and overlay: a plain render of the current view")
        self.all_off.clicked.connect(lambda: self._set_extras([]))
        self.restore_extras = QPushButton("Restore last extras")
        self.restore_extras.clicked.connect(lambda: self._set_extras(self._last_extras()))
        bar.addWidget(self.extras_label, 1)
        bar.addWidget(self.all_off)
        bar.addWidget(self.restore_extras)
        layout.addLayout(bar)
        test = QHBoxLayout()
        self.test_button = QPushButton(icons.icon("render"), "Test frame")
        self.test_button.setToolTip("Render one image with all the settings (at the current trajectory frame): "
                                    "preview and estimated time of the whole movie")
        self.test_button.clicked.connect(self.test_frame)
        self.count = QLabel()
        self.count.setProperty("muted", True)
        self.preview_button = QPushButton(icons.icon("play"), "Preview…")
        self.preview_button.setToolTip("The whole movie at viewport speed and reduced size, with all the extras: "
                                       "scrub and play it before the (slow) export")
        self.preview_button.clicked.connect(self.preview_movie)
        self.test_info = QLabel()
        self.test_info.setWordWrap(True)
        self.test_info.setProperty("muted", True)
        test.addWidget(self.test_button)
        test.addWidget(self.preview_button)
        test.addWidget(self.count)
        test.addWidget(self.test_info, 1)
        layout.addLayout(test)
        self.test_image = QLabel()
        self.test_image.setAlignment(Qt.AlignCenter)
        self.test_image.setVisible(False)
        layout.addWidget(self.test_image)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        export = buttons.addButton("Export", QDialogButtonBox.AcceptRole)
        export.setIcon(icons.icon("play", color="#ffffff"))
        export.setProperty("accent", True)
        background = buttons.addButton("Export in background", QDialogButtonBox.ActionRole)
        background.setIcon(icons.icon("film"))
        background.setToolTip("Render in a separate window and keep working: the export joins the movie queue "
                              "(progress in the status bar)")
        background.clicked.connect(lambda: self.export(background=True))
        buttons.accepted.connect(self.export)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        for w in (self.start, self.stop, self.step, self.duration, self.subframes, self.repeats):
            w.valueChanged.connect(self._update)
        for w in (self.fps, self.hold_start, self.hold_end):
            w.valueChanged.connect(self._update)
        for w in (self.remap, self.loop):
            w.currentTextChanged.connect(self._update)
        self.camera_mode.currentIndexChanged.connect(self._camera_mode_changed)
        self.play_frames.toggled.connect(self._update)
        self.interpolate.toggled.connect(self._update)
        self.format.currentTextChanged.connect(self._format_changed)
        self.overlay.textChanged.connect(self._update)
        self._ready = True              # every widget exists: _update can run (it is connected while building)
        self._camera_mode_changed()
        self._format_changed()
        self._renderer_changed()
        self._extras_changed()

    # --- frames and playback -------------------------------------------------------------------

    def _build_frames(self, form):
        store = self.store
        n = self.window.pipeline.n_frames
        rng = QHBoxLayout()
        self.start = QSpinBox()
        self.stop = QSpinBox()
        self.step = QSpinBox()
        for w in (self.start, self.stop):
            w.setRange(0, max(n - 1, 0))
        self.step.setRange(1, max(n, 1))
        self.stop.setValue(max(n - 1, 0))
        for label, w in (("from", self.start), ("to", self.stop), ("every", self.step)):
            rng.addWidget(QLabel(label))
            rng.addWidget(w)
        rng.addStretch(1)
        form.addRow("Frames", _row_widget(rng))
        self.fps = _spin(0.5, 120, float(store.value("movie/fps", 10)), decimals=2)
        form.addRow("Images per second", self.fps)
        self.interpolate = QCheckBox("Interpolate between frames (smooth slow motion)")
        self.interpolate.setChecked(_bool(store.value("movie/interpolate", False)))
        self.interpolate.setToolTip("Positions (minimum image across periodic boundaries) and colors are "
                                    "interpolated between consecutive trajectory frames")
        self.subframes = _spin(1, 100, int(store.value("movie/subframes", 1)),
                               tip="Images per trajectory frame interval (fixed camera); > 1 slows the motion down")
        form.addRow(self.interpolate)
        form.addRow("Images per frame", self.subframes)
        self.remap = QComboBox()
        self.remap.addItems(list(movie_fx.REMAPS))
        self.remap.setCurrentText(store.value("movie/remap", "linear"))
        self.remap.setToolTip("Time remapping: speed of the trajectory along the movie (ease in-out: slow at both "
                              "ends; slow start/end: speed ramps)")
        form.addRow("Speed", self.remap)
        self.loop = QComboBox()
        self.loop.addItems(movie_fx.LOOPS)
        self.loop.setCurrentText(store.value("movie/loop", "once"))
        self.loop.setToolTip("ping-pong: forward then backward (seamless loops of a reaction or vibration)")
        self.repeats = _spin(1, 100, int(store.value("movie/repeats", 1)), tip="Number of cycles")
        form.addRow("Playback", _row(self.loop, "repeats", self.repeats))
        self.hold_start = _spin(0, 60, float(store.value("movie/hold_start", 0)), " s", 1, 0.5)
        self.hold_end = _spin(0, 60, float(store.value("movie/hold_end", 0)), " s", 1, 0.5)
        form.addRow("Hold", _row("first image", self.hold_start, "last image", self.hold_end))

    # --- camera ------------------------------------------------------------------------------

    CAMERA_MODES = ["Fixed (current view)", "Orbit around the rotation center", "Camera path (keyframes)"]

    def _build_camera(self, form):
        self._form = form
        self.camera_mode = QComboBox()
        self.camera_mode.addItems(self.CAMERA_MODES)
        self.camera_mode.setCurrentIndex(int(self.store.value("movie/camera_mode", 0) or 0))
        self.camera_mode.setToolTip("Fixed: images follow the trajectory frames. Orbit and path: the camera moves "
                                    "for the given duration; the trajectory can play along")
        form.addRow("Camera", self.camera_mode)
        self.orbit_box = QGroupBox("Orbit")
        of = QFormLayout(self.orbit_box)
        self.orbit_degrees = _spin(-3600, 3600, 360, "°", 1)
        of.addRow("Rotation", self.orbit_degrees)
        self.orbit_axis = QComboBox()
        self.orbit_axis.addItems(["view up", "x", "y", "z"])
        self.orbit_axis.setToolTip("view up: turntable around the vertical of the screen")
        of.addRow("Axis", self.orbit_axis)
        self.orbit_wobble = _spin(0, 80, 0, "°", 1, tip="Tilt up and down once during the orbit")
        of.addRow("Tilt (wobble)", self.orbit_wobble)
        form.addRow(self.orbit_box)
        self.duration = _spin(0.5, 3600, float(self.store.value("movie/duration", 8.0)), " s", 2)
        form.addRow("Duration (orbit)", self.duration)

        self.path_box = QGroupBox("Keyframes")
        pl = QVBoxLayout(self.path_box)
        self.key_list = QListWidget()
        self.key_list.setMaximumHeight(130)
        self.key_list.currentRowChanged.connect(self._key_selected)
        pl.addWidget(self.key_list)
        row = QHBoxLayout()
        for text, slot, tip in (("Add view", self.add_keyframe, "Add the current camera (and frame) as a keyframe"),
                                ("Go to", self.go_to_keyframe, "Show the camera of the selected keyframe"),
                                ("Update", self.update_keyframe, "Replace the selected keyframe by the current view"),
                                ("Remove", self.remove_keyframe, ""), ("▲", lambda: self.move_keyframe(-1), ""),
                                ("▼", lambda: self.move_keyframe(1), "")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        pl.addLayout(row)
        row2 = QHBoxLayout()
        self.key_duration = _spin(0.0, 600, 2.0, " s to next", 2)
        self.key_hold = _spin(0.0, 600, 0.0, " s hold", 2)
        self.key_frame = QCheckBox("Keyframe sets the trajectory frame")
        self.key_frame.setToolTip("The trajectory frame of the keyframes is interpolated along the path")
        for w in (self.key_duration, self.key_hold):
            w.valueChanged.connect(self._key_edited)
        self.key_frame.toggled.connect(self._key_edited)
        self.easing = QComboBox()
        self.easing.addItems(["smooth", "linear"])
        self.easing.currentTextChanged.connect(self._update)
        for w in (self.key_duration, self.key_hold, self.key_frame, QLabel("easing"), self.easing):
            row2.addWidget(w)
        pl.addLayout(row2)
        row3 = QHBoxLayout()
        for text, slot in (("Preview", self.preview_camera), ("Save path…", self.save_path),
                           ("Load path…", self.load_path)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row3.addWidget(b)
        row3.addStretch(1)
        pl.addLayout(row3)
        form.addRow(self.path_box)
        self.play_frames = QCheckBox("Play the trajectory frames above during the camera move")
        self.play_frames.setChecked(self.window.pipeline.n_frames > 1)
        form.addRow(self.play_frames)
        try:
            self.cam_path = camera_path.CameraPath.from_dict(json.loads(self.store.value("movie/path", "{}") or "{}"))
        except (TypeError, ValueError):
            self.cam_path = camera_path.CameraPath()
        if getattr(self.window, "camera_path", None) is not None and self.window.camera_path.keyframes:
            self.cam_path = self.window.camera_path
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._preview_step)
        self._fill_keys()

    def _camera_mode_changed(self, *args):
        mode = self.camera_mode.currentIndex()
        self.orbit_box.setVisible(mode == 1)
        self._form.setRowVisible(self.duration, mode == 1)
        self.path_box.setVisible(mode == 2)
        self.play_frames.setVisible(mode != 0)
        self._form.setRowVisible(self.subframes, mode == 0)
        self._update()

    def _fill_keys(self):
        self.key_list.blockSignals(True)
        row = self.key_list.currentRow()
        self.key_list.clear()
        for k, key in enumerate(self.cam_path.keyframes):
            text = f"{k + 1}. {key.name or 'view'}  —  {key.duration:g} s to next"
            if key.hold:
                text += f", hold {key.hold:g} s"
            if key.frame >= 0:
                text += f", frame {key.frame}"
            self.key_list.addItem(text)
        self.key_list.blockSignals(False)
        if self.cam_path.keyframes:
            self.key_list.setCurrentRow(max(0, min(row, len(self.cam_path.keyframes) - 1)))
        self._store_path()
        self._update()

    def _store_path(self):
        self.cam_path.easing = self.easing.currentText()
        self.store.setValue("movie/path", json.dumps(self.cam_path.to_dict()))
        self.window.camera_path = self.cam_path

    def _key_selected(self, row):
        if 0 <= row < len(self.cam_path.keyframes):
            key = self.cam_path.keyframes[row]
            for w, v in ((self.key_duration, key.duration), (self.key_hold, key.hold)):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
            self.key_frame.blockSignals(True)
            self.key_frame.setChecked(key.frame >= 0)
            self.key_frame.blockSignals(False)

    def _key_edited(self, *args):
        row = self.key_list.currentRow()
        if 0 <= row < len(self.cam_path.keyframes):
            key = self.cam_path.keyframes[row]
            key.duration, key.hold = self.key_duration.value(), self.key_hold.value()
            if self.key_frame.isChecked() and key.frame < 0:
                key.frame = self.window.current_frame_index
            elif not self.key_frame.isChecked():
                key.frame = -1
            self._fill_keys()

    def add_keyframe(self):
        frame = self.window.current_frame_index if self.key_frame.isChecked() else -1
        self.cam_path.keyframes.append(camera_path.Keyframe(self.window._camera_state(), self.key_duration.value(),
                                                        self.key_hold.value(), frame,
                                                        f"view {len(self.cam_path.keyframes) + 1}"))
        self._fill_keys()
        self.key_list.setCurrentRow(len(self.cam_path.keyframes) - 1)

    def update_keyframe(self):
        row = self.key_list.currentRow()
        if 0 <= row < len(self.cam_path.keyframes):
            self.cam_path.keyframes[row].camera = self.window._camera_state()
            if self.cam_path.keyframes[row].frame >= 0:
                self.cam_path.keyframes[row].frame = self.window.current_frame_index
            self._fill_keys()

    def go_to_keyframe(self):
        row = self.key_list.currentRow()
        if 0 <= row < len(self.cam_path.keyframes):
            key = self.cam_path.keyframes[row]
            if key.frame >= 0:
                self.window.anim.slider.setValue(key.frame)
            self.window._apply_camera(key.camera)

    def remove_keyframe(self):
        row = self.key_list.currentRow()
        if 0 <= row < len(self.cam_path.keyframes):
            del self.cam_path.keyframes[row]
            self._fill_keys()

    def move_keyframe(self, delta):
        row = self.key_list.currentRow()
        j = row + delta
        keys = self.cam_path.keyframes
        if 0 <= row < len(keys) and 0 <= j < len(keys):
            keys[row], keys[j] = keys[j], keys[row]
            self._fill_keys()
            self.key_list.setCurrentRow(j)

    def save_path(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save camera path", os.path.join(self.window._last_dir(),
                                                                                    "camera_path.json"),
                                              "Camera path (*.json)")
        if path:
            self.cam_path.save(path)

    def load_path(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load camera path", self.window._last_dir(),
                                              "Camera path (*.json)")
        if path:
            self.cam_path = camera_path.CameraPath.load(path)
            self.easing.setCurrentText(self.cam_path.easing)
            self._fill_keys()

    def frames(self):
        return movie.frame_numbers(self.start.value(), self.stop.value(), self.step.value())

    def specs(self):
        """[ImageSpec] of every image of the movie: trajectory position, camera, animated parameters, time."""
        frames = self.frames()
        mode = self.camera_mode.currentIndex()
        fps = self.fps.value()
        current = self.window.current_frame_index
        options = dict(remap=self.remap.currentText(), loop=self.loop.currentText(), repeats=self.repeats.value(),
                       interpolate=self.interpolate.isChecked())
        if mode == 0:
            positions = movie_fx.playback(frames, subframes=self.subframes.value() if self.interpolate.isChecked()
                                          else 1, **options)
            cams = [None] * len(positions)
        else:
            if mode == 1:
                n = max(1, int(round(self.duration.value() * fps)))
                cams = camera_path.orbit(self.window._camera_state(), n, self.orbit_degrees.value(),
                                         self.orbit_axis.currentText(), self.orbit_wobble.value())
                keyed = []
            else:
                if len(self.cam_path.keyframes) < 2:
                    return []
                self.cam_path.easing = self.easing.currentText()
                samples = self.cam_path.sample(fps)
                cams = [c for c, _ in samples]
                keyed = [f for _, f in samples] if any(f >= 0 for _, f in samples) else []
            n = len(cams)
            if keyed:
                positions = [(f, f, 0.0) for f in keyed]
            elif self.play_frames.isChecked():
                positions = movie_fx.playback(frames, n_images=n, **options)
            else:
                positions = [(current, current, 0.0)] * n
        hold_a, hold_b = int(round(self.hold_start.value() * fps)), int(round(self.hold_end.value() * fps))
        if positions:
            positions = [positions[0]] * hold_a + positions + [positions[-1]] * hold_b
            cams = [cams[0]] * hold_a + cams + [cams[-1]] * hold_b
        tracks = self.tracks()
        n = len(positions)
        out = []
        for k, ((a, b, f), cam) in enumerate(zip(positions, cams)):
            u = k / (n - 1) if n > 1 else 0.0
            out.append(movie_fx.ImageSpec(int(a), int(b), float(f), cam,
                                          movie_fx.track_overrides(tracks, u) if tracks else None, k / fps))
        return out

    def images(self):
        """[(trajectory frame, camera state or None)] of every image (nearest frame)."""
        return [(s.frame_a if s.fraction < 0.5 else s.frame_b, s.camera) for s in self.specs()]

    def preview_camera(self):
        """Play the camera motion in the viewport (current frame only)."""
        self._preview = [c for _, c in self.images() if c is not None]
        if not self._preview:
            QMessageBox.information(self, "Preview", "Add at least two keyframes (or choose the orbit).")
            return
        self._preview_start = self.window._camera_state()
        self._preview_k = 0
        self._preview_timer.start(int(1000 / self.fps.value()))

    def _preview_step(self):
        if self._preview_k >= len(self._preview):
            self._preview_timer.stop()
            self.window._apply_camera(self._preview_start)
            return
        self.window._apply_camera(self._preview[self._preview_k])
        self._preview_k += 1

    # --- renderer ----------------------------------------------------------------------------

    def _build_renderer(self, form):
        """The viewport (screenshots) or a ray tracer with the controls of the render dialog."""
        from snow.gui.app.povray_dialog import SIZE_PRESETS, PovRayDialog, tachyon_settings
        from snow.gui.core.povray import FINISHES, QUALITIES, parallel_frames
        store, viewport = self.store, self.window.viewport
        rf = self._rf = form
        self.renderer = QComboBox()
        self.renderer.addItems(["Viewport", "POV-Ray", "Tachyon"])
        self.renderer.setCurrentText(store.value("movie/renderer", "Viewport"))
        self.renderer.setToolTip("Viewport: screenshots, fastest. POV-Ray: shadows, glossy, metallic and glass "
                                 "materials, radiosity, depth of field (slowest). Tachyon: ambient occlusion, "
                                 "outlines and depth cueing, fast with large structures")
        rf.addRow("Renderer", self.renderer)
        self.renderer_status = QLabel()
        self.renderer_status.setWordWrap(True)
        self.renderer_status.setProperty("muted", True)
        rf.addRow("", self.renderer_status)
        self.scale = _spin(1, 4, int(store.value("movie/scale", 2)), tip="Resolution multiplier of the viewport "
                                                                         "screenshots")
        rf.addRow("Scale", self.scale)
        size = QHBoxLayout()
        self.width_px = QSpinBox()
        self.height_px = QSpinBox()
        for w, v in ((self.width_px, 1280), (self.height_px, 720)):
            w.setRange(64, 8192)
            w.setSingleStep(16)
            w.setValue(int(store.value(f"movie/{'w' if w is self.width_px else 'h'}", v)))
        size.addWidget(self.width_px)
        size.addWidget(QLabel("×"))
        size.addWidget(self.height_px)
        size.addStretch(1)
        self.size_widget = _row_widget(size)
        rf.addRow("Size (px)", self.size_widget)
        self.size_preset = QComboBox()
        self.size_preset.addItem("Custom", None)
        for group, presets in SIZE_PRESETS:
            for name, pw, ph in presets:
                if ph and pw <= 8192 and ph <= 8192:
                    self.size_preset.addItem(f"{group}: {name}  ({pw} × {ph})", (pw, ph))
        self.size_preset.addItem("Viewport aspect ratio", "viewport")
        self.size_preset.setToolTip("Standard video sizes; side by side and top-bottom stereo double the width or "
                                    "the height. Viewport aspect ratio: the height follows the width")
        self.size_preset.activated.connect(self._size_preset_chosen)
        rf.addRow("Size preset", self.size_preset)
        self.pov_quality = QComboBox()
        self.pov_quality.addItems(list(QUALITIES))
        self.pov_quality.setCurrentText(store.value("movie/pov_quality", "Good"))
        self.pov_quality.setToolTip("Draft: no antialiasing, hard shadows (several times faster). Best: about 4× "
                                    "slower than Good")
        rf.addRow("Quality", self.pov_quality)
        self.finish = QComboBox()
        self.finish.addItems(list(FINISHES))
        self.finish.setCurrentText(store.value("movie/finish", "Metallic" if viewport.settings.render_mode == "pbr"
                                               else "Glossy"))
        self.finish.setToolTip("Material of all the atoms (Metallic: reflective metal atoms, glossy non-metals)")
        rf.addRow("Material", self.finish)
        self.per_element = QCheckBox("Per-element materials of the render dialog")
        self.per_element.setChecked(_bool(store.value("movie/per_element", True)))
        rf.addRow(self.per_element)
        self.shadows = QCheckBox("Shadows")
        self.shadows.setChecked(_bool(store.value("movie/shadows", True)))
        self.radiosity = QCheckBox("Radiosity (global illumination, slower)")
        self.radiosity.setChecked(_bool(store.value("movie/radiosity", False)))
        self.pov_effects = _row(self.shadows, self.radiosity)
        rf.addRow("Lighting", self.pov_effects)
        saved = tachyon_settings()
        self.ambient_occlusion = QCheckBox("Ambient occlusion")
        self.ambient_occlusion.setChecked(saved["ambient_occlusion"])
        self.ao_strength = PovRayDialog._slider(saved["ao_strength"], "Share of the light coming from the sky")
        self.ambient_occlusion.toggled.connect(self.ao_strength.setEnabled)
        self.ao_strength.setEnabled(saved["ambient_occlusion"])
        ao = QHBoxLayout()
        ao.addWidget(self.ambient_occlusion)
        ao.addWidget(self.ao_strength, 1)
        self.ao_widget = _row_widget(ao)
        rf.addRow("Sky light", self.ao_widget)
        self.outline = PovRayDialog._slider(saved["outline"], "Dark lines along the silhouettes of atoms and bonds")
        rf.addRow("Outlines", self.outline)
        self.depth_cueing = PovRayDialog._slider(saved["depth_cueing"], "Far atoms fade into the background")
        rf.addRow("Depth cueing", self.depth_cueing)
        self.transparent = QCheckBox("Transparent background (PNG frames, WebM, ProRes, FFV1 outputs)")
        self.transparent.setChecked(_bool(store.value("movie/transparent", False)))
        self.transparent.setToolTip("MP4 and GIF have no transparency: the background color is used there")
        rf.addRow(self.transparent)
        cpus = os.cpu_count() or 1
        self.pov_parallel = _spin(0, max(1, cpus), int(store.value("movie/pov_parallel", 0) or 0),
                                  tip="Images rendered at the same time (the cores are shared between them). Each "
                                      "image has a second or two of single-threaded work: 2 at a time is typically "
                                      "~1.4× faster than one after the other")
        self.pov_parallel.setSpecialValueText(f"auto ({parallel_frames()[0]})")
        self.threads = _spin(0, max(1, cpus), int(store.value("movie/threads", 0) or 0),
                             tip="Threads of each renderer process (auto: the cores divided among the images "
                                 "rendered at once); fewer keep the computer responsive")
        self.threads.setSpecialValueText("auto")
        self.parallel_widget = _row("at once", self.pov_parallel, "threads each", self.threads)
        rf.addRow("Parallel", self.parallel_widget)
        self.legend = QCheckBox("Color bar / element legend")
        self.legend.setChecked(_bool(store.value("movie/legend", viewport.settings.show_legend)))
        self.scale_bar = QCheckBox("Scale bar")
        self.scale_bar.setChecked(viewport.settings.show_scale_bar)
        self.scale_bar.setToolTip("Style of the scale bar of the viewport (View settings)")
        self.decor_widget = _row(self.legend, self.scale_bar)
        rf.addRow("Overlays", self.decor_widget)
        for w in (self.renderer, self.pov_quality, self.finish):
            w.currentTextChanged.connect(self._renderer_changed)
        for w in (self.shadows, self.radiosity, self.ambient_occlusion, self.per_element, self.transparent):
            w.toggled.connect(self._renderer_changed)
        for w in (self.width_px, self.height_px, self.scale, self.pov_parallel, self.threads):
            w.valueChanged.connect(self._renderer_changed)
        self.width_px.valueChanged.connect(self._width_changed)

    def _ray_tracer(self):
        name = self.renderer.currentText()
        return name if name != "Viewport" else None

    def _viewport_aspect(self):
        w, h = self.window.viewport.plotter.window_size
        return w / max(h, 1)

    def _size_preset_chosen(self, index):
        preset = self.size_preset.itemData(index)
        if preset == "viewport":
            self._width_changed(self.width_px.value())
        elif preset:
            for box, value in zip((self.width_px, self.height_px), preset):
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        self._renderer_changed()

    def _width_changed(self, width):
        if self.size_preset.currentData() == "viewport":
            self.height_px.blockSignals(True)
            self.height_px.setValue(max(64, 2 * round(width / self._viewport_aspect() / 2)))
            self.height_px.blockSignals(False)

    def _renderer_changed(self, *args):
        """Rows of the chosen renderer only; the previous test frame no longer applies."""
        from snow.gui.core import renderers
        name = self._ray_tracer()
        rows = {self.scale: name is None, self.size_widget: name is not None, self.size_preset: name is not None,
                self.pov_quality: name is not None, self.finish: name is not None,
                self.per_element: name is not None, self.pov_effects: name == "POV-Ray",
                self.ao_widget: name == "Tachyon", self.outline: name == "Tachyon",
                self.depth_cueing: name == "Tachyon", self.parallel_widget: name is not None,
                self.transparent: name != "Tachyon",
                self.decor_widget: name is not None}
        for widget, visible in rows.items():
            self._rf.setRowVisible(widget, visible)
        preset = self.size_preset.currentData()
        if preset not in (None, "viewport") and tuple(preset) != (self.width_px.value(), self.height_px.value()):
            self.size_preset.setCurrentIndex(0)
        if name is None:
            self.renderer_status.setText("Screenshots of the viewport, as displayed (with its legend and scale "
                                         "bar).")
        elif renderers.executable(name) is None:
            self.renderer_status.setText(f"⚠ {name} was not found. {renderers.INSTALL_HINTS[name]}.")
        else:
            self.renderer_status.setText(f"{renderers.executable(name)}")
        if hasattr(self, "dof_widget"):
            self._effects_changed()
        self._invalidate_test()

    def renderer_options(self, threads=0):
        """Options of the chosen ray tracer (snow.gui.core.renderers.make_options)."""
        from snow.gui.core import renderers
        s = self.window.viewport.settings
        bottom, top = QColor(s.background), QColor(s.background_top)
        return renderers.make_options(
            self._ray_tracer(), width=self.width_px.value(), height=self.height_px.value(),
            quality=self.pov_quality.currentText(), finish=self.finish.currentText(),
            shadows=self.shadows.isChecked(), radiosity=self.radiosity.isChecked(), transparent=self._alpha(),
            threads=self.threads.value() or threads,
            background=(bottom.redF(), bottom.greenF(), bottom.blueF()),
            background_top=(top.redF(), top.greenF(), top.blueF()) if s.gradient else None,
            ambient_occlusion=self.ambient_occlusion.isChecked(), ao_strength=self.ao_strength.value() / 100,
            outline=self.outline.value() / 100, depth_cueing=self.depth_cueing.value() / 100,
            focal_blur=self.dof.value() / 1000 if "dof" in self.active_extras() else 0.0)

    def _alpha(self):
        """Transparent background: asked, and possible with the output format."""
        return (self.transparent.isChecked() and self.format.currentText() in movie.ALPHA_FORMATS
                and self._ray_tracer() != "Tachyon")          # Tachyon always renders the background

    # --- optional extras -----------------------------------------------------------------------

    def _extra(self, key, title, tip=""):
        """A checkable group for an optional extra: off when the dialog opens (a plain render needs nothing to be
        switched off), its contents greyed out while it is off. Listed in the extras bar at the bottom."""
        box = QGroupBox(title)
        box.setCheckable(True)
        box.setChecked(False)
        box.setToolTip(tip)
        from snow.gui.app import theme
        t = theme.current()
        box.setStyleSheet(f"QGroupBox:!checked {{ color: {t.muted}; }} "
                          f"QGroupBox:checked {{ color: {t.accent}; font-weight: bold; }} "
                          f"QGroupBox::title:!checked {{ color: {t.muted}; }} "
                          f"QGroupBox::title:checked {{ color: {t.accent}; }}")
        box.setProperty("base_title", title)
        box.toggled.connect(lambda on, b=box: self._collapse(b))
        box.toggled.connect(self._extras_changed)
        self._extras[key] = box
        return box

    @staticmethod
    def _collapse(box):
        """An extra that is off shows only its title ('… — off'); on, its settings (in normal weight)."""
        from PySide6.QtWidgets import QWidget as _W
        on = box.isChecked()
        for child in box.findChildren(_W, options=Qt.FindDirectChildrenOnly):
            child.setVisible(on)
            if on:
                font = child.font()
                font.setBold(False)
                child.setFont(font)
        title = box.property("base_title") or box.title()
        box.setTitle(title if on else f"{title}  — off")
        box.setFlat(not on)
        box.setMaximumHeight(16777215 if on else box.fontMetrics().height() + 8)    # off: just the title line

    # --- effects -------------------------------------------------------------------------------

    def _build_effects(self, form):
        store = self.store
        self._ef = form
        blur = self._extra("blur", "Motion blur", "Average of several sub-frames per image: smooth motion, but the "
                                                  "render time is multiplied by the samples")
        bf = QFormLayout(blur)
        self.blur_box = blur
        self.blur_samples = _spin(2, 32, max(2, int(store.value("movie/blur_samples", 4))),
                                  tip="Sub-frames averaged per image (render time × samples)")
        self.shutter = _spin(0.05, 1.0, float(store.value("movie/shutter", 0.5)), decimals=2, step=0.05,
                             tip="Fraction of the interval between images over which the motion is blurred")
        bf.addRow("Samples", _row(self.blur_samples, "shutter", self.shutter))
        form.addRow(blur)

        dof = self._extra("dof", "Depth of field", "Blur in front of and behind the rotation center (POV-Ray, "
                                                    "perspective views)")
        df = QFormLayout(dof)
        self.dof_enabled = dof
        self.dof = _spin(1, 200, int(store.value("movie/dof_strength", 20)),
                         tip="Aperture (‰ of the distance to the focal point): larger, shallower focus")
        df.addRow("Aperture", _row(self.dof, "‰ of the focal distance"))
        self.dof_widget = dof
        form.addRow(dof)

        trails = self._extra("trails", "Atom trails", "Paths of atoms over the last frames")
        tf = QFormLayout(trails)
        self.trails = trails
        self.trail_atoms = QLineEdit(store.value("movie/trail_atoms", ""))
        self.trail_atoms.setPlaceholderText("selected atoms  (or an expression, e.g. Element == 'O')")
        self.trail_atoms.setToolTip("Atoms of the first frame of the movie (pipeline output) whose paths are drawn")
        tf.addRow("Atoms", self.trail_atoms)
        self.trail_length = _spin(2, 10000, int(store.value("movie/trail_length", 20)), " frames")
        self.trail_width = _spin(0.5, 20, float(store.value("movie/trail_width", 3.0)), " ‰ of height", 1)
        tf.addRow("Length", _row(self.trail_length, "width", self.trail_width))
        self.trail_color = QComboBox()
        self.trail_color.addItems(["rainbow (one color per atom)", "#ffd23f", "#ffffff", "#ff5a5f", "#4c9be8",
                                   "#000000"])
        self.trail_color.setEditable(True)
        self.trail_color.setCurrentText(store.value("movie/trail_color", "rainbow (one color per atom)"))
        self.trail_fade = QCheckBox("Fading tail")
        self.trail_fade.setChecked(_bool(store.value("movie/trail_fade", True)))
        tf.addRow("Color", _row(self.trail_color, self.trail_fade))
        form.addRow(trails)

        stereo = self._extra("stereo", "Stereoscopic 3D", "Every image is rendered twice, once per eye")
        sf = QFormLayout(stereo)
        self.stereo_box = stereo
        self.stereo = QComboBox()
        self.stereo.addItems([m for m in movie_fx.STEREO_MODES if movie_fx.STEREO_MODES[m] is not None])
        self.stereo.setCurrentText(store.value("movie/stereo", "Anaglyph red/cyan (Dubois, least ghosting)"))
        self.stereo.setToolTip("Anaglyphs: colored glasses. Side by side / top-bottom: VR headsets, 3D TVs and "
                               "projectors (half width/height: frame-compatible formats). Row interleaved: passive "
                               "polarized monitors. Wiggle: eyes alternate, depth without glasses")
        sf.addRow("Mode", self.stereo)
        self.eye_separation = _spin(0.2, 15, float(store.value("movie/eye_separation", 3.3)), " %", 1, 0.1,
                                    tip="Eye distance over the convergence distance (3.3 % = 1/30, comfortable; "
                                        "larger: stronger depth)")
        sf.addRow("Eye separation", self.eye_separation)
        self.convergence = QComboBox()
        self.convergence.addItems(["rotation center (screen plane)", "custom distance"])
        self.convergence.setCurrentIndex(int(store.value("movie/convergence_mode", 0) or 0))
        self.convergence_distance = _spin(0.1, 1e5, float(store.value("movie/convergence", 30.0)), " Å", 1)
        self.convergence_distance.setToolTip("Distance from the camera seen at the screen depth: nearer objects "
                                             "pop out of the screen")
        sf.addRow("Convergence", _row(self.convergence, self.convergence_distance))
        self.stereo_note = QLabel()
        self.stereo_note.setWordWrap(True)
        self.stereo_note.setProperty("muted", True)
        sf.addRow(self.stereo_note)
        form.addRow(stereo)

        tracks = self._extra("tracks", "Animated parameters (keyframed styles)",
                             "Modifier parameters changing along the movie")
        tl = QVBoxLayout(tracks)
        self.tracks_box = tracks
        hint = QLabel("Modifier parameters changing along the movie: slice planes sweeping through the structure "
                      "(Slice → distance), fading transparency, color-map ranges (Color coding → start/end value), "
                      "modifiers switched on or off ('enabled', from 0 to 1).")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        tl.addWidget(hint)
        self.track_table = QTableWidget(0, 7)
        self.track_table.setHorizontalHeaderLabels(["Modifier", "Parameter", "From", "To", "Start %", "End %",
                                                    "Easing"])
        self.track_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.track_table.horizontalHeader().setStretchLastSection(True)
        self.track_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.track_table.setMinimumHeight(140)
        tl.addWidget(self.track_table)
        add = QPushButton("Add")
        add.clicked.connect(lambda: self._add_track())
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_track)
        tl.addWidget(_row(add, remove))
        form.addRow(tracks)
        try:
            saved_tracks = getattr(self.window, "movie_tracks", None)
            if saved_tracks is None:
                saved_tracks = json.loads(store.value("movie/tracks", "[]") or "[]")
            for t in saved_tracks:
                if 0 <= int(t.get("modifier", -1)) < len(self.window.pipeline.modifiers):
                    self._add_track(movie_fx.Track(**t))
        except (TypeError, ValueError, KeyError):
            pass

        self.trail_fade.toggled.connect(self._effects_changed)
        for w in (self.stereo, self.convergence, self.trail_color):
            w.currentTextChanged.connect(self._effects_changed)
        for w in (self.blur_samples, self.dof, self.eye_separation, self.trail_length, self.convergence_distance,
                  self.shutter, self.trail_width):
            w.valueChanged.connect(self._effects_changed)
        self.trail_atoms.textChanged.connect(self._effects_changed)

    def _add_track(self, track=None):
        mods = self.window.pipeline.modifiers
        if not mods:
            QMessageBox.information(self, "Animated parameters", "The pipeline has no modifiers.")
            return
        row = self.track_table.rowCount()
        self.track_table.insertRow(row)
        mod_box = QComboBox()
        for i, m in enumerate(mods):
            mod_box.addItem(f"{i + 1}. {m.title}", i)
        param_box = QComboBox()
        start, end = QDoubleSpinBox(), QDoubleSpinBox()
        for box in (start, end):
            box.setRange(-1e6, 1e6)
            box.setDecimals(3)
        t0, t1 = _spin(0, 100, 0, decimals=1), _spin(0, 100, 100, decimals=1)
        easing = QComboBox()
        easing.addItems(list(movie_fx.EASINGS))

        def fill_params(*_):
            m = mods[mod_box.currentData()]
            param_box.blockSignals(True)
            param_box.clear()
            param_box.addItems(movie_fx.animatable_params(m))
            param_box.blockSignals(False)
            param_changed()

        def param_changed(*_):
            m = mods[mod_box.currentData()]
            name = param_box.currentText()
            value = float(m.enabled) if name == "enabled" else float(m.values.get(name, 0) or 0)
            start.setValue(value)
            end.setValue(value)

        mod_box.currentIndexChanged.connect(fill_params)
        param_box.currentTextChanged.connect(param_changed)
        fill_params()
        if track is not None:
            mod_box.setCurrentIndex(int(track.modifier))
            param_box.setCurrentText(track.param)
            start.setValue(track.start_value)
            end.setValue(track.end_value)
            t0.setValue(100 * track.start)
            t1.setValue(100 * track.end)
            easing.setCurrentText(track.easing)
        for col, w in enumerate((mod_box, param_box, start, end, t0, t1, easing)):
            self.track_table.setCellWidget(row, col, w)
            signal = getattr(w, "currentTextChanged", None) or w.valueChanged
            signal.connect(self._effects_changed)
        self._effects_changed()

    def _remove_track(self):
        row = self.track_table.currentRow()
        if row >= 0:
            self.track_table.removeRow(row)
            self._effects_changed()

    def tracks(self):
        if not hasattr(self, "track_table") or not self.tracks_box.isChecked():
            return []
        out = []
        for r in range(self.track_table.rowCount()):
            w = [self.track_table.cellWidget(r, c) for c in range(7)]
            if w[0].currentData() is None or not w[1].currentText():
                continue
            out.append(movie_fx.Track(int(w[0].currentData()), w[1].currentText(), w[2].value(), w[3].value(),
                                      w[4].value() / 100, w[5].value() / 100, w[6].currentText()))
        return out

    def _stereo_mode(self):
        return movie_fx.STEREO_MODES.get(self.stereo.currentText()) if self.stereo_box.isChecked() else None

    def _blur_samples(self):
        return self.blur_samples.value() if self.blur_box.isChecked() else 1

    def _dof_available(self):
        return self._ray_tracer() == "POV-Ray" and not self.window.viewport.plotter.camera.parallel_projection

    def _effects_changed(self, *args):
        available = self._dof_available()
        self.dof_enabled.setEnabled(available)
        self.dof_enabled.setProperty("base_title", "Depth of field" if available else
                                     "Depth of field (POV-Ray renderer and perspective views only)")
        self._collapse(self.dof_enabled)
        self.convergence_distance.setEnabled(self.convergence.currentIndex() == 1)
        w, h = self._eye_size()
        ow, oh = movie_fx.output_size(self.stereo.currentText(), w, h)
        self.stereo_note.setText(f"Each eye {w} × {h} px, movie {ow} × {oh} px; every image is rendered twice.")
        self._invalidate_test()

    def _eye_size(self):
        if self._ray_tracer():
            return self.width_px.value(), self.height_px.value()
        w, h = self.window.viewport.plotter.window_size
        return w * self.scale.value(), h * self.scale.value()

    # --- overlays ------------------------------------------------------------------------------

    def _build_overlays(self, form):
        store, window = self.store, self.window
        text = self._extra("text", "Text overlay", "Frame number, time, temperature… (attributes of the frames)")
        xf = QFormLayout(text)
        self.text_box = text
        self.overlay = QLineEdit(store.value("movie/overlay", DEFAULT_OVERLAY) or DEFAULT_OVERLAY)
        self.overlay.setToolTip("Attributes of the frame in braces, with an optional format, e.g.\n"
                                "Frame {Frame}   t = {Time (ps):.2f} ps   T = {Temperature (K):.0f} K\n"
                                "Use \\n for a new line.")
        xf.addRow("Text", self.overlay)
        self.attrs = QComboBox()
        self.attrs.addItem("Insert attribute…")
        numeric = sorted(k for k, v in (window.output.attributes.items() if window.output is not None else [])
                         if isinstance(v, (int, float, np.integer, np.floating)))
        if window.output is not None:
            self.attrs.addItems(sorted(window.output.attributes))
        self.attrs.activated.connect(self._insert_attribute)
        xf.addRow("", self.attrs)
        self.position = QComboBox()
        self.position.addItems(POSITIONS)
        self.position.setCurrentText(store.value("movie/text_position", "top left"))
        self.text_size = _spin(1, 15, float(store.value("movie/text_size", 3.5)), " % of height", 1)
        xf.addRow("Position", _row(self.position, self.text_size))
        self.preview = QLabel()
        self.preview.setProperty("muted", True)
        self.preview.setWordWrap(True)
        xf.addRow("Preview", self.preview)
        form.addRow(text)

        inset = self._extra("inset", "Plot inset", "Plot of an attribute with a cursor moving along the movie")
        pf = QFormLayout(inset)
        self.inset = inset
        self.inset_y = QComboBox()
        self.inset_y.addItems(numeric or ["(no numeric attributes)"])
        self.inset_y.setCurrentText(store.value("movie/inset_y", numeric[0] if numeric else ""))
        self.inset_x = QComboBox()
        self.inset_x.addItems(["Frame"] + [k for k in numeric if k != "Frame"])
        self.inset_x.setCurrentText(store.value("movie/inset_x", "Frame"))
        pf.addRow("Plot", _row(self.inset_y, "versus", self.inset_x))
        self.inset_position = QComboBox()
        self.inset_position.addItems(movie_fx.INSET_POSITIONS)
        self.inset_position.setCurrentText(store.value("movie/inset_position", "bottom right"))
        self.inset_size = _spin(10, 60, float(store.value("movie/inset_size", 32)), " % of width", 0)
        pf.addRow("Where", _row(self.inset_position, self.inset_size))
        self.inset_window = _spin(0, 1e9, float(store.value("movie/inset_window", 0)), decimals=2,
                                  tip="Scrolling plot: only the last x units (0: the whole curve)")
        self.inset_window.setSpecialValueText("whole curve")
        pf.addRow("Window", self.inset_window)
        form.addRow(inset)

        bar = self._extra("progress", "Progress bar", "Thin bar showing the position in the movie")
        self.progress_bar = bar
        self.progress_position = QComboBox()
        self.progress_position.addItems(["bottom", "top"])
        self.progress_position.setCurrentText(store.value("movie/progress_position", "bottom"))
        QFormLayout(bar).addRow("Edge", self.progress_position)
        form.addRow(bar)

        title = self._extra("title", "Title card", "Title (and subtitle) over the first seconds")
        tf = QFormLayout(title)
        self.title_box = title
        self.title = QLineEdit(store.value("movie/title", ""))
        self.title.setPlaceholderText("title")
        self.subtitle = QLineEdit(store.value("movie/subtitle", ""))
        self.subtitle.setPlaceholderText("subtitle, authors…")
        tf.addRow("Title", self.title)
        tf.addRow("Subtitle", self.subtitle)
        self.title_time = _spin(0.5, 60, float(store.value("movie/title_time", 3.0)), " s", 1,
                                tip="Shown at the start for this time (fading out during the last third)")
        tf.addRow("Duration", self.title_time)
        form.addRow(title)

        fades = self._extra("fade", "Fade in / out", "Fade from and to a color at the start and the end")
        ff = QFormLayout(fades)
        self.fade_box = fades
        self.fade_in = _spin(0, 30, float(store.value("movie/fade_in", 1.0)), " s", 1, 0.5)
        self.fade_out = _spin(0, 30, float(store.value("movie/fade_out", 1.0)), " s", 1, 0.5)
        self.fade_color = QComboBox()
        self.fade_color.addItems(["black", "white", "background"])
        self.fade_color.setCurrentText(store.value("movie/fade_color", "black"))
        ff.addRow("Fade", _row("in", self.fade_in, "out", self.fade_out, "to", self.fade_color))
        form.addRow(fades)
        for w in (self.inset_y, self.inset_x, self.inset_position, self.position, self.fade_color,
                  self.progress_position):
            w.currentTextChanged.connect(self._overlays_changed)
        for w in (self.title, self.subtitle):
            w.textChanged.connect(self._overlays_changed)
        for w in (self.inset_size, self.inset_window, self.title_time, self.fade_in, self.fade_out, self.text_size):
            w.valueChanged.connect(self._overlays_changed)

    def _overlays_changed(self, *args):
        self._invalidate_test()

    def _insert_attribute(self, index):
        if index > 0:
            name = self.attrs.itemText(index)
            self.overlay.insert(("  " if self.overlay.text() else "") + f"{name} = {{{name}:.4g}}")
            self.attrs.setCurrentIndex(0)

    def _template(self):
        return self.overlay.text().replace("\\n", "\n") if self.text_box.isChecked() else ""

    # --- extras bar ----------------------------------------------------------------------------

    EXTRA_NAMES = {"blur": "motion blur", "dof": "depth of field", "trails": "atom trails", "stereo": "3D",
                   "tracks": "animated parameters", "text": "text", "inset": "plot inset", "progress": "progress bar",
                   "title": "title card", "fade": "fades"}
    EXTRA_TABS = {"blur": 2, "dof": 2, "trails": 2, "stereo": 2, "tracks": 2, "text": 3, "inset": 3, "progress": 3,
                  "title": 3, "fade": 3}
    TAB_TITLES = {2: "Effects && 3D", 3: "Overlays"}

    def active_extras(self):
        """Keys of the extras switched on and used with the current renderer."""
        return [k for k, box in self._extras.items() if box.isChecked() and box.isEnabled()]

    def _extras_changed(self, *args):
        if not hasattr(self, "extras_label"):
            return
        for box in self._extras.values():
            self._collapse(box)
        from snow.gui.app import theme
        t = theme.current()
        on = self.active_extras()
        for tab, title in self.TAB_TITLES.items():
            n = sum(self.EXTRA_TABS[k] == tab for k in on)
            self.tabs.setTabText(tab, f"{title}  ●{n}" if n else title)
        if on:
            cost = []
            if "stereo" in on:
                cost.append("×2 renders (3D)")
            if "blur" in on:
                cost.append(f"×{self.blur_samples.value()} renders (motion blur)")
            self.extras_label.setText(f"<b style='color:{t.accent}'>Extras on:</b> "
                                      + ", ".join(self.EXTRA_NAMES[k] for k in on)
                                      + (f" <span style='color:{t.muted}'>— {', '.join(cost)}</span>" if cost else ""))
        else:
            self.extras_label.setText(f"<span style='color:{t.muted}'>Extras: none — plain render "
                                      "(switch them on in the Effects and Overlays tabs)</span>")
        self.all_off.setEnabled(bool(on))
        last = self._last_extras()
        self.restore_extras.setEnabled(bool(last) and set(last) != set(on))
        self.restore_extras.setToolTip("Switch on the extras of the last export: "
                                       + (", ".join(self.EXTRA_NAMES.get(k, k) for k in last) or "none"))
        self._effects_changed()

    def _last_extras(self):
        try:
            return [k for k in json.loads(self.store.value("movie/last_extras", "[]") or "[]") if k in self._extras]
        except (TypeError, ValueError):
            return []

    def _set_extras(self, keys):
        for k, box in self._extras.items():
            box.blockSignals(True)
            box.setChecked(k in keys)
            box.blockSignals(False)
        self._extras_changed()

    # --- output --------------------------------------------------------------------------------

    def _build_output(self, form):
        store, window = self.store, self.window
        self.format = QComboBox()
        self.format.addItems(list(movie.FORMATS))
        self.format.setCurrentText(store.value("movie/format", "MP4 (H.264)"))
        self.format.setToolTip("H.264: plays everywhere. H.265: half the size, recent players. VP9 (WebM): web, "
                               "transparency. ProRes 4444 and FFV1: high quality with transparency, for video "
                               "editors (large files)")
        form.addRow("Format", self.format)
        out = QHBoxLayout()
        self.path = QLineEdit(os.path.join(window._last_dir(), "movie.mp4"))
        browse = QPushButton()
        browse.setIcon(icons.icon("open"))
        browse.clicked.connect(self._browse)
        out.addWidget(self.path, 1)
        out.addWidget(browse)
        form.addRow("File", _row_widget(out))
        self.quality_preset = QComboBox()
        self.quality_preset.addItems(list(movie.QUALITY_PRESETS) + ["Custom"])
        self.quality_preset.setCurrentText(store.value("movie/quality_preset", "High quality"))
        self.crf = _spin(0, 51, int(store.value("movie/crf", 17)),
                         tip="Constant rate factor (as in x264): 0 lossless, ~17 visually lossless, 23 default, "
                             "28 small files; mapped to the scales of H.265 and VP9")
        form.addRow("Quality", _row(self.quality_preset, "CRF", self.crf))
        self.speed = QComboBox()
        self.speed.addItems(movie.SPEEDS)
        self.speed.setCurrentText(store.value("movie/speed", "slow"))
        self.speed.setToolTip("Slower encoding: smaller files at the same quality")
        form.addRow("Encoding speed", self.speed)
        self.gif_colors = _spin(16, 256, int(store.value("movie/gif_colors", 256)), " colors",
                                tip="Palette of the animated GIF (fewer: smaller file)")
        form.addRow("GIF palette", self.gif_colors)
        self.keep_frames = QCheckBox("Keep the rendered frames (resume an interrupted export, re-encode later)")
        self.keep_frames.setChecked(_bool(store.value("movie/keep_frames", False)))
        self.keep_frames.setToolTip("The PNG frames are kept in <movie>_frames: an export with the same settings "
                                    "re-uses them (only the missing or changed images are rendered)")
        form.addRow(self.keep_frames)
        reencode = QPushButton(icons.icon("refresh"), "Encode existing frames…")
        reencode.setToolTip("Encode a folder of frames (frame_00000.png, …) with the format, quality and images "
                            "per second chosen here, without rendering")
        reencode.clicked.connect(self.reencode)
        form.addRow(reencode)
        self.ffmpeg_note = QLabel()
        self.ffmpeg_note.setWordWrap(True)
        form.addRow(self.ffmpeg_note)

        cluster = QGroupBox("Render on a cluster (POV-Ray / Tachyon)")
        cf = QFormLayout(cluster)
        hint = QLabel("Write the scenes of every image with a SLURM array script (and a local script), render them "
                      "elsewhere, copy the folder back and assemble the movie here: overlays, 3D, trails and "
                      "encoding are done at the assembly, without the session that wrote the bundle.")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        cf.addRow(hint)
        self.bundle_chunk = _spin(1, 100000, int(store.value("movie/bundle_chunk", 20)), " scenes per task")
        self.bundle_cpus = _spin(1, 512, int(store.value("movie/bundle_cpus", 8)), " CPUs per task")
        cf.addRow("Array tasks", _row(self.bundle_chunk, self.bundle_cpus))
        self.bundle_time = QLineEdit(store.value("movie/bundle_time", "02:00:00"))
        self.bundle_time.setToolTip("Time limit of each array task (SLURM format)")
        self.bundle_extra = QLineEdit(store.value("movie/bundle_extra", ""))
        self.bundle_extra.setPlaceholderText("e.g. --partition=cpu --account=myproject  (one #SBATCH option each, ';' "
                                             "separated)")
        cf.addRow("Time limit", self.bundle_time)
        cf.addRow("More #SBATCH", self.bundle_extra)
        buttons = QHBoxLayout()
        write = QPushButton(icons.icon("save"), "Write render bundle…")
        write.clicked.connect(self.write_bundle)
        assemble = QPushButton(icons.icon("film"), "Assemble a rendered bundle…")
        assemble.clicked.connect(self.assemble_bundle)
        buttons.addWidget(write)
        buttons.addWidget(assemble)
        buttons.addStretch(1)
        cf.addRow(_row_widget(buttons))
        form.addRow(cluster)
        self.quality_preset.currentTextChanged.connect(self._quality_preset_chosen)
        self.crf.valueChanged.connect(self._crf_changed)

    def _quality_preset_chosen(self, name):
        value = movie.QUALITY_PRESETS.get(name)
        if value is not None:
            self.crf.blockSignals(True)
            self.crf.setValue(value)
            self.crf.blockSignals(False)

    def _crf_changed(self, value):
        name = next((k for k, v in movie.QUALITY_PRESETS.items() if v == value), "Custom")
        self.quality_preset.blockSignals(True)
        self.quality_preset.setCurrentText(name)
        self.quality_preset.blockSignals(False)

    def _browse(self):
        ext = movie.FORMATS[self.format.currentText()]
        if not ext:
            path = QFileDialog.getExistingDirectory(self, "Folder for the frames", os.path.dirname(self.path.text()))
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Movie", self.path.text(), f"*{ext}")
        if path:
            self.path.setText(path)

    def _format_changed(self, *args):
        name = self.format.currentText()
        ext = movie.FORMATS[name]
        base = os.path.splitext(self.path.text())[0]
        if base.endswith("_frames"):
            base = base[:-len("_frames")]
        self.path.setText(base + ext if ext else base + "_frames")
        quality = name in movie.QUALITY_FORMATS
        for w in (self.quality_preset, self.crf, self.speed):
            w.setEnabled(quality)
        self.gif_colors.setEnabled(name == "Animated GIF")
        self.keep_frames.setEnabled(bool(ext))
        self._update()

    def _encode_options(self):
        return {"encoder": self.format.currentText(), "crf": self.crf.value(), "speed": self.speed.currentText(),
                "gif_colors": self.gif_colors.value(), "alpha": self._alpha()}

    def reencode(self):
        ext = movie.FORMATS[self.format.currentText()]
        if not ext:
            QMessageBox.information(self, "Encode frames", "Choose a movie format (not PNG frames).")
            return
        default = os.path.splitext(self.path.text())[0] + "_frames"
        folder = QFileDialog.getExistingDirectory(self, "Folder of the frames",
                                                  default if os.path.isdir(default) else self.window._last_dir())
        if not folder:
            return
        output = self.path.text().strip()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            written = movie.assemble(folder, output, self.fps.value(), **self._encode_options())
        except Exception as err:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Encode frames", f"{type(err).__name__}: {err}")
            return
        QApplication.restoreOverrideCursor()
        self.window.statusBar().showMessage(f"Movie written to {written}", 10000)

    # --- summary -------------------------------------------------------------------------------

    def _update(self, *args):
        if not getattr(self, "_ready", False):
            return
        n = len(self.specs())
        if self.camera_mode.currentIndex() == 2 and len(self.cam_path.keyframes) < 2:
            self.count.setText("Add at least two keyframes")
        else:
            self.count.setText(f"{n} image(s), {n / self.fps.value():.1f} s")
        out = self.window.output
        self.preview.setText(movie.format_overlay(self._template(), out.attributes if out is not None else {},
                                                  self.window.current_frame_index) or "(no text)")
        ext = movie.FORMATS[self.format.currentText()]
        if ext and ext != ".gif" and movie.find_ffmpeg() is None:
            self.ffmpeg_note.setText("⚠ ffmpeg not found: install it (conda install ffmpeg, or pip install "
                                     "imageio-ffmpeg) or export a GIF or PNG frames.")
        else:
            self.ffmpeg_note.setText("")
        if self._test_seconds is not None:
            self.test_info.setText(self._estimate(n))

    def _invalidate_test(self):
        self._test_seconds = None
        if hasattr(self, "test_info"):
            self.test_info.setText("")
            self.test_image.setVisible(False)
            self._update()

    def _save_settings(self):
        values = {
            "fps": self.fps.value(), "format": self.format.currentText(), "interpolate": self.interpolate.isChecked(),
            "subframes": self.subframes.value(), "remap": self.remap.currentText(), "loop": self.loop.currentText(),
            "repeats": self.repeats.value(), "hold_start": self.hold_start.value(), "hold_end": self.hold_end.value(),
            "camera_mode": self.camera_mode.currentIndex(), "duration": self.duration.value(),
            "overlay": self.overlay.text(), "text_position": self.position.currentText(),
            "text_size": self.text_size.value(), "renderer": self.renderer.currentText(),
            "pov_quality": self.pov_quality.currentText(), "pov_parallel": self.pov_parallel.value(),
            "threads": self.threads.value(), "w": self.width_px.value(), "h": self.height_px.value(),
            "scale": self.scale.value(), "finish": self.finish.currentText(),
            "per_element": self.per_element.isChecked(), "shadows": self.shadows.isChecked(),
            "radiosity": self.radiosity.isChecked(), "transparent": self.transparent.isChecked(),
            "legend": self.legend.isChecked(), "blur_samples": self.blur_samples.value(),
            "shutter": self.shutter.value(), "dof_strength": self.dof.value(),
            "extras": json.dumps(sorted(self.active_extras())), "trail_atoms": self.trail_atoms.text(),
            "trail_length": self.trail_length.value(), "trail_width": self.trail_width.value(),
            "trail_color": self.trail_color.currentText(), "trail_fade": self.trail_fade.isChecked(),
            "stereo": self.stereo.currentText(), "eye_separation": self.eye_separation.value(),
            "convergence_mode": self.convergence.currentIndex(), "convergence": self.convergence_distance.value(),
            "inset_y": self.inset_y.currentText(),
            "inset_x": self.inset_x.currentText(), "inset_position": self.inset_position.currentText(),
            "inset_size": self.inset_size.value(), "inset_window": self.inset_window.value(),
            "progress_position": self.progress_position.currentText(),
            "title": self.title.text(),
            "subtitle": self.subtitle.text(), "title_time": self.title_time.value(),
            "fade_in": self.fade_in.value(), "fade_out": self.fade_out.value(),
            "fade_color": self.fade_color.currentText(), "quality_preset": self.quality_preset.currentText(),
            "crf": self.crf.value(), "speed": self.speed.currentText(), "gif_colors": self.gif_colors.value(),
            "keep_frames": self.keep_frames.isChecked(),
            "tracks": json.dumps([vars(t) for t in self.tracks()])}
        for key, value in values.items():
            self.store.setValue(f"movie/{key}", value)
        for key, value in (("ambient_occlusion", self.ambient_occlusion.isChecked()),
                           ("ao_strength", self.ao_strength.value()), ("outline", self.outline.value()),
                           ("depth_cueing", self.depth_cueing.value())):
            self.store.setValue(f"tachyon/{key}", value)
        self.window.movie_tracks = [vars(t) for t in self.tracks()]

    def _settings_key(self):
        """Everything (besides the image itself) that changes a rendered image: for resuming exports."""
        w = self.window
        values = {k: self.store.value(f"movie/{k}") for k in (
            "renderer", "pov_quality", "w", "h", "scale", "finish", "per_element", "shadows", "radiosity",
            "transparent", "legend", "blur_samples", "shutter", "extras", "dof_strength", "trail_atoms",
            "trail_length", "trail_width", "trail_color", "trail_fade", "stereo", "eye_separation",
            "convergence_mode", "convergence", "overlay", "text_position", "text_size", "inset", "inset_y",
            "inset_x", "inset_position", "inset_size", "inset_window", "progress_position", "title",
            "subtitle", "title_time", "fade_in", "fade_out", "fade_color")}
        vs = w.viewport.settings
        values["view"] = {k: str(v) for k, v in sorted(vars(vs).items())} if hasattr(vs, "__dict__") else str(vs)
        values["pipeline"] = [m.state_key() for m in w.pipeline.modifiers]
        values["source"] = getattr(w.pipeline.source, "path", "")
        values["camera"] = w._camera_state()
        values["n"] = len(self.specs())
        values["fps"] = self.fps.value()
        return values

    # --- export --------------------------------------------------------------------------------

    def export(self, background=False):
        specs = self.specs()
        if not specs:
            QMessageBox.information(self, "Export movie", "Nothing to render (camera path: add at least two "
                                    "keyframes).")
            return
        ext = movie.FORMATS[self.format.currentText()]
        output = self.path.text().strip()
        if not output:
            return
        if ext and movie.find_ffmpeg() is None and ext != ".gif":
            QMessageBox.warning(self, "Export movie", "ffmpeg was not found.")
            return
        from snow.gui.core import renderers
        if self._ray_tracer() and renderers.executable(self._ray_tracer()) is None:
            QMessageBox.warning(self, "Export movie", f"{self._ray_tracer()} was not found.")
            return
        self._save_settings()
        self.store.setValue("movie/last_extras", json.dumps(self.active_extras()))
        if background:
            from snow.gui.app.movie_queue import MovieJob
            self.window.movie_queue().add(MovieJob(self, specs, output, ext))
            self.accept()
            return
        try:
            written = self.render(specs, output, ext)
        except Exception as err:
            QMessageBox.critical(self, "Export movie", f"{type(err).__name__}: {err}")
            return
        if written:
            self.window.statusBar().showMessage(f"Movie written to {written}", 10000)
            self.accept()

    def test_frame(self):
        """Render the image of the movie closest to the current trajectory frame with all the settings, and time
        it."""
        specs = self.specs()
        if not specs:
            QMessageBox.information(self, "Test frame", "Nothing to render (camera path: add at least two keyframes).")
            return
        current = self.window.current_frame_index
        k = min(range(len(specs)), key=lambda i: abs(specs[i].frame_a + specs[i].fraction - current))
        self._save_settings()
        folder = tempfile.mkdtemp(prefix="snow_movie_test_")
        self.test_button.setEnabled(False)
        self.test_info.setText("Rendering…")
        QApplication.processEvents()
        try:
            start = time.perf_counter()
            written = self.render(specs, folder, "", only=[k])
            seconds = time.perf_counter() - start
            if not written:
                self.test_info.setText("Cancelled.")
                return
            pixmap = QPixmap(os.path.join(folder, f"frame_{k:05d}.png"))
            self.test_image.setPixmap(pixmap.scaled(520, 240, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.test_image.setVisible(True)
            self._test_seconds = seconds
            self._update()
        except Exception as err:
            self.test_info.setText(f"⚠ {type(err).__name__}: {err}")
        finally:
            self.test_button.setEnabled(True)
            shutil.rmtree(folder, ignore_errors=True)

    def write_bundle(self):
        if not self._ray_tracer():
            QMessageBox.information(self, "Render bundle", "Choose POV-Ray or Tachyon on the Renderer page: the "
                                    "viewport renders here only.")
            return
        specs = self.specs()
        if not specs:
            return
        folder = QFileDialog.getExistingDirectory(self, "Empty folder for the render bundle",
                                                  self.window._last_dir())
        if not folder:
            return
        if os.listdir(folder) and QMessageBox.question(
                self, "Render bundle", f"{folder} is not empty: write the bundle there anyway?") != QMessageBox.Yes:
            return
        self._save_settings()
        for key, value in (("bundle_chunk", self.bundle_chunk.value()), ("bundle_cpus", self.bundle_cpus.value()),
                           ("bundle_time", self.bundle_time.text()), ("bundle_extra", self.bundle_extra.text())):
            self.store.setValue(f"movie/{key}", value)
        bundle = {"folder": folder, "chunk": self.bundle_chunk.value(), "cpus": self.bundle_cpus.value(),
                  "time_limit": self.bundle_time.text().strip() or "02:00:00",
                  "extra": self.bundle_extra.text().replace(";", "\n"), "parallel": 2}
        ext = movie.FORMATS[self.format.currentText()]
        try:
            written = self.render(specs, self.path.text().strip() or "movie.mp4", ext, bundle=bundle)
        except Exception as err:
            QMessageBox.critical(self, "Render bundle", f"{type(err).__name__}: {err}")
            return
        if written:
            n = sum(1 for _ in open(os.path.join(folder, "commands.txt")))
            QMessageBox.information(self, "Render bundle", f"{n} scenes written to {written}.\n\nOn the cluster: "
                                    "sbatch submit.slurm (or ./render_local.sh on any machine); then copy the "
                                    "folder back and use 'Assemble a rendered bundle…'. See README.txt.")

    def assemble_bundle(self):
        from snow.gui.core import movie_bundle
        folder = QFileDialog.getExistingDirectory(self, "Rendered bundle folder", self.window._last_dir())
        if not folder:
            return
        if not os.path.isfile(os.path.join(folder, movie_bundle.BUNDLE_FILE)):
            QMessageBox.warning(self, "Assemble bundle", f"No {movie_bundle.BUNDLE_FILE} in {folder}.")
            return
        try:
            _, missing = movie_bundle.missing_renders(folder)
            if missing:
                QMessageBox.warning(self, "Assemble bundle", f"{len(missing)} scene(s) are not rendered yet "
                                    f"(e.g. {missing[0]}): render them first (the scripts skip the done ones).")
                return
            written = self._drive(movie_bundle.assemble_steps(folder))
        except Exception as err:
            QMessageBox.critical(self, "Assemble bundle", f"{type(err).__name__}: {err}")
            return
        if written:
            self.window.statusBar().showMessage(f"Movie written to {written}", 15000)
            QMessageBox.information(self, "Assemble bundle", f"Written: {written}")

    def preview_movie(self):
        specs = self.specs()
        if not specs:
            QMessageBox.information(self, "Preview", "Nothing to render (camera path: add at least two keyframes).")
            return
        self._save_settings()
        MoviePreview(self, specs).exec()

    def _estimate(self, n):
        """Estimated rendering time of n images from the test frame (2 images at once ≈ 1.4× faster)."""
        if self._test_seconds is None:
            return ""
        from snow.gui.core.povray import parallel_frames
        n_parallel = parallel_frames(self.pov_parallel.value())[0] if self._ray_tracer() else 1
        speedup = 1.0 + 0.4 * (n_parallel - 1) if n_parallel > 1 else 1.0
        total = self._test_seconds * n / speedup
        return (f"Test image: {self._test_seconds:.1f} s; whole movie ≈ "
                + (f"{total / 3600:.1f} h" if total >= 5400 else f"{total / 60:.1f} min" if total >= 90
                   else f"{total:.0f} s"))

    # --- rendering -----------------------------------------------------------------------------

    def _trail_setup(self, frames, mods):
        """(atom mask, {frame: positions}) for the trails, or None."""
        if not self.trails.isChecked():
            return None
        from snow.gui.core import expressions
        first = self._pipeline.evaluate(frames[0], mods)[0]
        text = self.trail_atoms.text().strip()
        if text:
            mask = np.asarray(expressions.evaluate(first, text)).astype(bool)
        else:
            sel = first.properties.get("Selection")
            if sel is None or not np.any(sel):
                sel = self.window.output.properties.get("Selection") if self.window.output is not None else None
            if sel is None or not np.any(sel) or len(sel) != first.n_atoms:
                raise ValueError("Atom trails: select the atoms (or give an expression)")
            mask = np.asarray(sel).astype(bool)
        if not mask.any():
            raise ValueError("Atom trails: no atoms match")
        return mask, {}, first.n_atoms, (first.box, first.pbc)

    def _trail_history(self, trail, frames, spec, frame, mods):
        """Past positions of the trail atoms (oldest first) ending at the image's own positions."""
        mask, cache, n_atoms, (box, pbc) = trail
        if frame.n_atoms != n_atoms:
            self._trail_warning = ("Atom trails need the same atoms in every image: a modifier changes their "
                                   "number")
            return []
        try:
            i = frames.index(spec.frame_a)
        except ValueError:
            return [frame.positions[mask]]
        history = []
        for f in frames[max(0, i - self.trail_length.value() + 1):i + 1]:
            if f not in cache:
                out = self._pipeline.evaluate(f, mods)[0]
                cache[f] = out.positions[mask] if out.n_atoms == n_atoms else None
            if cache[f] is not None:
                history.append(cache[f])
        history.append(frame.positions[mask])
        return movie_fx.unwrap(history, box, pbc)

    def _plot_point(self, plot, f, mods):
        """Add the attribute of frame f to the plot data."""
        y_name, x_name = self.inset_y.currentText(), self.inset_x.currentText()
        attrs = self._pipeline.evaluate(f, mods)[0].attributes
        y = attrs.get(y_name)
        x = f if x_name == "Frame" else attrs.get(x_name)
        if isinstance(y, (int, float, np.integer, np.floating)) and x is not None:
            plot["x"].append(float(x))
            plot["y"].append(float(y))

    def _plot_finish(self, plot, frames):
        y_name = self.inset_y.currentText()
        if len(plot["x"]) < 2:
            raise ValueError(f"Plot inset: '{y_name}' is not available in the frames")
        return {"frames": frames, "x": np.array(plot["x"]), "y": np.array(plot["y"]), "label": y_name,
                "x_label": self.inset_x.currentText()}

    def _cursor(self, plot, spec):
        """x of the plot cursor for an image (interpolated between the frames)."""
        frames, x = plot["frames"], plot["x"]
        try:
            i = frames.index(spec.frame_a)
            j = frames.index(spec.frame_b)
        except ValueError:
            return float(x[0])
        i, j = min(i, len(x) - 1), min(j, len(x) - 1)
        return float(x[i] + spec.fraction * (x[j] - x[i]))

    def render(self, specs, output, ext, only=None, bundle=None):
        """Render the images (PNG frame_#####.png) and assemble them in the main viewport, with a progress dialog;
        returns the output path, or None if cancelled. only: indices of the images to render (test frame)."""
        return self._drive(self.render_steps(specs, output, ext, only, bundle=bundle), only is None)

    def _drive(self, steps, show=True):
        """Run a step generator (done, total, label[, waiting]) with a progress dialog; its return value."""
        progress = QProgressDialog("Rendering frames…", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0 if show else 10 ** 6)
        try:
            while True:
                done, total, label, *rest = next(steps)
                waiting = bool(rest and rest[0])
                progress.setMaximum(max(total, 1))
                progress.setValue(min(done, total))
                progress.setLabelText(label)
                QApplication.processEvents()
                if progress.wasCanceled():
                    steps.close()
                    return None
                if waiting:
                    time.sleep(0.02)
        except StopIteration as stop:
            return stop.value
        finally:
            progress.close()

    def _apply_cam(self, viewport, state):
        cam = viewport.plotter.camera
        cam.position, cam.focal_point, cam.up = state["position"], state["focal_point"], state["view_up"]
        cam.view_angle = state.get("view_angle", cam.view_angle)
        cam.parallel_scale = state.get("parallel_scale", cam.parallel_scale)
        viewport._camera_initialized = True
        viewport.plotter.render()

    def render_steps(self, specs, output, ext, only=None, viewport=None, pipeline=None, camera=None, preview=False,
                     bundle=None):
        """Generator rendering the movie step by step: yields (images done, images to do, label, waiting) and
        returns the output path. viewport/pipeline/camera: those of a background render (default: the main
        window's, restored at the end); preview: viewport renderer at scale 1 whatever the settings; bundle:
        {folder, chunk, cpus, time_limit, extra, parallel}: write the scenes, commands and scripts of a render bundle
        instead of rendering (see snow.gui.core.movie_bundle)."""
        from snow.gui.core import movie_bundle
        w = self.window
        background = viewport is not None
        viewport = viewport or w.viewport
        self._rv = viewport
        self._pipeline = pipeline or w.pipeline
        base_mods = self._pipeline.snapshot() if pipeline is None else list(self._pipeline.modifiers)
        tracer = None if preview else self._ray_tracer()
        scale = 1 if preview else self.scale.value()
        template = self._template()
        eyes = ["left", "right"] if self._stereo_mode() is not None else ["mono"]
        offsets = movie_fx.shutter_offsets(self._blur_samples(), self.shutter.value())
        keep = bool(ext) and self.keep_frames.isChecked() and only is None and bundle is None
        if not ext:
            folder = output
        elif keep:
            folder = os.path.splitext(output)[0] + "_frames"
        else:
            folder = tempfile.mkdtemp(prefix="snow_movie_")
        os.makedirs(folder, exist_ok=True)
        work = tempfile.mkdtemp(prefix="snow_movie_work_")
        todo = list(range(len(specs))) if only is None else list(only)
        settings = self._settings_key()
        keys = [movie_fx.image_key(settings, s.to_dict()) for s in specs]
        if only is None and (keep or not ext) and bundle is None:
            done_before = movie_fx.reusable(folder, keys)
            todo = [k for k in todo if k not in done_before]
        original = viewport.frame
        original_camera = camera or w._camera_state()
        center_mode = viewport.settings.rotation_center
        moving = any(s.camera is not None for s in specs) or len(eyes) > 1
        if moving:
            viewport.settings.rotation_center = "free"        # the cameras decide where the view looks
        fg = viewport._fg()
        fade_color = {"black": "#000000", "white": "#ffffff"}.get(self.fade_color.currentText(),
                                                                   viewport.settings.background)
        duration = len(specs) / self.fps.value()
        from snow.gui.core.povray import PovCamera, cancel_render, finish_render, parallel_frames
        n_parallel, threads = parallel_frames(self.pov_parallel.value()) if tracer and only is None else (1, 0)
        running = []            # ray tracer jobs: (job, image k, eye, sample, (camera, height))
        records = {}            # image k -> state of its renders
        finished = [0]
        evaluated = {}
        total = len(todo)

        def evaluate(index, mods):
            key = (index, tuple(m.state_key() for m in mods))
            if key not in evaluated:
                if len(evaluated) > 8:
                    evaluated.clear()
                evaluated[key] = self._pipeline.evaluate(index, mods)[0]
            return evaluated[key]

        def frame_at(spec, mods, offset=0.0):
            f = float(np.clip(spec.fraction + offset, 0, 1))
            a = evaluate(spec.frame_a, mods)
            if spec.frame_b == spec.frame_a or f <= 1e-9:
                return a
            return movie_fx.interpolate_frames(a, evaluate(spec.frame_b, mods), f)

        def eye_states(spec):
            state = spec.camera or original_camera
            if len(eyes) == 1:
                return {"mono": state}
            conv = self.convergence_distance.value() if self.convergence.currentIndex() == 1 else None
            left, right = movie_fx.eye_cameras(state, self.eye_separation.value() / 100, conv)
            return {"left": left, "right": right}

        def view_camera(state):
            cam = viewport.plotter.camera
            return PovCamera(np.asarray(state["position"], float), np.asarray(state["focal_point"], float),
                             np.asarray(state["view_up"], float), state.get("view_angle", 30.0),
                             bool(cam.parallel_projection), state.get("parallel_scale", 1.0))

        def finalize(k):
            rec = records.pop(k)
            png = os.path.join(folder, f"frame_{k:05d}.png")
            movie_bundle.finalize_image(cfg, rec["public"], rec["images"], rec["cameras"], png, work)
            self.last_frame = png
            finished[0] += 1
            if keep and finished[0] % 10 == 0:
                movie_fx.write_manifest(folder, keys, self.fps.value(), {})

        def collect():
            """Complete the ray-tracer jobs that have finished."""
            for entry in list(running):
                job, k, eye, s, (camera, height) = entry
                if job.done():
                    running.remove(entry)
                    finish_render(job)
                    rec = records[k]
                    rec["images"][eye][s] = movie_fx.load_image(job.png_file)
                    rec["cameras"][eye] = (movie_bundle.camera_dict(camera), height)
                    rec["left"] -= 1
                    if rec["left"] == 0:
                        finalize(k)

        try:
            frames = self.frames() or sorted({s.frame_a for s in specs})      # range of the trails and the plot
            trail = self._trail_setup(frames, base_mods)
            plot = None
            if self.inset.isChecked():
                plot = {"x": [], "y": []}
                for k, f in enumerate(frames):
                    yield 0, total, f"Collecting the plot data ({k + 1}/{len(frames)})…", False
                    self._plot_point(plot, f, base_mods)
                plot = self._plot_finish(plot, frames)
            cfg = self.post_config(specs, eyes, len(offsets), fg, fade_color, duration, tracer, plot, preview)
            bundle_images, commands = [], []
            if bundle is not None:
                os.makedirs(os.path.join(bundle["folder"], "scenes"), exist_ok=True)
                os.makedirs(os.path.join(bundle["folder"], "renders"), exist_ok=True)
            for n_done, k in enumerate(todo):
                spec = specs[k]
                label = (f"Rendering image {n_done + 1}/{total} (frame {spec.frame_a}"
                         + (f" → {spec.frame_b}" if spec.frame_b != spec.frame_a and spec.fraction else "") + ")"
                         + (f", {n_parallel} at once" if n_parallel > 1 else "") + "…")
                yield finished[0], total, label, False
                mods = movie_fx.apply_overrides(base_mods, spec.overrides)
                frame = frame_at(spec, mods)
                states = eye_states(spec)
                species = frame.species() if "Color" not in frame.properties and len(frame.species()) <= 12 else None
                public = {"k": k, "time": spec.time,
                          "text": movie.format_overlay(template, frame.attributes, spec.frame_a),
                          "cursor": self._cursor(plot, spec) if plot is not None else None,
                          "trail": self._trail_history(trail, frames, spec, frame, mods) if trail else None,
                          "legend": {"color_legend": frame.color_legend, "species": species},
                          "annotations": viewport.annotation_items(frame) if tracer and viewport.annotations
                          else None}
                rec = {"public": public, "images": {e: [None] * len(offsets) for e in eyes}, "cameras": {},
                       "left": len(eyes) * len(offsets), "raws": []}
                records[k] = rec
                for eye in eyes:
                    for s, offset in enumerate(offsets):
                        sub = frame_at(spec, mods, offset) if offset else frame
                        if bundle is not None:
                            viewport.show_frame(sub)
                            self._apply_cam(viewport, states[eye])
                            commands.append(self._write_scene(bundle["folder"], f"raw_{k}_{eye}_{s}", rec, eye, s))
                            continue
                        if tracer:
                            while len(running) >= n_parallel:       # wait for a free slot
                                collect()
                                if len(running) >= n_parallel:
                                    yield finished[0], total, label, True
                        viewport.show_frame(sub)
                        self._apply_cam(viewport, states[eye])
                        png = os.path.join(work, f"raw_{k}_{eye}_{s}.png")
                        if tracer:
                            job, (camera, height) = self._povray_start(png, threads)
                            running.append((job, k, eye, s, (camera, height)))
                        else:
                            viewport.screenshot(png, scale=scale, transparent=self._alpha() and not preview)
                            rec["images"][eye][s] = movie_fx.load_image(png)
                            rec["cameras"][eye] = (movie_bundle.camera_dict(view_camera(states[eye])), None)
                            rec["left"] -= 1
                if bundle is not None:
                    records.pop(k)
                    bundle_images.append({"record": movie_bundle.to_json(rec["public"]), "raws": rec["raws"],
                                          "cameras": movie_bundle.to_json(rec["cameras"])})
                elif not tracer:
                    finalize(k)
            if bundle is not None:
                yield total, total, "Writing the bundle…", False
                return self._finish_bundle(bundle, cfg, bundle_images, commands, output, ext)
            while running:
                collect()
                if running:
                    yield finished[0], total, f"Finishing the last images ({len(running)} rendering)…", True
            if getattr(self, "_trail_warning", ""):
                w.statusBar().showMessage(self._trail_warning, 15000)
                self._trail_warning = ""
            if only is not None:
                return folder
            if keep or not ext:
                movie_fx.write_manifest(folder, keys, self.fps.value(), {})
            if not ext:
                return folder
            yield total, total, "Encoding…", False
            return movie.assemble(folder, output, self.fps.value(), **self._encode_options())
        finally:
            for entry in running:
                cancel_render(entry[0])
            viewport.settings.rotation_center = center_mode
            if not background:
                if original is not None:
                    viewport.show_frame(original)
                if moving:
                    w._apply_camera(original_camera)
            shutil.rmtree(work, ignore_errors=True)
            if ext and not keep:
                shutil.rmtree(folder, ignore_errors=True)
            elif keep:
                movie_fx.write_manifest(folder, [key if os.path.isfile(os.path.join(folder, f"frame_{k:05d}.png"))
                                                 else None for k, key in enumerate(keys)], self.fps.value(), {})

    def post_config(self, specs, eyes, samples, fg, fade_color, duration, tracer, plot, preview=False):
        """Configuration of the post-processing of the images (snow.gui.core.movie_bundle.finalize_image)."""
        from dataclasses import asdict
        color = self.trail_color.currentText()
        cfg = {"eyes": eyes, "stereo": self.stereo.currentText(), "samples": samples, "fg": fg,
               "fade_color": fade_color, "duration": duration, "n_images": len(specs), "tracer": bool(tracer),
               "alpha": self._alpha() and not preview, "legend": self.legend.isChecked(),
               "scale_bar": asdict(self.window.viewport.scale_bar_style())
               if tracer and self.scale_bar.isChecked() else None,
               "trail": {"color": None if color.startswith("rainbow") else color,
                         "width": self.trail_width.value() / 1000, "fade": self.trail_fade.isChecked()},
               "inset": None, "progress": self.progress_position.currentText() if self.progress_bar.isChecked()
               else None,
               "title": {"title": self.title.text(), "subtitle": self.subtitle.text(),
                         "time": self.title_time.value()}
               if self.title_box.isChecked() and self.title.text().strip() else None,
               "fade": {"in": self.fade_in.value(), "out": self.fade_out.value()} if self.fade_box.isChecked()
               else None,
               "text_position": self.position.currentText(), "text_size": self.text_size.value() / 100}
        if plot is not None:
            cfg["inset"] = {"x": plot["x"].tolist(), "y": plot["y"].tolist(), "label": plot["label"],
                            "x_label": plot["x_label"], "position": self.inset_position.currentText(),
                            "size": self.inset_size.value() / 100, "window": self.inset_window.value() or None}
        return cfg

    def _write_scene(self, folder, name, rec, eye, sample):
        """Scene file of the current view for a render bundle: (output png, command)."""
        from snow.gui.core import movie_bundle, renderers
        tracer = self._ray_tracer()
        scene, camera, height = self._scene_and_camera()
        options = self.renderer_options(int(movie_bundle.THREADS_SENTINEL))
        scene_rel = os.path.join("scenes", name + renderers.EXTENSIONS[tracer])
        png_rel = os.path.join("renders", name + ".png")
        renderers.module(tracer).write_scene(os.path.join(folder, scene_rel), scene, camera, options)
        rec["raws"].append([eye, sample, png_rel])
        rec["cameras"][eye] = (movie_bundle.camera_dict(camera), height)
        program = "povray" if tracer == "POV-Ray" else "tachyon"
        return png_rel, [program] + renderers.module(tracer).render_arguments(scene_rel, png_rel, options)

    def _finish_bundle(self, bundle, cfg, images, commands, output, ext):
        from snow.gui.core import movie_bundle
        folder = bundle["folder"]
        encode = dict(self._encode_options(), ext=ext)
        with open(os.path.join(folder, movie_bundle.BUNDLE_FILE), "w") as f:
            json.dump(movie_bundle.to_json({"config": cfg, "images": images, "fps": self.fps.value(),
                                            "output": output, "encode": encode,
                                            "renderer": self._ray_tracer()}), f)
        movie_bundle.write_bundle_scripts(folder, commands, "povray" if self._ray_tracer() == "POV-Ray"
                                          else "tachyon", bundle["chunk"], bundle["cpus"], bundle["time_limit"],
                                          bundle["extra"], "snow_movie", bundle["parallel"])
        return folder

    def _scene_and_camera(self):
        """Scene of the render viewport and the camera framing the render size: (scene, camera, height)."""
        from snow.gui.core.povray import fit_camera
        viewport = getattr(self, "_rv", None) or self.window.viewport
        scene, camera = viewport.pov_scene()
        if self.per_element.isChecked():
            try:        # per-element materials chosen in the render dialog
                saved = json.loads(QSettings("pySNOW", "snow-gui").value("povray/materials", "{}"))
                scene.materials = [saved.get(str(el), "Default") for el in viewport.frame.elements]
            except (TypeError, ValueError):
                pass
        size = viewport.plotter.window_size
        width, height = self.width_px.value(), self.height_px.value()
        return scene, fit_camera(camera, size[0], size[1], width / height), height

    def _povray_start(self, png, threads=0):
        """Start the ray-traced render (POV-Ray or Tachyon) of the current view: (job, (camera, height)) to finish
        later."""
        from snow.gui.core import renderers
        name = self._ray_tracer() or "POV-Ray"
        scene, camera, height = self._scene_and_camera()
        return (renderers.module(name).start_render(png, scene, camera, self.renderer_options(threads)),
                (camera, height))


class MoviePreview(QDialog):
    """The movie at viewport speed: images rendered off-screen (half the viewport size, every extra included) and
    shown as they come; scrub with the slider, play at the movie speed."""

    def __init__(self, movie_dialog, specs):
        super().__init__(movie_dialog)
        from PySide6.QtWidgets import QSlider
        from snow.gui.app.viewport import Viewport
        from snow.gui.core.pipeline import Pipeline
        w = movie_dialog.window
        self.movie, self.specs = movie_dialog, specs
        self.setWindowTitle("Movie preview")
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        self.image = QLabel("Rendering…")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(400, 300)
        layout.addWidget(self.image, 1)
        row = QHBoxLayout()
        self.play = QPushButton(icons.icon("play"), "")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._show)
        self.position = QLabel()
        self.position.setMinimumWidth(150)
        row.addWidget(self.play)
        row.addWidget(self.slider, 1)
        row.addWidget(self.position)
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setProperty("muted", True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        size = w.viewport.plotter.window_size
        self.viewport = Viewport(offscreen_size=(max(160, size[0] // 2), max(120, size[1] // 2)))
        import copy
        self.viewport.set_settings(copy.deepcopy(w.viewport.settings))
        self.viewport.annotations = list(w.viewport.annotations)
        self.folder = tempfile.mkdtemp(prefix="snow_movie_preview_")
        self.steps = movie_dialog.render_steps(specs, self.folder, "", viewport=self.viewport,
                                               pipeline=Pipeline(w.pipeline.source, w.pipeline.snapshot()),
                                               camera=w._camera_state(), preview=True)
        self.available = 0
        self.rendered = False
        self.render_timer = QTimer(self)
        self.render_timer.setInterval(10)
        self.render_timer.timeout.connect(self._render_step)
        self.render_timer.start()
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(max(15, int(1000 / movie_dialog.fps.value())))
        self.play_timer.timeout.connect(self._advance)
        self._t0 = time.time()

    def _render_step(self):
        end = time.time() + 0.04
        try:
            while time.time() < end:
                _done, _total, label, _waiting = next(self.steps)
        except StopIteration:
            self.rendered = True
            self.render_timer.stop()
            label = ""
        except Exception as err:
            self.rendered = True
            self.render_timer.stop()
            self.status.setText(f"⚠ {type(err).__name__}: {err}")
            return
        n = sum(1 for k in range(len(self.specs)) if os.path.isfile(self._path(k)))
        if n != self.available:
            follow = self.slider.value() >= self.available - 1
            self.available = n
            self.slider.setRange(0, max(0, n - 1))
            if follow and not self.play.isChecked():
                self.slider.setValue(n - 1)
        elapsed = time.time() - self._t0
        self.status.setText(f"{n}/{len(self.specs)} images ready" + (f" — {label}" if label else "")
                            + (f" (preview rendered in {elapsed:.0f} s)" if self.rendered else ""))

    def _path(self, k):
        return os.path.join(self.folder, f"frame_{k:05d}.png")

    def _show(self, k):
        pixmap = QPixmap(self._path(k))
        if not pixmap.isNull():
            self.image.setPixmap(pixmap.scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        spec = self.specs[k] if k < len(self.specs) else None
        if spec is not None:
            frame = f"frame {spec.frame_a}" + (f"→{spec.frame_b} ({spec.fraction:.2f})" if spec.fraction else "")
            self.position.setText(f"{k + 1}/{len(self.specs)} · {spec.time:.2f} s · {frame}")

    def _toggle_play(self, on):
        self.play.setIcon(icons.icon("pause" if on else "play"))
        if on:
            self.play_timer.start()
        else:
            self.play_timer.stop()

    def _advance(self):
        if self.available:
            self.slider.setValue((self.slider.value() + 1) % self.available)

    def reject(self):
        self.render_timer.stop()
        self.play_timer.stop()
        if not self.rendered:
            self.steps.close()
        self.viewport.close()
        shutil.rmtree(self.folder, ignore_errors=True)
        super().reject()
