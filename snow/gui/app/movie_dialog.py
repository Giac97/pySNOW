"""Export a movie of the trajectory (viewport, POV-Ray or Tachyon frames, text overlay with frame attributes), with a
fixed camera, an orbit around the rotation center or a camera path through keyframes."""

import json
import os
import shutil
import tempfile
import time

from PySide6.QtCore import QRectF, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QMessageBox, QProgressDialog, QPushButton, QSpinBox, QVBoxLayout)

from snow.gui.app import icons
from snow.gui.core import camera_path, movie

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


class MovieDialog(QDialog):
    """Frames are evaluated with the current pipeline, drawn with the current camera and display settings."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.setWindowTitle("Export movie")
        self.store = QSettings("pySNOW", "snow-gui")
        n = window.pipeline.n_frames
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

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
        form.addRow("Frames", rng)
        self.count = QLabel()
        self.count.setProperty("muted", True)
        form.addRow("", self.count)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(0.5, 120)
        self.fps.setValue(float(self.store.value("movie/fps", 10)))
        form.addRow("Frames per second", self.fps)

        self._build_camera(form)

        self.format = QComboBox()
        self.format.addItems(list(movie.FORMATS))
        self.format.setCurrentText(self.store.value("movie/format", "MP4 (H.264)"))
        form.addRow("Format", self.format)
        out = QHBoxLayout()
        self.path = QLineEdit(os.path.join(window._last_dir(), "movie.mp4"))
        browse = QPushButton()
        browse.setIcon(icons.icon("open"))
        browse.clicked.connect(self._browse)
        out.addWidget(self.path, 1)
        out.addWidget(browse)
        form.addRow("Output", out)

        self.renderer = QComboBox()
        self.renderer.addItems(["Viewport", "POV-Ray", "Tachyon"])
        self.renderer.setCurrentText(self.store.value("movie/renderer", "Viewport"))
        self.renderer.setToolTip("POV-Ray renders every frame with shadows and glossy materials (much slower). "
                                 "Tachyon: ambient occlusion, outlines and depth cueing as set in the render dialog, "
                                 "fast with large structures")
        form.addRow("Renderer", self.renderer)
        size = QHBoxLayout()
        self.width_px = QSpinBox()
        self.height_px = QSpinBox()
        for w, v in ((self.width_px, 1280), (self.height_px, 720)):
            w.setRange(64, 8192)
            w.setSingleStep(16)
            w.setValue(int(self.store.value(f"movie/{'w' if w is self.width_px else 'h'}", v)))
        size.addWidget(self.width_px)
        size.addWidget(QLabel("×"))
        size.addWidget(self.height_px)
        size.addStretch(1)
        self.size_row = size
        form.addRow("Size (ray tracer)", size)
        from snow.gui.core.povray import QUALITIES, parallel_frames
        self.pov_quality = QComboBox()
        self.pov_quality.addItems(list(QUALITIES))
        self.pov_quality.setCurrentText(self.store.value("movie/pov_quality", "Good"))
        self.pov_quality.setToolTip("Draft: no antialiasing, hard shadows (several times faster). Best: about 4× "
                                    "slower than Good")
        form.addRow("Quality (ray tracer)", self.pov_quality)
        self.pov_parallel = QSpinBox()
        self.pov_parallel.setRange(0, max(1, os.cpu_count() or 1))
        self.pov_parallel.setSpecialValueText(f"auto ({parallel_frames()[0]})")
        self.pov_parallel.setValue(int(self.store.value("movie/pov_parallel", 0) or 0))
        self.pov_parallel.setToolTip("Ray-traced frames rendered at the same time (the cores are shared between them). "
                                     "Each frame has a second or two of single-threaded work: 2 at a time is "
                                     "typically ~1.4× faster than one after the other")
        form.addRow("Frames at once (ray tracer)", self.pov_parallel)
        self.scale = QSpinBox()
        self.scale.setRange(1, 4)
        self.scale.setValue(2)
        self.scale.setToolTip("Resolution multiplier of the viewport screenshots")
        form.addRow("Scale (viewport)", self.scale)

        self.overlay = QLineEdit(self.store.value("movie/overlay", DEFAULT_OVERLAY))
        self.overlay.setToolTip("Attributes of the frame in braces, with an optional format, e.g.\n"
                                "Frame {Frame}   t = {Time (ps):.2f} ps   T = {Temperature (K):.0f} K\n"
                                "Use \\n for a new line. Empty: no text.")
        form.addRow("Overlay text", self.overlay)
        self.attrs = QComboBox()
        self.attrs.addItem("Insert attribute…")
        if window.output is not None:
            self.attrs.addItems(sorted(window.output.attributes))
        self.attrs.activated.connect(self._insert_attribute)
        form.addRow("", self.attrs)
        pos = QHBoxLayout()
        self.position = QComboBox()
        self.position.addItems(POSITIONS)
        self.text_size = QDoubleSpinBox()
        self.text_size.setRange(1, 15)
        self.text_size.setValue(3.5)
        self.text_size.setSuffix(" % of height")
        pos.addWidget(self.position)
        pos.addWidget(self.text_size)
        form.addRow("Text position", pos)
        self.preview = QLabel()
        self.preview.setProperty("muted", True)
        self.preview.setWordWrap(True)
        form.addRow("Preview", self.preview)

        self.ffmpeg_note = QLabel()
        self.ffmpeg_note.setWordWrap(True)
        layout.addWidget(self.ffmpeg_note)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        export = buttons.addButton("Export", QDialogButtonBox.AcceptRole)
        export.setIcon(icons.icon("play", color="#ffffff"))
        export.setProperty("accent", True)
        buttons.accepted.connect(self.export)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for w in (self.start, self.stop, self.step, self.duration):
            w.valueChanged.connect(self._update)
        self.fps.valueChanged.connect(self._update)
        self.camera_mode.currentIndexChanged.connect(self._camera_mode_changed)
        self.play_frames.toggled.connect(self._update)
        self._camera_mode_changed()
        self.format.currentTextChanged.connect(self._format_changed)
        self.renderer.currentTextChanged.connect(self._update)
        self.overlay.textChanged.connect(self._update)
        self._format_changed()

    # --- camera ------------------------------------------------------------------------------

    CAMERA_MODES = ["Fixed (current view)", "Orbit around the rotation center", "Camera path (keyframes)"]

    def _build_camera(self, form):
        self._form = form
        self.camera_mode = QComboBox()
        self.camera_mode.addItems(self.CAMERA_MODES)
        self.camera_mode.setCurrentIndex(int(self.store.value("movie/camera_mode", 0) or 0))
        self.camera_mode.setToolTip("Fixed: one image per trajectory frame. Orbit and path: the camera moves for "
                                    "the given duration; the trajectory can play along")
        form.addRow("Camera", self.camera_mode)
        self.orbit_box = QGroupBox("Orbit")
        of = QFormLayout(self.orbit_box)
        self.orbit_degrees = QDoubleSpinBox()
        self.orbit_degrees.setRange(-3600, 3600)
        self.orbit_degrees.setValue(360)
        self.orbit_degrees.setSuffix("°")
        of.addRow("Rotation", self.orbit_degrees)
        self.orbit_axis = QComboBox()
        self.orbit_axis.addItems(["view up", "x", "y", "z"])
        self.orbit_axis.setToolTip("view up: turntable around the vertical of the screen")
        of.addRow("Axis", self.orbit_axis)
        self.orbit_wobble = QDoubleSpinBox()
        self.orbit_wobble.setRange(0, 80)
        self.orbit_wobble.setSuffix("°")
        self.orbit_wobble.setToolTip("Tilt up and down once during the orbit")
        of.addRow("Tilt (wobble)", self.orbit_wobble)
        form.addRow(self.orbit_box)
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.5, 3600)
        self.duration.setValue(float(self.store.value("movie/duration", 8.0)))
        self.duration.setSuffix(" s")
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
        self.key_duration = QDoubleSpinBox()
        self.key_duration.setRange(0.0, 600)
        self.key_duration.setValue(2.0)
        self.key_duration.setSuffix(" s to next")
        self.key_hold = QDoubleSpinBox()
        self.key_hold.setRange(0.0, 600)
        self.key_hold.setSuffix(" s hold")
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
        self.duration.setVisible(mode == 1)
        self.form_label(self.duration).setVisible(mode == 1)
        self.path_box.setVisible(mode == 2)
        self.play_frames.setVisible(mode != 0)
        self.adjustSize()
        self._update()

    def form_label(self, widget):
        label = self._form.labelForField(widget)
        return label if label is not None else QLabel()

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

    def images(self):
        """[(trajectory frame, camera state or None)] of every image of the movie."""
        frames = self.frames()
        mode = self.camera_mode.currentIndex()
        fps = self.fps.value()
        current = self.window.current_frame_index
        if mode == 0:
            return [(i, None) for i in frames]
        if mode == 1:
            n = max(1, int(round(self.duration.value() * fps)))
            cams = camera_path.orbit(self.window._camera_state(), n, self.orbit_degrees.value(),
                                     self.orbit_axis.currentText(), self.orbit_wobble.value())
        else:
            if len(self.cam_path.keyframes) < 2:
                return []
            self.cam_path.easing = self.easing.currentText()
            samples = self.cam_path.sample(fps)
            cams = [c for c, _ in samples]
            n = len(cams)
            keyed = [f for _, f in samples]
            if any(f >= 0 for f in keyed):
                return list(zip(keyed, cams))
        traj = camera_path.trajectory_frames(frames, n) if self.play_frames.isChecked() else [current] * n
        return list(zip(traj, cams))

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

    # --- form ----------------------------------------------------------------------------------

    def _browse(self):
        ext = movie.FORMATS[self.format.currentText()]
        if not ext:
            path = QFileDialog.getExistingDirectory(self, "Folder for the frames", os.path.dirname(self.path.text()))
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Movie", self.path.text(), f"*{ext}")
        if path:
            self.path.setText(path)

    def _format_changed(self, *args):
        ext = movie.FORMATS[self.format.currentText()]
        base = os.path.splitext(self.path.text())[0]
        self.path.setText(base + ext if ext else base + "_frames")
        self._update()

    def _insert_attribute(self, index):
        if index > 0:
            name = self.attrs.itemText(index)
            self.overlay.insert(("  " if self.overlay.text() else "") + f"{name} = {{{name}:.4g}}")
            self.attrs.setCurrentIndex(0)

    def frames(self):
        return movie.frame_numbers(self.start.value(), self.stop.value(), self.step.value())

    def _template(self):
        return self.overlay.text().replace("\\n", "\n")

    def _update(self, *args):
        if not hasattr(self, "count") or not hasattr(self, "camera_mode"):
            return
        if not hasattr(self, "renderer") or not hasattr(self, "cam_path"):
            return
        n = len(self.images())
        if self.camera_mode.currentIndex() == 2 and len(self.cam_path.keyframes) < 2:
            self.count.setText("Add at least two keyframes")
        else:
            self.count.setText(f"{n} image(s), {n / self.fps.value():.1f} s")
        pov = self.renderer.currentText() != "Viewport"
        self.width_px.setEnabled(pov)
        self.height_px.setEnabled(pov)
        self.pov_quality.setEnabled(pov)
        self.pov_parallel.setEnabled(pov)
        self.scale.setEnabled(not pov)
        out = self.window.output
        self.preview.setText(movie.format_overlay(self._template(), out.attributes if out is not None else {},
                                                  self.window.current_frame_index) or "(no text)")
        ext = movie.FORMATS[self.format.currentText()]
        if ext in (".mp4", ".webm") and movie.find_ffmpeg() is None:
            self.ffmpeg_note.setText("⚠ ffmpeg not found: install it (conda install ffmpeg, or pip install "
                                     "imageio-ffmpeg) or export a GIF or PNG frames.")
        else:
            self.ffmpeg_note.setText("")

    # --- export --------------------------------------------------------------------------------

    def export(self):
        images = self.images()
        if not images:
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
        for key, value in (("fps", self.fps.value()), ("format", self.format.currentText()),
                           ("camera_mode", self.camera_mode.currentIndex()), ("duration", self.duration.value()),
                           ("pov_quality", self.pov_quality.currentText()), ("renderer", self.renderer.currentText()),
                           ("pov_parallel", self.pov_parallel.value()),
                           ("overlay", self.overlay.text()), ("w", self.width_px.value()),
                           ("h", self.height_px.value())):
            self.store.setValue(f"movie/{key}", value)
        try:
            written = self.render(images, output, ext)
        except Exception as err:
            QMessageBox.critical(self, "Export movie", f"{type(err).__name__}: {err}")
            return
        if written:
            self.window.statusBar().showMessage(f"Movie written to {written}", 10000)
            self.accept()

    def render(self, images, output, ext):
        """Render the images [(trajectory frame, camera state or None)] (PNG) and assemble them; returns the
        output path, or None if cancelled."""
        w = self.window
        viewport = w.viewport
        mods = w.pipeline.snapshot()
        pov = self.renderer.currentText() != "Viewport"
        template = self._template()
        folder = output if not ext else tempfile.mkdtemp(prefix="snow_movie_")
        os.makedirs(folder, exist_ok=True)
        progress = QProgressDialog("Rendering frames…", "Cancel", 0, len(images) + 1, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        original = w.output
        original_camera = w._camera_state()
        center_mode = viewport.settings.rotation_center
        moving = any(cam is not None for _, cam in images)
        if moving and self.camera_mode.currentIndex() == 2:
            viewport.settings.rotation_center = "free"        # the path decides where the camera looks
        fg = viewport._fg()
        cache = {}
        from snow.gui.core.povray import cancel_render, finish_render, parallel_frames
        n_parallel, threads = parallel_frames(self.pov_parallel.value()) if pov else (1, 0)
        running = []            # ray tracer jobs: (job, finishing data)
        done = [0]

        def finish(entry):
            job, (camera, text, height) = entry
            finish_render(job)
            self._pov_decorate(job.png_file, camera, height)
            draw_overlay(job.png_file, text, self.position.currentText(), self.text_size.value() / 100, fg)
            done[0] += 1

        def wait_for_slot(limit):
            """Keep the GUI alive while at most `limit` renders run (the finished ones are completed)."""
            while len(running) > limit:
                for entry in list(running):
                    if entry[0].done():
                        running.remove(entry)
                        finish(entry)
                if len(running) > limit:
                    if progress.wasCanceled():
                        return False
                    progress.setValue(done[0])
                    QApplication.processEvents()
                    time.sleep(0.02)
            return True

        try:
            for k, (index, cam) in enumerate(images):
                if progress.wasCanceled():
                    return None
                progress.setLabelText(f"Rendering image {k + 1}/{len(images)} (frame {index})"
                                      + (f", {n_parallel} at once" if n_parallel > 1 else "") + "…")
                progress.setValue(done[0] if pov else k)
                QApplication.processEvents()
                index = index if index >= 0 else w.current_frame_index
                if index not in cache:
                    cache.clear()
                    cache[index] = w.pipeline.evaluate(index, mods)[0]
                frame = cache[index]
                viewport.show_frame(frame)
                if cam is not None:
                    w._apply_camera(cam)
                png = os.path.join(folder, f"frame_{k:05d}.png")
                text = movie.format_overlay(template, frame.attributes, index)
                if pov:
                    if not wait_for_slot(n_parallel - 1):
                        return None
                    job, (camera, height) = self._povray_start(png, threads)
                    running.append((job, (camera, text, height)))
                else:
                    viewport.screenshot(png, scale=self.scale.value())
                    draw_overlay(png, text, self.position.currentText(), self.text_size.value() / 100, fg)
            if pov and not wait_for_slot(0):
                return None
            if not ext:
                return folder
            progress.setLabelText("Encoding…")
            progress.setValue(len(images))
            QApplication.processEvents()
            return movie.assemble(folder, output, self.fps.value())
        finally:
            for entry in running:
                cancel_render(entry[0])
            progress.close()
            viewport.settings.rotation_center = center_mode
            if original is not None:
                viewport.show_frame(original)
            if moving:
                w._apply_camera(original_camera)
            if ext:
                shutil.rmtree(folder, ignore_errors=True)

    def _povray_start(self, png, threads=0):
        """Start the ray-traced render (POV-Ray or Tachyon) of the current view: (job, (camera, height)) to finish
        later."""
        from snow.gui.app.povray_dialog import tachyon_settings
        from snow.gui.core import renderers
        from snow.gui.core.povray import fit_camera
        name = self.renderer.currentText() if self.renderer.currentText() in renderers.RENDERERS else "POV-Ray"
        viewport = self.window.viewport
        scene, camera = viewport.pov_scene()
        try:        # per-element materials chosen in the render dialog
            import json
            saved = json.loads(QSettings("pySNOW", "snow-gui").value("povray/materials", "{}"))
            scene.materials = [saved.get(str(el), "Default") for el in viewport.frame.elements]
        except (TypeError, ValueError):
            pass
        size = viewport.plotter.window_size
        width, height = self.width_px.value(), self.height_px.value()
        camera = fit_camera(camera, size[0], size[1], width / height)
        s = viewport.settings
        bottom, top = QColor(s.background), QColor(s.background_top)
        options = renderers.make_options(name, width=width, height=height, quality=self.pov_quality.currentText(),
                                         threads=threads, background=(bottom.redF(), bottom.greenF(), bottom.blueF()),
                                         background_top=(top.redF(), top.greenF(), top.blueF()) if s.gradient else None,
                                         **tachyon_settings())
        self._pov_annotations = (viewport.annotation_items() if viewport.annotations else None, viewport._fg(),
                                 s.show_scale_bar, viewport.scale_bar_style())
        return renderers.module(name).start_render(png, scene, camera, options), (camera, height)

    def _pov_decorate(self, png, camera, height):
        """Annotations and scale bar on a rendered frame (they depend on the camera of that frame)."""
        annotations, fg, scale_bar, style = self._pov_annotations
        if annotations:
            from snow.gui.core.annotations import draw_on_image
            draw_on_image(png, annotations, camera, fg)
        if scale_bar:
            from snow.gui.core.povray import add_scale_bar
            add_scale_bar(png, camera, height, fg, style=style)

    def _povray(self, png):
        """Render the current view with the ray tracer and wait (single image)."""
        from snow.gui.core.povray import finish_render
        job, (camera, height) = self._povray_start(png)
        finish_render(job)
        self._pov_decorate(png, camera, height)
