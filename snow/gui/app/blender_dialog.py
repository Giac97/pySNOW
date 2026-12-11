"""Export of the scene for path tracing: a Blender (Cycles) scene script, rendered in the background with the
progress read from Blender's output; glTF/OBJ for other renderers; OSPRay through VTK when available
(snow.gui.core.blender_export does the work)."""

import json
import os
from dataclasses import asdict

from PySide6.QtCore import QProcess, QSettings, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar,
                               QProgressDialog, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from snow.gui.app import icons
from snow.gui.core import blender_export as B

STORE_KEY = "blender/options"


def _spin(lo, hi, value, step=None, decimals=None):
    w = QDoubleSpinBox() if decimals is not None else QSpinBox()
    w.setRange(lo, hi)
    if decimals is not None:
        w.setDecimals(decimals)
    if step:
        w.setSingleStep(step)
    w.setValue(value)
    return w


class BlenderDialog(QDialog):
    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.viewport = window.viewport
        self.store = QSettings("pySNOW", "snow-gui")
        self.process = None
        self.blender = B.find_blender()
        self._progress_state = {}
        self.setWindowTitle("Path-traced rendering (Blender, glTF, OSPRay)")
        self.resize(980, 640)
        o = self._stored_options()

        layout = QHBoxLayout(self)
        left = QWidget()
        form = QFormLayout(left)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(440)
        layout.addWidget(scroll)

        row = QHBoxLayout()
        base = window._last_dir() if hasattr(window, "_last_dir") else os.getcwd()
        self.folder = QLineEdit(os.path.join(base, "blender_scene"))
        self.folder.setToolTip("Folder of the scene: scene.py (Blender script), scene.json (settings, editable), "
                               "scene_data.npz (atoms), scene.blend and the renders")
        browse = QPushButton(icons.icon("open"), "")
        browse.clicked.connect(self._browse)
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        form.addRow("Scene folder", row)
        self.output = QLineEdit(o.output)
        self.output.setToolTip("Image written by Blender (relative to the scene folder); animations add _0000…")
        form.addRow("Image", self.output)

        w, h = self.viewport.plotter.window_size
        self._aspect = w / h
        self.width = _spin(64, 16000, o.width)
        self.height = _spin(64, 16000, int(round(o.width / self._aspect)))
        self.keep = QCheckBox("Viewport aspect")
        self.keep.setChecked(True)
        self.width.valueChanged.connect(lambda v: self.keep.isChecked() and self.height.setValue(
            int(round(v / self._aspect))))
        size = QHBoxLayout()
        for widget in (self.width, QLabel("×"), self.height, self.keep):
            size.addWidget(widget)
        form.addRow("Size (px)", size)

        render = QGroupBox("Renderer")
        rf = QFormLayout(render)
        self.engine = QComboBox()
        self.engine.addItems(B.ENGINES)
        self.engine.setCurrentText(o.engine)
        self.engine.setToolTip("Cycles: path tracing (reflections, soft shadows, global illumination). EEVEE: "
                               "real-time rasterizer, much faster previews")
        rf.addRow("Engine", self.engine)
        self.samples = _spin(1, 100000, o.samples)
        rf.addRow("Samples", self.samples)
        self.denoise = QCheckBox("Denoise (OpenImageDenoise / OptiX)")
        self.denoise.setChecked(o.denoise)
        rf.addRow(self.denoise)
        self.gpu = QCheckBox("Use the GPU if available (OptiX, CUDA, HIP, oneAPI, Metal)")
        self.gpu.setChecked(o.gpu)
        rf.addRow(self.gpu)
        self.transparent = QCheckBox("Transparent background")
        self.transparent.setChecked(o.transparent)
        rf.addRow(self.transparent)
        self.view_transform = QComboBox()
        self.view_transform.addItems(["Standard", "AgX", "Filmic"])
        self.view_transform.setCurrentText(o.view_transform)
        self.view_transform.setToolTip("Standard: the pySNOW colors. AgX/Filmic: photographic tone mapping (softer "
                                       "highlights, less saturated)")
        rf.addRow("Color transform", self.view_transform)
        form.addRow(render)

        light = QGroupBox("Lights")
        lf = QFormLayout(light)
        self.lighting = QComboBox()
        self.lighting.addItems(B.LIGHTING)
        self.lighting.setCurrentText(o.lighting)
        self.lighting.setToolTip("studio: key sun + two area lights + world; sun: one sun + world; world: uniform "
                                 "ambient light only; hdri: an environment image")
        lf.addRow("Lighting", self.lighting)
        self.light_strength = _spin(0, 100, o.light_strength, 0.1, 2)
        lf.addRow("Light strength", self.light_strength)
        self.world_color = QLineEdit(o.world_color)
        lf.addRow("World color", self.world_color)
        self.world_strength = _spin(0, 100, o.world_strength, 0.05, 2)
        lf.addRow("World strength", self.world_strength)
        hrow = QHBoxLayout()
        self.hdri = QLineEdit(o.hdri_path)
        self.hdri.setPlaceholderText("equirectangular .hdr / .exr")
        hb = QPushButton(icons.icon("open"), "")
        hb.clicked.connect(self._browse_hdri)
        hrow.addWidget(self.hdri, 1)
        hrow.addWidget(hb)
        lf.addRow("HDRI", hrow)
        self.background = QLineEdit(o.background)
        self.background.setPlaceholderText(f"viewport ({self.viewport.settings.background})")
        lf.addRow("Background", self.background)
        form.addRow(light)

        geo = QGroupBox("Materials and geometry")
        gf = QFormLayout(geo)
        s = self.viewport.settings
        self.metallic = _spin(0, 1, s.metallic, 0.05, 2)
        gf.addRow("Metallic (metals)", self.metallic)
        self.roughness = _spin(0, 1, s.roughness, 0.05, 2)
        gf.addRow("Roughness", self.roughness)
        self.coat = _spin(0, 1, o.coat, 0.05, 2)
        gf.addRow("Clear coat", self.coat)
        self.segments = _spin(8, 128, o.sphere_segments)
        gf.addRow("Sphere segments", self.segments)
        self.bond_radius = _spin(0.0, 2, o.bond_radius, 0.02, 3)
        self.bond_radius.setSpecialValueText("auto")
        self.bond_radius.setToolTip("auto: 0.18 Å, at most 40% of the smallest bonded atom radius")
        gf.addRow("Bond radius (Å)", self.bond_radius)
        self.cell_radius = _spin(0.005, 1, o.cell_radius, 0.01, 3)
        gf.addRow("Cell radius (Å)", self.cell_radius)
        note = QLabel("Atom radii and colors, bonds, cell, sites and meshes are taken from the viewport (radius "
                      "scale, color coding, transparency included).")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        gf.addRow(note)
        form.addRow(geo)

        anim = QGroupBox("Frames")
        af = QFormLayout(anim)
        self.frames_mode = QComboBox()
        self.frames_mode.addItems(["Current frame", "Trajectory (animation)"])
        af.addRow("Export", self.frames_mode)
        n = max(1, window.pipeline.n_frames)
        self.first = _spin(0, n - 1, 0)
        self.last = _spin(0, n - 1, n - 1)
        self.every = _spin(1, 100000, max(1, n // 200))
        frow = QHBoxLayout()
        for text, widget in (("from", self.first), ("to", self.last), ("every", self.every)):
            frow.addWidget(QLabel(text))
            frow.addWidget(widget)
        af.addRow(frow)
        self.anim_mode = QComboBox()
        self.anim_mode.addItems(B.ANIMATION)
        self.anim_mode.setCurrentText(o.animation)
        self.anim_mode.setToolTip("shape keys: one set of objects with keyframed positions (same atoms in all frames; "
                                  "colors and bonds of the first frame); objects per frame: everything per frame "
                                  "(changing atoms, colors, bonds), heavier")
        af.addRow("Animation", self.anim_mode)
        self.fps = _spin(1, 240, o.fps)
        af.addRow("Frame rate", self.fps)
        form.addRow(anim)
        self.save_blend = QCheckBox("Save scene.blend (open it in Blender to tweak the scene)")
        self.save_blend.setChecked(o.save_blend)
        form.addRow(self.save_blend)

        osp = QGroupBox("OSPRay (VTK)")
        of = QFormLayout(osp)
        self.osp_samples = _spin(1, 4096, 16)
        of.addRow("Samples per pixel", self.osp_samples)
        self.osp_renderer = QComboBox()
        self.osp_renderer.addItems(["pathtracer", "scivis"])
        of.addRow("Renderer", self.osp_renderer)
        form.addRow(osp)

        right = QVBoxLayout()
        layout.addLayout(right, 1)
        found = QLabel(f"Blender: {self.blender}" if self.blender else
                       "Blender not found (install it from blender.org, put it on the PATH or set $SNOW_BLENDER). "
                       "The script can still be written and run on another machine.")
        found.setWordWrap(True)
        found.setProperty("muted", True)
        right.addWidget(found)
        ospray = B.ospray_available()
        found2 = QLabel("OSPRay: available in VTK" if ospray else
                        "OSPRay: not available (this VTK build has no vtkRenderingRayTracing module); export glTF "
                        "for OSPRay Studio or other path tracers")
        found2.setWordWrap(True)
        found2.setProperty("muted", True)
        right.addWidget(found2)
        self.image = QLabel("The render appears here")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(320, 220)
        right.addWidget(self.image, 2)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        right.addWidget(self.progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        right.addWidget(self.log, 1)
        buttons = QHBoxLayout()
        self.write_button = QPushButton(icons.icon("save"), "Write script")
        self.write_button.clicked.connect(self.write_script)
        self.render_button = QPushButton(icons.icon("render"), "Render with Blender")
        self.render_button.clicked.connect(self.render)
        self.render_button.setEnabled(self.blender is not None)
        self.open_button = QPushButton("Open in Blender")
        self.open_button.setToolTip("Write the scene and open it in the Blender interface")
        self.open_button.clicked.connect(self.open_in_blender)
        self.open_button.setEnabled(self.blender is not None)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        for b in (self.write_button, self.render_button, self.open_button, self.cancel_button):
            buttons.addWidget(b)
        right.addLayout(buttons)
        buttons2 = QHBoxLayout()
        mesh = QPushButton(icons.icon("file"), "Export glTF / OBJ…")
        mesh.setToolTip("The current frame as triangle meshes (spheres, cylinders) for other renderers")
        mesh.clicked.connect(self.export_mesh)
        self.osp_button = QPushButton("Render with OSPRay…")
        self.osp_button.setEnabled(ospray)
        self.osp_button.clicked.connect(self.render_ospray)
        folder = QPushButton(icons.icon("open"), "Open folder")
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder.text())))
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        for b in (mesh, self.osp_button, folder):
            buttons2.addWidget(b)
        buttons2.addStretch(1)
        buttons2.addWidget(close)
        right.addLayout(buttons2)
        self.status = QLabel()
        self.status.setProperty("muted", True)
        self.status.setWordWrap(True)
        right.addWidget(self.status)

    # --- options -------------------------------------------------------------------------------

    def _stored_options(self):
        try:
            return B.BlenderOptions.from_dict(json.loads(self.store.value(STORE_KEY, "{}") or "{}"))
        except (ValueError, TypeError):
            return B.BlenderOptions()

    def options(self, render=True):
        return B.BlenderOptions(
            width=self.width.value(), height=self.height.value(), engine=self.engine.currentText(),
            samples=self.samples.value(), denoise=self.denoise.isChecked(), gpu=self.gpu.isChecked(),
            transparent=self.transparent.isChecked(), lighting=self.lighting.currentText(),
            light_strength=self.light_strength.value(), world_color=self.world_color.text().strip() or "#ffffff",
            world_strength=self.world_strength.value(), hdri_path=self.hdri.text().strip(),
            background=self.background.text().strip(), view_transform=self.view_transform.currentText(),
            sphere_segments=self.segments.value(), bond_radius=self.bond_radius.value(),
            cell_radius=self.cell_radius.value(), metallic=self.metallic.value(), roughness=self.roughness.value(),
            coat=self.coat.value(), render=render, animation=self.anim_mode.currentText(), fps=self.fps.value(),
            output=self.output.text().strip() or "render.png", save_blend=self.save_blend.isChecked())

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "Scene folder", os.path.dirname(self.folder.text()))
        if path:
            self.folder.setText(path)

    def _browse_hdri(self):
        path, _ = QFileDialog.getOpenFileName(self, "Environment image", "", "Images (*.hdr *.exr *.png *.jpg)")
        if path:
            self.hdri.setText(path)
            self.lighting.setCurrentText("hdri")

    # --- frames ---------------------------------------------------------------------------------

    def frames(self):
        """Frames to export (pipeline output); the frame shown for 'Current frame'."""
        if self.frames_mode.currentIndex() == 0 or self.window.pipeline.n_frames <= 1:
            return [self.viewport.frame]
        indices = list(range(self.first.value(), self.last.value() + 1, self.every.value()))
        pipeline = self.window.pipeline
        modifiers = pipeline.snapshot()
        dialog = QProgressDialog("Evaluating the pipeline on the frames…", "Cancel", 0, len(indices), self)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(300)
        out = []
        for k, i in enumerate(indices):
            dialog.setValue(k)
            QApplication.processEvents()
            if dialog.wasCanceled():
                return None
            out.append(pipeline.evaluate(i, modifiers)[0])
        dialog.setValue(len(indices))
        return out

    # --- actions --------------------------------------------------------------------------------

    def write_script(self, render=False):
        if self.viewport.frame is None:
            QMessageBox.information(self, "Blender", "Load a structure first.")
            return None
        frames = self.frames()
        if not frames:
            return None
        options = self.options(render=render)
        self.store.setValue(STORE_KEY, json.dumps(asdict(options)))
        camera = B.viewport_camera(self.viewport, options.width / options.height)
        records = B.scene_records(self.viewport, frames)
        title = os.path.basename(getattr(self.window.pipeline.source, "path", "") or "pySNOW scene")
        script = B.write_blender_scene(self.folder.text(), records, camera, options, self.viewport.settings.background,
                                       self.viewport._fg(), title, self.viewport.settings.site_radius)
        mode = B.animation_mode(records, options.animation)
        self.status.setText(f"Wrote {script} ({len(records)} frame{'s' if len(records) > 1 else ''}, {mode}). Run: "
                            f"blender --background --python {os.path.basename(script)}")
        return script

    def render(self):
        if self.blender is None or self.process is not None:
            return
        script = self.write_script(render=True)
        if not script:
            return
        self.log.clear()
        self._progress_state = {}
        self.progress.setValue(0)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.setWorkingDirectory(os.path.dirname(script))
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        cmd = B.blender_command(self.blender, script, render=True)
        self.process.start(cmd[0], cmd[1:])
        self.cancel_button.setEnabled(True)
        self.render_button.setEnabled(False)
        self.status.setText("Rendering with Blender…")

    def open_in_blender(self):
        script = self.write_script(render=False)
        if script and self.blender:
            QProcess.startDetached(self.blender, ["--python", script], os.path.dirname(script))
            self.status.setText("Blender opened with the scene")

    def _read_output(self):
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        for line in text.splitlines():
            if not line.strip():
                continue
            fraction = B.parse_progress(line, self._progress_state)
            if fraction is not None:
                self.progress.setValue(int(1000 * fraction))
            if line.startswith("Fra:"):        # Cycles status lines: keep the last one only
                self.status.setText(line[:160])
                continue
            self.log.appendPlainText(line)
            if line.startswith("pySNOW: wrote "):
                self._show(line[len("pySNOW: wrote "):].strip())

    def _show(self, path):
        pixmap = QPixmap(path)
        if not pixmap.isNull():
            self.image.setPixmap(pixmap.scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.last_image = path

    def _finished(self, code, status):
        self._read_output()
        ok = code == 0 and status == QProcess.NormalExit
        self.process = None
        self.cancel_button.setEnabled(False)
        self.render_button.setEnabled(self.blender is not None)
        if ok:
            self.progress.setValue(1000)
        self.status.setText("Render finished" if ok else f"Blender stopped (exit code {code}): see the log")

    def cancel(self):
        if self.process is not None:
            self.process.kill()

    def reject(self):
        self.cancel()
        super().reject()

    def export_mesh(self, path=None):
        if self.viewport.frame is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export meshes", os.path.join(self.folder.text(), "scene.glb"),
                                                  "glTF binary (*.glb);;glTF (*.gltf);;Wavefront OBJ (*.obj)")
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            B.export_mesh_scene(self.viewport, path, options=self.options())
            self.status.setText(f"Saved {path}")
        return path

    def render_ospray(self, path=None):
        if not B.ospray_available():
            QMessageBox.information(self, "OSPRay", "This VTK build has no OSPRay support (vtkRenderingRayTracing).")
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "OSPRay render", os.path.join(self.folder.text(),
                                                                                     "ospray.png"), "PNG (*.png)")
        if path:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                B.render_ospray(self.viewport, path, self.width.value(), self.height.value(), self.osp_samples.value(),
                                self.osp_renderer.currentText(), self.denoise.isChecked(), options=self.options(),
                                transparent=self.transparent.isChecked())
            finally:
                QApplication.restoreOverrideCursor()
            self._show(path)
            self.status.setText(f"Saved {path}")
        return path


def blender_dialog(window):
    """Entry point for the main window menu."""
    if getattr(window, "output", None) is None or window.viewport.frame is None:
        QMessageBox.information(window, "Path-traced rendering", "Load a structure first.")
        return None
    dialog = BlenderDialog(window)
    dialog.exec()
    return dialog
