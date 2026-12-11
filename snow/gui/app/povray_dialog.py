"""Dialog rendering the current view with a ray tracer: POV-Ray or Tachyon."""

import os

import numpy as np
import json

from PySide6.QtCore import QPointF, QProcess, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider,
                               QSpinBox, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.core import renderers
from snow.gui.core.povray import (FINISHES, MATERIALS, QUALITIES, add_legend, add_scale_bar, fit_camera, parse_progress,
                                  render_frame)


# (group, [(name, width, height)]); height None: the width only, with the aspect ratio of the viewport
SIZE_PRESETS = [
    ("16:9", [("720p HD", 1280, 720), ("1080p Full HD", 1920, 1080), ("1440p QHD / 2K", 2560, 1440),
              ("4K UHD", 3840, 2160), ("8K UHD", 7680, 4320)]),
    ("Cinema", [("DCI 2K", 2048, 1080), ("DCI 4K", 4096, 2160), ("21:9 ultrawide", 2560, 1080)]),
    ("4:3", [("XGA", 1024, 768), ("UXGA", 1600, 1200), ("QXGA", 2048, 1536)]),
    ("3:2", [("6 MP", 3000, 2000)]),
    ("1:1", [("Square 1080", 1080, 1080), ("Square 2048", 2048, 2048), ("Square 4096", 4096, 4096)]),
    ("Portrait", [("9:16 1080 × 1920", 1080, 1920), ("4:5 1080 × 1350", 1080, 1350)]),
    ("Print 300 dpi", [("A4 landscape", 3508, 2480), ("A4 portrait", 2480, 3508), ("A5 landscape", 2480, 1748),
                       ("Letter landscape", 3300, 2550)]),
    ("Journal 600 dpi", [("single column 8.5 cm", 2008, None), ("1.5 column 11.4 cm", 2693, None),
                         ("double column 17.8 cm", 4205, None)]),
    ("Slides", [("16:9 slide", 1920, 1080), ("half slide", 960, 1080), ("4:3 slide", 1440, 1080)]),
]


def tachyon_settings():
    """Tachyon effects chosen in the render dialog (also used by the movie export)."""
    store = QSettings("pySNOW", "snow-gui")
    return {"ambient_occlusion": store.value("tachyon/ambient_occlusion", True) in (True, "true"),
            "ao_strength": int(store.value("tachyon/ao_strength", 70)) / 100,
            "outline": int(store.value("tachyon/outline", 0)) / 100,
            "depth_cueing": int(store.value("tachyon/depth_cueing", 0)) / 100}


class FramePreview(QWidget):
    """Snapshot of the viewport with the region that will be rendered highlighted.

    The camera can be moved here: left drag rotates, right/middle drag (or Shift + left drag) pans, the wheel zooms
    (signals in pixels of the snapshot)."""

    rotated = Signal(float, float)
    panned = Signal(float, float)
    zoomed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 260)
        self.image = None
        self.aspect = 4 / 3
        self.size_text = ""
        self._last = None
        self._mode = None
        self.setCursor(Qt.OpenHandCursor)

    def _scale(self):
        if self.image is None:
            return 1.0
        return min(self.width() / self.image.width(), self.height() / self.image.height())

    def mousePressEvent(self, event):
        self._last = event.position()
        pan = event.button() in (Qt.RightButton, Qt.MiddleButton) or event.modifiers() & Qt.ShiftModifier
        self._mode = "pan" if pan else "rotate"
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._last is None:
            return
        d = event.position() - self._last
        self._last = event.position()
        scale = self._scale()
        (self.panned if self._mode == "pan" else self.rotated).emit(d.x() / scale, d.y() / scale)

    def mouseReleaseEvent(self, event):
        self._last = None
        self.setCursor(Qt.OpenHandCursor)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.zoomed.emit(1.1 ** steps)

    def set_snapshot(self, array):
        array = np.ascontiguousarray(array[..., :3])
        h, w, _ = array.shape
        self.image = QImage(array.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.update()

    def set_frame(self, aspect, size_text):
        self.aspect, self.size_text = aspect, size_text
        self.update()

    def set_bar(self, bar):
        """(style, px per Å in the rendered image, image width, height, default color) or None."""
        self.bar = bar
        self.update()

    def _paint_bar(self, painter, frame):
        from PySide6.QtGui import QFont
        from snow.gui.core.scalebar import place
        style, ppa, w, h, fg = self.bar
        zoom = max(1.0, h / 450)
        font_px = max(8, round(style.font_size * zoom))
        layout = place(w, h, ppa, style, zoom, font_px)
        if layout is None:
            return
        _, _, (lines, rects, xs, width, top), labels, x0, y0, _ = layout
        k = frame.height() / h                       # image pixels -> preview pixels

        def to_preview(x, y):
            return QPointF(frame.x() + (x0 + x) * k, frame.y() + (h - y0 - y) * k)
        color = QColor(style.color or fg)
        for x, y, rw, rh in rects:
            painter.fillRect(QRectF(to_preview(x, y + rh), to_preview(x + rw, y)), color)
        painter.setPen(QPen(color, max(1.0, width * k)))
        for xa, ya, xb, yb in lines:
            painter.drawLine(to_preview(xa, ya), to_preview(xb, yb))
        font = QFont()
        font.setPixelSize(max(6, round(font_px * k)))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        for x, text in labels:
            p = to_preview(x, top + 3 * zoom)
            painter.drawText(QPointF(p.x() - metrics.horizontalAdvance(text) / 2, p.y() - metrics.descent()), text)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        t = theme.current()
        if self.image is None:
            painter.setPen(QColor(t.muted))
            painter.drawText(self.rect(), Qt.AlignCenter, "No viewport snapshot")
            return
        # viewport image scaled into the widget
        iw, ih = self.image.width(), self.image.height()
        scale = min(self.width() / iw, self.height() / ih)
        target = QRectF((self.width() - iw * scale) / 2, (self.height() - ih * scale) / 2, iw * scale, ih * scale)
        painter.drawImage(target, self.image)
        # dim everything outside the render frame
        x, y, w, h = render_frame(target.width(), target.height(), self.aspect)
        frame = QRectF(target.x() + x, target.y() + y, w, h)
        shade = QColor(0, 0, 0, 150)
        for r in (QRectF(target.x(), target.y(), target.width(), frame.y() - target.y()),
                  QRectF(target.x(), frame.bottom(), target.width(), target.bottom() - frame.bottom()),
                  QRectF(target.x(), frame.y(), frame.x() - target.x(), frame.height()),
                  QRectF(frame.right(), frame.y(), target.right() - frame.right(), frame.height())):
            if r.width() > 0 and r.height() > 0:
                painter.fillRect(r, shade)
        if getattr(self, "bar", None):
            self._paint_bar(painter, frame)
        pen = QPen(QColor(t.accent), 2)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.drawRect(frame)
        if self.size_text:
            painter.setPen(QColor("#ffffff"))
            bar_on_top = bool(getattr(self, "bar", None)) and "upper" in self.bar[0].position
            label = QRectF(frame.x() + 6, frame.bottom() - 24 if bar_on_top else frame.y() + 4, frame.width() - 12, 20)
            painter.fillRect(QRectF(label.x() - 2, label.y(), painter.fontMetrics().horizontalAdvance(self.size_text)
                                    + 8, 20), QColor(t.accent))
            painter.drawText(label.adjusted(2, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, self.size_text)


class PovRayDialog(QDialog):
    def __init__(self, viewport, directory, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Render image")
        self.viewport = viewport
        self.store = QSettings("pySNOW", "snow-gui")
        self.exe = None
        self.process = None
        self._output = ""
        self.resize(1100, 600)

        layout = QHBoxLayout(self)
        left = QWidget()
        form = QFormLayout(left)
        form.setRowWrapPolicy(QFormLayout.DontWrapRows)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(430)
        layout.addWidget(scroll)

        self.renderer = QComboBox()
        self.renderer.addItems(list(renderers.RENDERERS))
        self.renderer.setCurrentText(self.store.value("render/renderer", "POV-Ray"))
        self.renderer.setToolTip("POV-Ray: photographic materials (metal, glass, mirror), radiosity. Tachyon (the ray "
                                 "tracer of VMD): ambient occlusion, outlines and depth cueing, much faster with "
                                 "large structures (1e5-1e6 atoms)")
        form.addRow("Renderer", self.renderer)

        row = QHBoxLayout()
        self.path = QLineEdit(os.path.join(directory, "render.png"))
        browse = QPushButton()
        browse.setIcon(icons.icon("open"))
        browse.clicked.connect(self._browse)
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        form.addRow("Image", row)

        w, h = viewport.plotter.window_size
        self.width = QSpinBox()
        self.width.setRange(64, 16000)
        self.width.setValue(int(2 * w))
        self.height = QSpinBox()
        self.height.setRange(64, 16000)
        self.height.setValue(int(2 * h))
        size = QHBoxLayout()
        size.addWidget(self.width)
        size.addWidget(QLabel("×"))
        size.addWidget(self.height)
        form.addRow("Size (px)", size)
        self.size_preset = QComboBox()
        self.size_preset.addItem("Custom", None)
        for group, presets in SIZE_PRESETS:
            self.size_preset.insertSeparator(self.size_preset.count())
            for name, pw, ph in presets:
                text = f"{group}: {name}  ({pw} × {ph})" if ph else f"{group}: {name}  ({pw} px wide)"
                self.size_preset.addItem(text, (pw, ph))
        self.size_preset.setToolTip("Standard image sizes; the widths of the journal figures keep the aspect ratio "
                                    "of the viewport")
        self.size_preset.activated.connect(self._preset_chosen)
        form.addRow("Size preset", self.size_preset)
        self.keep_aspect = QCheckBox("Same aspect ratio as the viewport")
        self.keep_aspect.setChecked(True)
        self._aspect = w / h
        self.width.valueChanged.connect(self._width_changed)
        form.addRow(self.keep_aspect)

        self.quality = QComboBox()
        self.quality.addItems(list(QUALITIES))
        self.quality.setCurrentText("Good")
        self.quality.setToolTip("Draft: no antialiasing, hard shadows. Good/Best: antialiasing and soft shadows.")
        form.addRow("Quality", self.quality)
        self.threads = QSpinBox()
        self.threads.setRange(0, max(1, os.cpu_count() or 1))
        self.threads.setSpecialValueText(f"all ({os.cpu_count() or 1})")
        self.threads.setToolTip("CPU threads of the renderer (by default one image is rendered in parallel on all the "
                                "cores); fewer threads keep the computer responsive")
        form.addRow("Threads", self.threads)
        self.finish = QComboBox()
        self.finish.addItems(list(FINISHES))
        self.finish.setCurrentText("Metallic" if viewport.settings.render_mode == "pbr" else "Glossy")
        self.finish.setToolTip("Metallic: reflective metal atoms in a studio environment; non-metals stay glossy")
        form.addRow("Material", self.finish)
        self.materials = self._materials_table()
        form.addRow("Per element", self.materials)
        self.shadows = QCheckBox("Shadows")
        self.shadows.setChecked(True)
        form.addRow(self.shadows)
        self.radiosity = QCheckBox("Global illumination (radiosity, slower)")
        form.addRow(self.radiosity)
        self.transparent = QCheckBox("Transparent background")
        form.addRow(self.transparent)
        # Tachyon effects
        saved = tachyon_settings()
        self.ambient_occlusion = QCheckBox("Ambient occlusion")
        self.ambient_occlusion.setChecked(saved["ambient_occlusion"])
        self.ambient_occlusion.setToolTip("Light from the whole sky, blocked by the neighbours: soft contact shadows "
                                          "that show the shape of surfaces and pores")
        self.ao_strength = self._slider(saved["ao_strength"], "Share of the light coming from the sky")
        self.ambient_occlusion.toggled.connect(self.ao_strength.setEnabled)
        self.ao_strength.setEnabled(saved["ambient_occlusion"])
        ao_row = QHBoxLayout()
        ao_row.addWidget(self.ambient_occlusion)
        ao_row.addWidget(self.ao_strength, 1)
        self.outline = self._slider(saved["outline"], "Dark lines along the silhouettes of atoms and bonds")
        self.depth_cueing = self._slider(saved["depth_cueing"], "Far atoms fade into the background")
        self._tachyon_rows = [ao_row, self.outline, self.depth_cueing]
        form.addRow(ao_row)
        form.addRow("Outlines", self.outline)
        form.addRow("Depth cueing", self.depth_cueing)
        self.legend = QCheckBox("Overlay color bar / element legend")
        self.legend.setChecked(viewport.settings.show_legend or viewport.frame is not None
                               and viewport.frame.color_legend is not None)
        form.addRow(self.legend)
        from snow.gui.app.scalebar_widget import ScaleBarOptions
        self.scale_bar = ScaleBarOptions(viewport.scale_bar_style(), viewport.settings.show_scale_bar,
                                         "Scale bar overlay")
        self.scale_bar.setToolTip("Length in the plane of the rotation centre (exact everywhere in orthographic "
                                  "views); always kept inside the image")
        self.scale_bar.changed.connect(self._update_frame)
        form.addRow(self.scale_bar)
        self.keep_pov = QCheckBox("Keep the scene file")
        form.addRow(self.keep_pov)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        form.addRow(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        form.addRow(self.progress)

        buttons = QHBoxLayout()
        self.render_button = QPushButton("Render")
        self.render_button.setIcon(icons.icon("render", color="#ffffff"))
        self.render_button.setProperty("accent", True)
        self.render_button.clicked.connect(self.render)
        self.scene_button = QPushButton("Save scene only")
        self.scene_button.clicked.connect(self.save_scene_only)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self._close_or_cancel)
        for b in (self.render_button, self.scene_button, self.close_button):
            buttons.addWidget(b)
        form.addRow(buttons)

        self.tabs = QTabWidget()
        frame_page = QWidget()
        fl = QVBoxLayout(frame_page)
        self.frame_preview = FramePreview()
        fl.addWidget(self.frame_preview, 1)
        row = QHBoxLayout()
        hint = QLabel("The highlighted region is rendered. Drag to rotate, right drag (or Shift+drag) to pan, wheel "
                      "to zoom: the viewport camera follows.")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        refresh = QPushButton("Refresh")
        refresh.setIcon(icons.icon("refresh"))
        refresh.clicked.connect(self.refresh_preview)
        row.addWidget(hint, 1)
        for text, direction in (("X", "+x"), ("Y", "+y"), ("Z", "+z"), ("Iso", "iso")):
            b = QPushButton(text)
            b.setFixedWidth(52)
            b.setToolTip(f"View along {direction}" if direction != "iso" else "Isometric view")
            b.clicked.connect(lambda _=False, d=direction: (self.viewport.view(d), self.refresh_preview()))
            row.addWidget(b)
        row.addWidget(refresh)
        fl.addLayout(row)
        self.tabs.addTab(frame_page, icons.icon("fit"), "Frame")
        self.preview = QLabel("The rendered image will appear here")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(320, 240)
        self.preview.setProperty("muted", True)
        self.tabs.addTab(self.preview, icons.icon("render"), "Result")
        layout.addWidget(self.tabs, 1)
        self.height.valueChanged.connect(self._update_frame)
        self.width.valueChanged.connect(self._update_frame)
        self.keep_aspect.toggled.connect(self._keep_aspect_toggled)
        self.frame_preview.rotated.connect(self._rotate)
        self.frame_preview.panned.connect(self._pan)
        self.frame_preview.zoomed.connect(self._zoom)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(30)
        self._preview_timer.timeout.connect(self.refresh_preview)
        self.refresh_preview()
        self._form = form
        self.renderer.currentTextChanged.connect(self._renderer_changed)
        self._renderer_changed(self.renderer.currentText())

    # --- helpers -------------------------------------------------------------------------------

    @staticmethod
    def _slider(value, tooltip):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(round(100 * value))
        slider.setToolTip(tooltip)
        return slider

    def _set_row_visible(self, item, visible):
        if hasattr(self._form, "setRowVisible"):          # Qt >= 6.4
            self._form.setRowVisible(item, visible)

    def _renderer_changed(self, name):
        self.store.setValue("render/renderer", name)
        tachyon = name == "Tachyon"
        for item in self._tachyon_rows:
            self._set_row_visible(item, tachyon)
        for widget in (self.radiosity, self.transparent):     # POV-Ray only
            self._set_row_visible(widget, not tachyon)
        self.exe = renderers.executable(name)
        self.keep_pov.setText(f"Keep the scene file ({renderers.EXTENSIONS[name]})")
        if self.process is None:
            self.render_button.setEnabled(self.exe is not None)
        if self.exe is None:
            self.status.setText(f"{name} was not found on this computer. {renderers.INSTALL_HINTS[name]}; or save "
                                "the scene and render it elsewhere.")
        else:
            self.status.setText(f"Using {self.exe}")

    def _preset_chosen(self, index):
        preset = self.size_preset.itemData(index)
        if not preset:
            return
        pw, ph = preset
        self.keep_aspect.blockSignals(True)
        self.keep_aspect.setChecked(ph is None)
        self.keep_aspect.blockSignals(False)
        for box, value in ((self.width, pw), (self.height, ph)):
            if value is not None:
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        if ph is None:
            self._width_changed(pw)
        self._update_frame()

    def _match_preset(self):
        """Show the preset of the current size (the chosen one if several match), otherwise 'Custom'."""
        w, h, keep = self.width.value(), self.height.value(), self.keep_aspect.isChecked()

        def matches(i):
            preset = self.size_preset.itemData(i)
            return bool(preset) and preset[0] == w and (preset[1] == h if preset[1] else keep)

        if not matches(self.size_preset.currentIndex()):
            self.size_preset.setCurrentIndex(next((i for i in range(self.size_preset.count()) if matches(i)), 0))

    def _width_changed(self, w):
        if self.keep_aspect.isChecked():
            self.height.blockSignals(True)
            self.height.setValue(max(64, round(w / self._aspect)))
            self.height.blockSignals(False)

    def _keep_aspect_toggled(self, on):
        if on:
            self._width_changed(self.width.value())
        self._update_frame()

    # --- per-element materials -----------------------------------------------------------------

    def _materials_table(self):
        frame = self.viewport.frame
        species = frame.species() if frame is not None else []
        try:
            saved = json.loads(QSettings("pySNOW", "snow-gui").value("povray/materials", "{}"))
        except (TypeError, ValueError):
            saved = {}
        table = QTableWidget(len(species), 2)
        table.setHorizontalHeaderLabels(["Element", "Material"])
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.setMaximumHeight(36 + 30 * min(len(species), 5))
        self._material_boxes = {}
        for row, el in enumerate(species):
            item = QTableWidgetItem(el)
            item.setFlags(Qt.ItemIsEnabled)
            table.setItem(row, 0, item)
            box = QComboBox()
            box.addItems(["Default"] + MATERIALS)
            box.setCurrentText(saved.get(el, "Default"))
            box.setToolTip("Default: the material above (metallic for metals). Glass: transparent with refraction; "
                           "Mirror: strongly reflective")
            table.setCellWidget(row, 1, box)
            self._material_boxes[el] = box
        return table

    def element_materials(self):
        return {el: box.currentText() for el, box in self._material_boxes.items()}

    def _save_materials(self):
        store = QSettings("pySNOW", "snow-gui")
        try:
            saved = json.loads(store.value("povray/materials", "{}"))
        except (TypeError, ValueError):
            saved = {}
        saved.update(self.element_materials())
        store.setValue("povray/materials", json.dumps(saved))

    # --- interactive camera --------------------------------------------------------------------

    def _after_camera_change(self):
        self.viewport.plotter.renderer.ResetCameraClippingRange()
        self.viewport.plotter.render()
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def _rotate(self, dx, dy):
        cam = self.viewport.plotter.camera
        cam.Azimuth(-0.4 * dx)
        cam.Elevation(0.4 * dy)
        cam.OrthogonalizeViewUp()
        self._after_camera_change()

    def _pan(self, dx, dy):
        cam = self.viewport.plotter.camera
        h = self.viewport.plotter.window_size[1]
        per_px = 1.0 / max(self.viewport.px_per_angstrom(h), 1e-9)
        direction = np.array(cam.GetDirectionOfProjection())
        up = np.array(cam.GetViewUp())
        right = np.cross(direction, up)
        shift = per_px * (-dx * right + dy * up)
        cam.SetFocalPoint(*(np.array(cam.GetFocalPoint()) + shift))
        cam.SetPosition(*(np.array(cam.GetPosition()) + shift))
        self._after_camera_change()

    def _zoom(self, factor):
        cam = self.viewport.plotter.camera
        if cam.GetParallelProjection():
            cam.SetParallelScale(cam.GetParallelScale() / factor)
        else:
            cam.Dolly(factor)
        self._after_camera_change()

    def refresh_preview(self):
        """Take a new snapshot of the viewport (the camera may have changed)."""
        w, h = self.viewport.plotter.window_size
        self._aspect = w / h
        try:       # the overlay of the render is drawn by the preview: hide the viewport's own scale bar
            self.viewport.suppress_scale_bar = True
            self.frame_preview.set_snapshot(self.viewport.plotter.screenshot(None, return_img=True))
        except Exception:
            pass
        finally:
            self.viewport.suppress_scale_bar = False
            self.viewport.plotter.render()
        if self.keep_aspect.isChecked():
            self._width_changed(self.width.value())
        self._update_frame()

    def _update_frame(self, *args):
        if hasattr(self, "size_preset"):
            self._match_preset()
        self.frame_preview.set_frame(self.width.value() / self.height.value(),
                                     f"{self.width.value()} × {self.height.value()}")
        bar = None
        if getattr(self, "scale_bar", None) is not None and self.scale_bar.isChecked() and \
                self.viewport.frame is not None:
            from snow.gui.core.povray import fit_camera
            from snow.gui.core.scalebar import pixels_per_angstrom
            _, camera = self.viewport.pov_scene()
            vw, vh = self.viewport.plotter.window_size
            camera = fit_camera(camera, vw, vh, self.width.value() / self.height.value())
            ppa = pixels_per_angstrom(self.height.value(), camera.parallel, camera.parallel_scale, camera.view_angle,
                                      camera.position, camera.focal_point)
            bar = (self.scale_bar.style(), ppa, self.width.value(), self.height.value(), self.viewport._fg())
            from snow.gui.core.scalebar import label, place
            layout = place(self.width.value(), self.height.value(), ppa, bar[0], max(1.0, self.height.value() / 450),
                           bar[0].font_size * max(1.0, self.height.value() / 450))
            note = ""
            if layout is not None and not layout[6]:
                note = f"Too long for the image: shortened to {label(layout[0], bar[0].units)}"
            self.scale_bar.set_note(note)
        self.frame_preview.set_bar(bar)

    def _browse(self):
        path, _ = QFileDialog.getSaveFileName(self, "Rendered image", self.path.text(), "PNG (*.png)")
        if path:
            self.path.setText(path if path.lower().endswith(".png") else path + ".png")

    def tachyon_options(self):
        return {"ambient_occlusion": self.ambient_occlusion.isChecked(), "ao_strength": self.ao_strength.value() / 100,
                "outline": self.outline.value() / 100, "depth_cueing": self.depth_cueing.value() / 100}

    def _save_tachyon_options(self):
        for key, value in self.tachyon_options().items():
            self.store.setValue(f"tachyon/{key}", value if isinstance(value, bool) else round(100 * value))

    def options(self):
        vs = self.viewport.settings
        bg, top = QColor(vs.background), QColor(vs.background_top)
        return renderers.make_options(
            self.renderer.currentText(), background_top=(top.redF(), top.greenF(), top.blueF()) if vs.gradient else None,
            width=self.width.value(), height=self.height.value(), finish=self.finish.currentText(),
            quality=self.quality.currentText(), threads=self.threads.value(), shadows=self.shadows.isChecked(),
            radiosity=self.radiosity.isChecked(), transparent=self.transparent.isChecked(),
            background=(bg.redF(), bg.greenF(), bg.blueF()), **self.tachyon_options())

    def _write_scene(self):
        if self.viewport.frame is None:
            raise RuntimeError("Nothing to render: load a structure first")
        png = os.path.abspath(self.path.text())
        name = self.renderer.currentText()
        pov = os.path.splitext(png)[0] + renderers.EXTENSIONS[name]
        scene, camera = self.viewport.pov_scene()
        materials = self.element_materials()
        scene.materials = [materials.get(str(el), "Default") for el in self.viewport.frame.elements]
        self._save_materials()
        vw, vh = self.viewport.plotter.window_size
        camera = fit_camera(camera, vw, vh, self.width.value() / self.height.value())
        self._camera = camera
        self._save_tachyon_options()
        renderers.module(name).write_scene(pov, scene, camera, self.options())
        return pov, png

    def save_scene_only(self):
        try:
            pov, _ = self._write_scene()
        except Exception as err:
            QMessageBox.critical(self, "Render image", str(err))
            return
        name = self.renderer.currentText()
        command = "povray" if name == "POV-Ray" else "tachyon"
        self.status.setText(f"Scene written to {pov}\nRender it with: {command} " + " ".join(
            renderers.module(name).render_arguments(pov, os.path.splitext(pov)[0] + ".png", self.options())))

    # --- rendering -----------------------------------------------------------------------------

    def render(self):
        try:
            pov, png = self._write_scene()
        except Exception as err:
            QMessageBox.critical(self, "Render image", str(err))
            return
        self._pov, self._png = pov, png
        name = self.renderer.currentText()
        self._output = ""
        self.process = QProcess(self)
        self.process.setWorkingDirectory(os.path.dirname(png))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.start(self.exe, renderers.module(name).render_arguments(pov, png, self.options()))
        if name == "Tachyon":            # no progress output: busy indicator
            self.progress.setRange(0, 0)
        self.progress.setValue(0)
        self.renderer.setEnabled(False)
        self.status.setText("Rendering…")
        self.render_button.setEnabled(False)
        self.scene_button.setEnabled(False)
        self.close_button.setText("Cancel")

    def _read_output(self):
        text = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        self._output = (self._output + text)[-20000:]
        fraction = parse_progress(text.replace("\r", "\n"))
        if fraction is not None:
            self.progress.setValue(int(100 * fraction))

    def _finished(self, code, status):
        self.render_button.setEnabled(self.exe is not None)
        self.scene_button.setEnabled(True)
        self.renderer.setEnabled(True)
        self.progress.setRange(0, 100)
        self.close_button.setText("Close")
        cancelled = self.process is None or status == QProcess.CrashExit
        self.process = None
        if not self.keep_pov.isChecked() and os.path.exists(self._pov):
            os.remove(self._pov)
        if cancelled:
            self.status.setText("Rendering cancelled")
            return
        if code != 0 or not os.path.exists(self._png):
            self.status.setText(f"{self.renderer.currentText()} failed:\n" + self._output.strip()[-1500:])
            return
        self.progress.setValue(100)
        if self.legend.isChecked():
            self._add_legend()
        if self.viewport.annotations:
            from snow.gui.core.annotations import draw_on_image
            try:
                draw_on_image(self._png, self.viewport.annotation_items(), self._camera, self.viewport._fg())
            except Exception as err:
                self.status.setText(f"Annotations not drawn: {err}")
        if self.scale_bar.isChecked():
            self._add_scale_bar()
        self.status.setText(f"Image saved to {self._png}")
        self.tabs.setCurrentIndex(1)
        pix = QPixmap(self._png)
        self.preview.setPixmap(pix.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _add_legend(self):
        from snow.gui.core.elements import element_colors
        frame = self.viewport.frame
        species = frame.species() if "Color" not in frame.properties and len(frame.species()) <= 12 else None
        try:
            add_legend(self._png, frame.color_legend, species,
                       element_colors(species) if species else None, self.viewport._fg())
        except Exception as err:  # the image is still valid without the legend
            self.status.setText(f"Legend not added: {err}")

    def _add_scale_bar(self):
        try:
            add_scale_bar(self._png, self._camera, self.height.value(), self.viewport._fg(),
                          style=self.scale_bar.style())
        except Exception as err:
            self.status.setText(f"Scale bar not added: {err}")

    def _close_or_cancel(self):
        if self.process is not None:
            proc, self.process = self.process, None
            proc.kill()
        else:
            self.accept()

    def closeEvent(self, event):
        if self.process is not None:
            self.process.kill()
        super().closeEvent(event)
