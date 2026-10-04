"""Annotations editor (texts, atom labels, arrows) and multi-panel figure export."""

import os
import shutil
import tempfile

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QProgressDialog, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from snow.gui.app import icons
from snow.gui.core.annotations import describe

LETTERS = "abcdefghijklmnopqrstuvwxyz"


class AnnotationForm(QDialog):
    """Edit one annotation dict."""

    def __init__(self, annotation, parent=None):
        super().__init__(parent)
        self.a = dict(annotation)
        kind = self.a["type"]
        self.setWindowTitle({"text": "Text", "labels": "Atom labels", "arrow": "Arrow"}[kind])
        form = QFormLayout(self)
        self.widgets = {}
        if kind == "text":
            self._line(form, "text", "Text ({attribute} allowed)", "")
            self._spin(form, "x", "Position x (fraction of width)", 0.05, 0, 1)
            self._spin(form, "y", "Position y (fraction of height)", 0.92, 0, 1)
            self._spin(form, "size", "Size (px)", 18, 4, 200, 0)
        elif kind == "labels":
            self._line(form, "template", "Template", "{Element}{Index}")
            self._line(form, "expression", "Atoms by expression (empty = the chosen atoms)", "")
            form.addRow(QLabel(f"Chosen atoms: {self.a.get('atoms', [])}"))
            self._spin(form, "size", "Size (px)", 14, 4, 200, 0)
        else:
            form.addRow(QLabel(f"From {self.a.get('start')} to {self.a.get('end')} (atom indices or points)"))
            self._spin(form, "width", "Shaft radius (Å)", 0.12, 0.01, 5)
        self._line(form, "color", "Color (#rrggbb, empty = automatic)", "")
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _line(self, form, key, label, default):
        w = QLineEdit(str(self.a.get(key, default)))
        form.addRow(label, w)
        self.widgets[key] = w

    def _spin(self, form, key, label, default, lo, hi, decimals=3):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setDecimals(decimals)
        w.setSingleStep(0.01 if hi <= 1 else 1)
        w.setValue(float(self.a.get(key, default)))
        form.addRow(label, w)
        self.widgets[key] = w

    def annotation(self):
        out = dict(self.a)
        for key, w in self.widgets.items():
            out[key] = w.text() if isinstance(w, QLineEdit) else w.value()
        return out


class AnnotationsDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Annotations")
        self.resize(620, 420)
        layout = QVBoxLayout(self)
        info = QLabel("Texts on the screen, labels attached to atoms (with any property, e.g. {CN} or "
                      "{CNA_environment}) and 3D arrows. They are drawn in the viewport, in POV-Ray renders, movies "
                      "and figures, and saved with sessions. Pick atoms in the viewport before adding labels or "
                      "arrows.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _i: self.edit())
        layout.addWidget(self.list, 1)
        row = QHBoxLayout()
        for text, slot in (("Add text…", self.add_text), ("Label picked atoms…", self.add_labels),
                           ("Labels by expression…", self.add_expression_labels),
                           ("Arrow between 2 picked atoms", self.add_arrow)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        layout.addLayout(row)
        row = QHBoxLayout()
        for text, icon, slot in (("Edit…", "file", self.edit), ("Remove", "trash", self.remove),
                                 ("Clear all", "close", self.clear)):
            b = QPushButton(text)
            b.setIcon(icons.icon(icon))
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
        self.refresh()

    @property
    def items(self):
        return self.window.viewport.annotations

    def _set(self, items):
        self.window.viewport.set_annotations(items)
        self.refresh()

    def refresh(self):
        self.list.clear()
        for a in self.items:
            self.list.addItem(describe(a))

    def _add(self, a):
        form = AnnotationForm(a, self)
        if form.exec():
            self._set(self.items + [form.annotation()])

    def add_text(self):
        self._add({"type": "text", "text": "Frame {Frame}", "x": 0.05, "y": 0.92, "size": 18, "color": ""})

    def add_labels(self):
        picks = self.window.viewport.picks
        if not picks:
            QMessageBox.information(self, "Atom labels", "Pick atoms in the viewport first (Ctrl+click for "
                                                         "several), or use labels by expression.")
            return
        self._add({"type": "labels", "atoms": picks, "template": "{Element}{Index}", "size": 14, "color": ""})

    def add_expression_labels(self):
        self._add({"type": "labels", "atoms": [], "expression": "CN < 7", "template": "{CN:.0f}", "size": 12,
                   "color": ""})

    def add_arrow(self):
        picks = self.window.viewport.picks
        if len(picks) < 2:
            QMessageBox.information(self, "Arrow", "Pick two atoms in the viewport (click, then Ctrl+click).")
            return
        self._add({"type": "arrow", "start": picks[-2], "end": picks[-1], "color": "#ffc83d", "width": 0.12})

    def edit(self):
        r = self.list.currentRow()
        if r < 0:
            return
        form = AnnotationForm(self.items[r], self)
        if form.exec():
            items = list(self.items)
            items[r] = form.annotation()
            self._set(items)

    def remove(self):
        r = self.list.currentRow()
        if r >= 0:
            items = list(self.items)
            del items[r]
            self._set(items)

    def clear(self):
        self._set([])


VIEWS = ["current view", "+x", "-x", "+y", "-y", "+z", "-z", "iso"]


class FigureDialog(QDialog):
    """Several frames and/or views of the structure arranged in a grid, with panel letters and captions."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.store = QSettings("pySNOW", "snow-gui")
        self.setWindowTitle("Export figure")
        self.resize(820, 560)
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Frame", "View", "Caption ({attribute} allowed)"])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        layout.addWidget(self.table, 1)
        row = QHBoxLayout()
        for text, slot in (("Add panel", self.add_panel), ("Remove panel", self.remove_panel),
                           ("Frames along the trajectory…", self.spread_frames)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        layout.addLayout(row)
        form = QFormLayout()
        layout.addLayout(form)
        self.columns = QSpinBox()
        self.columns.setRange(1, 12)
        self.columns.setValue(3)
        form.addRow("Columns", self.columns)
        size = QHBoxLayout()
        self.panel_w, self.panel_h = QSpinBox(), QSpinBox()
        for w, v in ((self.panel_w, 800), (self.panel_h, 650)):
            w.setRange(100, 8000)
            w.setValue(v)
            size.addWidget(w)
        size.addStretch(1)
        form.addRow("Panel size (px)", size)
        self.letters = QComboBox()
        self.letters.addItems(["(a)", "a", "A", "a)", "none"])
        form.addRow("Panel letters", self.letters)
        self.font = QSpinBox()
        self.font.setRange(6, 200)
        self.font.setValue(34)
        form.addRow("Letter / caption size (px)", self.font)
        self.renderer = QComboBox()
        self.renderer.addItems(["Viewport", "POV-Ray"])
        form.addRow("Renderer", self.renderer)
        self.white = QCheckBox("White margins between panels")
        self.white.setChecked(True)
        form.addRow(self.white)
        out = QHBoxLayout()
        self.path = QLineEdit(os.path.join(window._last_dir(), "figure.png"))
        browse = QPushButton()
        browse.setIcon(icons.icon("open"))
        browse.clicked.connect(self._browse)
        out.addWidget(self.path, 1)
        out.addWidget(browse)
        form.addRow("Output (.png, .pdf, .tif)", out)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        export = buttons.addButton("Export", QDialogButtonBox.AcceptRole)
        export.setProperty("accent", True)
        buttons.accepted.connect(self.export)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for k in range(min(3, max(1, window.pipeline.n_frames))):
            self.add_panel(frame=window.current_frame_index if window.pipeline.n_frames == 1 else
                           k * (window.pipeline.n_frames - 1) // 2)

    def _browse(self):
        path, _ = QFileDialog.getSaveFileName(self, "Figure", self.path.text(), "Images (*.png *.pdf *.tif)")
        if path:
            self.path.setText(path)

    def add_panel(self, _=False, frame=None, view="current view", caption="Frame {Frame}"):
        r = self.table.rowCount()
        self.table.insertRow(r)
        spin = QSpinBox()
        spin.setRange(0, max(self.window.pipeline.n_frames - 1, 0))
        spin.setValue(self.window.current_frame_index if frame is None else frame)
        self.table.setCellWidget(r, 0, spin)
        combo = QComboBox()
        combo.addItems(VIEWS + sorted(self.window._bookmarks()))
        combo.setCurrentText(view)
        self.table.setCellWidget(r, 1, combo)
        self.table.setItem(r, 2, QTableWidgetItem(caption))

    def remove_panel(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()} or {self.table.rowCount() - 1}, reverse=True)
        for r in rows:
            if r >= 0:
                self.table.removeRow(r)

    def spread_frames(self):
        n = self.window.pipeline.n_frames
        count = max(1, self.table.rowCount())
        for r in range(self.table.rowCount()):
            self.table.cellWidget(r, 0).setValue(round(r * (n - 1) / max(count - 1, 1)))

    def panels(self):
        out = []
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 2)
            out.append((self.table.cellWidget(r, 0).value(), self.table.cellWidget(r, 1).currentText(),
                        item.text() if item else ""))
        return out

    # --- rendering -------------------------------------------------------------------------------

    def _set_view(self, view, saved_camera):
        w = self.window
        if view == "current view":
            w._apply_camera(saved_camera)
        elif view in VIEWS:
            w._apply_camera(saved_camera)
            w.viewport.view(view)
        else:
            w.go_to_bookmark(view)

    def _render_panel(self, png, pw, ph):
        from PIL import Image
        vp = self.window.viewport
        if self.renderer.currentText() == "POV-Ray":
            from PySide6.QtGui import QColor
            from snow.gui.core.povray import PovOptions, fit_camera, render_png
            scene, camera = vp.pov_scene()
            vw, vh = vp.plotter.window_size
            camera = fit_camera(camera, vw, vh, pw / ph)
            s = vp.settings
            b, t = QColor(s.background), QColor(s.background_top)
            render_png(png, scene, camera, PovOptions(width=pw, height=ph, background=(b.redF(), b.greenF(),
                                                                                      b.blueF()),
                                                      background_top=(t.redF(), t.greenF(), t.blueF())
                                                      if s.gradient else None))
            if vp.annotations:
                from snow.gui.core.annotations import draw_on_image
                draw_on_image(png, vp.annotation_items(), camera, vp._fg())
            return
        # rendered at the size of the panel: overlays (texts, legend, scale bar) are laid out for it
        vp.screenshot(png, window_size=(pw, ph))
        im = Image.open(png)
        if im.size != (pw, ph):
            im.resize((pw, ph), Image.LANCZOS).save(png)

    def export(self):
        from PIL import Image, ImageDraw
        from snow.gui.core.movie import format_overlay
        from snow.gui.core.scalebar import _font
        panels = self.panels()
        if not panels:
            return
        w = self.window
        pw, ph = self.panel_w.value(), self.panel_h.value()
        cols = min(self.columns.value(), len(panels))
        rows = int(np.ceil(len(panels) / cols))
        gap = max(4, pw // 60) if self.white.isChecked() else 0
        fig = Image.new("RGB", (cols * pw + (cols - 1) * gap, rows * ph + (rows - 1) * gap), "white")
        saved_camera, original, picks = w._camera_state(), w.output, w.viewport.picks
        w.viewport.set_picks([])         # no pick markers or measurements in figures
        mods = w.pipeline.snapshot()
        tmp = tempfile.mkdtemp(prefix="snow_figure_")
        progress = QProgressDialog("Rendering panels…", "Cancel", 0, len(panels), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        font = _font(self.font.value())
        try:
            for k, (index, view, caption) in enumerate(panels):
                if progress.wasCanceled():
                    return
                progress.setValue(k)
                QApplication.processEvents()
                frame, _ = w.pipeline.evaluate(index, mods)
                w.viewport.show_frame(frame)
                self._set_view(view, saved_camera)
                png = os.path.join(tmp, f"panel_{k}.png")
                self._render_panel(png, pw, ph)
                panel = Image.open(png).convert("RGB")
                draw = ImageDraw.Draw(panel)
                fg = (0, 0, 0) if w.viewport._fg() == "black" else (255, 255, 255)
                style = self.letters.currentText()
                if style != "none":
                    letter = LETTERS[k % 26]
                    letter = {"(a)": f"({letter})", "a": letter, "A": letter.upper(), "a)": f"{letter})"}[style]
                    draw.text((0.03 * pw, 0.02 * ph), letter, fill=fg, font=font)
                text = format_overlay(caption, frame.attributes, index) if caption.strip() else ""
                if text:
                    box = draw.textbbox((0, 0), text, font=font)
                    draw.text(((pw - (box[2] - box[0])) / 2, ph - (box[3] - box[1]) - 0.04 * ph), text, fill=fg,
                              font=font)
                r, c = divmod(k, cols)
                fig.paste(panel, (c * (pw + gap), r * (ph + gap)))
            path = self.path.text().strip()
            fig.save(path, dpi=(300, 300)) if not path.lower().endswith(".pdf") else fig.save(path, resolution=300)
        except Exception as err:
            QMessageBox.critical(self, "Export figure", f"{type(err).__name__}: {err}")
            return
        finally:
            progress.close()
            shutil.rmtree(tmp, ignore_errors=True)
            w._apply_camera(saved_camera)
            if original is not None:
                w.viewport.show_frame(original)
            w.viewport.set_picks(picks)
        w.statusBar().showMessage(f"Figure written to {path}", 8000)
        self.accept()
