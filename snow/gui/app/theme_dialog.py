"""Theme settings: built-in presets and custom themes (colors of every role, accent, font size, corner radius,
density), previewed live on the whole interface; custom themes are saved in the settings and can be exported and
imported as JSON."""

import json
import os
from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from snow.gui.app import theme


def _swatches(t, size=44):
    """Icon with the main colors of a theme (window, surface, accent, text)."""
    from PySide6.QtGui import QPainter
    pix = QPixmap(size, size // 2)
    painter = QPainter(pix)
    colors = [t.window, t.surface, t.accent, t.text]
    w = size / len(colors)
    for k, c in enumerate(colors):
        painter.fillRect(int(k * w), 0, int(w) + 1, size // 2, QColor(c))
    painter.end()
    return QIcon(pix)


class ColorButton(QPushButton):
    def __init__(self, color, on_change, parent=None):
        super().__init__(parent)
        self.on_change = on_change
        self.setFixedWidth(110)
        self.clicked.connect(self._pick)
        self.set_color(color)

    def set_color(self, color):
        self.color = QColor(color).name()
        light = QColor(self.color).lightness() > 128
        self.setText(self.color)
        self.setStyleSheet(f"QPushButton {{ background: {self.color}; color: {'#000' if light else '#fff'}; "
                           "border: 1px solid #888; }")

    def _pick(self):
        color = QColorDialog.getColor(QColor(self.color), self, "Color")
        if color.isValid():
            self.set_color(color.name())
            self.on_change()


class ThemeDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Theme")
        self.resize(820, 620)
        self.original = theme.current()
        self._updating = False
        layout = QHBoxLayout(self)

        left = QVBoxLayout()
        left.addWidget(QLabel("Presets and saved themes"))
        self.list = QListWidget()
        self.list.setIconSize(QPixmap(44, 22).size())
        self.list.currentRowChanged.connect(self._chosen)
        left.addWidget(self.list, 1)
        row = QHBoxLayout()
        for text, slot, tip in (("Save as…", self.save_as, "Save the current settings as a custom theme"),
                                ("Delete", self.delete, "Delete the selected custom theme"),
                                ("Import…", self.import_theme, "Load a theme from a JSON file"),
                                ("Export…", self.export_theme, "Write the current settings to a JSON file")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
            setattr(self, f"_{text.split()[0].strip('.…').lower()}_button", b)
        left.addLayout(row)
        layout.addLayout(left, 2)

        right = QVBoxLayout()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        form_layout = QVBoxLayout(inner)
        scroll.setWidget(inner)
        right.addWidget(scroll, 1)
        layout.addLayout(right, 3)

        look = QGroupBox("Look")
        lf = QFormLayout(look)
        self.base = QComboBox()
        self.base.addItems(["dark", "light"])
        self.base.setToolTip("Icons and plots follow it")
        lf.addRow("Base", self.base)
        accents = QHBoxLayout()
        accents.setSpacing(3)
        for c in theme.ACCENTS:
            b = QPushButton()
            b.setFixedSize(22, 22)
            b.setToolTip(c)
            b.setStyleSheet(f"QPushButton {{ background: {c}; border-radius: 11px; border: 1px solid #888; }}")
            b.clicked.connect(lambda _=False, c=c: self._set_accent(c))
            accents.addWidget(b)
        accents.addStretch(1)
        lf.addRow("Accent", accents)
        self.font_pt = QDoubleSpinBox()
        self.font_pt.setRange(0, 24)
        self.font_pt.setSingleStep(0.5)
        self.font_pt.setDecimals(1)
        self.font_pt.setSpecialValueText("system")
        self.font_pt.setSuffix(" pt")
        lf.addRow("Font size", self.font_pt)
        self.radius = QSpinBox()
        self.radius.setRange(0, 14)
        self.radius.setSuffix(" px")
        lf.addRow("Corner radius", self.radius)
        self.density = QComboBox()
        self.density.addItems(list(theme.DENSITIES))
        lf.addRow("Density", self.density)
        form_layout.addWidget(look)

        colors = QGroupBox("Colors")
        grid = QGridLayout(colors)
        self.color_buttons = {}
        for k, role in enumerate(theme.COLOR_ROLES):
            grid.addWidget(QLabel(theme.ROLE_LABELS[role]), k, 0)
            button = ColorButton("#000000", self._edited)
            grid.addWidget(button, k, 1)
            self.color_buttons[role] = button
        form_layout.addWidget(colors)
        form_layout.addStretch(1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        right.addWidget(self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        reset = buttons.addButton("Reset to preset", QDialogButtonBox.ResetRole)
        reset.clicked.connect(lambda: self._chosen(self.list.currentRow()))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        right.addWidget(buttons)

        for w in (self.base, self.density):
            w.currentTextChanged.connect(self._edited)
        self.font_pt.valueChanged.connect(self._edited)
        self.radius.valueChanged.connect(self._edited)
        self._fill_list(self.original.name)

    # --- list ----------------------------------------------------------------------------------

    def _fill_list(self, select=None):
        self.list.blockSignals(True)
        self.list.clear()
        custom = theme.custom_themes()
        for name in theme.all_names():
            t = theme.get(name)
            item = QListWidgetItem(_swatches(t), name + ("  (custom)" if name in custom else ""))
            item.setData(Qt.UserRole, name)
            self.list.addItem(item)
        self.list.blockSignals(False)
        names = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
        row = names.index(select) if select in names else 0
        self.list.setCurrentRow(row)
        self._chosen(row)

    def _selected_name(self):
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item else "dark"

    def _chosen(self, row):
        if row < 0:
            return
        self._show(theme.get(self._selected_name()))
        self._delete_button.setEnabled(self._selected_name() in theme.custom_themes())

    def _show(self, t):
        self._updating = True
        self.base.setCurrentText("dark" if t.dark else "light")
        self.font_pt.setValue(t.font_pt)
        self.radius.setValue(t.radius)
        self.density.setCurrentText(t.density)
        for role, button in self.color_buttons.items():
            button.set_color(getattr(t, role))
        self._updating = False
        self._preview()

    # --- editing -------------------------------------------------------------------------------

    def edited_theme(self):
        values = {role: b.color for role, b in self.color_buttons.items()}
        return replace(theme.get(self._selected_name()), base=self.base.currentText(), font_pt=self.font_pt.value(),
                       radius=self.radius.value(), density=self.density.currentText(), **values)

    def _set_accent(self, color):
        self.color_buttons["accent"].set_color(color)
        light = QColor(color).lightness() > 150
        self.color_buttons["accent_text"].set_color("#1d2128" if light else "#ffffff")
        self._edited()

    def _edited(self, *args):
        if not self._updating:
            self._preview()

    def _preview(self):
        t = self.edited_theme()
        self.window.apply_theme(t, save=False)
        changed = t != theme.get(self._selected_name())
        self.note.setText("Previewed on the whole interface. " + ("Modified: 'Save as…' keeps it as a custom "
                                                                  "theme, OK uses it for this session and later."
                                                                  if changed else ""))

    # --- persistence ---------------------------------------------------------------------------

    def save_as(self):
        current = self._selected_name()
        default = current if current in theme.custom_themes() else f"{current} custom"
        name, ok = QInputDialog.getText(self, "Save theme", "Name", text=default)
        name = name.strip()
        if not ok or not name:
            return
        if name in theme.PRESETS:
            QMessageBox.information(self, "Save theme", "That is the name of a preset: choose another one.")
            return
        theme.save_custom(replace(self.edited_theme(), name=name))
        self._fill_list(name)

    def delete(self):
        name = self._selected_name()
        if name in theme.custom_themes():
            theme.delete_custom(name)
            self._fill_list("dark")

    def export_theme(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export theme", os.path.expanduser(
            f"~/{self._selected_name().replace(' ', '_')}.snowtheme.json"), "Theme (*.json)")
        if path:
            with open(path, "w") as f:
                json.dump(self.edited_theme().to_dict(), f, indent=1)

    def import_theme(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import theme", os.path.expanduser("~"), "Theme (*.json)")
        if not path:
            return
        try:
            with open(path) as f:
                t = theme.Theme.from_dict(json.load(f))
        except (OSError, ValueError, TypeError) as err:
            QMessageBox.critical(self, "Import theme", f"Not a theme file: {err}")
            return
        if t.name in theme.PRESETS:
            t = replace(t, name=f"{t.name} (imported)")
        theme.save_custom(t)
        self._fill_list(t.name)

    def accept(self):
        t = self.edited_theme()
        if t != theme.get(self._selected_name()):          # modified without saving: keep it as 'last edited'
            t = replace(t, name="last edited")
            theme.save_custom(t)
        self.window.apply_theme(t.name)
        super().accept()

    def reject(self):
        self.window.apply_theme(self.original, save=False)
        super().reject()
