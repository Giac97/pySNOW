"""Compact editor of a scale bar style (snow.gui.core.scalebar.ScaleBarStyle), e.g. for rendered images."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QPushButton, QSpinBox)
from PySide6.QtGui import QColor

from snow.gui.core.scalebar import POSITIONS, STYLES, UNITS, ScaleBarStyle
from snow.gui.app import theme


class ScaleBarOptions(QGroupBox):
    """Checkable group box: checked = draw the scale bar with the style shown."""

    changed = Signal()

    def __init__(self, style: ScaleBarStyle, enabled: bool, title="Scale bar", parent=None):
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(enabled)
        form = QFormLayout(self)
        self.kind = QComboBox()
        self.kind.addItems(STYLES)
        self.kind.setCurrentText(style.style)
        self.kind.setToolTip("line: line with ticks; rectangle: outlined bar with alternately filled subdivisions; "
                             "filled: solid bar, subdivisions as gaps")
        self.position = QComboBox()
        self.position.addItems(POSITIONS)
        self.position.setCurrentText(style.position)
        row = QHBoxLayout()
        row.addWidget(self.kind)
        row.addWidget(self.position)
        form.addRow("Style", row)
        self.length = QDoubleSpinBox()
        self.length.setRange(0.0, 1e5)
        self.length.setDecimals(2)
        self.length.setSpecialValueText("auto")
        self.length.setSuffix(" Å")
        self.length.setValue(style.length)
        self.length.setToolTip("auto: a round length about a fifth of the image; too long lengths are shortened to "
                               "fit the image")
        self.units = QComboBox()
        self.units.addItems(UNITS)
        self.units.setCurrentText(style.units)
        row = QHBoxLayout()
        row.addWidget(self.length)
        row.addWidget(self.units)
        form.addRow("Length", row)
        self.divisions = QSpinBox()
        self.divisions.setRange(1, 20)
        self.divisions.setValue(style.divisions)
        self.division_labels = QCheckBox("label each")
        self.division_labels.setChecked(style.division_labels)
        row = QHBoxLayout()
        row.addWidget(self.divisions)
        row.addWidget(self.division_labels)
        form.addRow("Subintervals", row)
        self.thickness = QDoubleSpinBox()
        self.thickness.setRange(0.5, 30)
        self.thickness.setSingleStep(0.5)
        self.thickness.setValue(style.thickness)
        self.thickness.setSuffix(" px")
        self.font = QDoubleSpinBox()
        self.font.setRange(6, 72)
        self.font.setDecimals(0)
        self.font.setValue(style.font_size)
        self.font.setSuffix(" px text")
        row = QHBoxLayout()
        row.addWidget(self.thickness)
        row.addWidget(self.font)
        form.addRow("Size", row)
        self.auto_color = QCheckBox("automatic")
        self.auto_color.setChecked(not style.color)
        self._color = style.color or "#ffffff"
        self.color_button = QPushButton()
        self.color_button.setFixedSize(46, 24)
        self.color_button.clicked.connect(self._choose_color)
        self._show_color()
        row = QHBoxLayout()
        row.addWidget(self.auto_color)
        row.addWidget(self.color_button)
        row.addStretch(1)
        form.addRow("Color", row)
        self.note = QLabel()
        self.note.setWordWrap(True)
        theme.set_status(self.note, "warning")
        self.note.setVisible(False)
        form.addRow(self.note)
        for w in (self.kind, self.position, self.units):
            w.currentTextChanged.connect(self._changed)
        for w in (self.length, self.thickness, self.font):
            w.valueChanged.connect(self._changed)
        self.divisions.valueChanged.connect(self._changed)
        for w in (self.division_labels, self.auto_color):
            w.toggled.connect(self._changed)
        self.toggled.connect(self._changed)
        self._changed()

    def set_note(self, text):
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def _show_color(self):
        self.color_button.setStyleSheet(f"QPushButton {{ background: {self._color}; border-radius: 5px; }}")

    def _choose_color(self):
        c = QColorDialog.getColor(QColor(self._color), self)
        if c.isValid():
            self._color = c.name()
            self._show_color()
            self.auto_color.setChecked(False)
            self._changed()

    def _changed(self, *args):
        self.division_labels.setEnabled(self.divisions.value() > 1)
        self.color_button.setEnabled(not self.auto_color.isChecked())
        self.changed.emit()

    def style(self) -> ScaleBarStyle:
        return ScaleBarStyle(length=self.length.value(), divisions=self.divisions.value(),
                             style=self.kind.currentText(), thickness=self.thickness.value(),
                             units=self.units.currentText(), division_labels=self.division_labels.isChecked(),
                             font_size=self.font.value(), color="" if self.auto_color.isChecked() else self._color,
                             position=self.position.currentText())
