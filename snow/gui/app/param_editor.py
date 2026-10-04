"""Form editing the parameters of a modifier, generated from its `Param` declarations."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton, QSpinBox, QVBoxLayout,
                               QWidget)

from snow.gui.core import expressions


class ParamEditor(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self.modifier = None
        self._widgets = {}
        self._input = None
        self._form_host = None

    def set_modifier(self, modifier, input_frame=None):
        self.modifier = modifier
        self._input = input_frame
        self._widgets = {}
        if self._form_host is not None:
            self._layout.removeWidget(self._form_host)
            self._form_host.hide()
            self._form_host.setParent(None)
            self._form_host.deleteLater()
        self._form_host = QWidget(self)
        outer = QVBoxLayout(self._form_host)
        outer.setContentsMargins(0, 0, 0, 0)
        self._layout.addWidget(self._form_host)
        if modifier is None:
            return

        title = QLabel(modifier.label)
        title.setProperty("heading", True)
        outer.addWidget(title)
        if modifier.description:
            desc = QLabel(modifier.description)
            desc.setWordWrap(True)
            desc.setProperty("muted", True)
            outer.addWidget(desc)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        outer.addLayout(form)
        for p in modifier.params:
            w = self._make_widget(p, modifier.values[p.name])
            if p.tooltip:
                w.setToolTip(p.tooltip)
            self._widgets[p.name] = w
            if p.kind == "bool":
                form.addRow(w)
            else:
                form.addRow(p.label, w)
        outer.addStretch(1)

    def _edits_widget(self, operations, setter):
        """List of the operations of EditAtoms, with removal of the selected ones."""
        from snow.gui.core.modifiers import describe_edit
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        listing = QListWidget()
        listing.setSelectionMode(QListWidget.ExtendedSelection)
        for k, op in enumerate(operations, 1):
            listing.addItem(f"{k}. {describe_edit(op)}")
        if not operations:
            listing.addItem("No edits yet: pick atoms in the viewport and use the Edit menu")
            listing.setEnabled(False)
        layout.addWidget(listing)
        remove = QPushButton("Remove selected edits")
        remove.setEnabled(bool(operations))

        def do_remove():
            rows = {i.row() for i in listing.selectedIndexes()}
            if rows:
                setter([op for k, op in enumerate(operations) if k not in rows])
                self.set_modifier(self.modifier, self._input)
        remove.clicked.connect(do_remove)
        layout.addWidget(remove)
        return w

    def set_input_frame(self, frame):
        """Refresh the choices of 'property' and 'element' parameters from the modifier input."""
        self._input = frame
        if self.modifier is None:
            return
        for p in self.modifier.params:
            w = self._widgets.get(p.name)
            if p.kind in ("property", "element", "volume") and w is not None:
                w.blockSignals(True)
                current = self.modifier.values[p.name]
                w.clear()
                w.addItems(self._choices(p))
                w.setCurrentText(str(current))
                w.blockSignals(False)
            if p.kind == "expression" and w is not None and frame is not None:
                w.setToolTip("Available names: " + ", ".join(expressions.available_names(frame))
                             + "\nUse and/or/not, comparisons, +-*/**, numpy functions (sqrt, abs, ...).")

    # --- widgets -------------------------------------------------------------------------------

    def _choices(self, p):
        if self._input is None:
            return [""] if p.allow_empty else []
        if p.kind == "property":
            return self._input.scalar_choices()
        if p.kind == "volume":
            return [""] + list(getattr(self._input, "volumes", {}))
        return ([""] if p.allow_empty else []) + self._input.species()

    def _make_widget(self, p, value):
        def setter(v, name=p.name):
            self.modifier.values[name] = v
            self.changed.emit()

        if p.kind == "edits":
            return self._edits_widget(list(value), setter)
        if p.kind == "float":
            w = QDoubleSpinBox()
            w.setDecimals(p.decimals)
            w.setRange(p.minimum if p.minimum is not None else -1e12, p.maximum if p.maximum is not None else 1e12)
            w.setSingleStep(p.step or 0.1)
            w.setValue(float(value))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda v: setter(float(v)))
        elif p.kind == "int":
            w = QSpinBox()
            w.setRange(int(p.minimum if p.minimum is not None else -10**9),
                       int(p.maximum if p.maximum is not None else 10**9))
            w.setSingleStep(int(p.step or 1))
            w.setValue(int(value))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda v: setter(int(v)))
        elif p.kind == "bool":
            w = QCheckBox(p.label)
            w.setChecked(bool(value))
            w.toggled.connect(lambda v: setter(bool(v)))
        elif p.kind == "choice":
            w = QComboBox()
            w.addItems([str(c) for c in p.choices])
            w.setCurrentText(str(value))
            w.currentTextChanged.connect(setter)
        elif p.kind in ("property", "element", "volume"):
            w = QComboBox()
            w.setEditable(p.kind in ("property", "volume"))
            w.addItems(self._choices(p))
            if w.findText(str(value)) < 0 and p.kind in ("property", "volume"):
                w.addItem(str(value))
            w.setCurrentText(str(value))
            w.currentTextChanged.connect(setter)
        elif p.kind == "color":
            w = QPushButton(value)
            w.setStyleSheet(f"background-color: {value};")

            def pick(_=False, button=w):
                c = QColorDialog.getColor(QColor(button.text()), self)
                if c.isValid():
                    button.setText(c.name())
                    button.setStyleSheet(f"background-color: {c.name()};")
                    setter(c.name())
            w.clicked.connect(pick)
        elif p.kind == "file":
            w = QWidget()
            row = QHBoxLayout(w)
            row.setContentsMargins(0, 0, 0, 0)
            line = QLineEdit(str(value))
            line.editingFinished.connect(lambda: line.isModified() and (line.setModified(False), setter(line.text())))
            browse = QPushButton("…")
            browse.setMaximumWidth(30)

            def choose(_=False):
                path, _ = QFileDialog.getOpenFileName(self, p.label, line.text(), "XYZ (*.xyz);;All files (*)")
                if path:
                    line.setText(path)
                    setter(path)
            browse.clicked.connect(choose)
            row.addWidget(line, 1)
            row.addWidget(browse)
        else:  # str, expression
            w = QLineEdit(str(value))
            w.editingFinished.connect(lambda line=w: line.isModified() and (line.setModified(False),
                                                                             setter(line.text())))
            if p.kind == "expression":
                w.setPlaceholderText('e.g. CN < 9 and Element == "Au"')
        w.setFocusPolicy(Qt.StrongFocus)
        return w
