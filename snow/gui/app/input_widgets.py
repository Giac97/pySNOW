"""Widgets shared by the input generators (Quantum ESPRESSO, SIESTA, LAMMPS, GPAW)."""

import json
import os

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSettings, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPlainTextEdit, QPushButton, QRadioButton, QScrollArea, QSpinBox,
                               QStackedWidget, QTabWidget, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.core import qe


def page_frame(title, description):
    """Page with a heading and a description; returns (widget, layout)."""
    page = QWidget()
    layout = QVBoxLayout(page)
    heading = QLabel(title)
    heading.setProperty("heading", True)
    layout.addWidget(heading)
    desc = QLabel(description)
    desc.setWordWrap(True)
    desc.setProperty("muted", True)
    layout.addWidget(desc)
    return page, layout


class FieldsPage(QWidget):
    """Form for a list of `Field`s, with an optional free-text box for additional lines."""

    def __init__(self, title, description, fields, values, on_change, extra=None,
                 extra_label="Additional lines (key = value, one per line)", extra_placeholder=""):
        super().__init__()
        self.fields = list(fields)
        self.title = title
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, layout = page_frame(title, description)
        self.inactive = QLabel()
        self.inactive.setWordWrap(True)
        layout.addWidget(self.inactive)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        layout.addLayout(form)
        self.form = form
        self.widgets = {}
        for f in self.fields:
            w = self._widget(f, values.get(f.name, f.default), on_change)
            w.setToolTip(f.tooltip + (f"\ndefault of the code: {f.code_default}" if f.code_default not in (None, "") else ""))
            self.widgets[f.name] = w
            if f.kind == "bool":
                form.addRow(w)
            else:
                form.addRow(f.label or f.name, w)
        self.extra = self.extra_caption = None
        if extra is not None:
            caption = self.extra_caption = QLabel(extra_label)
            caption.setProperty("muted", True)
            layout.addWidget(caption)
            self.extra = QPlainTextEdit(extra)
            self.extra.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
            self.extra.setPlaceholderText(extra_placeholder)
            self.extra.setMaximumHeight(110)
            self.extra.textChanged.connect(on_change)
            layout.addWidget(self.extra)
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        outer.addWidget(scroll)

    @staticmethod
    def _widget(f, value, on_change):
        if f.kind == "bool":
            w = QCheckBox(f.label or f.name)
            w.setChecked(bool(value))
            w.toggled.connect(on_change)
        elif f.kind == "choice":
            w = QComboBox()
            w.addItems([str(c) for c in f.choices])
            w.setCurrentText(str(value))
            w.currentTextChanged.connect(on_change)
        elif f.kind == "int":
            w = QSpinBox()
            limit = 2 ** 31 - 1  # QSpinBox is 32 bit
            w.setRange(max(int(f.minimum if f.minimum is not None else -10**6), -limit),
                       min(int(f.maximum or 10**9), limit))
            w.setValue(int(value))
            w.valueChanged.connect(on_change)
        elif f.kind == "float":
            w = QLineEdit(f"{value:g}")  # free text: thresholds span many orders of magnitude
            w.textChanged.connect(on_change)
        else:
            w = QLineEdit(str(value))
            w.textChanged.connect(on_change)
        return w

    def values(self):
        out = {}
        for f in self.fields:
            w = self.widgets[f.name]
            if f.kind == "bool":
                out[f.name] = w.isChecked()
            elif f.kind == "choice":
                out[f.name] = w.currentText()
            elif f.kind == "int":
                out[f.name] = w.value()
            elif f.kind == "float":
                try:
                    out[f.name] = float(w.text().replace("d", "e").replace("D", "e"))
                    w.setStyleSheet("")
                except ValueError:
                    w.setStyleSheet(f"color: {theme.current().danger};")
                    raise ValueError(f"{self.title}: '{w.text()}' is not a number for {f.name}") from None
            else:
                out[f.name] = w.text().strip()
        return out

    def show_relevant(self, values=None):
        """Hide the fields whose `when` condition is false for `values` (default: the current values)."""
        values = self.values() if values is None else values
        for f in self.fields:
            if f.when is not None:
                self.form.setRowVisible(self.widgets[f.name], bool(f.when(values)))

    def extra_text(self):
        return self.extra.toPlainText() if self.extra is not None else ""

    def set_active(self, active, reason):
        self.inactive.setText("" if active else f"⚠ Not written: {reason}")
        self.inactive.setStyleSheet(f"color: {theme.current().danger};")


class TaskSignals(QObject):
    done = Signal(object)
    failed = Signal(str)


class Task(QRunnable):
    """Run a function in a worker thread (network access) and report back with Qt signals."""

    def __init__(self, func):
        super().__init__()
        self.func = func
        self.signals = TaskSignals()

    def run(self):
        try:
            result = self.func()
        except Exception as err:
            self._emit(self.signals.failed, f"{type(err).__name__}: {err}")
            return
        self._emit(self.signals.done, result)

    @staticmethod
    def _emit(signal, value):
        try:
            signal.emit(value)
        except RuntimeError:        # the dialog was closed while the task was running: nobody to report to
            pass


class StructurePage(QWidget):
    def __init__(self, frame, options: qe.StructureOptions, on_change, title="Cell & positions",
                 description="Simulation cell and atomic positions of the configuration currently shown.",
                 units=("angstrom", "crystal", "bohr"), fix_text="Fix the selected atoms"):
        super().__init__()
        self.frame = frame
        page, layout = page_frame(title, description)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        form = QFormLayout()
        layout.addLayout(form)
        self.use_frame = QRadioButton("Simulation cell of the structure")
        self.use_vacuum = QRadioButton("Orthorhombic box around the atoms (isolated systems)")
        group = QButtonGroup(self)
        group.addButton(self.use_frame)
        group.addButton(self.use_vacuum)
        has_box = frame.box is not None
        self.use_frame.setEnabled(has_box)
        (self.use_frame if has_box and options.cell_mode == "frame" else self.use_vacuum).setChecked(True)
        form.addRow(self.use_frame)
        form.addRow(self.use_vacuum)
        self.vacuum = QDoubleSpinBox()
        self.vacuum.setRange(0.0, 100.0)
        self.vacuum.setSingleStep(0.5)
        self.vacuum.setValue(options.vacuum)
        self.vacuum.setSuffix(" Å")
        form.addRow("Vacuum on each side", self.vacuum)
        self.units = QComboBox()
        self.units.addItems(list(units))
        self.units.setCurrentText(options.positions_units if options.positions_units in units else units[0])
        self.units.setVisible(len(units) > 1)
        form.addRow("ATOMIC_POSITIONS units", self.units)
        n_sel = int(np.asarray(frame.properties.get("Selection", np.zeros(0))).astype(bool).sum())
        self.fix = QCheckBox(f"{fix_text} — {n_sel} selected")
        self.fix.setChecked(options.fix_selected and n_sel > 0)
        self.fix.setEnabled(n_sel > 0)
        self.fix.setToolTip("Select atoms with a selection modifier, e.g. the bottom layers of a slab")
        form.addRow(self.fix)
        self.wrap = QCheckBox("Wrap atoms into the cell")
        self.wrap.setChecked(options.wrap)
        form.addRow(self.wrap)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setProperty("muted", True)
        layout.addWidget(self.info)
        layout.addStretch(1)
        for w in (self.use_frame, self.use_vacuum, self.fix, self.wrap):
            w.toggled.connect(on_change)
        self.vacuum.valueChanged.connect(on_change)
        self.units.currentTextChanged.connect(on_change)
        self.use_vacuum.toggled.connect(lambda on: self.vacuum.setEnabled(on))
        self.vacuum.setEnabled(self.use_vacuum.isChecked())

    def options(self):
        return qe.StructureOptions(cell_mode="frame" if self.use_frame.isChecked() else "vacuum",
                                   vacuum=self.vacuum.value(), positions_units=self.units.currentText(),
                                   fix_selected=self.fix.isChecked(), wrap=self.wrap.isChecked())

    def update_info(self):
        cell, _, periodic = qe.build_cell(self.frame, self.options())
        lengths = np.linalg.norm(cell, axis=1)
        self.info.setText(f"{self.frame.n_atoms} atoms, cell {lengths[0]:.3f} × {lengths[1]:.3f} × "
                          f"{lengths[2]:.3f} Å, volume {abs(np.linalg.det(cell)):.1f} Å³. Periodic directions: "
                          + (", ".join(a for a, p in zip("abc", periodic) if p) or "none (isolated system)"))


class KPointsPage(QWidget):
    MODES = [("gamma", "Γ point only"), ("automatic", "Monkhorst-Pack grid (manual)"),
             ("spacing", "Monkhorst-Pack from k-point spacing"), ("density", "Monkhorst-Pack from k-point density"),
             ("kppra", "Monkhorst-Pack from k-points per reciprocal atom")]

    def __init__(self, kp: qe.KPoints, on_change, title="K-points",
                 description="Brillouin zone sampling: Γ only, or a Monkhorst-Pack grid set by hand or from a "
                             "spacing/density.", gamma_text="Γ point only"):
        super().__init__()
        page, layout = page_frame(title, description)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        layout.addLayout(form)
        self.mode = QComboBox()
        for key, text in self.MODES:
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex([k for k, _ in self.MODES].index(kp.mode))
        form.addRow("Sampling", self.mode)

        self.stack = QStackedWidget()
        # gamma
        self.stack.addWidget(QLabel("A single k-point at Γ: appropriate for molecules, clusters and large supercells."))
        # manual grid
        manual = QWidget()
        ml = QHBoxLayout(manual)
        ml.setContentsMargins(0, 0, 0, 0)
        self.grid = []
        for n in kp.grid:
            s = QSpinBox()
            s.setRange(1, 200)
            s.setValue(int(n))
            s.valueChanged.connect(on_change)
            self.grid.append(s)
            ml.addWidget(s)
        self.stack.addWidget(manual)
        # spacing
        spacing = QWidget()
        sl = QFormLayout(spacing)
        sl.setContentsMargins(0, 0, 0, 0)
        self.spacing = QDoubleSpinBox()
        self.spacing.setDecimals(4)
        self.spacing.setRange(0.005, 10.0)
        self.spacing.setSingleStep(0.01)
        self.spacing.setValue(kp.spacing)
        self.spacing.setSuffix(" Å⁻¹")
        self.two_pi = QCheckBox("Reciprocal vectors include 2π (VASP KSPACING / ASE convention)")
        self.two_pi.setChecked(kp.two_pi)
        sl.addRow("Maximum spacing", self.spacing)
        sl.addRow(self.two_pi)
        hint = QLabel("nᵢ = ceil(|bᵢ| / spacing). Typical: 0.15-0.25 Å⁻¹ for metals, 0.3-0.5 for insulators (with 2π).")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        sl.addRow(hint)
        self.stack.addWidget(spacing)
        # density
        density = QWidget()
        dl = QFormLayout(density)
        dl.setContentsMargins(0, 0, 0, 0)
        self.density = QDoubleSpinBox()
        self.density.setRange(0.1, 100.0)
        self.density.setSingleStep(0.5)
        self.density.setValue(kp.density)
        self.density.setSuffix(" k-points per Å⁻¹")
        dl.addRow("Density", self.density)
        hint = QLabel("nᵢ = ceil(density · |bᵢ|), as ASE kpts={'density': d}. Typical: 3.5 (coarse) to 6 (fine).")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        dl.addRow(hint)
        self.stack.addWidget(density)
        # kppra
        kppra = QWidget()
        kl = QFormLayout(kppra)
        kl.setContentsMargins(0, 0, 0, 0)
        self.kppra = QDoubleSpinBox()
        self.kppra.setRange(1, 1e6)
        self.kppra.setDecimals(0)
        self.kppra.setSingleStep(100)
        self.kppra.setValue(kp.kppra)
        kl.addRow("k-points × atoms", self.kppra)
        hint = QLabel("Total k-points ≈ KPPRA / number of atoms, divided according to the cell lengths "
                      "(pymatgen automatic_density). Typical: 1000 (relaxations) to 3000+ (DOS).")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        kl.addRow(hint)
        self.stack.addWidget(kppra)
        form.addRow(self.stack)

        shifts = QHBoxLayout()
        self.shift = []
        for k, s in enumerate(kp.shift):
            c = QCheckBox("abc"[k])
            c.setChecked(bool(s))
            c.toggled.connect(on_change)
            self.shift.append(c)
            shifts.addWidget(c)
        shifts.addStretch(1)
        self.shift_row = QWidget()
        self.shift_row.setLayout(shifts)
        form.addRow("Offset (half step) along", self.shift_row)
        self.even = QCheckBox("Round the grid up to even numbers")
        self.even.setChecked(kp.even)
        form.addRow(self.even)
        self.only_periodic = QCheckBox("One k-point along non-periodic directions (e.g. vacuum of slabs)")
        self.only_periodic.setChecked(kp.only_periodic)
        form.addRow(self.only_periodic)
        self.result = QLabel()
        self.result.setProperty("heading", True)
        self.result.setWordWrap(True)
        layout.addWidget(self.result)
        self.details = QLabel()
        self.details.setProperty("muted", True)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        layout.addStretch(1)

        self.mode.currentIndexChanged.connect(self._mode_changed)
        for w in (self.spacing, self.density, self.kppra):
            w.valueChanged.connect(on_change)
        for w in (self.two_pi, self.even, self.only_periodic):
            w.toggled.connect(on_change)
        self._on_change = on_change
        self._mode_changed()

    def _mode_changed(self, *args):
        self.stack.setCurrentIndex(self.mode.currentIndex())
        gamma = self.mode.currentData() == "gamma"
        for w in (self.shift_row, self.even, self.only_periodic):
            w.setEnabled(not gamma)
        self._on_change()

    def kpoints(self):
        return qe.KPoints(mode=self.mode.currentData(), grid=tuple(s.value() for s in self.grid),
                          shift=tuple(int(c.isChecked()) for c in self.shift), spacing=self.spacing.value(),
                          two_pi=self.two_pi.isChecked(), density=self.density.value(), kppra=self.kppra.value(),
                          even=self.even.isChecked(), only_periodic=self.only_periodic.isChecked())

    def update_result(self, cell, n_atoms, periodic):
        kp = self.kpoints()
        mode, grid = kp.resolve(cell, n_atoms, periodic)
        b = qe.reciprocal_lengths(cell)
        if mode == "gamma":
            self.result.setText("K_POINTS gamma — 1 k-point")
        else:
            self.result.setText(f"Grid {grid[0]} × {grid[1]} × {grid[2]} = {int(np.prod(grid))} k-points"
                                + (" (shifted)" if any(kp.shift) else ""))
        spacing = [bi / n for bi, n in zip(b, grid)] if grid else None
        self.details.setText("|b| = " + ", ".join(f"{x:.3f}" for x in b) + " Å⁻¹ (with 2π)"
                             + ("; actual spacing " + ", ".join(f"{x:.3f}" for x in spacing) + " Å⁻¹"
                                if spacing else "")
                             + "; periodic: " + (", ".join(a for a, p in zip("abc", periodic) if p) or "none"))


def frame_formula(elements, limit=40):
    """Compact formula in order of appearance, e.g. 'Au55Pt92' or 'C2H6O' (for folder names)."""
    counts = {}
    for e in list(elements):
        counts[e] = counts.get(e, 0) + 1
    text = "".join(f"{e}{n if n > 1 else ''}" for e, n in counts.items())
    return text[:limit]


class InputDialog(QDialog):
    """Generator of input files: a sidebar of pages, a preview of every file and a Save button.

    Subclasses add their pages with `add_page` and implement `generate()`, returning
    {file name: text}; `extra_files()` returns {file name: source path} of files copied next to the
    inputs (pseudopotentials, interatomic potentials); `warnings()` returns a list of strings.
    """

    settings_key = "inputs/generic"

    def __init__(self, title, frame, directory, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1120, 720)
        self.frame = frame
        self.directory = directory
        self._loading = True
        self.state = self.load_state()

        layout = QHBoxLayout(self)
        self.nav = QListWidget()
        self.nav.setFixedWidth(210)
        self.stack = QStackedWidget()
        layout.addWidget(self.nav)
        right = QVBoxLayout()
        right.addWidget(self.stack, 1)
        layout.addLayout(right, 1)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)

        buttons = QHBoxLayout()
        self.error = QLabel()
        self.error.setWordWrap(True)
        buttons.addWidget(self.error, 1)
        copy = QPushButton("Copy")
        copy.setIcon(icons.icon("copy"))
        copy.setToolTip("Copy the file shown in the preview")
        copy.clicked.connect(self._copy)
        save = QPushButton("Save…")
        save.setIcon(icons.icon("save", color="#ffffff"))
        save.setProperty("accent", True)
        save.clicked.connect(self.save)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        for b in (copy, save, close):
            buttons.addWidget(b)
        right.addLayout(buttons)
        self.button_row = buttons

    def add_button(self, button):
        """Add a button before Copy/Save/Close."""
        self.button_row.insertWidget(1, button)

    # --- pages ---------------------------------------------------------------------------------

    def add_page(self, title, widget, tooltip=""):
        item = QListWidgetItem(title)
        item.setToolTip(tooltip)
        self.nav.addItem(item)
        self.stack.addWidget(widget)
        return self.nav.count() - 1

    def add_preview_page(self):
        page, layout = page_frame("Preview & save", "The generated files. Save writes all of them (and the copied "
                                  "potential files) into the chosen directory.")
        self.preview_tabs = QTabWidget()
        layout.addWidget(self.preview_tabs, 1)
        self._preview_index = self.add_page("Preview & save", page)

    def finish_setup(self):
        self.nav.setCurrentRow(0)
        self._loading = False
        self.changed()

    # --- generation ----------------------------------------------------------------------------

    def generate(self) -> dict:
        raise NotImplementedError

    def extra_files(self) -> dict:
        return {}

    def warnings(self) -> list:
        return []

    def changed(self, *args):
        if self._loading:
            return
        t = theme.current()
        self._update_run_label()               # also when the files cannot be generated yet
        try:
            self.update_pages()
            files = self.generate()
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            self.error.setStyleSheet(f"color: {t.danger};")
            return
        current = self.preview_tabs.currentIndex()
        self.preview_tabs.clear()
        for name, text in files.items():
            editor = QPlainTextEdit(text)
            editor.setReadOnly(True)
            editor.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
            editor.setLineWrapMode(QPlainTextEdit.NoWrap)
            self.preview_tabs.addTab(editor, name)
        for name in self.extra_files():
            label = QLabel(f"{name} will be copied next to the input files.")
            label.setProperty("muted", True)
            self.preview_tabs.addTab(label, name)
        self.preview_tabs.setCurrentIndex(max(0, min(current, self.preview_tabs.count() - 1)))
        warnings = self.warnings()
        self.error.setText(" ".join(warnings))
        self.error.setStyleSheet("color: #e0a030;" if warnings else "")
        self._update_run_label()

    def update_pages(self):
        """Hook to refresh page contents (e.g. k-point grid) before generating."""

    def fetch_missing(self, page, missing, what):
        """Before a run: True if nothing is missing; otherwise page.auto_fetch downloads it in the background and
        the run starts again when done (once: a second failure is reported)."""
        t = theme.current()
        if not missing:
            self._fetch_tried = False
            return True
        if getattr(self, "_fetch_tried", False):
            self._fetch_tried = False
            self.error.setText(f"⚠ The {what} of {', '.join(missing)} could not be obtained: choose the files")
            self.error.setStyleSheet(f"color: {t.danger};")
            return False
        self._fetch_tried = True
        self.error.setText(f"Getting the {what} of {', '.join(missing)}; the run starts when done…")
        self.error.setStyleSheet(f"color: {t.muted};")

        def done(ok):
            if ok:
                self.run_live()
            else:
                self._fetch_tried = False
                self.error.setText(f"⚠ Could not download the {what}: check the network or choose the files")
                self.error.setStyleSheet(f"color: {theme.current().danger};")
        page.auto_fetch(done)
        return False

    def run_task(self) -> str:
        """Short name of the calculation for run folder names (e.g. 'relax', 'neb'); subclasses override it."""
        return ""

    def run_label(self) -> str:
        return "_".join(p for p in (self.run_task(), frame_formula(self.frame.elements)) if p)

    def _update_run_label(self):
        page = getattr(self, "exec_page", None)
        if page is not None and hasattr(page, "set_run_label"):
            page.set_run_label(self.run_label(), self.directory)

    def _copy(self):
        widget = self.preview_tabs.currentWidget()
        if isinstance(widget, QPlainTextEdit):
            QApplication.clipboard().setText(widget.toPlainText())

    def save(self):
        self.changed()
        try:
            files = self.generate()
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            return
        directory = QFileDialog.getExistingDirectory(self, "Save input files in", self.directory)
        if not directory:
            return
        existing = [n for n in list(files) + list(self.extra_files()) if os.path.exists(os.path.join(directory, n))]
        if existing:
            from PySide6.QtWidgets import QMessageBox
            if QMessageBox.question(self, "Overwrite files", "These files exist and will be overwritten:\n"
                                    + "\n".join(existing)) != QMessageBox.Yes:
                return
        written = self.write_files(directory, files)
        self.save_state()
        self.error.setText(f"Saved {', '.join(written)} in {directory}")
        self.error.setStyleSheet(f"color: {theme.current().success};")

    def write_files(self, directory, files=None):
        import shutil
        files = self.generate() if files is None else files
        written = []
        for name, text in files.items():
            with open(os.path.join(directory, name), "w") as f:
                f.write(text)
            written.append(name)
        for name, source in self.extra_files().items():
            target = os.path.join(directory, name)
            if os.path.abspath(source) != os.path.abspath(target):
                shutil.copyfile(source, target)
            written.append(name)
        return written

    # --- state ---------------------------------------------------------------------------------

    def load_state(self):
        try:
            return json.loads(QSettings("pySNOW", "snow-gui").value(self.settings_key, "{}"))
        except (TypeError, ValueError):
            return {}

    def collect_state(self) -> dict:
        return {}

    def save_state(self):
        try:
            QSettings("pySNOW", "snow-gui").setValue(self.settings_key, json.dumps(self.collect_state()))
        except (ValueError, TypeError):
            pass

    def accept(self):
        self.save_state()
        super().accept()

    def closeEvent(self, event):
        self.save_state()
        super().closeEvent(event)


def default_kpoints(frame, state):
    """K-points from the saved state, or Γ for isolated systems and a spacing-based grid for periodic ones."""
    periodic = frame.box is not None and any(frame.pbc)
    kp_state = {k: (tuple(v) if isinstance(v, list) else v) for k, v in state.get("kpoints", {}).items()
                if k in qe.KPoints.__dataclass_fields__}
    kp = qe.KPoints(**kp_state) if kp_state else qe.KPoints(mode="spacing" if periodic else "gamma")
    if not periodic:
        kp.mode = "gamma"
    return kp


def default_structure(frame, state):
    opts = qe.StructureOptions(**{k: v for k, v in state.get("structure", {}).items()
                                  if k in qe.StructureOptions.__dataclass_fields__})
    if frame.box is None:
        opts.cell_mode = "vacuum"
    elif any(frame.pbc):
        opts.cell_mode = "frame"    # a periodic structure keeps its cell, whatever was used for the last one
    return opts
