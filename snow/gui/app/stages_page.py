"""Editor of a protocol of stages (minimization, MD with temperature ramps, basin hopping), shared by the ASE and
LAMMPS dialogs."""

from dataclasses import asdict

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QListWidget,
                               QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from snow.gui.app import icons
from snow.gui.app.input_widgets import page_frame
from snow.gui.core import ase_run
from snow.gui.core.ase_run import Stage

PROTOCOL_HELP = (
    "Stages run one after the other on the same atoms; MD stages keep the velocities of the previous MD stage. "
    "A temperature ramp (T start ≠ T end) heats, anneals or quenches. Basin hopping explores local minima with random "
    "displacements and, for alloys, exchanges of atoms of different elements (chemical ordering); the best "
    "structure is written to best.xyz. The structure shown in the viewport is the starting point: to continue a "
    "run, move to any of its frames and start a new protocol.")


def _spin(minimum, maximum, decimals, step, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(minimum, maximum)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    if suffix:
        w.setSuffix(suffix)
    return w


class StagesPage(QWidget):
    """List of stages with an editor for the selected one, and presets."""

    def __init__(self, stages, on_change, kinds=tuple(ase_run.STAGE_KINDS), description=PROTOCOL_HELP):
        super().__init__()
        self.on_change = on_change
        self.kinds = tuple(kinds)
        self.presets = {name: st for name, st in ase_run.PRESETS.items() if all(s.kind in self.kinds for s in st)}
        self.stages = [Stage(**asdict(s)) for s in stages if s.kind in self.kinds] or [Stage()]
        self._updating = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, layout = page_frame("Protocol", description)
        outer.addWidget(page)

        presets = QHBoxLayout()
        presets.addWidget(QLabel("Preset"))
        self.preset = QComboBox()
        self.preset.addItems(list(self.presets))
        presets.addWidget(self.preset, 1)
        apply = QPushButton("Replace stages")
        apply.setToolTip("Replace the stages with those of the preset")
        apply.clicked.connect(self._apply_preset)
        presets.addWidget(apply)
        layout.addLayout(presets)

        split = QSplitter()
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._select)
        lv.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        for text, icon, slot, tip in (("", "plus", self._add, "Add a stage after the selected one"),
                                      ("", "copy", self._duplicate, "Duplicate the selected stage"),
                                      ("", "up", lambda: self._move(-1), "Move up"),
                                      ("", "down", lambda: self._move(1), "Move down"),
                                      ("", "trash", self._remove, "Remove the selected stage")):
            b = QPushButton(text)
            b.setIcon(icons.icon(icon))
            b.setToolTip(tip)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch(1)
        lv.addLayout(buttons)
        split.addWidget(left)

        editor = QWidget()
        self.form = QFormLayout(editor)
        self.kind = QComboBox()
        self.kind.addItems(list(self.kinds))
        self.steps = QSpinBox()
        self.steps.setRange(1, 10 ** 9)
        self.fmax = _spin(1e-4, 10, 4, 0.01, " eV/Å")
        self.optimizer = QComboBox()
        self.optimizer.addItems(ase_run.OPTIMIZERS)
        self.cell = QCheckBox("Relax the cell too (FrechetCellFilter)")
        self.thermostat = QComboBox()
        self.thermostat.addItems(ase_run.THERMOSTATS)
        self.thermostat.setToolTip("langevin: stochastic, robust; bussi: canonical velocity rescaling; nve: no "
                                   "thermostat (constant energy)")
        self.t_start = _spin(0, 100000, 1, 50, " K")
        self.t_end = _spin(0, 100000, 1, 50, " K")
        self.timestep = _spin(0.01, 20, 3, 0.5, " fs")
        self.friction = _spin(1e-5, 10, 4, 0.005, " 1/fs")
        self.taut = _spin(1, 1e6, 1, 10, " fs")
        self.dr = _spin(0.0, 5, 3, 0.05, " Å")
        self.swap = _spin(0.0, 1.0, 2, 0.1)
        self.swap.setToolTip("Probability that a trial move exchanges two atoms of different elements instead of "
                             "displacing the atoms")
        self.rows = [("Stage", self.kind, None),
                     ("Steps", self.steps, None),
                     ("Optimizer", self.optimizer, ("minimize", "basin hopping")),
                     ("Force threshold", self.fmax, ("minimize", "basin hopping")),
                     ("", self.cell, ("minimize",)),
                     ("Thermostat", self.thermostat, ("md",)),
                     ("Temperature", self.t_start, ("md", "basin hopping")),
                     ("Final temperature", self.t_end, ("md",)),
                     ("Time step", self.timestep, ("md",)),
                     ("Langevin friction", self.friction, ("md",)),
                     ("Bussi time constant", self.taut, ("md",)),
                     ("Max displacement", self.dr, ("basin hopping",)),
                     ("Exchange probability", self.swap, ("basin hopping",))]
        for label, w, _ in self.rows:
            if label:
                self.form.addRow(label, w)
            else:
                self.form.addRow(w)
        for w in (self.kind, self.optimizer, self.thermostat):
            w.currentTextChanged.connect(self._edited)
        for w in (self.steps, self.fmax, self.t_start, self.t_end, self.timestep, self.friction, self.taut, self.dr,
                  self.swap):
            w.valueChanged.connect(self._edited)
        self.cell.toggled.connect(self._edited)
        split.addWidget(editor)
        split.setSizes([420, 380])
        layout.addWidget(split, 1)
        self.total = QLabel()
        self.total.setProperty("muted", True)
        self.total.setWordWrap(True)
        layout.addWidget(self.total)
        self._refresh_list(0)

    # --- list ----------------------------------------------------------------------------------

    def _refresh_list(self, select=None):
        row = self.list.currentRow() if select is None else select
        self.list.blockSignals(True)
        self.list.clear()
        for k, s in enumerate(self.stages, 1):
            self.list.addItem(f"{k}. {s.describe()}")
        self.list.blockSignals(False)
        self.list.setCurrentRow(max(0, min(row, len(self.stages) - 1)))
        self._select(self.list.currentRow())
        md = [s for s in self.stages if s.kind == "md"]
        ps = sum(s.steps * s.timestep for s in md) / 1000
        self.total.setText(f"{len(self.stages)} stage(s)" + (f"; {ps:g} ps of MD" if md else ""))

    def _select(self, row):
        if not 0 <= row < len(self.stages):
            return
        s = self.stages[row]
        self._updating = True
        self.kind.setCurrentText(s.kind)
        self.steps.setValue(s.steps)
        self.fmax.setValue(s.fmax)
        self.optimizer.setCurrentText(s.optimizer)
        self.cell.setChecked(s.cell)
        self.thermostat.setCurrentText(s.thermostat)
        for name in ("t_start", "t_end", "timestep", "friction", "taut", "dr", "swap"):
            getattr(self, name).setValue(getattr(s, name))
        self._updating = False
        self._show_rows(s)

    def _show_rows(self, s):
        for label, w, kinds in self.rows:
            visible = kinds is None or s.kind in kinds
            if w is self.t_end or w is self.friction:
                visible = visible and s.thermostat != "nve"
            if w is self.friction:
                visible = visible and s.thermostat == "langevin"
            if w is self.taut:
                visible = visible and s.thermostat == "bussi"
            self.form.setRowVisible(w, visible)
        self.form.labelForField(self.t_start).setText(
            "Temperature" if s.kind == "basin hopping" or s.thermostat == "nve" else "Start temperature")
        self.form.labelForField(self.steps).setText({"minimize": "Max steps", "md": "MD steps",
                                                     "basin hopping": "Trials"}[s.kind])

    def _edited(self, *args):
        if self._updating:
            return
        row = self.list.currentRow()
        if not 0 <= row < len(self.stages):
            return
        s = self.stages[row]
        kind_changed = s.kind != self.kind.currentText()
        s.kind = self.kind.currentText()
        s.steps = self.steps.value()
        s.fmax = self.fmax.value()
        s.optimizer = self.optimizer.currentText()
        s.cell = self.cell.isChecked()
        s.thermostat = self.thermostat.currentText()
        for name in ("t_start", "t_end", "timestep", "friction", "taut", "dr", "swap"):
            setattr(s, name, getattr(self, name).value())
        if kind_changed:     # sensible number of steps for the new kind
            s.steps = {"minimize": 500, "md": 10000, "basin hopping": 200}[s.kind]
            self._select(row)
        self.list.item(row).setText(f"{row + 1}. {s.describe()}")
        self._show_rows(s)
        md = [x for x in self.stages if x.kind == "md"]
        self.total.setText(f"{len(self.stages)} stage(s)" +
                           (f"; {sum(x.steps * x.timestep for x in md) / 1000:g} ps of MD" if md else ""))
        self.on_change()

    def _add(self):
        row = self.list.currentRow()
        self.stages.insert(row + 1, Stage())
        self._refresh_list(row + 1)
        self.on_change()

    def _duplicate(self):
        row = self.list.currentRow()
        if 0 <= row < len(self.stages):
            self.stages.insert(row + 1, Stage(**asdict(self.stages[row])))
            self._refresh_list(row + 1)
            self.on_change()

    def _move(self, delta):
        row = self.list.currentRow()
        new = row + delta
        if 0 <= row < len(self.stages) and 0 <= new < len(self.stages):
            self.stages[row], self.stages[new] = self.stages[new], self.stages[row]
            self._refresh_list(new)
            self.on_change()

    def _remove(self):
        row = self.list.currentRow()
        if 0 <= row < len(self.stages) and len(self.stages) > 1:
            del self.stages[row]
            self._refresh_list(row)
            self.on_change()

    def _apply_preset(self):
        self.stages = [Stage(**asdict(s)) for s in self.presets[self.preset.currentText()]]
        self._refresh_list(0)
        self.on_change()
