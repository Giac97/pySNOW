"""Build → Solvate: the structure shown (the solute) surrounded by explicit solvent molecules, in a periodic box or
a droplet (snow.build.solvate). The atoms get the properties 'Molecule' and 'Solvent', used by the 'Solvation shell'
modifier to cut microsolvated clusters from MD frames."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout)

from snow.build.solvate import SOLVENTS, solvate
from snow.gui.app import icons, theme


class SolvateDialog(QDialog):
    built = Signal(object, str)

    def __init__(self, solute, parent=None):
        super().__init__(parent)
        self.solute = solute
        self.setWindowTitle("Solvate (explicit solvent)")
        layout = QVBoxLayout(self)
        intro = QLabel("The structure shown is the solute; solvent molecules are packed around it with random "
                       "orientations and no overlaps. Relax or equilibrate the result (MD) before using it: the "
                       "packing has no hydrogen-bond network yet.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)
        self.solvent = QComboBox()
        self.solvent.addItems(list(SOLVENTS) + ["other molecule (file)…"])
        form.addRow("Solvent", self.solvent)
        row = QHBoxLayout()
        self.solvent_file = QLineEdit()
        self.solvent_file.setPlaceholderText("structure file of one solvent molecule")
        browse = QPushButton(icons.icon("open"), "")
        browse.clicked.connect(self._browse)
        row.addWidget(self.solvent_file, 1)
        row.addWidget(browse)
        form.addRow("Solvent file", row)
        self.mode = QComboBox()
        periodic = solute is not None and solute.box is not None and all(solute.pbc)
        self.mode.addItems(["periodic box", "droplet (non-periodic)"])
        form.addRow("Geometry", self.mode)
        self.padding = QDoubleSpinBox()
        self.padding.setRange(1.0, 100.0)
        self.padding.setValue(8.0)
        self.padding.setSuffix(" Å")
        self.padding.setToolTip("Solvent thickness around the solute (box: padding on every side; droplet: beyond "
                                "the farthest solute atom). With a periodic solute, its cell is filled")
        form.addRow("Solvent thickness", self.padding)
        self.density = QDoubleSpinBox()
        self.density.setRange(0.0, 5.0)
        self.density.setDecimals(3)
        self.density.setSpecialValueText("liquid")
        self.density.setSuffix(" g/cm³")
        form.addRow("Density", self.density)
        self.min_distance = QDoubleSpinBox()
        self.min_distance.setRange(1.0, 4.0)
        self.min_distance.setValue(2.0)
        self.min_distance.setSingleStep(0.1)
        self.min_distance.setSuffix(" Å")
        self.min_distance.setToolTip("Smallest distance between atoms of different molecules (smaller: denser "
                                     "packing, more overlaps to relax)")
        form.addRow("Minimum distance", self.min_distance)
        self.max_molecules = QSpinBox()
        self.max_molecules.setRange(0, 100000)
        self.max_molecules.setSpecialValueText("from the density")
        form.addRow("At most molecules", self.max_molecules)
        self.seed = QSpinBox()
        self.seed.setRange(0, 1 << 30)
        form.addRow("Random seed", self.seed)
        if periodic:
            note = QLabel("The solute is periodic: its cell is filled (box geometry).")
            note.setProperty("muted", True)
            form.addRow(note)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        build = buttons.addButton("Build", QDialogButtonBox.AcceptRole)
        build.setIcon(icons.icon("cube", color="#ffffff"))
        build.setProperty("accent", True)
        buttons.accepted.connect(self.build)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.solvent.currentIndexChanged.connect(self._solvent_changed)
        self._solvent_changed()

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Solvent molecule")
        if path:
            self.solvent_file.setText(path)

    def _solvent_changed(self, *args):
        custom = self.solvent.currentIndex() == len(SOLVENTS)
        self.solvent_file.setEnabled(custom)
        if not custom:
            self.info.setText(f"Liquid density of {self.solvent.currentText()}: "
                              f"{SOLVENTS[self.solvent.currentText()][2]:g} g/cm³.")

    def build(self):
        from snow.gui.core.frame import Frame
        import numpy as np
        custom = self.solvent.currentIndex() == len(SOLVENTS)
        solute = self.solute if self.solute is not None else Frame(np.array([], str), np.zeros((0, 3)))
        try:
            out = solvate(solute, None if custom else self.solvent.currentText(),
                          "box" if self.mode.currentIndex() == 0 else "sphere", self.padding.value(),
                          self.density.value() or None, self.min_distance.value(), self.seed.value(),
                          self.solvent_file.text().strip() if custom else None, self.max_molecules.value() or None)
        except Exception as err:
            self.info.setText(f"⚠ {err}")
            theme.set_status(self.info, "danger")
            return
        a = out.attributes
        if a["Solvent molecules"] < 0.95 * a["Target solvent molecules"]:
            self.info.setText(f"Packed {a['Solvent molecules']} of {a['Target solvent molecules']} molecules "
                              f"({a['Solvent density (g/cm3)']} g/cm³): lower the minimum distance for a denser "
                              "packing, or equilibrate with MD at constant pressure.")
        name = f"solvated_{'custom' if custom else self.solvent.currentText()}"
        self.built.emit(out, name)
