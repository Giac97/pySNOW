"""Page of the DFT input generators setting the initial magnetic moments (and charges) of every atom."""

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHeaderView, QLabel, QLineEdit,
                               QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from snow.gui.app import theme
from snow.gui.app.input_widgets import page_frame
from snow.gui.core.qe import AtomicInitial

MODES = {
    "species": "Per element (table of the species page)",
    "estimate": "Estimated for every atom (oxidation states, coordination)",
    "pipeline": "Pipeline properties 'Initial magmom' / 'Initial charge'",
}
ORDERS = {"ferro": "Ferromagnetic", "antiferro-layers": "Antiferromagnetic: alternating layers",
          "antiferro-neighbours": "Antiferromagnetic: alternating nearest neighbours"}

DESCRIPTION = (
    "Initial moments decide which magnetic solution the self-consistency finds. The estimate assigns formal "
    "oxidation states to the atoms bonded to anions (charge balance with common oxidation states; mixed valence "
    "goes to the sites with shorter bonds) and gives them the spin-only moment of their d/f shell (high spin 3d "
    "ions, low spin Co3+/Ni3+ and 4d/5d ions). Magnetic metals start from their bulk moment, increased towards the "
    "free-atom moment at surfaces and in small clusters. Starting above the expected moment is safe: a too large "
    "moment relaxes, a too small one may converge to a non-magnetic state.")


def _item(text, align=Qt.AlignCenter):
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemIsEnabled)
    item.setTextAlignment(align)
    return item


class MagnetismPage(QWidget):
    """Initial moments (and charges, if the code accepts them) per atom.

    structure_getter() returns (cell, positions, periodic) of the structure as it will be written;
    total_charge_getter() the total charge set in the input.
    """

    def __init__(self, frame, state, on_change, structure_getter, total_charge_getter, charges=False,
                 code_note=""):
        super().__init__()
        self.frame = frame
        self.on_change = on_change
        self.structure = structure_getter
        self.total_charge = total_charge_getter
        self.supports_charges = charges
        self._cache_key, self._guess = None, None
        self.notes_text, self.warnings_text = [], []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, layout = page_frame("Magnetism & charges", DESCRIPTION + (" " + code_note if code_note else ""))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        outer.addWidget(scroll)

        form = QFormLayout()
        layout.addLayout(form)
        self.mode = QComboBox()
        for key, text in MODES.items():
            self.mode.addItem(text, key)
        has_property = "Initial magmom" in frame.properties
        self.mode.model().item(2).setEnabled(has_property)
        self.mode.setItemData(2, "Add the 'Initial moments & oxidation states' modifier (or compute the properties) "
                                 "in the pipeline" if not has_property else "", Qt.ToolTipRole)
        mode = state.get("mode", "estimate")
        if mode == "pipeline" and not has_property:
            mode = "estimate"
        self.mode.setCurrentIndex(list(MODES).index(mode))
        form.addRow("Initial moments from", self.mode)

        self.spin_state = QComboBox()
        self.spin_state.addItems(["auto", "high", "low"])
        self.spin_state.setToolTip("auto: high spin 3d ions (low spin octahedral Co3+, Ni3+), low spin 4d/5d ions")
        self.spin_state.setCurrentText(state.get("spin_state", "auto"))
        form.addRow("Spin state of the ions", self.spin_state)
        self.ordering = QComboBox()
        for key, text in ORDERS.items():
            self.ordering.addItem(text, key)
        self.ordering.setCurrentIndex(max(0, list(ORDERS).index(state.get("ordering", "ferro"))
                                          if state.get("ordering") in ORDERS else 0))
        form.addRow("Magnetic order", self.ordering)
        self.direction = QLineEdit(state.get("direction", "0 0 1"))
        self.direction.setToolTip("Miller indices (h k l) of the antiferromagnetic layers, relative to the cell "
                                  "(Cartesian direction for isolated systems)")
        form.addRow("Layers normal to (h k l)", self.direction)
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.0, 5.0)
        self.scale.setSingleStep(0.1)
        self.scale.setValue(state.get("scale", 1.0))
        self.scale.setToolTip("Factor on the estimated moments (> 1 starts further above the expected moments)")
        form.addRow("Scale of the moments", self.scale)
        self.default = QDoubleSpinBox()
        self.default.setRange(-10.0, 10.0)
        self.default.setSingleStep(0.1)
        self.default.setValue(state.get("default", 0.0))
        self.default.setToolTip("Initial moment of the atoms that are not magnetic (e.g. 0.5 to polarize all atoms)")
        form.addRow("Moment of non-magnetic atoms (μB)", self.default)
        self.use_charges = QCheckBox("Starting charges from the oxidation states")
        self.charge_scale = QDoubleSpinBox()
        self.charge_scale.setRange(0.0, 1.0)
        self.charge_scale.setSingleStep(0.05)
        self.charge_scale.setValue(state.get("charge_scale", 0.5))
        self.charge_scale.setToolTip("Charges = this fraction of the formal oxidation states (Bader charges are "
                                     "typically 50-70 % of them)")
        if charges:
            self.use_charges.setChecked(state.get("charges", False))
            form.addRow(self.use_charges)
            form.addRow("Charges / oxidation states", self.charge_scale)
        else:
            self.use_charges.setVisible(False)
            self.charge_scale.setVisible(False)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Element", "Environment", "Oxidation", "Moment (μB)", "Charge (e)",
                                              "Atoms"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(180)
        layout.addWidget(self.table, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        layout.addWidget(self.notes)

        for w in (self.mode, self.spin_state, self.ordering):
            w.currentIndexChanged.connect(self._changed)
        self.direction.editingFinished.connect(self._changed)
        for w in (self.scale, self.default, self.charge_scale):
            w.valueChanged.connect(self._changed)
        self.use_charges.toggled.connect(self._changed)
        self._update_enabled()

    # --- state ---------------------------------------------------------------------------------

    def current_mode(self):
        return self.mode.currentData()

    def _update_enabled(self):
        estimate = self.current_mode() == "estimate"
        for w in (self.spin_state, self.ordering, self.scale, self.default):
            w.setEnabled(estimate)
        self.direction.setEnabled(estimate and self.ordering.currentData() == "antiferro-layers")
        self.charge_scale.setEnabled(estimate and self.use_charges.isChecked())
        self.use_charges.setEnabled(self.current_mode() != "species")

    def _changed(self, *args):
        self._update_enabled()
        self.on_change()

    def state(self):
        return {"mode": self.current_mode(), "spin_state": self.spin_state.currentText(),
                "ordering": self.ordering.currentData(), "direction": self.direction.text(),
                "scale": self.scale.value(), "default": self.default.value(),
                "charges": self.use_charges.isChecked(), "charge_scale": self.charge_scale.value()}

    # --- estimate ------------------------------------------------------------------------------

    def _direction(self):
        try:
            values = [float(x) for x in self.direction.text().replace(",", " ").split()]
        except ValueError:
            values = []
        if len(values) != 3 or not any(values):
            raise ValueError("Magnetism: the layer direction must be three numbers (h k l), not all zero")
        return tuple(values)

    def _estimate(self):
        from snow.build.magnetism import initial_guess
        cell, pos, periodic = self.structure()
        settings = (self.spin_state.currentText(), self.ordering.currentData(),
                    self._direction() if self.ordering.currentData() == "antiferro-layers" else (0, 0, 1),
                    self.default.value(), self.scale.value(), self.charge_scale.value(), float(self.total_charge()))
        key = (settings, np.asarray(cell).tobytes(), pos.tobytes(), tuple(periodic))
        if key != self._cache_key:
            has_cell = any(periodic)
            self._guess = initial_guess(self.frame.elements, pos, cell if has_cell else None, periodic,
                                        *settings)
            self._cache_key = key
        return self._guess

    def initial(self) -> AtomicInitial:
        """Per-atom moments/charges, or None to use the per-species values."""
        mode = self.current_mode()
        self.notes_text, self.warnings_text = [], []
        if mode == "species":
            self._show(None)
            return None
        if mode == "pipeline":
            props = self.frame.properties
            moments = np.asarray(props["Initial magmom"], float)
            charges = np.asarray(props["Initial charge"], float) if "Initial charge" in props else None
            self._show(None, moments, charges)
            return AtomicInitial(moments, charges if self.use_charges.isChecked() else None)
        guess = self._estimate()
        self.notes_text, self.warnings_text = list(guess.notes), list(guess.warnings)
        self._show(guess)
        return AtomicInitial(guess.moments, guess.charges if self.use_charges.isChecked() else None)

    def _show(self, guess, moments=None, charges=None):
        if guess is None and moments is None:
            self.table.setRowCount(0)
            self.summary.setText("The initial moments of the species page are used (one value per element).")
            self.notes.setText("")
            return
        if guess is not None:
            rows = sorted(guess.groups(), key=lambda r: (list(dict.fromkeys(guess.elements.tolist())).index(r[0]),
                                                         -r[2], -r[3]))
            moments = guess.moments
        else:
            n = self.frame.n_atoms
            charges = np.zeros(n) if charges is None else charges
            groups = {}
            for el, m, q in zip(self.frame.elements, moments, charges):
                key = (el, "", 0.0, round(float(m), 1), round(float(q), 2))
                groups[key] = groups.get(key, 0) + 1
            rows = [k + (c,) for k, c in groups.items()]
        self.table.setRowCount(len(rows))
        for r, (el, env, ox, m, q, count) in enumerate(rows):
            values = [el, env or "–", f"{ox:+g}" if env == "ionic" else "–", f"{m:+.2f}" if m else "0",
                      f"{q:+.2f}" if q else "0", str(count)]
            for c, text in enumerate(values):
                self.table.setItem(r, c, _item(text))
        total = float(np.sum(moments))
        self.summary.setText(f"Total initial moment: {total:+.2f} μB on {self.frame.n_atoms} atoms "
                             f"({int(np.sum(np.abs(moments) > 1e-6))} magnetic)."
                             + ("" if self.supports_charges else " This code takes no per-atom starting charges: "
                                "only the total charge of the input is used."))
        t = theme.current()
        self.notes.setText("<br>".join([f"<span style='color:{t.warning}'>⚠ {w}</span>" for w in self.warnings_text]
                                       + [f"<span style='color:{t.muted}'>{n}</span>" for n in self.notes_text]))
