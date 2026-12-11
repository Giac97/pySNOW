"""Build → Interface (lattice-matched heterostructures, supported clusters) and Build → Make periodic at the borders
(snow.build.interface, snow.build.pbc_enforce). Both dialogs emit `built(frame, name)`; `open_interface_dialog`
and `open_pbc_enforce_dialog` connect it to the main window, which saves and opens the result."""

import numpy as np
from PySide6.QtCore import Qt, QThreadPool, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from snow.build import interface as itf
from snow.build import pbc_enforce as pbe
from snow.gui.app import icons, theme
from snow.gui.app.input_widgets import Task


def _spin(value, lo, hi, step=0.1, decimals=2, suffix="", tip=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    if tip:
        w.setToolTip(tip)
    return w


def _ints(text, n=3):
    values = [int(v) for v in text.replace(",", " ").split()]
    if len(values) != n:
        raise ValueError(f"Expected {n} integers, got '{text}'")
    return values


def _read_structure(path):
    from snow.gui.core.io import open_source
    if not path:
        raise ValueError("Choose a structure file")
    return open_source(path).get_frame(0)


class _FileRow(QWidget):
    def __init__(self, title):
        super().__init__()
        self.title = title
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("structure file")
        browse = QPushButton(icons.icon("open"), "")
        browse.clicked.connect(self._browse)
        row.addWidget(self.edit, 1)
        row.addWidget(browse)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, self.title)
        if path:
            self.edit.setText(path)

    def text(self):
        return self.edit.text().strip()


class SlabSource(QGroupBox):
    """Where a slab comes from: the current structure, a file, a preset crystal or 2D layer; used as an oriented
    slab (cell vectors a, b span the surface) or cut from a bulk crystal along Miller indices."""

    SOURCES = ("current structure", "file", "preset crystal", "preset 2D layer")

    def __init__(self, title, current, default_source, default_preset, default_miller="1 1 1", layers=4):
        super().__init__(title)
        self.current = current
        form = QFormLayout(self)
        self.source = QComboBox()
        self.source.addItems(self.SOURCES)
        form.addRow("Source", self.source)
        self.file = _FileRow(title)
        form.addRow("File", self.file)
        self.preset = QComboBox()
        form.addRow("Preset", self.preset)
        self.lattice = _spin(0.0, 0.0, 30.0, 0.01, 4, " Å", "Lattice constant a (0: experimental value)")
        self.lattice.setSpecialValueText("default")
        form.addRow("Lattice constant", self.lattice)
        self.mode = QComboBox()
        self.mode.addItems(["cut a surface (h k l) from the bulk", "oriented slab (cell a, b in the surface)"])
        form.addRow("Use as", self.mode)
        self.miller = QLineEdit(default_miller)
        self.miller.setToolTip("Miller indices of the surface (cubic cell for the cubic presets, the structure's "
                               "cell otherwise)")
        form.addRow("Miller (h k l)", self.miller)
        self.layers = QSpinBox()
        self.layers.setRange(1, 100)
        self.layers.setValue(layers)
        self.layers.setToolTip("Repetitions of the surface cell along the normal (atomic layers for the "
                               "one-atom primitive cells)")
        form.addRow("Layers", self.layers)
        self.flip = QCheckBox("upside down (turn 180° about x)")
        form.addRow("", self.flip)
        self.source.currentIndexChanged.connect(self._update)
        self.mode.currentIndexChanged.connect(self._update)
        self.source.setCurrentText(default_source if current is not None or default_source != "current structure"
                                   else "preset crystal")
        self._update()
        if default_preset:
            self.preset.setCurrentText(default_preset)

    def _update(self, *args):
        src = self.source.currentText()
        preset_kind = src.startswith("preset")
        names = list(itf.BULK_PRESETS) if src == "preset crystal" else list(itf.LAYER_PRESETS)
        if preset_kind and [self.preset.itemText(i) for i in range(self.preset.count())] != names:
            self.preset.blockSignals(True)
            self.preset.clear()
            self.preset.addItems(names)
            self.preset.blockSignals(False)
        self.file.setEnabled(src == "file")
        self.preset.setEnabled(preset_kind)
        self.lattice.setEnabled(preset_kind)
        if src == "preset crystal":
            self.mode.setCurrentIndex(0)
        elif src == "preset 2D layer":
            self.mode.setCurrentIndex(1)
        self.mode.setEnabled(not preset_kind)
        cut = self.mode.currentIndex() == 0
        self.miller.setEnabled(cut)
        self.layers.setEnabled(cut)

    def description(self):
        src = self.source.currentText()
        name = self.preset.currentText() if src.startswith("preset") else src
        if self.mode.currentIndex() == 0:
            name += "(" + "".join(self.miller.text().split()) + ")"
        return name

    def label(self):
        src = self.source.currentText()
        base = self.preset.currentText().split(" ")[0] if src.startswith("preset") else (
            "file" if src == "file" else "current")
        if self.mode.currentIndex() == 0:
            base += "".join(self.miller.text().split())
        return base.replace("(", "").replace(")", "")

    def slab(self):
        src = self.source.currentText()
        a = self.lattice.value() or None
        if src == "preset 2D layer":
            slab = itf.layer_2d(self.preset.currentText(), a)
            return itf.standardize_slab(slab, flip=True) if self.flip.isChecked() else slab
        if src == "preset crystal":
            frame = itf.bulk_crystal(self.preset.currentText(), a)
        elif src == "file":
            frame = _read_structure(self.file.text())
        else:
            if self.current is None:
                raise ValueError("No structure is loaded")
            frame = self.current
        if frame.box is None:
            raise ValueError("The structure has no cell")
        if self.mode.currentIndex() == 0:
            slab = itf.surface_slab(frame, _ints(self.miller.text()), self.layers.value())
            return itf.standardize_slab(slab, flip=True) if self.flip.isChecked() else slab
        return itf.standardize_slab(frame, flip=self.flip.isChecked())


class InterfaceDialog(QDialog):
    built = Signal(object, str)

    def __init__(self, current, parent=None, mode="heterostructure"):
        super().__init__(parent)
        self.current = current
        self.setWindowTitle("Interface builder")
        self.resize(1000, 760)
        self.pool = QThreadPool(self)
        self._tasks = []
        self.matches = []
        self._slabs = None
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.tabs.addTab(self._hetero_tab(), "Heterostructure (lattice matching)")
        self.tabs.addTab(self._cluster_tab(), "Supported cluster")
        if mode == "cluster":
            self.tabs.setCurrentIndex(1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.info)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.build_button = buttons.addButton("Build && open", QDialogButtonBox.AcceptRole)
        self.build_button.setIcon(icons.icon("cube", color="#ffffff"))
        self.build_button.setProperty("accent", True)
        buttons.accepted.connect(self.build)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.tabs.currentChanged.connect(lambda *_: self._refresh_button())
        self._refresh_button()

    # --- heterostructure ------------------------------------------------------------------------------------------

    def _hetero_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        intro = QLabel("Coincidence supercells of two slabs (Zur–McGill): all integer supercells up to the maximum "
                       "area are compared through their reduced cells; the strain is the in-plane deformation "
                       "mapping the overlayer supercell on the substrate one, the twist its rotation part.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        outer.addWidget(intro)
        sources = QHBoxLayout()
        outer.addLayout(sources)
        self.substrate = SlabSource("Substrate", self.current, "current structure" if self.current is not None
                                    else "preset crystal", "Ni", "1 1 1", 4)
        self.overlayer = SlabSource("Overlayer", self.current, "preset 2D layer", "graphene", "0 0 1", 1)
        sources.addWidget(self.substrate)
        sources.addWidget(self.overlayer)
        params = QHBoxLayout()
        outer.addLayout(params)
        search = QGroupBox("Matching")
        form = QFormLayout(search)
        self.max_area = _spin(150.0, 1.0, 5000.0, 10.0, 1, " Å²", "Largest supercell area searched")
        form.addRow("Max area", self.max_area)
        self.max_strain = _spin(2.0, 0.01, 20.0, 0.25, 2, " %", "Largest principal strain of the overlayer")
        form.addRow("Max strain", self.max_strain)
        self.max_atoms = QSpinBox()
        self.max_atoms.setRange(2, 1000000)
        self.max_atoms.setValue(1500)
        form.addRow("Max atoms", self.max_atoms)
        twist_row = QHBoxLayout()
        self.use_twist = QCheckBox("fix")
        self.twist = _spin(0.0, -180.0, 180.0, 1.0, 2, "°", "Overlayer rotation (twist) to require")
        self.twist_tol = _spin(1.0, 0.01, 30.0, 0.5, 2, "° tol")
        twist_row.addWidget(self.use_twist)
        twist_row.addWidget(self.twist, 1)
        twist_row.addWidget(self.twist_tol, 1)
        form.addRow("Twist angle", twist_row)
        self.find_button = QPushButton(icons.icon("refresh"), "Find matches")
        self.find_button.clicked.connect(self.find)
        form.addRow(self.find_button)
        params.addWidget(search)
        stack = QGroupBox("Stacking")
        form = QFormLayout(stack)
        self.distance = _spin(3.0, 0.5, 20.0, 0.1, 2, " Å", "Vertical gap between the top substrate atom and "
                              "the bottom overlayer atom")
        form.addRow("Interlayer distance", self.distance)
        self.vacuum = _spin(15.0, 0.0, 200.0, 1.0, 1, " Å")
        form.addRow("Vacuum", self.vacuum)
        shift_row = QHBoxLayout()
        self.shift_a = _spin(0.0, -1.0, 1.0, 0.05, 3, "", "Lateral shift of the overlayer, fraction of a")
        self.shift_b = _spin(0.0, -1.0, 1.0, 0.05, 3, "", "Lateral shift of the overlayer, fraction of b")
        shift_row.addWidget(self.shift_a)
        shift_row.addWidget(self.shift_b)
        form.addRow("Shift (a, b)", shift_row)
        self.split = QComboBox()
        self.split.addItems(["strain the overlayer", "split half/half", "strain the substrate"])
        form.addRow("Strain on", self.split)
        params.addWidget(stack)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Atoms", "Area (Å²)", "Strain 1 (%)", "Strain 2 (%)",
                                              "Twist (°)", "Angle mism. (°)", "Substrate", "Overlayer"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._preview)
        outer.addWidget(self.table, 1)
        for w in (self.distance, self.vacuum, self.shift_a, self.shift_b):
            w.valueChanged.connect(self._preview)
        self.split.currentIndexChanged.connect(self._preview)
        for src in (self.substrate, self.overlayer):
            for w in (src.source, src.preset, src.mode):
                w.currentIndexChanged.connect(self._invalidate)
            src.lattice.valueChanged.connect(self._invalidate)
            src.layers.valueChanged.connect(self._invalidate)
            src.miller.textChanged.connect(self._invalidate)
            src.file.edit.textChanged.connect(self._invalidate)
            src.flip.toggled.connect(self._invalidate)
        return page

    def _invalidate(self, *args):
        self.matches = []
        self._slabs = None
        self.table.setRowCount(0)
        self._refresh_button()

    def _message(self, text, error=False):
        self.info.setText(("⚠ " if error else "") + text)
        theme.set_status(self.info, "danger" if error else "")

    def find(self):
        try:
            sub, over = self.substrate.slab(), self.overlayer.slab()
        except Exception as err:
            self._message(f"{type(err).__name__}: {err}", True)
            return
        kwargs = dict(max_area=self.max_area.value(), max_strain=self.max_strain.value() / 100,
                      max_atoms=self.max_atoms.value(),
                      twist=self.twist.value() if self.use_twist.isChecked() else None,
                      twist_tol=self.twist_tol.value())
        self._message(f"Searching… substrate {sub.n_atoms} atoms/cell, overlayer {over.n_atoms} atoms/cell")
        self.find_button.setEnabled(False)
        task = Task(lambda: (sub, over, itf.find_matches(sub, over, **kwargs)))
        task.signals.done.connect(self._found)
        task.signals.failed.connect(lambda msg: (self.find_button.setEnabled(True), self._message(msg, True)))
        self._tasks.append(task)
        self.pool.start(task)

    def _found(self, result):
        self.find_button.setEnabled(True)
        sub, over, matches = result
        self._slabs = (sub, over)
        self.matches = matches
        self.table.setRowCount(len(matches))
        for row, m in enumerate(matches):
            values = (m.n_atoms, f"{m.area:.2f}", f"{100 * m.strain[0]:+.3f}", f"{100 * m.strain[1]:+.3f}",
                      f"{m.rotation:+.2f}", f"{m.angle_mismatch:+.3f}",
                      " ".join(str(int(v)) for v in m.sub_matrix.ravel()) + f"  (×{m.n_sub})",
                      " ".join(str(int(v)) for v in m.over_matrix.ravel()) + f"  (×{m.n_over})")
            for col, v in enumerate(values):
                item = QTableWidgetItem(str(v))
                if col < 6:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, col, item)
        if matches:
            self.table.selectRow(0)
        else:
            self._message("No match: increase the maximum area or the strain tolerance.", True)
        self._refresh_button()

    def _hetero_frame(self):
        row = self.table.currentRow()
        if not self.matches or self._slabs is None or row < 0:
            raise ValueError("Find matches and select one")
        sub, over = self._slabs
        return itf.build_interface(sub, over, self.matches[row], self.distance.value(), self.vacuum.value(),
                                   (self.shift_a.value(), self.shift_b.value()),
                                   (0.0, 0.5, 1.0)[self.split.currentIndex()])

    def _preview(self, *args):
        self._refresh_button()
        if self.tabs.currentIndex() != 0 or not self.matches or self.table.currentRow() < 0:
            return
        try:
            frame = self._hetero_frame()
        except Exception as err:
            self._message(f"{type(err).__name__}: {err}", True)
            return
        m = self.matches[self.table.currentRow()]
        counts = {e: int((frame.elements == e).sum()) for e in frame.species()}
        cell = np.linalg.norm(frame.box, axis=1)
        gamma = np.degrees(np.arccos(frame.box[0] @ frame.box[1] / (cell[0] * cell[1])))
        self._message(f"{m.describe()}\n{frame.n_atoms} atoms ({', '.join(f'{e}{n}' for e, n in counts.items())}), "
                      f"cell {cell[0]:.3f} × {cell[1]:.3f} Å, γ = {gamma:.2f}°, height {cell[2]:.2f} Å; "
                      f"closest interlayer distance {itf.interface_min_distance(frame):.3f} Å. "
                      f"Length mismatch {100 * m.length_mismatch[0]:+.2f} / {100 * m.length_mismatch[1]:+.2f} %.")

    # --- supported cluster ---------------------------------------------------------------------------------------

    def _cluster_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        intro = QLabel("A cluster put on a slab with a chosen facet down, at a height above a site; the slab is "
                       "repeated until the periodic images of the cluster are far enough apart.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        outer.addWidget(intro)
        row = QHBoxLayout()
        outer.addLayout(row)
        cluster_box = QGroupBox("Cluster")
        form = QFormLayout(cluster_box)
        self.cluster_source = QComboBox()
        self.cluster_source.addItems(["current structure", "file"])
        if self.current is None:
            self.cluster_source.setCurrentIndex(1)
        form.addRow("Source", self.cluster_source)
        self.cluster_file = _FileRow("Cluster")
        form.addRow("File", self.cluster_file)
        self.facet = QComboBox()
        self.facet.addItems(["largest flat facet down", "as it is", "direction (x y z) down"])
        form.addRow("Orientation", self.facet)
        self.facet_dir = QLineEdit("0 0 -1")
        self.facet_dir.setToolTip("Direction in the cluster coordinates that will point down, e.g. a facet normal")
        form.addRow("Direction", self.facet_dir)
        self.cluster_rot = _spin(0.0, -180.0, 180.0, 5.0, 1, "°", "Rotation about the surface normal")
        form.addRow("Rotation about z", self.cluster_rot)
        row.addWidget(cluster_box)
        self.support = SlabSource("Support", self.current, "preset crystal", "MgO", "1 0 0", 3)
        row.addWidget(self.support)
        place = QGroupBox("Placement")
        form = QFormLayout(place)
        self.site = QComboBox()
        self.site.addItems(["hollow", "top", "bridge", "free"])
        form.addRow("Site", self.site)
        pos_row = QHBoxLayout()
        self.pos_a = _spin(0.5, 0.0, 1.0, 0.05, 3, "", "Position (fraction of a) near which the site is chosen")
        self.pos_b = _spin(0.5, 0.0, 1.0, 0.05, 3, "", "Position (fraction of b)")
        pos_row.addWidget(self.pos_a)
        pos_row.addWidget(self.pos_b)
        form.addRow("Near (a, b)", pos_row)
        self.height = _spin(2.3, 0.5, 20.0, 0.1, 2, " Å", "Vertical gap between the lowest cluster atoms and the "
                            "top layer of the support")
        form.addRow("Height", self.height)
        rep = QHBoxLayout()
        self.rep_a, self.rep_b = QSpinBox(), QSpinBox()
        for w in (self.rep_a, self.rep_b):
            w.setRange(0, 200)
            w.setSpecialValueText("auto")
            rep.addWidget(w)
        form.addRow("Repeat (a, b)", rep)
        self.padding = _spin(8.0, 0.0, 100.0, 1.0, 1, " Å", "Smallest distance between the cluster and its periodic "
                             "images (automatic repetition)")
        form.addRow("Lateral padding", self.padding)
        self.cluster_vacuum = _spin(15.0, 0.0, 200.0, 1.0, 1, " Å")
        form.addRow("Vacuum", self.cluster_vacuum)
        preview = QPushButton(icons.icon("refresh"), "Preview")
        preview.clicked.connect(self._cluster_preview)
        form.addRow(preview)
        outer.addWidget(place)
        outer.addStretch(1)
        self.cluster_source.currentIndexChanged.connect(
            lambda *_: self.cluster_file.setEnabled(self.cluster_source.currentIndex() == 1))
        self.cluster_file.setEnabled(self.cluster_source.currentIndex() == 1)
        self.facet.currentIndexChanged.connect(lambda i: self.facet_dir.setEnabled(i == 2))
        self.facet_dir.setEnabled(False)
        return page

    def _cluster_frame(self):
        if self.cluster_source.currentIndex() == 0:
            if self.current is None:
                raise ValueError("No structure is loaded")
            cluster = self.current
        else:
            cluster = _read_structure(self.cluster_file.text())
        facet = ("auto", "as is", None)[self.facet.currentIndex()]
        if facet is None:
            facet = [float(v) for v in self.facet_dir.text().replace(",", " ").split()]
            if len(facet) != 3 or not np.any(facet):
                raise ValueError("Direction: three numbers, not all zero")
        return itf.support_cluster(self.support.slab(), cluster, self.height.value(), self.site.currentText(),
                                   facet, self.cluster_rot.value(), (self.rep_a.value(), self.rep_b.value()),
                                   self.padding.value(), self.cluster_vacuum.value(),
                                   (self.pos_a.value(), self.pos_b.value()))

    def _cluster_preview(self):
        try:
            frame = self._cluster_frame()
        except Exception as err:
            self._message(f"{type(err).__name__}: {err}", True)
            return
        from scipy.spatial import cKDTree
        layer = frame.properties["Layer"]
        slab, cl = frame.positions[layer == 0], frame.positions[layer == 1]
        T = frame.box[:2]
        imgs = np.array([i * T[0] + j * T[1] for i in (-1, 0, 1) for j in (-1, 0, 1)])
        d = cKDTree((slab[None] + imgs[:, None]).reshape(-1, 3)).query(cl)[0].min()
        cell = np.linalg.norm(frame.box, axis=1)
        self._message(f"{frame.n_atoms} atoms ({int((layer == 1).sum())} in the cluster), support repeated "
                      f"{frame.attributes['Support: repeat']}, cell {cell[0]:.2f} × {cell[1]:.2f} × {cell[2]:.2f} Å; "
                      f"closest cluster–support distance {d:.3f} Å.")
        return frame

    # --- build ---------------------------------------------------------------------------------------------------

    def _refresh_button(self):
        if self.tabs.currentIndex() == 0:
            self.build_button.setEnabled(bool(self.matches) and self.table.currentRow() >= 0)
        else:
            self.build_button.setEnabled(True)

    def build(self):
        try:
            if self.tabs.currentIndex() == 0:
                frame = self._hetero_frame()
                name = f"interface_{self.overlayer.label()}_on_{self.substrate.label()}"
            else:
                frame = self._cluster_frame()
                name = f"supported_on_{self.support.label()}"
        except Exception as err:
            self._message(f"{type(err).__name__}: {err}", True)
            return
        name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
        self.built.emit(frame, name)


class PbcEnforceDialog(QDialog):
    """Make the structure periodic at the cell faces, modifying only a border region (snow.build.pbc_enforce)."""

    built = Signal(object, str)

    def __init__(self, frame, parent=None):
        super().__init__(parent)
        self.frame = frame
        self.result = None
        self.pool = QThreadPool(self)
        self._tasks = []
        self.setWindowTitle("Make periodic at the borders")
        self.resize(760, 680)
        layout = QVBoxLayout(self)
        intro = QLabel("Only the atoms within the border thickness from the chosen cell faces are changed: atoms "
                       "overlapping with the periodic images are removed, gaps are filled (extending the crystal "
                       "when the interior is crystalline, at bonding distance otherwise) and the border can be "
                       "relaxed with the interior fixed. Modified atoms get the property 'Modified' = 1.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)
        dirs = QHBoxLayout()
        self.dirs = []
        default = list(frame.pbc) if frame is not None and any(frame.pbc) else [True, True, True]
        for axis, on in zip("abc", default):
            box = QCheckBox(axis)
            box.setChecked(bool(on))
            dirs.addWidget(box)
            self.dirs.append(box)
        dirs.addStretch(1)
        form.addRow("Periodic along", dirs)
        self.border = _spin(3.0, 0.2, 50.0, 0.5, 2, " Å", "Thickness of the region modified, from each face")
        form.addRow("Border thickness", self.border)
        self.overlap = _spin(0.75, 0.3, 1.0, 0.05, 2, " × bond", "Atoms closer than this fraction of the bonding "
                             "distance (closest approach in the interior) overlap")
        form.addRow("Overlap tolerance", self.overlap)
        self.strategy = QComboBox()
        self.strategy.addItems(["trim", "trim + fill", "trim + fill + relax"])
        self.strategy.setCurrentIndex(2)
        form.addRow("Strategy", self.strategy)
        self.relax = QComboBox()
        self.relax.addItems(["auto (Lennard-Jones for metals, springs otherwise)", "springs (keep bonds)",
                             "Lennard-Jones (minimum at the bond length)", "EMT (ASE)"])
        form.addRow("Relaxation", self.relax)
        self.steps = QSpinBox()
        self.steps.setRange(10, 20000)
        self.steps.setValue(300)
        form.addRow("Relaxation steps", self.steps)
        self.enclosed = QCheckBox("fill only enclosed gaps (not free surfaces, e.g. slabs or clusters in vacuum)")
        self.enclosed.setChecked(True)
        form.addRow("", self.enclosed)
        self.bond = _spin(0.0, 0.0, 10.0, 0.05, 3, " Å", "Bonding distance used for all pairs (0: measured on the "
                          "interior, per pair of elements)")
        self.bond.setSpecialValueText("measured")
        form.addRow("Bond length", self.bond)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        layout.addWidget(self.text, 1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.analyze_button = buttons.addButton("Analyze", QDialogButtonBox.ActionRole)
        self.analyze_button.clicked.connect(self.analyze)
        self.preview_button = buttons.addButton("Preview", QDialogButtonBox.ActionRole)
        self.preview_button.setIcon(icons.icon("refresh"))
        self.preview_button.clicked.connect(self.preview)
        self.open_button = buttons.addButton("Open result", QDialogButtonBox.AcceptRole)
        self.open_button.setIcon(icons.icon("cube", color="#ffffff"))
        self.open_button.setProperty("accent", True)
        self.open_button.setEnabled(False)
        buttons.accepted.connect(self.open_result)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for w in self.dirs + [self.enclosed]:
            w.toggled.connect(self._invalidate)
        for w in (self.border, self.overlap, self.bond):
            w.valueChanged.connect(self._invalidate)
        for w in (self.strategy, self.relax):
            w.currentIndexChanged.connect(self._invalidate)
        self.steps.valueChanged.connect(self._invalidate)
        self.strategy.currentIndexChanged.connect(lambda i: (self.relax.setEnabled(i == 2),
                                                             self.steps.setEnabled(i == 2)))
        if frame is None or frame.box is None:
            self._message("The structure has no cell: define a simulation box first.", True)
            self.analyze_button.setEnabled(False)
            self.preview_button.setEnabled(False)
        else:
            self.analyze()

    def _message(self, text, error=False):
        self.info.setText(("⚠ " if error else "") + text)
        theme.set_status(self.info, "danger" if error else "")

    def _invalidate(self, *args):
        self.result = None
        self.open_button.setEnabled(False)

    def _directions(self):
        return tuple(b.isChecked() for b in self.dirs)

    def _kwargs(self):
        return dict(directions=self._directions(), border=self.border.value(), overlap=self.overlap.value(),
                    strategy=pbe.STRATEGIES[self.strategy.currentIndex()],
                    relax=pbe.RELAX_MODELS[self.relax.currentIndex()], steps=self.steps.value(),
                    bond_length=self.bond.value() or None, enclosed=0.55 if self.enclosed.isChecked() else 0.0)

    def analyze(self):
        try:
            report = pbe.analyze(self.frame, self._directions(), self.border.value(), self.overlap.value(),
                                 self.bond.value() or None)
        except Exception as err:
            self._message(f"{type(err).__name__}: {err}", True)
            return
        self.text.setPlainText("Current structure\n\n" + pbe.format_report(report))
        self._message("")

    def _busy(self, busy):
        for b in (self.analyze_button, self.preview_button):
            b.setEnabled(not busy)

    def preview(self):
        kwargs = self._kwargs()
        frame = self.frame
        self._busy(True)
        self._invalidate()
        self._message("Working…")
        task = Task(lambda: pbe.enforce_periodicity(frame, **kwargs))
        task.signals.done.connect(self._done)
        task.signals.failed.connect(lambda msg: (self._busy(False), self._message(msg, True)))
        self._tasks.append(task)
        self.pool.start(task)

    def _done(self, result):
        self._busy(False)
        self.result, report = result
        self.text.setPlainText(pbe.format_report(report))
        relax = f", relaxation: {report['relax']}" if report.get("relax") else ""
        self._message(f"{self.result.n_atoms} atoms ({report['strategy']}{relax}). 'Open result' opens it; color "
                      "by 'Modified' to see the atoms changed.")
        self.open_button.setEnabled(True)

    def open_result(self):
        if self.result is None:
            self.preview()
            return
        self.built.emit(self.result, "periodic")


def open_interface_dialog(window, mode="heterostructure"):
    """Entry point for the main window menu: the result is saved and opened with window._open_built."""
    dialog = InterfaceDialog(window.output, window, mode)
    dialog.built.connect(lambda frame, name: window._open_built(dialog, frame, name))
    dialog.exec()


def open_pbc_enforce_dialog(window):
    if window.output is None:
        QMessageBox.information(window, "Make periodic", "Load a structure first.")
        return
    dialog = PbcEnforceDialog(window.output, window)
    dialog.built.connect(lambda frame, name: window._open_built(dialog, frame, name))
    dialog.exec()
