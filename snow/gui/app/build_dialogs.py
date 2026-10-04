"""Dialogs building structures: shell-by-shell icosahedra (snow.build.icosahedra) and ASE clusters/surfaces/bulk."""

import os

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThreadPool, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from snow.build import icosahedra as ico
from snow.gui.app import icons, theme
from snow.gui.app.input_widgets import FieldsPage, Task
from snow.gui.core import builders
from snow.gui.core.elements import element_colors, element_radius


class PreviewCanvas(FigureCanvasQTAgg):
    """Rotatable 3D scatter preview of a structure."""

    def __init__(self):
        self.figure = Figure(figsize=(4, 4), layout="constrained")
        super().__init__(self.figure)
        self.ax = self.figure.add_subplot(projection="3d")

    def show(self, positions, colors, sizes, cell=None):
        t = theme.current()
        self.ax.clear()
        self.figure.set_facecolor(t.surface)
        self.ax.set_facecolor(t.surface)
        if len(positions):
            self.ax.scatter(*positions.T, c=colors, s=sizes, depthshade=True, edgecolors="none")
            span = np.ptp(positions, axis=0).max() / 2 or 1.0
            centre = positions.mean(axis=0)
            if cell is not None:
                corners = np.array([i * cell[0] + j * cell[1] + k * cell[2] for i in (0, 1) for j in (0, 1)
                                    for k in (0, 1)])
                for a, b in ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6),
                             (5, 7), (6, 7)):
                    self.ax.plot(*np.array([corners[a], corners[b]]).T, color=t.muted, lw=0.6)
                span = max(span, np.ptp(corners, axis=0).max() / 2)
                centre = corners.mean(axis=0)
            for setter, c in zip((self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim), centre):
                setter(c - span, c + span)
        self.ax.set_axis_off()
        self.ax.set_box_aspect((1, 1, 1))
        self.draw_idle()


def _sizes(elements, n):
    scale = 900.0 / max(n, 1) ** (2 / 3)
    return np.array([element_radius(e) ** 2 for e in elements]) * scale


def _cell(item):
    cell = QTableWidgetItem(item)
    cell.setFlags(Qt.ItemIsEnabled)
    return cell


class IcosahedronDialog(QDialog):
    """Shell-by-shell icosahedra of Canestrari, Nelli & Ferrando, Nat. Commun. 16, 1655 (2025)."""

    built = Signal(object, str)
    COLUMNS = ["h", "k", "Type", "Element", "d (Å)", "Class", "Atoms", "Radius (Å)", "Total", "Step",
               "Optimal sm (Eq. 3)"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Icosahedral shells")
        self.resize(1250, 700)
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        left = QWidget()
        ll = QVBoxLayout(left)
        title = QLabel("Multi-shell icosahedra")
        title.setProperty("heading", True)
        ll.addWidget(title)
        ref = QLabel("Shells are Caspar-Klug (h, k) shells — Mackay (MC, on the axes), Bergman (BG, on the diagonal) "
                     "or chiral (Chn) — or anti-Mackay shells. Paths in the hexagonal lattice ((h,k) → (h,k+1) or "
                     "(h+1,k)) give compact clusters. N. Canestrari, D. Nelli, R. Ferrando, Nat. Commun. 16, 1655 "
                     "(2025).")
        ref.setWordWrap(True)
        ref.setProperty("muted", True)
        ll.addWidget(ref)

        presets = QHBoxLayout()
        self.n_shells = QSpinBox()
        self.n_shells.setRange(1, 15)
        self.n_shells.setValue(4)
        mackay = QPushButton("Mackay")
        mackay.setToolTip("(0,0), (0,1), …: Mackay icosahedron (1, 13, 55, 147, 309, … atoms)")
        mackay.clicked.connect(lambda: self.set_path(ico.mackay_path(self.n_shells.value())))
        bg = QPushButton("BG / chiral path")
        bg.setToolTip("(0,0), (0,1), (1,1), (1,2), (2,2), …: path of Fig. 4a (1, 13, 45, 117, 239, … atoms)")
        bg.clicked.connect(lambda: self.set_path(ico.bg_path(self.n_shells.value())))
        presets.addWidget(QLabel("Preset"))
        presets.addWidget(self.n_shells)
        presets.addWidget(QLabel("shells:"))
        presets.addWidget(mackay)
        presets.addWidget(bg)
        presets.addStretch(1)
        load = QPushButton("Load…")
        load.setIcon(icons.icon("open"))
        load.setToolTip("icobuild parameter file: one line 'h k d element type' per shell")
        load.clicked.connect(self.load_parameters)
        save = QPushButton("Save…")
        save.setIcon(icons.icon("save"))
        save.clicked.connect(self.save_parameters)
        presets.addWidget(load)
        presets.addWidget(save)
        ll.addLayout(presets)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.itemChanged.connect(lambda *_: self.refresh())
        ll.addWidget(self.table, 1)

        edit = QHBoxLayout()
        add_k = QPushButton("Add (h, k+1)")
        add_k.setIcon(icons.icon("plus"))
        add_k.clicked.connect(lambda: self.add_step(0, 1))
        add_h = QPushButton("Add (h+1, k)")
        add_h.setIcon(icons.icon("plus"))
        add_h.clicked.connect(lambda: self.add_step(1, 0))
        remove = QPushButton("Remove last")
        remove.setIcon(icons.icon("trash"))
        remove.clicked.connect(lambda: self.table.removeRow(self.table.rowCount() - 1) or self.refresh())
        edit.addWidget(add_k)
        edit.addWidget(add_h)
        edit.addWidget(remove)
        edit.addStretch(1)
        self.xi = QDoubleSpinBox()
        self.xi.setRange(-0.2, 0.2)
        self.xi.setDecimals(3)
        self.xi.setSingleStep(0.005)
        self.xi.setToolTip("ξ of Eq. (3): expansion coefficient of the pair distances in the core")
        self.xi.valueChanged.connect(lambda _: self.refresh())
        optimal = QPushButton("Apply optimal mismatch")
        optimal.setToolTip("Set d of every shell from the previous one with the optimal size mismatch of Eq. (3)")
        optimal.clicked.connect(self.apply_optimal)
        edit.addWidget(QLabel("ξ"))
        edit.addWidget(self.xi)
        edit.addWidget(optimal)
        ll.addLayout(edit)
        self.messages = QLabel()
        self.messages.setWordWrap(True)
        ll.addWidget(self.messages)
        splitter.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        self.preview = PreviewCanvas()
        rl.addWidget(self.preview, 1)
        self.color_by = QComboBox()
        self.color_by.addItems(["Color by shell", "Color by element"])
        self.color_by.currentIndexChanged.connect(lambda _: self.refresh())
        rl.addWidget(self.color_by)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        rl.addWidget(self.summary)
        buttons = QHBoxLayout()
        self.build_button = QPushButton("Build && open")
        self.build_button.setIcon(icons.icon("check", color="#ffffff"))
        self.build_button.setProperty("accent", True)
        self.build_button.clicked.connect(self.build)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons.addStretch(1)
        buttons.addWidget(self.build_button)
        buttons.addWidget(close)
        rl.addLayout(buttons)
        splitter.addWidget(right)
        splitter.setSizes([780, 470])
        self.set_path(ico.bg_path(4))

    # --- table ---------------------------------------------------------------------------------

    def _add_row(self, shell: ico.Shell):
        self.table.blockSignals(True)
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(str(shell.h)))
        self.table.setItem(r, 1, QTableWidgetItem(str(shell.k)))
        kind = QComboBox()
        kind.addItems(["ck", "am"])
        kind.setCurrentText(shell.kind)
        kind.setToolTip("ck: Caspar-Klug shell; am: anti-Mackay shell (h, k ≥ 1)")
        kind.currentTextChanged.connect(lambda _: self.refresh())
        self.table.setCellWidget(r, 2, kind)
        self.table.setItem(r, 3, QTableWidgetItem(shell.element))
        self.table.setItem(r, 4, QTableWidgetItem(f"{shell.d:.4g}"))
        for c in range(5, len(self.COLUMNS)):
            self.table.setItem(r, c, _cell(""))
        self.table.blockSignals(False)

    def set_path(self, path, element="Au"):
        d = 2 * element_radius(element)
        self.table.setRowCount(0)
        for h, k in path:
            self._add_row(ico.Shell(h, k, element, d))
        self.refresh()

    def add_step(self, dh, dk):
        shells = self.shells(strict=False)
        last = shells[-1] if shells else ico.Shell(0, 0)
        self._add_row(ico.Shell(last.h + dh, last.k + dk, last.element, last.d))
        self.refresh()

    def shells(self, strict=True):
        out = []
        for r in range(self.table.rowCount()):
            try:
                h, k = int(self.table.item(r, 0).text()), int(self.table.item(r, 1).text())
                d = float(self.table.item(r, 4).text())
                if h < 0 or k < 0 or d <= 0:
                    raise ValueError
            except (ValueError, AttributeError):
                if strict:
                    raise ValueError(f"Row {r + 1}: h, k must be non-negative integers and d positive") from None
                continue
            out.append(ico.Shell(h, k, self.table.item(r, 3).text().strip() or "X", d,
                                 self.table.cellWidget(r, 2).currentText()))
        return out

    def apply_optimal(self):
        shells = self.shells(strict=False)
        self.table.blockSignals(True)
        for r in range(1, len(shells)):
            inner, outer = shells[r - 1], shells[r]
            if (inner.h, inner.k) == (0, 0):
                continue
            sm = ico.optimal_mismatch((inner.h, inner.k), (outer.h, outer.k), self.xi.value())
            shells[r].d = inner.d * (1 + sm)
            self.table.item(r, 4).setText(f"{shells[r].d:.4f}")
        self.table.blockSignals(False)
        self.refresh()

    # --- update --------------------------------------------------------------------------------

    def refresh(self):
        t = theme.current()
        try:
            shells = self.shells()
        except ValueError as err:
            self.messages.setText(f"⚠ {err}")
            self.messages.setStyleSheet(f"color: {t.danger};")
            self.build_button.setEnabled(False)
            return
        total = 0
        self.table.blockSignals(True)
        for r, sh in enumerate(shells):
            try:
                n = sh.size
                radius = sh.radius
            except ValueError:
                n, radius = 0, float("nan")
            total += n
            cls = ico.shell_class(sh.h, sh.k)
            hand = ico.handedness(sh.h, sh.k)
            label = cls if sh.kind == "ck" else "anti-Mackay"
            if sh.kind == "ck" and hand != "achiral":
                label += f" ({hand})"
            values = [label, str(n), f"{radius:.3f}", str(total), "", ""]
            if r > 0:
                prev = shells[r - 1]
                values[4] = ico.step_kind((prev.h, prev.k), (sh.h, sh.k)) if ico.is_path_step(
                    (prev.h, prev.k), (sh.h, sh.k)) else "not a path step"
                if (prev.h, prev.k) != (0, 0):
                    sm = ico.optimal_mismatch((prev.h, prev.k), (sh.h, sh.k), self.xi.value())
                    actual = sh.d / prev.d - 1
                    values[5] = f"{sm:+.3f} (actual {actual:+.3f})"
            for c, v in enumerate(values, 5):
                self.table.item(r, c).setText(v)
            self.table.item(r, 9).setForeground(QBrush(QColor(t.danger if values[4] == "not a path step"
                                                               else t.text)))
        self.table.blockSignals(False)
        issues = ico.check_shells(shells)
        errors = [m for lvl, m in issues if lvl == "error"]
        warnings = [m for lvl, m in issues if lvl == "warning"]
        self.messages.setText("\n".join([f"⚠ {m}" for m in errors] + [f"• {m}" for m in warnings]))
        self.messages.setStyleSheet(f"color: {t.danger};" if errors else "color: #e0a030;" if warnings else "")
        self.build_button.setEnabled(not errors and bool(shells))
        if errors or not shells:
            self.preview.show(np.zeros((0, 3)), [], [])
            self.summary.setText("")
            return
        elements, positions = ico.build_icosahedron(shells, check=False)
        if self.color_by.currentIndex() == 0:
            from matplotlib import colormaps
            shell_index = np.repeat(np.arange(len(shells)), [s.size for s in shells])
            colors = colormaps["viridis"](shell_index / max(len(shells) - 1, 1))
        else:
            colors = element_colors(elements)
        self.preview.show(positions, colors, _sizes(elements, len(elements)))
        composition = {}
        for e in elements:
            composition[e] = composition.get(e, 0) + 1
        formula = "".join(f"{e}{n}" for e, n in composition.items())
        self.summary.setText(f"<b>{len(elements)} atoms</b> — {formula} — radius {shells[-1].radius:.2f} Å")
        self._formula = formula

    # --- files ---------------------------------------------------------------------------------

    def load_parameters(self):
        path, _ = QFileDialog.getOpenFileName(self, "Icosahedron parameters", "", "Parameter files (*.in *.txt);;"
                                              "All files (*)")
        if path:
            shells = ico.read_parameters(path)
            self.table.setRowCount(0)
            for sh in shells:
                self._add_row(sh)
            self.refresh()

    def save_parameters(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save icosahedron parameters", "icosahedron_parameters.in",
                                              "Parameter files (*.in)")
        if path:
            ico.write_parameters(path, self.shells())

    def build(self):
        shells = self.shells()
        frame = builders.icosahedron_frame(shells)
        self.built.emit(frame, f"ico_{self._formula}")


class ASEBuildDialog(QDialog):
    """Clusters, surface slabs and bulk crystals with the ASE builders."""

    built = Signal(object, str)
    TITLES = {"cluster": "Build a sussy cluster (ASE)", "surface": "Build a surface slab (ASE)",
              "bulk": "Build a bulk crystal (ASE)", "molecule": "Build a molecule (SMILES / PubChem)", "graphene": "Build a graphene sheet"}

    def __init__(self, kind, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle(self.TITLES[kind])
        self.resize(1000, 620)
        layout = QHBoxLayout(self)
        left = QWidget()
        ll = QVBoxLayout(left)
        self.choice = QComboBox()
        self.choice.addItems(list(builders.KINDS[kind]))
        ll.addWidget(self.choice)
        self.stack = QStackedWidget()
        self.pages = {}
        for name, fields in builders.KINDS[kind].items():
            page = FieldsPage(name, "", fields, {f.name: f.default for f in fields}, self.refresh)
            self.pages[name] = page
            self.stack.addWidget(page)
        ll.addWidget(self.stack, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        ll.addWidget(self.message)
        layout.addWidget(left, 1)
        right = QWidget()
        rl = QVBoxLayout(right)
        self.preview = PreviewCanvas()
        rl.addWidget(self.preview, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        rl.addWidget(self.summary)
        buttons = QHBoxLayout()
        self.live = kind not in builders.NETWORK_KINDS
        self.generate_button = QPushButton("Generate")
        self.generate_button.setIcon(icons.icon("refresh"))
        self.generate_button.setToolTip("Build the structure (may download it from PubChem)")
        self.generate_button.clicked.connect(self.generate)
        self.generate_button.setVisible(not self.live)
        self.build_button = QPushButton("Build && open")
        self.build_button.setIcon(icons.icon("check", color="#ffffff"))
        self.build_button.setProperty("accent", True)
        self.build_button.clicked.connect(self.build)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons.addStretch(1)
        buttons.addWidget(self.generate_button)
        buttons.addWidget(self.build_button)
        buttons.addWidget(close)
        rl.addLayout(buttons)
        layout.addWidget(right, 1)
        self.choice.currentIndexChanged.connect(self._choice_changed)
        self.frame = None
        self.pool = QThreadPool(self)
        self._tasks = []
        self._choice_changed(0)

    def _choice_changed(self, index):
        self.stack.setCurrentIndex(index)
        self.refresh()

    def refresh(self, *args):
        if not self.live:   # network builders run on request only
            self.frame = None
            self.build_button.setEnabled(False)
            self.message.setText("Press Generate to build the molecule.")
            self.message.setStyleSheet(f"color: {theme.current().muted};")
            return
        name = self.choice.currentText()
        try:
            values = self.pages[name].values()
            self._show(builders.build(self.kind, name, values))
        except Exception as err:
            self._failed(str(err))

    def generate(self):
        name = self.choice.currentText()
        try:
            values = self.pages[name].values()
        except ValueError as err:
            self._failed(str(err))
            return
        self.message.setText("Generating…")
        self.message.setStyleSheet(f"color: {theme.current().muted};")
        self.generate_button.setEnabled(False)
        task = Task(lambda: builders.build(self.kind, name, values))
        task.signals.done.connect(lambda frame: (self.generate_button.setEnabled(True), self._show(frame)))
        task.signals.failed.connect(lambda msg: (self.generate_button.setEnabled(True), self._failed(msg)))
        self._tasks.append(task)
        self.pool.start(task)

    def _failed(self, message):
        self.frame = None
        self.message.setText(f"⚠ {message}")
        self.message.setStyleSheet(f"color: {theme.current().danger};")
        self.build_button.setEnabled(False)

    def _show(self, frame):
        self.frame = frame
        self.message.setText("")
        self.build_button.setEnabled(True)
        f = self.frame
        if f.n_atoms <= 20000:
            self.preview.show(f.positions, element_colors(f.elements), _sizes(f.elements, f.n_atoms),
                              f.box if f.box is not None else None)
        species, counts = np.unique(f.elements, return_counts=True)
        text = f"<b>{f.n_atoms} atoms</b> — " + "".join(f"{s}{c}" for s, c in zip(species, counts))
        if f.box is not None:
            text += " — cell " + " × ".join(f"{np.linalg.norm(v):.2f}" for v in f.box) + " Å, periodic " + \
                    ("".join(a for a, p in zip("xyz", f.pbc) if p) or "none")
        for key in ("Name", "Formula", "CID"):
            if f.attributes.get(key):
                text += f"<br>{key}: {f.attributes[key]}"
        self.summary.setText(text)

    def build(self):
        if self.frame is not None and self.kind == "molecule":
            label = self.frame.attributes.get("Formula") or "".join(sorted(set(self.frame.elements.tolist())))
            self.built.emit(self.frame, f"molecule_{label}")
        elif self.frame is not None:
            name = self.choice.currentText().split(" (")[0].replace(" ", "_").lower()
            self.built.emit(self.frame, f"{name}_{''.join(sorted(set(self.frame.elements.tolist())))}")


def save_built(frame, name) -> str:
    """Write a built structure into ~/.cache/snow/built and return the path (opened as a normal file)."""
    from snow.gui.core.io import write_frame_xyz
    from snow.gui.core.pseudos import cache_dir
    directory = os.path.join(os.path.dirname(cache_dir()), "built")
    os.makedirs(directory, exist_ok=True)
    base = os.path.join(directory, f"{name}_{frame.n_atoms}")
    path, k = base + ".xyz", 1
    while os.path.exists(path):
        k += 1
        path = f"{base}_{k}.xyz"
    write_frame_xyz(path, frame)
    return path
