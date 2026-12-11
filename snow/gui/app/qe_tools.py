"""Widgets of the pw.x input dialog: help on the input keys, diff highlighting of the preview, cost estimate,
auto-setup checklist, restart & continuation and symmetry tools (see snow.gui.app.qe_dialog)."""

import html

from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QStringListModel
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import (QCheckBox, QComboBox, QCompleter, QDoubleSpinBox, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
                               QSizePolicy, QSpinBox, QTextBrowser, QToolButton, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.core import qe_cost, qe_help


def _muted(text=""):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("muted", True)
    return label


# --------------------------------------------------------------------------------------------
# Help
# --------------------------------------------------------------------------------------------

class HelpPane(QWidget):
    """'?' pane: the documentation of the key being edited, or of any pw.x key typed in the search box."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        row = QHBoxLayout()
        self.toggle = QToolButton()
        self.toggle.setText("?")
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.setToolTip("Show or hide the documentation of the pw.x keys (INPUT_PW)")
        self.toggle.toggled.connect(self._toggled)
        row.addWidget(self.toggle)
        caption = QLabel("Help on")
        caption.setProperty("muted", True)
        row.addWidget(caption)
        self.search = QLineEdit()
        self.search.setPlaceholderText("any pw.x key, e.g. nosym, mixing_ndim, Hubbard_occ")
        self.search.setClearButtonEnabled(True)
        self.completer = QCompleter()
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchContains)
        self.search.setCompleter(self.completer)
        self.search.returnPressed.connect(lambda: self.show_key(self.search.text()))
        self.completer.activated.connect(self.show_key)
        row.addWidget(self.search, 1)
        layout.addLayout(row)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setMaximumHeight(160)
        self.browser.setMinimumHeight(90)
        layout.addWidget(self.browser)
        self.source = _muted()
        layout.addWidget(self.source)
        self.refresh_keys()
        self.current = ""

    def refresh_keys(self):
        docs, source = qe_help.load()
        self.completer.setModel(QStringListModel(sorted(docs, key=str.lower), self.completer))
        self.source.setText(f"Documentation: {source}")

    def _toggled(self, on):
        self.browser.setVisible(on)
        self.source.setVisible(on)

    def show_key(self, name):
        name = (name or "").strip()
        if not name:
            return
        doc = qe_help.lookup(name)
        self.current = name
        if doc is None:
            self.browser.setHtml(f"<p><b>{html.escape(name)}</b>: not documented in INPUT_PW.</p>")
        else:
            self.browser.setHtml(doc.full_html())


class FocusHelp(QObject):
    """Shows the help of a key in a HelpPane when its widget gets the focus."""

    def __init__(self, pane, parent=None):
        super().__init__(parent)
        self.pane = pane

    def watch(self, widget, key):
        widget.setProperty("qe_key", key)
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.FocusIn and obj.property("qe_key"):
            self.pane.show_key(obj.property("qe_key"))
        return False


def key_tooltip(name, field_tooltip=""):
    doc = qe_help.lookup(name)
    if doc is None:
        return field_tooltip
    body = doc.tooltip()
    if field_tooltip:
        body = body.replace("<qt>", f"<qt><span style='color:gray'>{html.escape(field_tooltip)}</span><hr>", 1)
    return body


# --------------------------------------------------------------------------------------------
# Diff highlighting of the preview
# --------------------------------------------------------------------------------------------

class DiffHighlighter(QSyntaxHighlighter):
    """Colors the lines of a pw.x input by their status (see snow.gui.core.qe_help.line_status)."""

    def __init__(self, document):
        super().__init__(document)
        self.status = []

    def set_status(self, status):
        self.status = list(status)
        self.rehighlight()

    def highlightBlock(self, text):
        n = self.currentBlock().blockNumber()
        if n >= len(self.status):
            return
        kind = self.status[n][0]
        if not kind:
            return
        t = theme.current()
        fmt = QTextCharFormat()
        if kind == "changed":
            fmt.setFontWeight(QFont.Bold)
            fmt.setForeground(QColor(t.accent))
        elif kind == "default":
            fmt.setForeground(QColor(t.muted))
        elif kind == "required":
            fmt.setFontWeight(QFont.Bold)
        elif kind in ("new", "modified"):
            color = QColor(t.success if kind == "new" else t.warning)
            color.setAlpha(60)
            fmt.setBackground(QBrush(color))
            fmt.setFontWeight(QFont.Bold)
        self.setFormat(0, len(text), fmt)


# --------------------------------------------------------------------------------------------
# Cost estimate
# --------------------------------------------------------------------------------------------

_SEGMENT_COLORS = ("#4c8bf5", "#38b07a", "#e0a030", "#b061d6", "#e05a5a", "#5ac8d8", "#9aa0a6", "#c8a04c")


class MemoryBar(QWidget):
    """Horizontal stacked bar of the memory of one process by item, with the memory available per process."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items, self.available = [], None
        self.setMinimumHeight(22)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_data(self, items, available):
        self.items = [(k, v) for k, v in items if v > 0]
        self.available = available
        tip = "<br>".join(f"<span style='color:{_SEGMENT_COLORS[i % len(_SEGMENT_COLORS)]}'>■</span> {html.escape(k)}: "
                          f"{qe_cost.format_mb(v)}" for i, (k, v) in enumerate(self.items))
        if available:
            tip += f"<br>available per process: {qe_cost.format_mb(available)}"
        self.setToolTip(f"<qt>{tip}</qt>")
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = theme.current()
        w, h = self.width() - 2, self.height() - 2
        total = sum(v for _k, v in self.items)
        scale = max(total, self.available or 0, 1e-9)
        p.setPen(QColor(t.border))
        p.setBrush(QColor(t.surface))
        p.drawRoundedRect(QRectF(1, 1, w, h), 4, 4)
        x = 1.0
        p.setPen(Qt.NoPen)
        for i, (_k, v) in enumerate(self.items):
            width = w * v / scale
            p.setBrush(QColor(_SEGMENT_COLORS[i % len(_SEGMENT_COLORS)]))
            p.drawRect(QRectF(x, 3, max(width, 0.5), h - 4))
            x += width
        if self.available:
            xa = 1 + w * self.available / scale
            p.setPen(QColor(t.danger))
            p.drawLine(int(xa), 0, int(xa), h + 2)
        p.end()


class CostPanel(QGroupBox):
    """Estimated size, memory and time of the run, with the suggested parallel layout."""

    def __init__(self, on_apply_layout, on_pools, parent=None):
        super().__init__("Cost estimate", parent)
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        self.values = {}
        rows = [("pw", "Plane waves"), ("fft", "FFT grids"), ("k", "k-points"), ("bands", "Bands, electrons"),
                ("memory", "Memory"), ("time", "Wall time")]
        for r, (key, title) in enumerate(rows):
            caption = QLabel(title)
            caption.setProperty("muted", True)
            value = QLabel()
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(caption, r, 0, Qt.AlignTop)
            grid.addWidget(value, r, 1)
            self.values[key] = value
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.bar = MemoryBar()
        layout.addWidget(self.bar)
        row = QHBoxLayout()
        caption = QLabel("k-point pools (-nk)")
        caption.setProperty("muted", True)
        row.addWidget(caption)
        self.pools = QSpinBox()
        self.pools.setRange(1, 1024)
        self.pools.setToolTip("pw.x -nk: the MPI processes are split into groups working on different k-points "
                              "(scales almost perfectly, more memory per process). Must divide the processes.")
        self.pools.valueChanged.connect(lambda _v: on_pools())
        row.addWidget(self.pools)
        row.addStretch(1)
        self.apply = QPushButton("Apply suggested layout")
        self.apply.setToolTip("Set MPI processes, threads and pools to the suggestion")
        self.apply.clicked.connect(on_apply_layout)
        row.addWidget(self.apply)
        layout.addLayout(row)
        self.suggestion = _muted()
        layout.addWidget(self.suggestion)
        self.warnings = QLabel()
        self.warnings.setWordWrap(True)
        layout.addWidget(self.warnings)
        self.notes = _muted()
        layout.addWidget(self.notes)
        self.estimate = None

    def show_estimate(self, est, available_mb=None):
        self.estimate = est
        v = self.values
        v["pw"].setText(f"{est.npw:,} per k-point{' (Γ tricks: real wavefunctions)' if est.gamma else ''}; "
                        f"{est.ngm:,} G-vectors for the density")
        dense = "×".join(map(str, est.fft))
        smooth = "×".join(map(str, est.fft_smooth))
        v["fft"].setText(f"dense {dense}" + (f", smooth {smooth}" if smooth != dense else "")
                         + f" (ecutwfc {est.ecutwfc:g}, ecutrho {est.ecutrho:g} Ry)")
        if est.gamma:
            k = "Γ only"
        else:
            k = (f"{est.nk} irreducible of {est.nk_full}" if est.nk_exact else
                 f"≈{est.nk} of {est.nk_full} (time reversal only: symmetry not analyzed)")
            if est.nks != est.nk:
                k += f"; ×2 spins = {est.nks}"
        v["k"].setText(k)
        v["bands"].setText(f"{est.nbnd} bands, {est.nelec:g} valence electrons, {est.nkb} projectors"
                           + (" (ultrasoft/PAW)" if est.ultrasoft else ""))
        avail_proc = available_mb / max(est.layout.ranks, 1) if available_mb else None
        v["memory"].setText(f"~{qe_cost.format_mb(est.ram_per_process)} per process, "
                            f"~{qe_cost.format_mb(est.ram_total)} in total"
                            + (f" ({qe_cost.format_mb(available_mb)} available)" if available_mb else ""))
        self.bar.set_data(sorted(est.ram.items(), key=lambda kv: -kv[1]), avail_proc)
        steps = f", {est.ionic_steps} ionic steps" if est.ionic_steps > 1 else ""
        v["time"].setText(f"~{qe_cost.format_seconds(est.seconds)} with {est.layout.ranks} process"
                          f"{'es' if est.layout.ranks > 1 else ''} × {est.layout.threads} thread"
                          f"{'s' if est.layout.threads > 1 else ''} (~{est.scf_iterations} SCF iterations{steps}; "
                          f"rough: {est.calibration})")
        self.suggestion.setText("Suggested: " + est.suggestion_text)
        if est.warnings:
            self.warnings.setText("<br>".join(f"⚠ {html.escape(w)}" for w in est.warnings))
            theme.set_status(self.warnings, "danger")
        else:
            self.warnings.setText("")
        self.notes.setText(" ".join(est.notes))

    def line(self):
        """One-line summary (preview page)."""
        return self.estimate.summary() if self.estimate is not None else ""


# --------------------------------------------------------------------------------------------
# Auto-setup
# --------------------------------------------------------------------------------------------

class AutoSetupPage(QWidget):
    """Checklist of suggested settings with their explanations; 'Apply selected' applies the checked ones."""

    def __init__(self, title, description, on_analyze, on_apply, on_gap_file, parent=None):
        super().__init__(parent)
        from snow.gui.app.input_widgets import page_frame
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, layout = page_frame(title, description)
        outer.addWidget(page)
        self.kind = QLabel()
        self.kind.setProperty("heading", True)
        self.kind.setWordWrap(True)
        layout.addWidget(self.kind)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setAlternatingRowColors(True)
        self.list.currentRowChanged.connect(self._show)
        layout.addWidget(self.list, 1)
        self.explanation = QLabel()
        self.explanation.setWordWrap(True)
        self.explanation.setMinimumHeight(60)
        self.explanation.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        layout.addWidget(self.explanation)
        row = QHBoxLayout()
        analyze = QPushButton("Analyze again")
        analyze.setIcon(icons.icon("refresh"))
        analyze.clicked.connect(on_analyze)
        gap = QPushButton("Check metal/insulator with an output…")
        gap.setToolTip("Read the gap (HOMO/LUMO or the bands around the Fermi energy) of a previous pw.x output")
        gap.clicked.connect(on_gap_file)
        self.apply = QPushButton("Apply selected")
        self.apply.setProperty("accent", True)
        self.apply.clicked.connect(on_apply)
        for w in (analyze, gap):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.apply)
        layout.addLayout(row)
        self.message = _muted()
        layout.addWidget(self.message)
        self.suggestions = []

    def set_result(self, kind_text, suggestions):
        self.kind.setText(kind_text)
        self.suggestions = list(suggestions)
        self.list.clear()
        for s in self.suggestions:
            item = QListWidgetItem(f"{s.title}\n    {s.summary()}")
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if s.checked else Qt.Unchecked)
            item.setToolTip(f"<qt>{html.escape(s.explanation)}</qt>")
            self.list.addItem(item)
        if not self.suggestions:
            self.list.addItem(QListWidgetItem("Nothing to suggest: the settings suit the structure."))
        self.list.setCurrentRow(0)

    def _show(self, row):
        if 0 <= row < len(self.suggestions):
            self.explanation.setText(self.suggestions[row].explanation)
        else:
            self.explanation.setText("")

    def selected(self):
        return [s for k, s in enumerate(self.suggestions)
                if self.list.item(k) is not None and self.list.item(k).checkState() == Qt.Checked]


# --------------------------------------------------------------------------------------------
# Restart & continuation
# --------------------------------------------------------------------------------------------

class RestartPage(QWidget):
    def __init__(self, title, description, callbacks, state, parent=None):
        """callbacks: {'browse', 'browse_file', 'inspect', 'continue', 'geometry', 'load', 'reuse', 'revert'}."""
        super().__init__(parent)
        from snow.gui.app.input_widgets import page_frame
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, layout = page_frame(title, description)
        outer.addWidget(page)
        form = QFormLayout()
        layout.addLayout(form)
        row = QHBoxLayout()
        self.run = QComboBox()
        self.run.setEditable(True)
        self.run.setMinimumWidth(380)
        self.run.lineEdit().setPlaceholderText("folder of a previous pw.x run (or its .pwo/.pwi file)")
        self.run.activated.connect(lambda _i: callbacks["inspect"]())
        self.run.lineEdit().editingFinished.connect(callbacks["inspect"])
        row.addWidget(self.run, 1)
        for text, key, tip in (("", "browse", "Choose a run folder"), ("File…", "browse_file",
                                                                       "Choose a pw.x input or output file")):
            b = QPushButton(text)
            if not text:
                b.setIcon(icons.icon("open"))
            b.setToolTip(tip)
            b.clicked.connect(callbacks[key])
            row.addWidget(b)
        form.addRow("Previous run", row)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("", self.info)

        actions = QGroupBox("Continue or reuse")
        al = QVBoxLayout(actions)
        self.continue_button = QPushButton("Continue this run (restart_mode = 'restart')")
        self.continue_button.setToolTip("Load the settings of the run, keep its prefix and outdir and run pw.x again in "
                                        "its folder with restart_mode = 'restart' (the old output is kept as "
                                        "<prefix>.pwo.1). Only after a clean stop (max_seconds or Stop).")
        self.continue_button.clicked.connect(callbacks["continue"])
        self.geometry_button = QPushButton("Start from its last geometry")
        self.geometry_button.setToolTip("Use the final (or last) structure of the run, e.g. of a crashed or "
                                        "unfinished relaxation, for a new calculation")
        self.geometry_button.clicked.connect(callbacks["geometry"])
        self.load_button = QPushButton("Load its settings")
        self.load_button.setToolTip("Namelists, k-points, pseudopotentials and cards of its input")
        self.load_button.clicked.connect(callbacks["load"])
        brow = QHBoxLayout()
        for b in (self.continue_button, self.geometry_button, self.load_button):
            brow.addWidget(b)
        brow.addStretch(1)
        al.addLayout(brow)
        self.reuse_density = QCheckBox("Start from its charge density (startingpot = 'file')")
        self.reuse_wfc = QCheckBox("and from its wavefunctions (startingwfc = 'file': same k-points and cutoffs)")
        for w in (self.reuse_density, self.reuse_wfc):
            w.setToolTip("Its <prefix>.save folder is copied into the outdir of the new run when it starts: the "
                         "previous run is not modified")
            w.toggled.connect(lambda _on: callbacks["reuse"]())
            al.addWidget(w)
        layout.addWidget(actions)

        chain = QGroupBox("Chain")
        cl = QVBoxLayout(chain)
        self.chain = QCheckBox("relax / vc-relax → scf: after the relaxation, an scf run on the final structure "
                               "(one run, two steps)")
        self.chain.setChecked(bool(state.get("chain", False)))
        self.chain.setToolTip("The relaxed cell and positions are carried to the scf input "
                              "(snow.electronic.workflow); the scf output gives the energy, forces and density of "
                              "the final structure with a fresh basis set (important after vc-relax)")
        self.chain.toggled.connect(lambda _on: callbacks["reuse"]())
        cl.addWidget(self.chain)
        layout.addWidget(chain)

        srow = QHBoxLayout()
        self.structure_note = _muted()
        srow.addWidget(self.structure_note, 1)
        self.revert = QPushButton("Use the structure of the viewport")
        self.revert.clicked.connect(callbacks["revert"])
        self.revert.setVisible(False)
        srow.addWidget(self.revert)
        layout.addLayout(srow)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        layout.addStretch(1)
        self.set_info(None)

    def set_info(self, info):
        t = theme.current()
        if info is None:
            self.info.setText("Choose the folder of a previous run.")
            theme.set_status(self.info, "muted")
            for b in (self.continue_button, self.geometry_button, self.load_button, self.reuse_density,
                      self.reuse_wfc):
                b.setEnabled(False)
            return
        status = {"complete": "success", "stopped": "accent", "crashed": "warning", "error": "danger",
                  "running": "muted", "unknown": "muted"}[info.status]
        extra = []
        if info.save_dir:
            extra.append(f"restart data: {'yes' if info.has_density else 'no'}"
                         + (" (with wavefunctions)" if info.has_wavefunctions else ""))
        if info.last_source:
            extra.append(f"geometry: {info.last_source}")
        self.info.setText(info.summary() + ("<br><span style='color:%s'>%s</span>" % (t.muted, "; ".join(extra))
                                             if extra else ""))
        theme.set_status(self.info, status)
        self.continue_button.setEnabled(info.restartable and info.input is not None)
        self.geometry_button.setEnabled(info.last_positions is not None)
        self.load_button.setEnabled(info.input is not None)
        self.reuse_density.setEnabled(info.has_density)
        self.reuse_wfc.setEnabled(info.has_wavefunctions and self.reuse_density.isChecked())
        if not info.has_density:
            self.reuse_density.setChecked(False)
        if not info.has_wavefunctions:
            self.reuse_wfc.setChecked(False)

    def say(self, text, level="muted"):
        self.message.setText(text)
        theme.set_status(self.message, level if level in theme.STATUSES else "warning")


# --------------------------------------------------------------------------------------------
# Symmetry (STRUCTURE page)
# --------------------------------------------------------------------------------------------

class SymmetryBox(QGroupBox):
    def __init__(self, on_analyze, on_symmetrize, on_primitive, on_standardize, parent=None):
        super().__init__("Symmetry", parent)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        caption = QLabel("Tolerance")
        caption.setProperty("muted", True)
        row.addWidget(caption)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setDecimals(4)
        self.tolerance.setRange(1e-5, 0.5)
        self.tolerance.setSingleStep(0.005)
        self.tolerance.setValue(0.01)
        self.tolerance.setSuffix(" Å")
        self.tolerance.setToolTip("Atoms closer than this to their symmetric images count as symmetric (pw.x "
                                  "itself uses ~1e-5 of the cell: nearly symmetric structures lose symmetry)")
        self.tolerance.valueChanged.connect(lambda _v: on_analyze())
        row.addWidget(self.tolerance)
        self.analyze = QPushButton("Analyze")
        self.analyze.clicked.connect(on_analyze)
        row.addWidget(self.analyze)
        row.addStretch(1)
        self.symmetrize = QPushButton("Symmetrize")
        self.symmetrize.setToolTip("Make the symmetry found within the tolerance exact (positions and cell), "
                                   "moving the origin to the best point for pw.x in supercells")
        self.symmetrize.clicked.connect(on_symmetrize)
        self.primitive = QPushButton("Primitive cell")
        self.primitive.clicked.connect(on_primitive)
        self.standardize = QPushButton("Standardize")
        self.standardize.setToolTip("Standard cell of the Bravais lattice (spglib conventional cell, or the "
                                    "standard primitive cell of ASE without spglib)")
        self.standardize.clicked.connect(on_standardize)
        for b in (self.symmetrize, self.primitive, self.standardize):
            row.addWidget(b)
        layout.addLayout(row)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.result)
        self.warnings = QLabel()
        self.warnings.setWordWrap(True)
        layout.addWidget(self.warnings)
        self.ibrav = _muted()
        self.ibrav.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.ibrav)

    def show_result(self, lines, warnings, ibrav_text):
        self.result.setText("<br>".join(lines))
        self.warnings.setText("<br>".join(f"⚠ {html.escape(w)}" for w in warnings))
        theme.set_status(self.warnings, "warning" if warnings else "muted")
        self.ibrav.setText(ibrav_text)
