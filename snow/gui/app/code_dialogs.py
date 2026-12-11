"""Input generators for SIESTA, LAMMPS and GPAW (Quantum ESPRESSO has its own dialog)."""

import os
from dataclasses import asdict

import numpy as np

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.input_widgets import (FieldsPage, InputDialog, KPointsPage, StructurePage, Task, default_kpoints,
                                        default_structure, page_frame)
from snow.gui.app.execution_page import ExecutionPage
from snow.gui.app.magnetism_page import MagnetismPage
from snow.gui.core import gpaw_input, lammps_input, potentials, pseudos, siesta


def _status_item(text, color, tip=""):
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemIsEnabled)
    item.setForeground(QBrush(QColor(color)))
    item.setToolTip(tip)
    return item


def _readonly(text):
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemIsEnabled)
    return item


class _Worker:
    """Runs network tasks in the background and reports to a label."""

    def __init__(self, owner, message_label, buttons):
        self.pool = QThreadPool(owner)
        self.pool.setMaxThreadCount(2)
        self.message = message_label
        self.buttons = buttons
        self.tasks = []

    def run(self, func, done, busy_text):
        self.message.setText(busy_text)
        theme.set_status(self.message, "muted")
        for b in self.buttons:
            b.setEnabled(False)
        task = Task(func)
        task.signals.done.connect(lambda result: (self._idle(), done(result)))
        task.signals.failed.connect(self._failed)
        self.tasks.append(task)
        self.pool.start(task)

    def _idle(self):
        for b in self.buttons:
            b.setEnabled(True)

    def _failed(self, message):
        self._idle()
        self.message.setText(f"⚠ {message}. Check the network connection, or download the files manually.")
        theme.set_status(self.message, "danger")

    def say(self, text, kind="muted"):
        self.message.setText(text)
        theme.set_status(self.message, kind)


def _dir_row(line_edit, owner, title):
    row = QHBoxLayout()
    row.addWidget(line_edit, 1)
    browse = QPushButton()
    browse.setIcon(icons.icon("open"))

    def choose():
        path = QFileDialog.getExistingDirectory(owner, title, line_edit.text() or os.path.expanduser("~"))
        if path:
            line_edit.setText(path)
            line_edit.editingFinished.emit()
    browse.clicked.connect(choose)
    row.addWidget(browse)
    return row


def _run_button(dialog, tooltip):
    button = QPushButton("Run in pySNOW")
    button.setIcon(icons.icon("play", color="#ffffff"))
    button.setProperty("accent", True)
    button.setToolTip(tooltip)
    button.clicked.connect(dialog.run_live)
    dialog.add_button(button)
    dialog.run_request = None
    return button


def _python_problem(exe, package):
    return "" if package in exe.packages else f"{package} is not installed in this Python environment"


def magnetism_warnings(frame, page, polarized, total_charge, how_to_polarize, species_moments=None):
    """Warnings about the initial moments: unused moments, odd number of electrons, notes of the estimate."""
    from snow.build.magnetism import electron_parity_note
    initial = page.initial()
    if initial is not None:
        moments = initial.moments
    else:
        moments = species_moments
    has = moments is not None and np.any(np.abs(moments) > 1e-6)
    out = []
    if has and not polarized:
        out.append(f"Initial moments are not used: {how_to_polarize}.")
    note = electron_parity_note(frame.elements, total_charge, moments if polarized else None)
    if note:
        out.append(note)
    out += [f"Magnetism: {w}" for w in page.warnings_text]
    return out


# ==============================================================================================
# SIESTA
# ==============================================================================================

class SiestaSpeciesPage(QWidget):
    C_EL, C_LABEL, C_FILE, C_XC, C_Z, C_STATUS, C_MAG = range(7)

    def __init__(self, elements, state, functional_getter, on_change):
        super().__init__()
        self.functional = functional_getter
        self.on_change = on_change
        self.candidates = {}
        page, layout = page_frame("Species & pseudopotentials",
                                  "One species per element. SIESTA reads '<Label>.psml' or '<Label>.psf': the chosen "
                                  "files are copied next to the .fdf with these names when saving.")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        form = QFormLayout()
        self.pseudo_dir = QLineEdit(state.get("pseudo_dir", os.path.join(pseudos.cache_dir(), "siesta")))
        self.pseudo_dir.setToolTip("Directory searched for .psml/.psf files, and where downloads are saved")
        self.pseudo_dir.editingFinished.connect(self.refresh)
        form.addRow("Pseudopotential directory", _dir_row(self.pseudo_dir, self, "Pseudopotential directory"))
        self.library = QComboBox()
        self.library.addItems(list(pseudos.SIESTA_LIBRARIES))
        self.library.setCurrentText(state.get("library", self.library.currentText()))
        form.addRow("Online library", self.library)
        layout.addLayout(form)

        actions = QHBoxLayout()
        self.search = QPushButton("Search online")
        self.search.setIcon(icons.icon("refresh"))
        self.download = QPushButton("Download missing")
        self.download.setIcon(icons.icon("load"))
        local = QPushButton("Use local files")
        local.setIcon(icons.icon("open"))
        for b in (self.search, self.download, local):
            actions.addWidget(b)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.table = QTableWidget(len(elements), 7)
        self.table.setHorizontalHeaderLabels(["Element", "Label", "Pseudopotential", "XC", "Z val.", "Status",
                                              "Initial spin (μB)"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(self.C_FILE, QHeaderView.Stretch)
        self.combos = []
        saved = state.get("species", {})
        for r, el in enumerate(elements):
            info = saved.get(el, {})
            self.table.setItem(r, self.C_EL, _readonly(el))
            self.table.setItem(r, self.C_LABEL, QTableWidgetItem(info.get("label", el)))
            combo = QComboBox()
            combo.setEditable(True)
            combo.setMinimumWidth(240)
            combo.setEditText(info.get("pseudo", ""))
            combo.currentTextChanged.connect(lambda _t, row=r: self._row_changed(row))
            combo.activated.connect(lambda i, c=combo: c.setEditText(c.itemData(i) or c.itemText(i)))
            self.table.setCellWidget(r, self.C_FILE, combo)
            self.combos.append(combo)
            for c in (self.C_XC, self.C_Z, self.C_STATUS):
                self.table.setItem(r, c, _readonly(""))
            self.table.setItem(r, self.C_MAG, QTableWidgetItem(f"{info.get('magnetization', 0.0):g}"))
        self.table.itemChanged.connect(lambda *_: on_change())
        layout.addWidget(self.table, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.worker = _Worker(self, self.message, [self.search, self.download])
        self.search.clicked.connect(self.search_online)
        self.download.clicked.connect(self.download_missing)
        local.clicked.connect(self.use_local)
        self.refresh()

    def _el(self, r):
        return self.table.item(r, self.C_EL).text()

    def _path(self, r):
        name = self.combos[r].currentText().strip()
        if not name:
            return ""
        return name if os.path.isabs(name) else os.path.join(os.path.expanduser(self.pseudo_dir.text()), name)

    def refresh(self):
        directory = os.path.expanduser(self.pseudo_dir.text())
        for r, combo in enumerate(self.combos):
            el, current = self._el(r), combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            for name in pseudos.local_files(directory, el, pseudos.SIESTA_EXTENSIONS):
                combo.addItem(icons.icon("check", color=theme.current().success), name)
            for name in self.candidates.get(el, {}):
                if combo.findText(name) < 0:
                    combo.addItem(icons.icon("load", color=theme.current().accent), name, name)
            if not current and combo.count():
                current = combo.itemText(0)
            combo.setEditText(current)
            combo.lineEdit().setCursorPosition(0)
            combo.blockSignals(False)
            self._row_changed(r)

    def _row_changed(self, r):
        t = theme.current()
        path = self._path(r)
        name = os.path.basename(path)
        if path and os.path.isfile(path):
            info = pseudos.siesta_pseudo_info(path)
            self.table.setItem(r, self.C_XC, _readonly(info.functional))
            self.table.setItem(r, self.C_Z, _readonly(f"{info.z_valence:g}" if info.z_valence else ""))
            want = self.functional()
            if info.element and info.element.lower() != self._el(r).lower():
                status = _status_item("⚠ wrong element", t.danger, f"File for {info.element}")
            elif info.functional and info.functional != want:
                status = _status_item(f"⚠ {info.functional} ≠ {want}", t.danger,
                                      "The functional of the pseudopotential differs from the one chosen")
            else:
                status = _status_item("✓ found", t.success, path)
        elif name in self.candidates.get(self._el(r), {}):
            status = _status_item("⇣ online", t.accent, "Use 'Download missing'")
        else:
            status = _status_item("✗ missing", t.danger, "Search online, use local files, or type a path")
        self.table.setItem(r, self.C_STATUS, status)
        self.on_change()

    def search_online(self):
        library, functional = self.library.currentText(), self.functional()
        elements = [self._el(r) for r in range(len(self.combos))]
        self.worker.run(lambda: {el: pseudos.siesta_candidates(el, library, functional) for el in elements},
                        self._search_done, f"Searching {library} ({functional})…")

    def _search_done(self, result):
        for r, combo in enumerate(self.combos):
            cands = result.get(self._el(r), [])
            self.candidates[self._el(r)] = {c.filename: c for c in cands}
            if cands:
                combo.setEditText(cands[0].filename)
        self.worker.say("Found online files: use 'Download missing'.")
        self.refresh()

    def download_missing(self):
        todo = [self.candidates[self._el(r)][os.path.basename(self._path(r))] for r in range(len(self.combos))
                if not os.path.isfile(self._path(r)) and os.path.basename(self._path(r)) in
                self.candidates.get(self._el(r), {})]
        if not todo:
            self.worker.say("Nothing to download: search online first.")
            return
        directory = os.path.expanduser(self.pseudo_dir.text())
        self.worker.run(lambda: [pseudos.download(c, directory) for c in todo],
                        lambda paths: (self.worker.say(f"Downloaded {len(paths)} file(s).", "success"),
                                       self.refresh()),
                        f"Downloading {len(todo)} file(s)…")

    def missing_elements(self):
        return [self._el(r) for r in range(len(self.combos)) if not os.path.isfile(self._path(r))]

    def auto_fetch(self, done):
        """Download the missing pseudopotentials (current library and functional), then done(ok)."""
        library, functional = self.library.currentText(), self.functional()
        rows = {self._el(r): os.path.basename(self._path(r)) for r in range(len(self.combos))
                if not os.path.isfile(self._path(r))}
        directory = os.path.expanduser(self.pseudo_dir.text())

        def work():
            os.makedirs(directory, exist_ok=True)
            out = {}
            for el, current in rows.items():
                local = pseudos.local_files(directory, el, pseudos.SIESTA_EXTENSIONS)
                if local:
                    out[el] = local[0]
                    continue
                cands = pseudos.siesta_candidates(el, library, functional)
                chosen = next((c for c in cands if c.filename == current), cands[0] if cands else None)
                if chosen is None:
                    raise RuntimeError(f"no {library} {functional} pseudopotential for {el}")
                out[el] = os.path.basename(pseudos.download(chosen, directory))
            return out

        def finished(result):
            for r, combo in enumerate(self.combos):
                if self._el(r) in result:
                    combo.setEditText(result[self._el(r)])
            self.worker.say(f"Downloaded {', '.join(result.values())}.", "success")
            self.refresh()
            done(True)
        self.worker.run(work, finished, f"Getting the missing pseudopotentials ({library}, {functional})…")
        self.worker.tasks[-1].signals.failed.connect(lambda _m: done(False))

    def use_local(self):
        directory = os.path.expanduser(self.pseudo_dir.text())
        for r, combo in enumerate(self.combos):
            files = pseudos.local_files(directory, self._el(r), pseudos.SIESTA_EXTENSIONS)
            if files:
                combo.setEditText(files[0])
        self.refresh()

    def species(self):
        out = []
        for r in range(len(self.combos)):
            try:
                mag = float(self.table.item(r, self.C_MAG).text() or 0)
            except ValueError:
                raise ValueError(f"Invalid initial spin for {self._el(r)}") from None
            path = self._path(r)
            out.append(siesta.SiestaSpecies(self._el(r), path if os.path.isfile(path) else "", mag,
                                            self.table.item(r, self.C_LABEL).text().strip() or self._el(r)))
        return out

    def state(self):
        return {"pseudo_dir": self.pseudo_dir.text(), "library": self.library.currentText(),
                "species": {sp.element: {"label": sp.label, "pseudo": self.combos[r].currentText(),
                                         "magnetization": sp.magnetization}
                            for r, sp in enumerate(self.species())}}


class SiestaDialog(InputDialog):
    settings_key = "inputs/siesta"

    def __init__(self, frame, directory, parent=None):
        super().__init__("SIESTA input (.fdf)", frame, directory, parent)
        values = siesta.default_values()
        for sec, d in self.state.get("values", {}).items():
            if sec in values:
                values[sec].update({k: v for k, v in d.items() if k in values[sec]})
        self.run_page = FieldsPage("Run", "Label, type of run (single point, relaxation or molecular dynamics) and its "
                                   "parameters.", siesta.SECTIONS["Run"], values["Run"], self.changed)
        self.elec_page = FieldsPage("Electronic structure", "Functional, basis set, real space mesh, spin, smearing "
                                    "and self-consistency.", siesta.SECTIONS["Electronic"], values["Electronic"],
                                    self.changed, extra=self.state.get("extra", ""),
                                    extra_label="Additional fdf lines (written at the end)",
                                    extra_placeholder="e.g.  SaveRho T\n      %block ProjectedDensityOfStates ...")
        self.add_page("Run", self.run_page)
        self.add_page("Electronic", self.elec_page)
        elements = list(dict.fromkeys(frame.elements.tolist()))
        self.species_page = SiestaSpeciesPage(elements, self.state.get("species_page", {}),
                                              lambda: self.elec_page.widgets["XC"].currentText(), self.changed)
        self.add_page("Species & pseudos", self.species_page)
        self.magnetism_page = MagnetismPage(
            frame, self.state.get("magnetism", {}), self.changed,
            lambda: siesta.build_cell(self.frame, self.structure_page.options()),
            lambda: self.elec_page.values()["NetCharge"],
            code_note="SIESTA: written as the DM.InitSpin block (used with Spin = polarized).")
        self.add_page("Magnetism & charges", self.magnetism_page)
        self.structure_page = StructurePage(frame, default_structure(frame, self.state), self.changed,
                                            units=("angstrom", "crystal", "bohr"),
                                            fix_text="Fix the selected atoms (Geometry.Constraints)")
        self.add_page("Cell & positions", self.structure_page)
        self.kpoints_page = KPointsPage(default_kpoints(frame, self.state), self.changed,
                                        description="kgrid.MonkhorstPack block (none for Γ only).")
        self.add_page("k-points", self.kpoints_page)
        self.exec_page = ExecutionPage(
            "siesta", self.state.get("execution", {}), self.changed,
            "Run SIESTA from pySNOW: the .fdf and the pseudopotentials are written in the run directory, SIESTA is "
            "started there and the relaxation/MD steps are shown while they are written. SIESTA has no clean stop "
            "file: Stop terminates it (the steps already written are kept).")
        self.add_page("Run in pySNOW", self.exec_page)
        _run_button(self, "Write the files in the run directory, start SIESTA and follow the calculation live")
        self.add_preview_page()
        self.elec_page.widgets["XC"].currentTextChanged.connect(lambda _: self.species_page.refresh())
        self.finish_setup()

    def values(self):
        return {"Run": self.run_page.values(), "Electronic": self.elec_page.values()}

    def update_pages(self):
        self.structure_page.update_info()
        cell, _, periodic = siesta.build_cell(self.frame, self.structure_page.options())
        self.kpoints_page.update_result(cell, self.frame.n_atoms, periodic)

    def generate(self):
        values = self.values()
        text = siesta.fdf_input(self.frame, values, self.species_page.species(), self.structure_page.options(),
                                self.kpoints_page.kpoints(), self.elec_page.extra_text(),
                                initial=self.magnetism_page.initial())
        return {f"{values['Run']['SystemLabel'] or 'siesta'}.fdf": text}

    def extra_files(self):
        return siesta.pseudo_targets(self.species_page.species())

    def run_live(self):
        from snow.gui.core.runners import LiveOutput, with_mpi
        from snow.gui.core.siesta_output import read_siesta_output
        if not self.fetch_missing(self.species_page, self.species_page.missing_elements(), "pseudopotentials"):
            return
        try:
            files = self.generate()
            missing = [sp.element for sp in self.species_page.species() if not sp.pseudo]
            if missing:
                raise ValueError(f"No pseudopotential file for {', '.join(missing)}")
            exe = self.exec_page.validated()
            fdf = next(iter(files))
            argv, env = with_mpi(exe, [exe.path], self.exec_page.ranks.value(), self.exec_page.threads.value())
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        self.write_files(directory, files)
        self.save_state()
        out = fdf[:-4] + ".out"
        self.run_request = {"directory": directory, "argv": argv, "env": env, "code": "SIESTA",
                            "run": LiveOutput(os.path.join(directory, out), read_siesta_output, "SIESTA",
                                              "siesta-out"),
                            "stop_files": [], "stdin": fdf, "stdout": out}
        self.accept()

    def warnings(self):
        missing = [sp.element for sp in self.species_page.species() if not sp.pseudo]
        out = [f"No pseudopotential file for {', '.join(missing)}: provide '<Label>.psml' yourself."] if missing else []
        elec = self.values()["Electronic"]
        polarized = elec["Spin"] != "non-polarized"
        by_element = {sp.element: sp.magnetization for sp in self.species_page.species()}
        out += magnetism_warnings(self.frame, self.magnetism_page, polarized, elec["NetCharge"],
                                  "set Spin = polarized (Electronic page)",
                                  np.array([by_element.get(el, 0.0) for el in self.frame.elements]))
        return out

    def collect_state(self):
        return {"values": self.values(), "extra": self.elec_page.extra_text(),
                "species_page": self.species_page.state(), "magnetism": self.magnetism_page.state(),
                "execution": self.exec_page.state(), "structure": asdict(self.structure_page.options()),
                "kpoints": asdict(self.kpoints_page.kpoints())}


# ==============================================================================================
# LAMMPS
# ==============================================================================================

class LammpsPotentialPage(QWidget):
    INTRO = ("Pair style and its potential file (local, or downloaded from the potentials folder of the LAMMPS "
             "repository) or parameters.")

    def __init__(self, elements, state, on_change, exclude=(), intro=""):
        super().__init__()
        self.elements = list(elements)
        self.on_change = on_change
        self.intro = intro or self.INTRO
        page, layout = page_frame("Interatomic potential", self._description())
        self.description = layout.itemAt(1).widget()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        form = QFormLayout()
        self.style = QComboBox()
        for name, ps in potentials.PAIR_STYLES.items():
            if name not in exclude:
                self.style.addItem(f"{name} — {ps.description}", name)
        index = self.style.findData(state.get("style", "eam/alloy"))
        self.style.setCurrentIndex(max(index, 0))
        form.addRow("Pair style", self.style)
        layout.addLayout(form)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)

        # --- file based styles
        files = QWidget()
        fl = QVBoxLayout(files)
        fl.setContentsMargins(0, 0, 0, 0)
        ff = QFormLayout()
        self.pot_dir = QLineEdit(state.get("pot_dir", os.path.join(pseudos.cache_dir(), "lammps")))
        self.pot_dir.setToolTip("Searched together with $LAMMPS_POTENTIALS and the potentials folders of the LAMMPS "
                                "installations found; downloads are saved here")
        ff.addRow("Potential directory", _dir_row(self.pot_dir, self, "Potential directory"))
        fl.addLayout(ff)
        row = QHBoxLayout()
        self.search_local = QPushButton("Search local")
        self.search_local.setIcon(icons.icon("open"))
        self.search_online = QPushButton("Search online")
        self.search_online.setIcon(icons.icon("refresh"))
        self.download = QPushButton("Download selected")
        self.download.setIcon(icons.icon("load"))
        browse = QPushButton("Choose file…")
        for b in (self.search_local, self.search_online, self.download, browse):
            row.addWidget(b)
        row.addStretch(1)
        fl.addLayout(row)
        self.list = QListWidget()
        fl.addWidget(self.list, 1)
        self.chosen = QLineEdit(state.get("file", ""))
        self.chosen.setPlaceholderText("Potential file used (path)")
        self.chosen.textChanged.connect(lambda _: self._file_changed())
        cf = QFormLayout()
        cf.addRow("Potential file", self.chosen)
        self.second = QLineEdit(state.get("second", ""))
        self.second.setPlaceholderText("MEAM parameter file (e.g. AlSi.meam)")
        self.second.textChanged.connect(lambda _: on_change())
        self.second_label = QLabel("MEAM parameter file")
        cf.addRow(self.second_label, self.second)
        fl.addLayout(cf)
        self.stack.addWidget(files)

        # --- RGL tabulated as eam/fs, and native smatb
        rgl = QWidget()
        rl = QVBoxLayout(rgl)
        rl.setContentsMargins(0, 0, 0, 0)
        rr = QHBoxLayout()
        self.rgl_file = QLineEdit(state.get("rgl_file", ""))
        self.rgl_file.setPlaceholderText("RGL parameter file (format of snow.io.potential.read_rgl)")
        self.rgl_file.textChanged.connect(lambda _: self._rgl_changed())
        rgl_browse = QPushButton("Choose…")
        rgl_browse.clicked.connect(self._choose_rgl)
        rr.addWidget(self.rgl_file, 1)
        rr.addWidget(rgl_browse)
        rl.addLayout(rr)
        self.smatb_table = QTableWidget(0, 9)
        self.smatb_table.setHorizontalHeaderLabels(["i", "j", "r0 (Å)", "p", "q", "A (eV)", "ξ (eV)", "rc1 (Å)",
                                                    "rc2 (Å)"])
        self.smatb_table.verticalHeader().setVisible(False)
        self.smatb_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.smatb_table.itemChanged.connect(lambda *_: on_change())
        rl.addWidget(self.smatb_table, 1)
        self.rgl_note = QLabel()
        self.rgl_note.setWordWrap(True)
        self.rgl_note.setProperty("muted", True)
        rl.addWidget(self.rgl_note)
        self.stack.addWidget(rgl)
        self._fill_smatb(state.get("smatb", {}))

        # --- Lennard-Jones
        lj = QWidget()
        ljl = QVBoxLayout(lj)
        ljl.setContentsMargins(0, 0, 0, 0)
        self.lj_table = QTableWidget(len(elements), 3)
        self.lj_table.setHorizontalHeaderLabels(["Element", "ε (eV)", "σ (Å)"])
        self.lj_table.verticalHeader().setVisible(False)
        self.lj_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        saved_lj = state.get("lj", {})
        for r, el in enumerate(elements):
            eps, sigma = saved_lj.get(el, (0.01, 3.0))
            self.lj_table.setItem(r, 0, _readonly(el))
            self.lj_table.setItem(r, 1, QTableWidgetItem(f"{eps:g}"))
            self.lj_table.setItem(r, 2, QTableWidgetItem(f"{sigma:g}"))
        self.lj_table.itemChanged.connect(lambda *_: on_change())
        ljl.addWidget(self.lj_table, 1)
        lf = QFormLayout()
        self.lj_cut = QDoubleSpinBox()
        self.lj_cut.setRange(1, 100)
        self.lj_cut.setValue(state.get("lj_cutoff", 10.0))
        self.lj_cut.valueChanged.connect(lambda _: on_change())
        lf.addRow("Cutoff (Å)", self.lj_cut)
        note = QLabel("Mixed pairs use the arithmetic mixing rule (pair_modify mix arithmetic).")
        note.setProperty("muted", True)
        lf.addRow(note)
        ljl.addLayout(lf)
        self.stack.addWidget(lj)

        # --- KIM
        kim = QWidget()
        kl = QFormLayout(kim)
        self.kim = QLineEdit(state.get("kim", ""))
        self.kim.setPlaceholderText("e.g. EAM_Dynamo_SheltonSmithMishin_2004_Pd__MO_000000000000_000")
        self.kim.textChanged.connect(lambda _: on_change())
        kl.addRow("OpenKIM model", self.kim)
        hint = QLabel("Requires LAMMPS built with the KIM package and the model installed with "
                      "kim-api-collections-management. Models: https://openkim.org")
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        kl.addRow(hint)
        self.stack.addWidget(kim)

        self.worker = _Worker(self, self.message, [self.search_local, self.search_online, self.download])
        self.style.currentIndexChanged.connect(self._style_changed)
        self.search_local.clicked.connect(self.find_local)
        self.search_online.clicked.connect(self.find_online)
        self.download.clicked.connect(self.download_selected)
        browse.clicked.connect(self._choose_file)
        self.list.itemClicked.connect(self._pick)
        self._style_changed()

    def _description(self):
        return (self.intro + " Types follow the order: "
                + ", ".join(f"{k} = {el}" for k, el in enumerate(self.elements, 1)) + ".")

    def set_elements(self, elements):
        """Change the elements (e.g. a different gas species): tables, file checks and the search follow."""
        elements = list(elements)
        if elements == self.elements:
            return
        lj = self.potential().lj
        smatb = {f"{a}-{b}": asdict(p) for (a, b), p in self._smatb_pairs().items()}
        self.elements = elements
        self.description.setText(self._description())
        self.lj_table.blockSignals(True)
        self.lj_table.setRowCount(len(elements))
        for r, el in enumerate(elements):
            eps, sigma = lj.get(el, (0.01, 3.0))
            self.lj_table.setItem(r, 0, _readonly(el))
            self.lj_table.setItem(r, 1, QTableWidgetItem(f"{eps:g}"))
            self.lj_table.setItem(r, 2, QTableWidgetItem(f"{sigma:g}"))
        self.lj_table.blockSignals(False)
        self._fill_smatb(smatb)
        self.list.clear()
        self._file_changed()

    def style_name(self):
        return self.style.currentData()

    def _style_changed(self, *args):
        style = self.style_name()
        self.stack.setCurrentIndex({"rgl": 1, "smatb": 1, "lj/cut": 2, "kim": 3}.get(style, 0))
        meam = style == "meam"
        self.second.setVisible(meam)
        self.second_label.setVisible(meam)
        self.rgl_file.setVisible(True)
        self.smatb_table.setEnabled(style == "smatb")
        self.rgl_note.setText(
            "The RGL file is tabulated exactly as an eam/fs potential (F = -√ρ), which works with any LAMMPS build."
            if style == "rgl" else
            "pair_style smatb needs LAMMPS built with the SMTBQ/EXTRA-PAIR package. Edit the parameters or load "
            "them from an RGL file.")
        self.list.clear()
        self._file_changed()

    def _dirs(self):
        return potentials.potential_dirs([os.path.expanduser(self.pot_dir.text())])

    def find_local(self):
        style = self.style_name()
        found = potentials.local_potentials(style, self.elements, self._dirs())
        self._show(found)
        self.worker.say(f"{len(found)} local file(s) for {', '.join(self.elements)} with pair_style {style}"
                        + ("" if found else ": try 'Search online'"))

    def find_online(self):
        style, elements = self.style_name(), list(self.elements)
        self.worker.run(lambda: potentials.online_potentials(style, elements), self._online_done,
                        "Searching the LAMMPS repository…")

    def _online_done(self, found):
        self._show(found)
        self.worker.say(f"{len(found)} file(s) in the LAMMPS repository" +
                        ("" if found else ": none for these elements. See also the NIST Interatomic Potentials "
                                          "Repository (https://www.ctcms.nist.gov/potentials) and OpenKIM."))

    def _show(self, found):
        self.list.clear()
        for pot in found:
            item = QListWidgetItem(icons.icon("check" if pot.local else "load",
                                              color=theme.current().success if pot.local else theme.current().accent),
                                   f"{pot.name}   [{' '.join(pot.elements)}]   — {pot.source}")
            item.setData(Qt.UserRole, pot)
            self.list.addItem(item)
        if found and found[0].local and not self.chosen.text():
            self.chosen.setText(found[0].path)

    def _pick(self, item):
        pot = item.data(Qt.UserRole)
        if pot.local:
            self.chosen.setText(pot.path)
            if self.style_name() == "meam" and not self.second.text():
                self.second.setText(potentials.meam_parameter_file(pot.path) or "")

    def download_selected(self):
        item = self.list.currentItem()
        pot = item.data(Qt.UserRole) if item else None
        if pot is None or pot.local:
            self.worker.say("Select an online file in the list first.")
            return
        directory = os.path.expanduser(self.pot_dir.text())
        style = self.style_name()

        def done(result):
            self.chosen.setText(result.path)
            els = potentials.file_elements(result.path, style)
            ok = set(self.elements) <= set(els)
            self.worker.say(f"Downloaded {result.name}: elements {', '.join(els)}"
                            + ("" if ok else " — does not contain all the elements of the structure!"),
                            "success" if ok else "danger")
            self.find_local()
        self.worker.run(lambda: potentials.download_potential(pot, directory), done, f"Downloading {pot.name}…")

    def _choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Potential file", self.pot_dir.text())
        if path:
            self.chosen.setText(path)

    def _choose_rgl(self):
        path, _ = QFileDialog.getOpenFileName(self, "RGL parameter file", os.path.dirname(self.rgl_file.text()))
        if path:
            self.rgl_file.setText(path)

    def _file_changed(self):
        path = os.path.expanduser(self.chosen.text())
        if self.stack.currentIndex() == 0 and path:
            if os.path.isfile(path):
                els = potentials.file_elements(path, self.style_name())
                missing = set(self.elements) - set(els)
                self.worker.say(f"{os.path.basename(path)}: elements {', '.join(els) or '?'}"
                                + (f" — missing {', '.join(sorted(missing))}" if missing else ""),
                                "danger" if missing else "success")
            else:
                self.worker.say("The potential file does not exist", "danger")
        self.on_change()

    def _rgl_changed(self):
        path = os.path.expanduser(self.rgl_file.text())
        if os.path.isfile(path):
            try:
                pairs = potentials.smatb_from_rgl(path)
                self._fill_smatb({f"{a}-{b}": asdict(p) for (a, b), p in pairs.items()})
                self.worker.say(f"RGL parameters for {', '.join(f'{a}-{b}' for a, b in pairs)}", "success")
            except Exception as err:
                self.worker.say(f"Cannot read the RGL file: {err}", "danger")
        self.on_change()

    def _fill_smatb(self, saved):
        pairs = [(a, b) for i, a in enumerate(self.elements) for b in self.elements[i:]]
        self.smatb_table.blockSignals(True)
        self.smatb_table.setRowCount(len(pairs))
        for r, (a, b) in enumerate(pairs):
            p = saved.get(f"{a}-{b}") or saved.get(f"{b}-{a}") or {}
            self.smatb_table.setItem(r, 0, _readonly(a))
            self.smatb_table.setItem(r, 1, _readonly(b))
            for c, key in enumerate(("r0", "p", "q", "A", "xi", "rc1", "rc2"), 2):
                self.smatb_table.setItem(r, c, QTableWidgetItem(f"{p[key]:.6g}" if key in p else ""))
        self.smatb_table.blockSignals(False)

    def _smatb_pairs(self):
        out = {}
        for r in range(self.smatb_table.rowCount()):
            a, b = self.smatb_table.item(r, 0).text(), self.smatb_table.item(r, 1).text()
            try:
                vals = [float(self.smatb_table.item(r, c).text()) for c in range(2, 9)]
            except (ValueError, AttributeError):
                continue
            out[(a, b)] = potentials.SMATBPair(*vals)
        return out

    def needs_file(self):
        """True if the pair style needs a potential file that is not chosen (or does not exist)."""
        ps = potentials.PAIR_STYLES.get(self.style_name())
        if ps is None or ps.parameters or not ps.extensions or self.stack.currentIndex() != 0:
            return False
        path = os.path.expanduser(self.chosen.text().strip())
        return not (path and os.path.isfile(path))

    def auto_fetch(self, done):
        """Use a local potential file for the elements, or download one from the LAMMPS repository; done(ok)."""
        style, elements = self.style_name(), list(self.elements)
        directory = os.path.expanduser(self.pot_dir.text())

        def work():
            local = potentials.local_potentials(style, elements, self._dirs())
            if local:
                return local[0].path
            found = potentials.online_potentials(style, elements)
            if not found:
                others = [name for name, ps in potentials.PAIR_STYLES.items() if name != style and not ps.parameters
                          and potentials.online_potentials(name, elements)]
                raise RuntimeError(f"no {style} potential for {', '.join(elements)} in the LAMMPS repository"
                                   + (f" (available as: {', '.join(others)})" if others else ""))
            return potentials.download_potential(found[0], directory).path

        def finished(path):
            self.chosen.setText(path)
            self.worker.say(f"Using {os.path.basename(path)}.", "success")
            self.find_local()
            done(True)
        self.worker.run(work, finished, f"Looking for a {style} potential for {', '.join(elements)}…")
        self.worker.tasks[-1].signals.failed.connect(lambda _m: done(False))

    def potential(self):
        style = self.style_name()
        files = []
        if self.stack.currentIndex() == 0 and self.chosen.text():
            files = [os.path.expanduser(self.chosen.text())]
            if style == "meam" and self.second.text():
                files.append(os.path.expanduser(self.second.text()))
        lj = {}
        for r in range(self.lj_table.rowCount()):
            try:
                lj[self.lj_table.item(r, 0).text()] = (float(self.lj_table.item(r, 1).text()),
                                                       float(self.lj_table.item(r, 2).text()))
            except ValueError:
                pass
        return lammps_input.LammpsPotential(style=style, files=files, smatb=self._smatb_pairs(), lj=lj,
                                            lj_cutoff=self.lj_cut.value(), kim_model=self.kim.text().strip(),
                                            rgl_file=os.path.expanduser(self.rgl_file.text()) if style == "rgl" else "")

    def state(self):
        return {"style": self.style_name(), "pot_dir": self.pot_dir.text(), "file": self.chosen.text(),
                "second": self.second.text(), "rgl_file": self.rgl_file.text(), "kim": self.kim.text(),
                "lj_cutoff": self.lj_cut.value(),
                "lj": {k: list(v) for k, v in self.potential().lj.items()},
                "smatb": {f"{a}-{b}": asdict(p) for (a, b), p in self._smatb_pairs().items()}}


def _lammps_style_problem(style, exe):
    """A message if the potential needs a style that is not compiled in the LAMMPS executable."""
    if style == "kim":
        return "" if "KIM" in getattr(exe, "packages", []) else "The KIM package is not installed in this executable"
    needed = "eam/fs" if style == "rgl" else style
    styles = getattr(exe, "pair_styles", set())
    if styles and needed not in styles:
        return f"pair_style {needed} is not available in this executable"
    return ""


def _green_kubo_post(directory):
    """post hook of a Green-Kubo run: analyse the heat flux files and show the thermal conductivity."""
    def post(window, run=None):
        from snow.gui.core.thermal_tasks import analyse_run_folder
        from snow.descriptors.green_kubo import find_run_files
        if find_run_files(directory)[1]:
            window.show_results(analyse_run_folder(directory))
    return post


class LammpsDialog(InputDialog):
    settings_key = "inputs/lammps"

    def __init__(self, frame, directory, parent=None):
        super().__init__("LAMMPS input", frame, directory, parent)
        values = lammps_input.default_values()
        values["Run"].update({k: v for k, v in self.state.get("values", {}).get("Run", {}).items()
                              if k in values["Run"]})
        self.elements = lammps_input.type_order(frame)
        self.pot_page = LammpsPotentialPage(self.elements, self.state.get("potential", {}), self.changed)
        self.add_page("Potential", self.pot_page)
        self.run_page = FieldsPage("Run", "Minimization or molecular dynamics (units metal).", lammps_input.RUN_FIELDS,
                                   values["Run"], self.changed)
        self.add_page("Run", self.run_page)
        from snow.gui.app.stages_page import StagesPage
        from snow.gui.core import ase_run
        self.stages_page = StagesPage(
            ase_run.stages_from_state(self.state.get("stages", [])) or ase_run.PRESETS["Anneal"], self.changed,
            kinds=lammps_input.STAGE_KINDS,
            description="Used with the task 'protocol (stages)' of the Run page. Stages run one after the other: "
                        "minimizations (cg or fire, optionally with the box) and MD with a constant temperature or a "
                        "ramp (T start → T end: heating, annealing, quenching) with a Langevin or CSVR (Bussi) "
                        "thermostat, or NVE. Velocities are kept between consecutive MD stages. The structure in the "
                        "viewport is the starting point: to continue a run, go to one of its frames.")
        self._protocol_row = self.add_page("Protocol", self.stages_page)
        self.structure_page = StructurePage(frame, default_structure(frame, self.state), self.changed,
                                            description="Simulation box (written in the restricted triclinic form "
                                                        "of LAMMPS) and atoms. Non-periodic directions are "
                                                        "shrink-wrapped.", units=("angstrom",),
                                            fix_text="Fix the selected atoms (group + setforce)")
        self.add_page("Box & atoms", self.structure_page)
        self.exec_page = ExecutionPage(
            "lammps", self.state.get("execution", {}), self.changed,
            "Run the simulation from pySNOW: the input files are written in the run directory, LAMMPS is started "
            "there and the trajectory is shown in the viewport while it is written (the pipeline is applied to every "
            "new frame; the viewport follows the dump written every 'Dump trajectory every' steps). Stop ends the "
            "run cleanly (fix halt) and executes the rest of the script.",
            check=lambda exe: _lammps_style_problem(self.pot_page.potential().style, exe))
        self.add_page("Run in pySNOW", self.exec_page)
        self.pot_page.style.currentIndexChanged.connect(lambda _i: self.exec_page.refresh_check())
        self.add_preview_page()
        self.run_request = None
        run = QPushButton("Run in pySNOW")
        run.setIcon(icons.icon("play", color="#ffffff"))
        run.setProperty("accent", True)
        run.setToolTip("Write the files in the run directory, start LAMMPS and follow the trajectory live")
        run.clicked.connect(self.run_live)
        self.add_button(run)
        self.finish_setup()

    def update_pages(self):
        self.structure_page.update_info()
        self.run_page.show_relevant({"Run": self.run_page.values()})
        protocol = self.run_page.values()["task"] == lammps_input.PROTOCOL
        self.nav.item(self._protocol_row).setForeground(QBrush() if protocol else
                                                        QBrush(QColor(theme.current().muted)))

    def run_live(self):
        """Write the inputs (with a clean stop) in the run directory and ask the main window to start LAMMPS."""
        from PySide6.QtWidgets import QMessageBox
        from snow.gui.core import lammps_run
        if not self.fetch_missing(self.pot_page, [self.pot_page.style_name()] if self.pot_page.needs_file() else [],
                                  "interatomic potential"):
            return
        try:
            files = self.generate()
            exe = self.exec_page.validated()
            argv, env = lammps_run.command(exe, "in.lammps", self.exec_page.ranks.value(),
                                           self.exec_page.threads.value())
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        run = self.run_page.values()
        if run["task"] != "single point" and run["dump"] <= 0:
            if QMessageBox.question(self, "No trajectory", "The dump is disabled ('Dump trajectory every' = 0): "
                                    "the run cannot be followed in the viewport. Start anyway?") != QMessageBox.Yes:
                return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        files["in.lammps"] = lammps_run.live_script(files["in.lammps"])
        self.write_files(directory, files)
        self.save_state()
        from snow.gui.core.lammps_run import LiveLammpsRun
        live = LiveLammpsRun(directory, "trajectory.lammpstrj")
        if run["task"] == lammps_input.GREEN_KUBO:
            live.post = _green_kubo_post(directory)
        self.run_request = {"directory": directory, "argv": argv, "env": env, "run": live, "code": "LAMMPS"}
        self.accept()

    def generate(self):
        values = {"Run": self.run_page.values()}
        structure = self.structure_page.options()
        pot = self.pot_page.potential()
        files = {"in.lammps": lammps_input.input_script(self.frame, values, pot, structure, self.stages_page.stages),
                 values["Run"]["data_file"]: lammps_input.data_file(self.frame, structure)}
        files.update(lammps_input.generated_potential(pot, self.frame))
        if values["Run"]["task"] == lammps_input.GREEN_KUBO:
            files[lammps_input.GK_INFO] = lammps_input.green_kubo_info(self.frame, values, structure)
        return files

    def run_task(self):
        return "green_kubo" if self.run_page.values()["task"] == lammps_input.GREEN_KUBO else ""

    def extra_files(self):
        pot = self.pot_page.potential()
        return {name: path for name, path in lammps_input.potential_files(pot).items() if os.path.isfile(path)}

    def warnings(self):
        pot = self.pot_page.potential()
        missing = [f for f in pot.files if not os.path.isfile(f)]
        return [f"Potential file not found: {', '.join(missing)}"] if missing else []

    def collect_state(self):
        from snow.gui.core import ase_run
        return {"values": {"Run": self.run_page.values()}, "potential": self.pot_page.state(),
                "stages": ase_run.stages_state(self.stages_page.stages),
                "structure": asdict(self.structure_page.options()), "execution": self.exec_page.state()}


# ==============================================================================================
# GPAW
# ==============================================================================================

class GpawSetupsPage(QWidget):
    def __init__(self, elements, state, xc_getter, on_change):
        super().__init__()
        self.elements = elements
        self.xc = xc_getter
        self.on_change = on_change
        page, layout = page_frame("PAW datasets", "GPAW needs a PAW dataset ('setup') per element and functional. "
                                  "They are searched in the directory below, $GPAW_SETUP_PATH, ~/.gpaw and the "
                                  "gpaw_data package. Datasets for other functionals (e.g. PBEsol) can be generated "
                                  "by the script itself.")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        form = QFormLayout()
        self.setup_dir = QLineEdit(state.get("setup_dir", ""))
        self.setup_dir.setPlaceholderText("(GPAW defaults)")
        self.setup_dir.setToolTip("Added to gpaw.setup_paths in the script")
        self.setup_dir.editingFinished.connect(self.refresh)
        form.addRow("Datasets directory", _dir_row(self.setup_dir, self, "GPAW datasets directory"))
        layout.addLayout(form)
        row = QHBoxLayout()
        self.download = QPushButton(f"Download GPAW datasets {pseudos.GPAW_SETUPS_VERSION}")
        self.download.setIcon(icons.icon("load"))
        self.download.setToolTip("About 30 MB, extracted into ~/.cache/snow/pseudos/gpaw (or the directory above)")
        self.download.clicked.connect(self.download_setups)
        row.addWidget(self.download)
        row.addStretch(1)
        layout.addLayout(row)
        self.generate = QCheckBox("Generate the missing datasets in the script (gpaw.atom.generator)")
        self.generate.setChecked(state.get("generate", True))
        self.generate.toggled.connect(lambda _: on_change())
        layout.addWidget(self.generate)
        self.table = QTableWidget(len(elements), 3)
        self.table.setHorizontalHeaderLabels(["Element", "Dataset", "Initial magnetic moment (μB)"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        saved = state.get("magmoms", {})
        for r, el in enumerate(elements):
            self.table.setItem(r, 0, _readonly(el))
            self.table.setItem(r, 1, _readonly(""))
            self.table.setItem(r, 2, QTableWidgetItem(f"{saved.get(el, 0.0):g}"))
        self.table.itemChanged.connect(lambda *_: on_change())
        layout.addWidget(self.table, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.worker = _Worker(self, self.message, [self.download])
        self.refresh()

    def _dirs(self):
        return pseudos.gpaw_setup_dirs([os.path.expanduser(self.setup_dir.text())])

    def missing(self):
        dirs = self._dirs()
        return [el for el in self.elements if pseudos.gpaw_setup_file(el, self.xc(), dirs) is None]

    def refresh(self, *args):
        t = theme.current()
        dirs = self._dirs()
        xc = self.xc()
        self.table.blockSignals(True)
        for r, el in enumerate(self.elements):
            path = pseudos.gpaw_setup_file(el, xc, dirs)
            exact = path is not None and os.path.basename(path).split(".")[1] == xc
            if path is None:
                item = _status_item(f"✗ no {xc} dataset", t.danger)
            elif not exact:
                # only the PBE file is distributed: gpaw needs an XC specific one
                item = _status_item(f"✗ no {xc} dataset (only {os.path.basename(path)})", t.danger)
            else:
                item = _status_item(f"✓ {os.path.basename(path)}", t.success, path)
            self.table.setItem(r, 1, item)
        self.table.blockSignals(False)
        self.on_change()

    def missing_exact(self):
        dirs = self._dirs()
        xc = self.xc()
        out = []
        for el in self.elements:
            path = pseudos.gpaw_setup_file(el, xc, dirs)
            if path is None or os.path.basename(path).split(".")[1] != xc:
                out.append(el)
        return out

    def download_setups(self):
        destination = os.path.expanduser(self.setup_dir.text()) or os.path.join(pseudos.cache_dir(), "gpaw")

        def done(path):
            self.setup_dir.setText(path)
            self.worker.say(f"Datasets installed in {path}", "success")
            self.refresh()
        self.worker.run(lambda: pseudos.download_gpaw_setups(destination), done,
                        "Downloading the GPAW datasets (about 30 MB)…")

    def options(self):
        magmoms = {}
        for r, el in enumerate(self.elements):
            try:
                magmoms[el] = float(self.table.item(r, 2).text() or 0)
            except ValueError:
                raise ValueError(f"Invalid magnetic moment for {el}") from None
        generate = tuple(self.missing_exact()) if self.generate.isChecked() else ()
        return gpaw_input.GPAWOptions(setup_dir=os.path.expanduser(self.setup_dir.text()), magmoms=magmoms,
                                      generate=generate)

    def state(self):
        opts = self.options()
        return {"setup_dir": self.setup_dir.text(), "generate": self.generate.isChecked(), "magmoms": opts.magmoms}


class GpawDialog(InputDialog):
    settings_key = "inputs/gpaw"

    def run_task(self):
        return "gpaw"

    def __init__(self, frame, directory, parent=None):
        super().__init__("GPAW script", frame, directory, parent)
        values = gpaw_input.default_values()
        for sec, d in self.state.get("values", {}).items():
            if sec in values:
                values[sec].update({k: v for k, v in d.items() if k in values[sec]})
        self.calc_page = FieldsPage("Calculator", "GPAW calculator: mode, functional, occupations, spin and "
                                    "convergence.", gpaw_input.CALC_FIELDS, values["Calculator"], self.changed)
        self.task_page = FieldsPage("Task", "Single point, relaxation (ASE optimizers) or molecular dynamics "
                                    "(ASE integrators).", gpaw_input.TASK_FIELDS, values["Task"], self.changed)
        self.add_page("Calculator", self.calc_page)
        self.add_page("Task", self.task_page)
        elements = list(dict.fromkeys(frame.elements.tolist()))
        self.setups_page = GpawSetupsPage(elements, self.state.get("setups", {}),
                                          lambda: self.calc_page.widgets["xc"].currentText(), self.changed)
        self.calc_page.widgets["xc"].currentTextChanged.connect(self.setups_page.refresh)
        self.add_page("PAW datasets", self.setups_page)
        self.magnetism_page = MagnetismPage(
            frame, self.state.get("magnetism", {}), self.changed,
            lambda: gpaw_input.build_cell(self.frame, self.structure_page.options()),
            lambda: self.calc_page.values()["charge"],
            code_note="GPAW: per-atom moments are written in the structure file (initial_magmoms) and used "
                      "with 'Spin polarized'.")
        self.add_page("Magnetism & charges", self.magnetism_page)
        self.structure_page = StructurePage(frame, default_structure(frame, self.state), self.changed,
                                            description="Cell and positions written to the structure file read by the "
                                                        "script.", units=("angstrom",),
                                            fix_text="Fix the selected atoms (FixAtoms)")
        self.add_page("Cell & positions", self.structure_page)
        self.kpoints_page = KPointsPage(default_kpoints(frame, self.state), self.changed,
                                        description="kpts of the GPAW calculator.")
        self.add_page("k-points", self.kpoints_page)
        self.exec_page = ExecutionPage(
            "python", self.state.get("execution", {}), self.changed,
            "Run the GPAW script from pySNOW with a Python interpreter that has GPAW (environments are detected "
            "automatically): the steps of the relaxation/MD are shown while gpaw.txt is written. Stop ends the "
            "optimizer or the dynamics cleanly (the final structure is still written). Several MPI processes need "
            "a GPAW compiled with MPI.", check=lambda exe: _python_problem(exe, "gpaw"), require=("gpaw",))
        self.add_page("Run in pySNOW", self.exec_page)
        _run_button(self, "Write the script and the structure in the run directory, run it and follow GPAW live")
        self.add_preview_page()
        self.finish_setup()

    def values(self):
        return {"Calculator": self.calc_page.values(), "Task": self.task_page.values()}

    def update_pages(self):
        self.structure_page.update_info()
        cell, _, periodic = gpaw_input.build_cell(self.frame, self.structure_page.options())
        self.kpoints_page.update_result(cell, self.frame.n_atoms, periodic)

    def options(self):
        options = self.setups_page.options()
        initial = self.magnetism_page.initial()
        options.site_moments = None if initial is None else initial.moments
        return options

    def generate(self):
        values = self.values()
        structure = self.structure_page.options()
        options = self.options()
        script = gpaw_input.script(self.frame, values, structure, self.kpoints_page.kpoints(), options)
        moments = options.site_moments if gpaw_input.uses_site_moments(values, options) else None
        return {values["Task"]["script_file"]: script,
                values["Task"]["structure_file"]: gpaw_input.structure_xyz(self.frame, structure, moments)}

    def run_live(self):
        from snow.gui.core.gpaw_output import read_gpaw_output
        from snow.gui.core.runners import STOP_FILE, LiveOutput, with_mpi
        try:
            values = self.values()
            structure = self.structure_page.options()
            options = self.options()
            options.stop_file = STOP_FILE
            script = gpaw_input.script(self.frame, values, structure, self.kpoints_page.kpoints(), options)
            moments = options.site_moments if gpaw_input.uses_site_moments(values, options) else None
            files = {values["Task"]["script_file"]: script,
                     values["Task"]["structure_file"]: gpaw_input.structure_xyz(self.frame, structure, moments)}
            exe = self.exec_page.validated()
            argv, env = with_mpi(exe, [exe.path, "-u", values["Task"]["script_file"]], self.exec_page.ranks.value(),
                                 self.exec_page.threads.value(), gpaw=True)
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        self.write_files(directory, files)
        self.save_state()
        txt = values["Calculator"]["txt"] or "gpaw.txt"
        self.run_request = {"directory": directory, "argv": argv, "env": env, "code": "GPAW",
                            "run": LiveOutput(os.path.join(directory, txt), read_gpaw_output, "GPAW", "gpaw-out")}
        task = values["Task"]
        kind = task.get("task", "")
        self.run_request["run"].expected_steps = (1 if kind == "single point" else task.get("max_steps")
                                                  if kind.startswith("relax") else task.get("md_steps"))
        self.accept()

    def warnings(self):
        out = []
        missing = self.setups_page.missing_exact()
        if missing and not self.setups_page.generate.isChecked():
            out.append(f"No {self.values()['Calculator']['xc']} PAW dataset for {', '.join(missing)}.")
        calc = self.values()["Calculator"]
        magmoms = self.setups_page.options().magmoms or {}
        species = np.array([magmoms.get(el, 0.0) for el in self.frame.elements])
        out += magnetism_warnings(self.frame, self.magnetism_page, calc["spinpol"], calc["charge"],
                                  "check 'Spin polarized' (Calculator page)", species)
        return out

    def collect_state(self):
        return {"values": self.values(), "setups": self.setups_page.state(), "magnetism": self.magnetism_page.state(),
                "execution": self.exec_page.state(),
                "structure": asdict(self.structure_page.options()), "kpoints": asdict(self.kpoints_page.kpoints())}


__all__ = ["SiestaDialog", "LammpsDialog", "GpawDialog"]
