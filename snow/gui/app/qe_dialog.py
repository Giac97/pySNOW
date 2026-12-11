"""Dialog generating a Quantum ESPRESSO pw.x input file from the configuration shown in the viewport."""

import copy
import json
import os
import re
import sys
from dataclasses import asdict

import numpy as np

from PySide6.QtCore import QSettings, Qt, QThreadPool, QTimer
from PySide6.QtGui import QBrush, QColor, QFontDatabase
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox,
                               QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.input_widgets import FieldsPage, KPointsPage, StructurePage, Task, default_structure, page_frame
from snow.gui.app.execution_page import ExecutionPage
from snow.gui.app.magnetism_page import MagnetismPage
from snow.gui.app.qe_tools import (AutoSetupPage, CostPanel, DiffHighlighter, FocusHelp, HelpPane, RestartPage,
                                   SymmetryBox, key_tooltip)
from snow.gui.core import pseudos, qe, qe_cost, qe_defaults, qe_help, qe_restart, symmetry
from html import escape as html_escape

PAGES = ["CONTROL", "SYSTEM", "ELECTRONS", "IONS", "CELL", "ATOMIC_SPECIES", "MAGNETISM", "STRUCTURE", "K_POINTS",
         "CARDS", "CHECKS", "AUTO", "RESTART", "RUN", "PREVIEW"]
TITLES = {"CONTROL": "&CONTROL", "SYSTEM": "&SYSTEM", "ELECTRONS": "&ELECTRONS", "IONS": "&IONS", "CELL": "&CELL",
          "ATOMIC_SPECIES": "ATOMIC_SPECIES", "MAGNETISM": "Magnetism & charges",
          "STRUCTURE": "CELL & POSITIONS", "K_POINTS": "K_POINTS", "RUN": "Run in pySNOW",
          "PREVIEW": "Preview & save", "CARDS": "Extra cards", "CHECKS": "Checks", "AUTO": "Auto-setup",
          "RESTART": "Restart & continue"}
DESCRIPTIONS = {
    "CONTROL": "Type of calculation, files and convergence of the ionic steps.",
    "SYSTEM": "Cutoffs, occupations, spin and corrections. ibrav = 0, nat and ntyp are set automatically.",
    "ELECTRONS": "Self-consistency: convergence threshold, mixing and diagonalization.",
    "IONS": "Ionic dynamics — written only for relax, md, vc-relax and vc-md calculations.",
    "CELL": "Cell dynamics — written only for vc-relax and vc-md calculations.",
    "ATOMIC_SPECIES": "Masses and pseudopotential files of the elements in the structure.",
    "MAGNETISM": "Initial moments and charges of every atom (species are split by their values, e.g. Fe1, Fe2).",
    "STRUCTURE": "CELL_PARAMETERS and ATOMIC_POSITIONS of the configuration currently shown.",
    "K_POINTS": "Brillouin zone sampling: Γ only, or a Monkhorst-Pack grid set by hand or from a spacing/density.",
    "RUN": "Run pw.x from pySNOW and follow the relaxation/MD steps and the SCF convergence live.",
    "PREVIEW": "The generated pw.x input. Save it, or copy it to the clipboard.",
    "CARDS": "Cards written after K_POINTS, as they are (e.g. HUBBARD of QE ≥ 7.1, OCCUPATIONS, CONSTRAINTS).",
    "CHECKS": "Consistency of the pseudopotentials with the input and the planned calculation: functionals, "
              "cutoffs, types, spin-orbit, semicore states. Errors make pw.x (or the post-processing) fail.",
    "AUTO": "Settings proposed from the structure: metal or insulator, slab, molecule, magnetism, dispersion, "
            "Hubbard U, convergence and mixing. Each suggestion is explained (select it); the checked ones are "
            "applied to the other pages by 'Apply selected'.",
    "RESTART": "Continue a run stopped cleanly (max_seconds, Stop) with restart_mode = 'restart', start a new run "
               "from the last geometry of a previous one (also of a crashed relaxation), reuse its charge density "
               "or wavefunctions, or chain a relaxation with an scf run on the final structure.",
}
SETTINGS_KEY = "qe/state"
LAST_INPUT_KEY = "qe/last_input"
_DOC_DOWNLOAD_TRIED = []       # once per session


def default_pseudo_dir():
    for path in (os.environ.get("ESPRESSO_PSEUDO", ""), os.path.expanduser("~/espresso/pseudo"),
                 os.path.expanduser("~/pseudo")):
        if path and os.path.isdir(path):
            return path
    return "./pseudo"


class NamelistPage(FieldsPage):
    """One pw.x namelist, with the documentation of every key (tooltips and the '?' help pane)."""

    def __init__(self, name, values, extra, on_change):
        super().__init__(TITLES[name], DESCRIPTIONS[name], qe.NAMELISTS[name], values, on_change, extra=extra,
                         extra_placeholder="e.g.  edir = 3\n      dipfield = .true.")
        self.name = name
        self.help = HelpPane()
        self.layout().addWidget(self.help)
        self._focus = FocusHelp(self.help, self)
        for f in self.fields:
            self._focus.watch(self.widgets[f.name], f.name)
        if self.extra is not None:
            self.extra.cursorPositionChanged.connect(self._extra_help)
        self.refresh_help()
        self.help.browser.setHtml(f"<p style='color:gray'>Click a field (or a line of the additional lines) to read "
                                  f"its documentation; type any key of &amp;{name} above.</p>")

    def refresh_help(self):
        """Tooltips from the pw.x documentation (again after it has been downloaded)."""
        for f in self.fields:
            self.widgets[f.name].setToolTip(key_tooltip(f.name, f.tooltip))
        self.help.refresh_keys()

    def _extra_help(self):
        m = re.match(r"\s*([A-Za-z_]\w*)", self.extra.textCursor().block().text())
        if m:
            self.help.show_key(m.group(1))


class SpeciesPage(QWidget):
    COLUMNS = ["Element", "Mass", "Pseudopotential", "Type", "XC", "Cutoffs (Ry)", "Status", "Start. mag."]
    C_EL, C_MASS, C_PP, C_TYPE, C_XC, C_CUT, C_STATUS, C_MAG = range(8)

    def __init__(self, species, pseudo_dir_getter, on_change, on_cutoffs):
        super().__init__()
        self.pseudo_dir = pseudo_dir_getter      # resolved pseudo_dir (absolute path)
        self.on_change = on_change
        self.on_cutoffs = on_cutoffs             # callback(ecutwfc, ecutrho)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self._tasks = []
        self._candidates = {}                    # element -> {filename: Candidate}
        page, layout = page_frame(TITLES["ATOMIC_SPECIES"], DESCRIPTIONS["ATOMIC_SPECIES"])
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        choose = QHBoxLayout()
        self.library = QComboBox()
        self.library.addItems(list(pseudos.LIBRARIES))
        self.functional = QComboBox()
        self.ptype = QComboBox()
        for label, w in (("Library", self.library), ("Functional", self.functional), ("Type", self.ptype)):
            caption = QLabel(label)
            caption.setProperty("muted", True)
            choose.addWidget(caption)
            choose.addWidget(w, 1 if w is self.library else 0)
        layout.addLayout(choose)
        self.library_info = QLabel()
        self.library_info.setProperty("muted", True)
        self.library_info.setWordWrap(True)
        layout.addWidget(self.library_info)

        actions = QHBoxLayout()
        self.search_button = QPushButton("Search online")
        self.search_button.setIcon(icons.icon("refresh"))
        self.search_button.setToolTip("List the files of the chosen library, functional and type for every element")
        self.search_button.clicked.connect(self.search_online)
        self.download_button = QPushButton("Download missing")
        self.download_button.setIcon(icons.icon("load"))
        self.download_button.setToolTip("Download the selected files that are not in pseudo_dir yet")
        self.download_button.clicked.connect(self.download_missing)
        local = QPushButton("Use local files")
        local.setIcon(icons.icon("open"))
        local.setToolTip("Select files already present in pseudo_dir")
        local.clicked.connect(self.use_local)
        cutoffs = QPushButton("Suggest cutoffs")
        cutoffs.setToolTip("Set ecutwfc and ecutrho of &SYSTEM from the suggestions of the pseudopotentials")
        cutoffs.clicked.connect(self.suggest_cutoffs)
        for b in (self.search_button, self.download_button, local, cutoffs):
            actions.addWidget(b)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.table = QTableWidget(len(species), len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.horizontalHeader().setSectionResizeMode(self.C_PP, QHeaderView.Stretch)
        for c in (self.C_EL, self.C_MASS, self.C_TYPE, self.C_XC, self.C_CUT, self.C_STATUS, self.C_MAG):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.table.setAlternatingRowColors(True)
        self.combos = []
        for r, sp in enumerate(species):
            item = QTableWidgetItem(sp.element)
            item.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(r, self.C_EL, item)
            self.table.setItem(r, self.C_MASS, QTableWidgetItem(f"{sp.mass:.4f}"))
            combo = QComboBox()
            combo.setEditable(True)
            combo.setInsertPolicy(QComboBox.NoInsert)
            combo.setEditText(sp.pseudo)
            combo.setMinimumWidth(240)
            combo.currentTextChanged.connect(lambda _text, row=r: self._row_changed(row))
            # online entries show a note in their label: keep only the file name (item data)
            combo.activated.connect(lambda i, c=combo: c.setEditText(c.itemData(i) or c.itemText(i)))
            self.table.setCellWidget(r, self.C_PP, combo)
            self.combos.append(combo)
            for c in (self.C_TYPE, self.C_XC, self.C_CUT, self.C_STATUS):
                cell = QTableWidgetItem("")
                cell.setFlags(Qt.ItemIsEnabled)
                self.table.setItem(r, c, cell)
            self.table.setItem(r, self.C_MAG, QTableWidgetItem(f"{sp.magnetization:g}"))
        self.table.itemChanged.connect(lambda *_: on_change())
        layout.addWidget(self.table, 1)

        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        note = QLabel("Files are downloaded into pseudo_dir (&CONTROL). The starting magnetization is used with "
                      "nspin = 2. Downloads are cached in ~/.cache/snow/pseudos.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        layout.addWidget(note)

        self.library.currentTextChanged.connect(self._library_changed)
        self._library_changed(self.library.currentText())
        self.refresh_rows()

    # --- library choice ------------------------------------------------------------------------

    def _library_changed(self, name):
        lib = pseudos.LIBRARIES[name]
        for combo, items in ((self.functional, lib.functionals), (self.ptype, lib.types)):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(list(items))
            if current in items:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        self.library_info.setText(lib.description)

    def set_choice(self, library, functional, ptype):
        if library in pseudos.LIBRARIES:
            self.library.setCurrentText(library)
        self.functional.setCurrentText(functional)
        self.ptype.setCurrentText(ptype)

    def choice(self):
        return self.library.currentText(), self.functional.currentText(), self.ptype.currentText()

    # --- rows ----------------------------------------------------------------------------------

    def _element(self, row):
        return self.table.item(row, self.C_EL).text()

    def _set_cell(self, row, col, text, color=None, tip=""):
        self.table.blockSignals(True)
        item = self.table.item(row, col)
        item.setText(text)
        item.setToolTip(tip)
        item.setForeground(QBrush(QColor(color)) if color else QBrush())
        self.table.blockSignals(False)

    def row_info(self, row):
        """(status, UPFInfo or Candidate) of the file chosen for a row."""
        name = self.combos[row].currentText().strip()
        path = os.path.join(self.pseudo_dir(), name)
        if name and os.path.isfile(path):
            return "local", pseudos.upf_info(path)
        cand = self._candidates.get(self._element(row), {}).get(name)
        if cand is not None:
            return "online", cand
        return "missing", None

    def _row_changed(self, row):
        t = theme.current()
        status, info = self.row_info(row)
        if info is not None:
            cut = "" if not info.ecutwfc else f"{info.ecutwfc:.0f} / {info.ecutrho:.0f}" if info.ecutrho \
                else f"{info.ecutwfc:.0f}"
            self._set_cell(row, self.C_TYPE, info.pseudo_type)
            self._set_cell(row, self.C_XC, info.functional)
            self._set_cell(row, self.C_CUT, cut)
        else:
            for c in (self.C_TYPE, self.C_XC, self.C_CUT):
                self._set_cell(row, c, "")
        text, color, tip = {
            "local": ("✓ in pseudo_dir", t.success, "The file is in pseudo_dir"),
            "online": ("⇣ online", t.accent, "Available online: use 'Download missing'"),
            "missing": ("✗ missing", t.danger, "Not in pseudo_dir: search online or choose another file"),
        }[status]
        if status == "local" and info.element and info.element.strip().lower() != self._element(row).lower():
            text, color, tip = "⚠ wrong element", t.danger, f"The file is a pseudopotential for {info.element}"
        self._set_cell(row, self.C_STATUS, text, color, tip)
        self._check_consistency()
        self.on_change()

    def refresh_rows(self):
        for row, combo in enumerate(self.combos):
            el = self._element(row)
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            for name in pseudos.local_files(self.pseudo_dir(), el):
                combo.addItem(icons.icon("check", color=theme.current().success), name)
            for name, cand in self._candidates.get(el, {}).items():
                if combo.findText(name) < 0:
                    combo.addItem(icons.icon("load", color=theme.current().accent),
                                  name + (f"  ({cand.note})" if cand.note else ""), name)
            combo.setEditText(current)
            combo.lineEdit().setCursorPosition(0)  # show the beginning (element) of long file names
            combo.setToolTip(current)
            combo.blockSignals(False)
            self._row_changed(row)

    def _check_consistency(self):
        functionals = set()
        for row in range(len(self.combos)):
            _, info = self.row_info(row)
            if info is not None and info.functional:
                functionals.add(info.functional)
        warning = "⚠ The pseudopotentials use different functionals"
        if len(functionals) > 1:
            self.message.setText(f"{warning}: {', '.join(sorted(functionals))}. pw.x stops unless input_dft is set.")
            theme.set_status(self.message, "danger")
        elif self.message.text().startswith(warning):  # only clear our own warning
            self.message.setText("")

    # --- actions -------------------------------------------------------------------------------

    def _run(self, func, done, busy_text):
        self.message.setText(busy_text)
        theme.set_status(self.message, "muted")
        self.search_button.setEnabled(False)
        self.download_button.setEnabled(False)
        task = Task(func)
        task.signals.done.connect(done)
        task.signals.failed.connect(self._failed)
        self._tasks.append(task)
        self.pool.start(task)

    def _idle(self):
        self.search_button.setEnabled(True)
        self.download_button.setEnabled(True)

    def _failed(self, message):
        self._idle()
        self.message.setText(f"⚠ {message}. Check the network connection, or download the files manually.")
        theme.set_status(self.message, "danger")

    def search_online(self):
        library, functional, ptype = self.choice()
        elements = [self._element(r) for r in range(len(self.combos))]

        def work():
            return {el: pseudos.online_candidates(el, library, functional, ptype) for el in elements}
        self._run(work, self._search_done, f"Searching {library} ({functional}, {ptype})…")

    def _search_done(self, result):
        self._idle()
        missing = []
        for row, combo in enumerate(self.combos):
            el = self._element(row)
            cands = result.get(el, [])
            self._candidates[el] = {c.filename: c for c in cands}
            if cands:
                combo.setEditText(cands[0].filename)
            else:
                missing.append(el)
        self.message.setText("" if not missing else
                             f"⚠ Not available in this library for: {', '.join(missing)}")
        theme.set_status(self.message, "danger" if missing else "")
        self.refresh_rows()

    def download_missing(self):
        todo = [info for row in range(len(self.combos)) for status, info in [self.row_info(row)]
                if status == "online"]
        if not todo:
            self.message.setText("Nothing to download: choose online files first ('Search online').")
            theme.set_status(self.message, "muted")
            return
        destination = self.pseudo_dir()

        def work():
            return [pseudos.download(c, destination) for c in todo]
        self._run(work, self._download_done, f"Downloading {len(todo)} file(s) into {destination}…")

    def missing_elements(self):
        return [self._element(r) for r in range(len(self.combos)) if self.row_info(r)[0] != "local"]

    def auto_fetch(self, done):
        """Search and download the pseudopotentials not in pseudo_dir (current choice of library, functional and
        type), then call done(ok)."""
        library, functional, ptype = self.choice()
        rows = {self._element(r): self.combos[r].currentText().strip() for r in range(len(self.combos))
                if self.row_info(r)[0] != "local"}
        destination = self.pseudo_dir()

        def work():
            os.makedirs(destination, exist_ok=True)
            out = {}
            for el, current in rows.items():
                cands = pseudos.online_candidates(el, library, functional, ptype)
                chosen = next((c for c in cands if c.filename == current), cands[0] if cands else None)
                if chosen is None:
                    raise RuntimeError(f"no {library} {functional} {ptype} pseudopotential for {el}")
                out[el] = os.path.basename(pseudos.download(chosen, destination))
            return out

        def finished(result):
            self._idle()
            for r, combo in enumerate(self.combos):
                if self._element(r) in result:
                    combo.setEditText(result[self._element(r)])
            self.message.setText(f"Downloaded {', '.join(result.values())} into {destination}.")
            theme.set_status(self.message, "success")
            self.refresh_rows()
            done(True)

        def failed(message):
            self._failed(message)
            done(False)
        self.message.setText(f"Getting the missing pseudopotentials ({library}, {functional}, {ptype})…")
        self.search_button.setEnabled(False)
        self.download_button.setEnabled(False)
        task = Task(work)
        task.signals.done.connect(finished)
        task.signals.failed.connect(failed)
        self._tasks.append(task)
        self.pool.start(task)

    def _download_done(self, paths):
        self._idle()
        self.message.setText(f"Downloaded {len(paths)} file(s).")
        theme.set_status(self.message, "success")
        self.refresh_rows()

    def use_local(self):
        for row, combo in enumerate(self.combos):
            files = pseudos.local_files(self.pseudo_dir(), self._element(row))
            if files:
                combo.setEditText(files[0])
        self.refresh_rows()

    def suggest_cutoffs(self):
        infos = [info for row in range(len(self.combos)) for _, info in [self.row_info(row)] if info is not None]
        if not infos:
            self.message.setText("Choose the pseudopotentials first.")
            return
        known = [i for i in infos if i.ecutwfc]
        wfc, rho = pseudos.suggest_cutoffs(infos)
        self.on_cutoffs(wfc, rho)
        self.message.setText(f"ecutwfc = {wfc:.0f} Ry, ecutrho = {rho:.0f} Ry set in &SYSTEM"
                             + ("" if len(known) == len(infos) else
                                " (some files have no suggestion: verify convergence)"))
        theme.set_status(self.message, "success")

    def species(self):
        out = []
        for r in range(self.table.rowCount()):
            try:
                mass = float(self.table.item(r, self.C_MASS).text())
                mag = float(self.table.item(r, self.C_MAG).text() or 0)
            except ValueError:
                raise ValueError(f"ATOMIC_SPECIES: invalid number in row {r + 1}") from None
            out.append(qe.Species(self._element(r), mass, self.combos[r].currentText().strip(), mag))
        return out


class QEInputDialog(QDialog):
    single_pw_run = True        # False in dialogs running their own steps (tasks, workflows, scans)

    def __init__(self, frame, directory, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quantum ESPRESSO input (pw.x)")
        self.resize(1120, 700)
        self.frame = frame
        self._viewport_frame = frame       # the dialog may replace the structure (restart, symmetry tools)
        self.directory = directory
        self._loading = True
        state = self._load_state()
        self._state = state
        self._run_info = None              # previous run of the Restart page
        self._continue_run = None          # run continued with restart_mode = 'restart'
        self._reuse = None                 # {'source': save folder, 'wfc': bool} copied at run time
        self._gap_text = None              # previous output for the metal/insulator check
        self._sym_cache = {}
        self._sym_key = None               # input of the symmetry analysis shown (not redone if unchanged)
        self._calibration = (None, 0)

        values = qe.default_values()
        for nl, d in state.get("values", {}).items():
            if nl in values:
                values[nl].update({k: v for k, v in d.items() if k in values[nl]})
        if "pseudo_dir" not in state.get("values", {}).get("CONTROL", {}):
            values["CONTROL"]["pseudo_dir"] = default_pseudo_dir()
        periodic = frame.box is not None and any(frame.pbc)

        layout = QHBoxLayout(self)
        self.nav = QListWidget()
        self.nav.setFixedWidth(200)
        self.stack = QStackedWidget()
        layout.addWidget(self.nav)
        right = QVBoxLayout()
        right.addWidget(self.stack, 1)
        layout.addLayout(right, 1)

        self.namelists = {}
        for name in ("CONTROL", "SYSTEM", "ELECTRONS", "IONS", "CELL"):
            page = NamelistPage(name, values[name], state.get("extra", {}).get(name, ""), self._changed)
            self.namelists[name] = page
            self._add_page(name, page)

        species = qe.species_from_elements(frame.elements)
        saved_pseudos = state.get("pseudos", {})
        for sp in species:
            sp.pseudo = (saved_pseudos.get(sp.element)
                         or qe.find_pseudo(self._resolve(values["CONTROL"]["pseudo_dir"]), sp.element)
                         or sp.pseudo)
        self.species_page = SpeciesPage(species, self.pseudo_dir, self._changed, self._set_cutoffs)
        self.species_page.set_choice(*state.get("pseudo_choice", ["pslibrary 1.0.0", "PBE", "PAW"]))
        self.namelists["CONTROL"].widgets["pseudo_dir"].editingFinished.connect(self.species_page.refresh_rows)
        self._add_page("ATOMIC_SPECIES", self.species_page)
        self.magnetism_page = MagnetismPage(
            frame, state.get("magnetism", {}), self._changed,
            lambda: qe.build_cell(self.frame, self.structure_page.options()),
            lambda: self.namelists["SYSTEM"].values()["tot_charge"], charges=True,
            code_note="pw.x: atoms with different initial moments or charges become different species (Fe1, Fe2, "
                      "…; at most 10), with starting_magnetization = moment / valence charge of the "
                      "pseudopotential (used with nspin = 2) and starting_charge. The 'Start. mag.' column of "
                      "ATOMIC_SPECIES is used only with the per-element option.")
        self._add_page("MAGNETISM", self.magnetism_page)

        sopts = default_structure(frame, state)
        self.structure_page = StructurePage(frame, sopts, self._changed, TITLES["STRUCTURE"], DESCRIPTIONS["STRUCTURE"],
                                            fix_text="Fix the selected atoms (if_pos = 0 0 0)")
        self.symmetry_box = SymmetryBox(lambda: self.update_symmetry(force=True), self.symmetrize_structure,
                                        lambda: self.reduce_structure("primitive"),
                                        lambda: self.reduce_structure("standard"))
        self.symmetry_box.tolerance.setValue(float(state.get("symmetry_tolerance", 0.01)))
        self.structure_note = QLabel()
        self.structure_note.setWordWrap(True)
        theme.set_status(self.structure_note, "warning")
        self.structure_note.setVisible(False)
        self.structure_page.layout().addWidget(self.structure_note)
        self.structure_page.layout().addWidget(self.symmetry_box)
        self._add_page("STRUCTURE", self.structure_page)

        kp_state = {k: (tuple(v) if isinstance(v, list) else v) for k, v in state.get("kpoints", {}).items()
                    if k in qe.KPoints.__dataclass_fields__}
        kp = qe.KPoints(**kp_state) if kp_state else qe.KPoints(mode="spacing" if periodic else "gamma")
        if not periodic and frame.box is None:
            kp.mode = "gamma"
        self.kpoints_page = KPointsPage(kp, self._changed, TITLES["K_POINTS"], DESCRIPTIONS["K_POINTS"])
        self._add_page("K_POINTS", self.kpoints_page)

        cards, cl = page_frame(TITLES["CARDS"], DESCRIPTIONS["CARDS"])
        self.cards_text = QPlainTextEdit(state.get("cards", ""))
        self.cards_text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.cards_text.setPlaceholderText("HUBBARD {ortho-atomic}\nU Fe-3d 4.0")
        self.cards_text.textChanged.connect(self._changed)
        cl.addWidget(self.cards_text, 1)
        self._add_page("CARDS", cards)
        checks, chl = page_frame(TITLES["CHECKS"], DESCRIPTIONS["CHECKS"])
        self.checks_list = QListWidget()
        self.checks_list.setWordWrap(True)
        chl.addWidget(self.checks_list, 1)
        apply_cut = QPushButton("Apply the suggested cutoffs")
        apply_cut.clicked.connect(self.species_page.suggest_cutoffs)
        chl.addWidget(apply_cut)
        self._add_page("CHECKS", checks)
        self._check_errors = []

        self.auto_page = AutoSetupPage(TITLES["AUTO"], DESCRIPTIONS["AUTO"], self.update_suggestions,
                                       self.apply_suggestions, self._choose_gap_output)
        self._add_page("AUTO", self.auto_page)
        self.restart_page = RestartPage(TITLES["RESTART"], DESCRIPTIONS["RESTART"], {
            "browse": self._browse_run, "browse_file": self._browse_run_file, "inspect": self.inspect_run,
            "continue": self.continue_run, "geometry": self.geometry_from_run, "load": self.load_run_settings,
            "reuse": self._reuse_changed, "revert": self.revert_structure}, state.get("restart", {}))
        self._add_page("RESTART", self.restart_page)

        self.exec_page = ExecutionPage(
            "pw.x", state.get("execution", {}), self._changed,
            "Run pw.x from pySNOW: the input is written in the run directory (pseudo_dir is written as an absolute "
            "path), pw.x is started there and the ionic steps, energies, forces and SCF convergence are shown while "
            "the output is written. Stop creates '<prefix>.EXIT': pw.x stops cleanly, saving its restart data.")
        self.cost_panel = CostPanel(self.apply_layout, self._pools_changed)
        self.cost_panel.pools.setValue(int(state.get("pools", 1)))
        self.exec_page.extra_layout.addWidget(self.cost_panel)
        self._add_page("RUN", self.exec_page)
        self.run_request = None

        preview, pl = page_frame(TITLES["PREVIEW"], DESCRIPTIONS["PREVIEW"])
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        diff_row = QHBoxLayout()
        caption = QLabel("Highlight")
        caption.setProperty("muted", True)
        diff_row.addWidget(caption)
        self.diff_mode = QComboBox()
        for key, text in (("defaults", "keys that differ from the pw.x defaults"),
                          ("last", "differences from the last input run or saved here"),
                          ("file", "differences from a pw.x input file…"), ("none", "nothing")):
            self.diff_mode.addItem(text, key)
        mode = state.get("diff_mode", "defaults")
        self.diff_mode.setCurrentIndex(max(0, self.diff_mode.findData(mode if mode != "file" else "defaults")))
        self.diff_mode.activated.connect(self._diff_mode_changed)
        diff_row.addWidget(self.diff_mode, 1)
        self.diff_legend = QLabel()
        self.diff_legend.setProperty("muted", True)
        diff_row.addWidget(self.diff_legend)
        pl.addLayout(diff_row)
        pl.addWidget(self.text, 1)
        self.diff_missing = QLabel()
        self.diff_missing.setWordWrap(True)
        self.diff_missing.setProperty("muted", True)
        pl.addWidget(self.diff_missing)
        self.cost_line = QLabel()
        self.cost_line.setWordWrap(True)
        self.cost_line.setProperty("muted", True)
        self.cost_line.setToolTip("Estimated size and cost of the run (details on the Run in pySNOW page)")
        pl.addWidget(self.cost_line)
        self.highlighter = DiffHighlighter(self.text.document())
        self._diff_reference = None
        self._diff_reference_name = ""
        self._add_page("PREVIEW", preview)
        self._diff_timer = QTimer(self)
        self._diff_timer.setSingleShot(True)
        self._diff_timer.setInterval(50)
        self._diff_timer.timeout.connect(self.update_diff)
        self.text.textChanged.connect(self._diff_timer.start)
        self._cost_timer = QTimer(self)
        self._cost_timer.setSingleShot(True)
        self._cost_timer.setInterval(250)
        self._cost_timer.timeout.connect(self.update_cost)
        self._sym_timer = QTimer(self)
        self._sym_timer.setSingleShot(True)
        self._sym_timer.setInterval(300)
        self._sym_timer.timeout.connect(self.update_symmetry)

        buttons = QHBoxLayout()
        self.error = QLabel()
        self.error.setWordWrap(True)
        buttons.addWidget(self.error, 1)
        copy = QPushButton("Copy")
        copy.setIcon(icons.icon("copy"))
        copy.clicked.connect(lambda: QApplication.clipboard().setText(self.text.toPlainText()))
        save = QPushButton("Save…")
        save.setIcon(icons.icon("save", color="#ffffff"))
        save.setProperty("accent", True)
        save.clicked.connect(self.save)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        auto = QPushButton("Auto-setup…")
        auto.setToolTip("Settings proposed from the structure (metal/insulator, slab, molecule, magnetism, vdW, U)")
        auto.clicked.connect(lambda: self.show_page(TITLES["AUTO"]))
        buttons.addWidget(auto)
        run = QPushButton("Run in pySNOW")
        run.setIcon(icons.icon("play", color="#ffffff"))
        run.setProperty("accent", True)
        run.setToolTip("Write the input in the run directory, start pw.x and follow the calculation live")
        run.clicked.connect(self.run_live)
        for b in (run, copy, save, close):
            buttons.addWidget(b)
        right.addLayout(buttons)

        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)
        self._loading = False
        self._changed()
        if not self.single_pw_run:
            # dialogs running their own steps: no continuation, reuse, chain or pools
            page = self.restart_page
            for w in (page.continue_button, page.reuse_density, page.reuse_wfc, page.chain):
                w.setEnabled(False)
                w.setToolTip("Only in the pw.x input dialog (Inputs ▸ Quantum ESPRESSO)")
            page.chain.setChecked(False)
            page.set_info = self._limited_restart_info(page.set_info)
            self.cost_panel.pools.setValue(1)
            self.cost_panel.pools.setEnabled(False)
            self.cost_panel.pools.setToolTip("The steps of this dialog run without k-point pools")
        self._start_background()
        self.update_suggestions()
        self._fill_recent_runs()

    @staticmethod
    def _limited_restart_info(set_info):
        def wrapped(info):
            set_info(info)
            page = set_info.__self__
            for w in (page.continue_button, page.reuse_density, page.reuse_wfc):
                w.setEnabled(False)
        return wrapped

    def _resolve(self, path):
        """pseudo_dir as an absolute path; relative paths refer to the directory of the input file."""
        path = os.path.expanduser(path)
        return path if os.path.isabs(path) else os.path.normpath(os.path.join(self.directory, path))

    def pseudo_dir(self):
        return self._resolve(self.namelists["CONTROL"].widgets["pseudo_dir"].text())

    def _set_cutoffs(self, wfc, rho):
        self.namelists["SYSTEM"].widgets["ecutwfc"].setText(f"{wfc:g}")
        self.namelists["SYSTEM"].widgets["ecutrho"].setText(f"{rho:g}")

    def _add_page(self, name, widget):
        item = QListWidgetItem(TITLES[name])
        item.setToolTip(DESCRIPTIONS[name])
        self.nav.addItem(item)
        self.stack.addWidget(widget)

    # --- state ---------------------------------------------------------------------------------

    def _load_state(self):
        try:
            return json.loads(QSettings("pySNOW", "snow-gui").value(SETTINGS_KEY, "{}"))
        except (TypeError, ValueError):
            return {}

    def _save_state(self):
        try:
            state = {"values": self.values(), "extra": self.extra(),
                     "pseudos": {sp.element: sp.pseudo for sp in self.species_page.species()},
                     "pseudo_choice": list(self.species_page.choice()),
                     "structure": asdict(self.structure_page.options()), "kpoints": asdict(self.kpoints_page.kpoints()),
                     "magnetism": self.magnetism_page.state(), "execution": self.exec_page.state(),
                     "cards": self.cards_text.toPlainText(), "pools": self.cost_panel.pools.value(),
                     "diff_mode": self.diff_mode.currentData(),
                     "symmetry_tolerance": self.symmetry_box.tolerance.value(),
                     "restart": {"chain": self.restart_page.chain.isChecked()}}
            QSettings("pySNOW", "snow-gui").setValue(SETTINGS_KEY, json.dumps(state))
        except ValueError:
            pass

    def values(self):
        return {name: page.values() for name, page in self.namelists.items()}

    def extra(self):
        out = {name: page.extra_text() for name, page in self.namelists.items()}
        out["CARDS"] = self.cards_text.toPlainText()
        return out

    def check_tasks(self):
        """Programs run after pw.x whose pseudopotential requirements are checked (see pseudos.TASK_REQUIREMENTS);
        overridden by the task dialogs."""
        return ()

    def _update_checks(self, values):
        from snow.build.magnetism import nominal_valence
        infos = {}
        for row in range(len(self.species_page.combos)):
            status, info = self.species_page.row_info(row)
            infos[self.species_page._element(row)] = info if status == "local" else None
        checks = pseudos.pseudo_checks(infos, values, self.check_tasks(),
                                       {el: nominal_valence(el) for el in infos})
        t = theme.current()
        self.checks_list.clear()
        icon = {"error": ("close", t.danger), "warning": ("warning", t.warning), "info": ("check", t.muted)}
        for level, text in checks:
            item = QListWidgetItem(icons.icon(icon[level][0], color=icon[level][1]), text)
            self.checks_list.addItem(item)
        if not checks:
            self.checks_list.addItem(QListWidgetItem(icons.icon("check", color=t.success),
                                                     "Pseudopotentials consistent with the input"))
        self._check_errors = [text for level, text in checks if level == "error"]
        n_bad = sum(level in ("error", "warning") for level, _ in checks)
        row = next((i for i in range(self.nav.count()) if self.nav.item(i).text().startswith(TITLES["CHECKS"])),
                   None)
        if row is not None:
            item = self.nav.item(row)
            item.setText(TITLES["CHECKS"] + (f"  ({n_bad})" if n_bad else "  ✓"))
            item.setForeground(QBrush(QColor(t.danger if self._check_errors else t.warning if n_bad
                                             else t.success)))

    # --- generation ----------------------------------------------------------------------------

    def _changed(self, *args):
        if self._loading:
            return
        t = theme.current()
        try:
            values = self.values()
        except ValueError as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        fixes = qe.dynamics_corrections(values)
        if fixes:   # e.g. ion_dynamics = 'langevin' left over from an MD when switching to a relaxation
            for (namelist, key), value in fixes.items():
                combo = self.namelists[namelist].widgets[key]
                combo.blockSignals(True)
                combo.setCurrentText(value)
                combo.blockSignals(False)
            values = self.values()
        calc = values["CONTROL"]["calculation"]
        for row, name in enumerate(PAGES):
            if name in ("IONS", "CELL"):
                active = qe.namelist_active(name, values)
                self.namelists[name].set_active(active, f"calculation = '{calc}'")
                self.nav.item(row).setForeground(QBrush(QColor(t.muted)) if not active else QBrush())
        self.structure_page.update_info()
        cell, _, periodic = qe.build_cell(self.frame, self.structure_page.options())
        self.kpoints_page.update_result(cell, self.frame.n_atoms, periodic)
        try:
            initial = self.initial()
            text = qe.pw_input(self.frame, values, self.species_page.species(), self.structure_page.options(),
                               self.kpoints_page.kpoints(), self.extra(), initial)
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        self.text.setPlainText(text)
        self._update_checks(values)
        self.exec_page.set_run_label(self.run_label(), self.directory)
        warnings = self._warnings(values) + self._magnetism_warnings(values, initial)
        self.error.setText(" ".join(warnings))
        theme.set_status(self.error, "warning" if warnings else "muted")
        self._cost_timer.start()
        self._sym_timer.start()

    def _fetch_missing(self):
        """True if all pseudopotentials are in pseudo_dir; otherwise download them and run again when done."""
        missing = self.species_page.missing_elements()
        if not missing:
            self._fetch_tried = False
            return True
        if getattr(self, "_fetch_tried", False):
            self.error.setText(f"⚠ Pseudopotentials missing for {', '.join(missing)}: choose files in "
                               "ATOMIC_SPECIES (or another library)")
            theme.set_status(self.error, "danger")
            self._fetch_tried = False
            return False
        self._fetch_tried = True
        self.error.setText(f"Downloading the pseudopotentials of {', '.join(missing)}; the run starts when done…")
        theme.set_status(self.error, "muted")
        self.species_page.auto_fetch(lambda ok: self.run_live() if ok else self._fetch_failed())
        return False

    def _fetch_failed(self):
        self._fetch_tried = False
        self.error.setText("⚠ Could not download the pseudopotentials: see ATOMIC_SPECIES")
        theme.set_status(self.error, "danger")

    def run_label(self):
        from snow.gui.app.input_widgets import frame_formula
        try:
            calc = self.namelists["CONTROL"].values()["calculation"]
        except Exception:
            calc = ""
        return "_".join(p for p in (frame_formula(self.frame.elements), calc) if p)

    def initial(self):
        """Per-atom initial moments and charges, with the valence charges of the chosen pseudopotentials."""
        initial = self.magnetism_page.initial()
        if initial is not None:
            for row in range(len(self.species_page.combos)):
                _, info = self.species_page.row_info(row)
                zv = getattr(info, "z_valence", None)
                if zv and zv == zv:      # not NaN
                    initial.z_valence[self.species_page._element(row)] = float(zv)
        return initial

    def _magnetism_warnings(self, values, initial):
        from snow.build.magnetism import electron_parity_note, nominal_valence
        out = []
        polarized = int(values["SYSTEM"]["nspin"]) == 2
        if initial is not None:
            moments = initial.moments
            unknown = sorted({el for el in self.frame.elements.tolist() if el not in initial.z_valence})
            if initial.has_moments() and polarized and unknown:
                out.append("Valence charge assumed for " + ", ".join(f"{el} ({nominal_valence(el):g})"
                                                                     for el in unknown)
                           + ": choose local pseudopotentials for exact starting_magnetization.")
        else:
            by_element = {sp.element: sp.magnetization for sp in self.species_page.species()}
            moments = np.array([by_element.get(el, 0.0) for el in self.frame.elements])
        if moments is not None and np.any(np.abs(moments) > 1e-6) and not polarized:
            out.append("Initial moments are not used: set nspin = 2 in &SYSTEM.")
        note = electron_parity_note(self.frame.elements, values["SYSTEM"]["tot_charge"],
                                    moments if polarized else None)
        if note:
            out.append(note)
        out += [f"Magnetism: {w}" for w in self.magnetism_page.warnings_text]
        return out

    def _warnings(self, values):
        out = []
        pseudo_dir = self.pseudo_dir()
        if os.path.isdir(pseudo_dir):
            missing = [sp.pseudo for sp in self.species_page.species()
                       if not os.path.exists(os.path.join(pseudo_dir, sp.pseudo))]
            if missing:
                out.append(f"Not found in pseudo_dir: {', '.join(missing)}.")
        sysv = values["SYSTEM"]
        if sysv["ecutrho"] and sysv["ecutrho"] < 4 * sysv["ecutwfc"]:
            out.append("ecutrho should be at least 4 × ecutwfc.")
        if self.structure_page.options().cell_mode == "vacuum" and sysv["assume_isolated"] == "none" \
                and abs(sysv["tot_charge"]) > 0:
            out.append("Charged isolated system: consider assume_isolated.")
        return out

    # --- navigation and generic setters ---------------------------------------------------------

    def show_page(self, title):
        for i in range(self.nav.count()):
            if self.nav.item(i).text().startswith(title):
                self.nav.setCurrentRow(i)
                return

    def set_key(self, namelist, key, value):
        """Set a namelist key: its widget if the page has one, else a free line of the page (None removes it)."""
        page = self.namelists.get(namelist)
        if page is None:
            return
        field = next((f for f in page.fields if f.name == key), None)
        w = page.widgets.get(key)
        if field is not None and value is not None:
            if field.kind == "bool":
                w.setChecked(bool(value))
                return
            if field.kind == "choice":
                if str(value) in [str(c) for c in field.choices]:
                    w.setCurrentText(str(value))
                    if page.extra is not None and key in qe.extra_keys(page.extra_text()):
                        page.extra.setPlainText(qe.set_extra_key(page.extra_text(), key, None))
                    return
            elif field.kind == "int":
                w.setValue(int(value))
                return
            elif field.kind == "float":
                w.setText(f"{float(value):g}")
                return
            else:
                w.setText(str(value))
                return
        if field is not None and value is None:
            if field.kind == "choice":
                w.setCurrentText(str(field.code_default if field.code_default is not None else field.default))
            return
        if page.extra is not None:
            page.extra.setPlainText(qe.set_extra_key(page.extra_text(), key, value))

    def set_kpoints(self, settings):
        """Set the K_POINTS page from {mode, grid, shift, spacing, two_pi, ...} (fields of qe.KPoints)."""
        kp = self.kpoints_page
        mode = settings.get("mode")
        if mode == "automatic" and "grid" in settings:
            for spin, n in zip(kp.grid, settings["grid"]):
                spin.setValue(int(n))
        if "shift" in settings:
            for box, s in zip(kp.shift, settings["shift"]):
                box.setChecked(bool(s))
        if "spacing" in settings:
            kp.spacing.setValue(float(settings["spacing"]))
        if "two_pi" in settings:
            kp.two_pi.setChecked(bool(settings["two_pi"]))
        if mode:
            index = kp.mode.findData(mode)
            if index >= 0:
                kp.mode.setCurrentIndex(index)

    def atom_labels(self):
        """Species label of every atom as written in the input (types split by initial moments/charges)."""
        try:
            initial = self.initial()
            if initial is not None and (initial.has_moments() or initial.has_charges()):
                _types, labels = qe.site_types(self.frame.elements, self.species_page.species(), initial)
                return list(labels)
        except Exception:
            pass
        return list(self.frame.elements)

    def _pseudo_infos(self):
        infos = {}
        for row in range(len(self.species_page.combos)):
            status, info = self.species_page.row_info(row)
            infos[self.species_page._element(row)] = info if status == "local" else None
        return infos

    # --- background work: documentation, calibration -----------------------------------------------

    def _start_background(self):
        from snow.gui.app.execution_page import default_runs_root
        roots = [self.exec_page.directory.text().strip(), default_runs_root(), self.directory]

        def calibrate():
            return qe_cost.calibrate(qe_cost.find_outputs(roots))
        task = Task(calibrate)
        task.signals.done.connect(self._calibrated)
        self.species_page._tasks.append(task)
        self.species_page.pool.start(task)
        if not qe_help.have_full_doc() and not _DOC_DOWNLOAD_TRIED and not os.environ.get("SNOW_OFFLINE"):
            _DOC_DOWNLOAD_TRIED.append(True)
            doc_task = Task(qe_help.download)
            doc_task.signals.done.connect(self._doc_downloaded)
            self.species_page._tasks.append(doc_task)
            self.species_page.pool.start(doc_task)

    def _calibrated(self, result):
        try:
            self._calibration = result
            self.update_cost()
        except RuntimeError:          # closed meanwhile
            pass

    def _doc_downloaded(self, path):
        try:
            qe_help.load(reload=True)
            for page in self.namelists.values():
                page.refresh_help()
            self.update_diff()
        except RuntimeError:
            pass

    # --- cost estimate ----------------------------------------------------------------------------

    def _symmetry_ops(self, cell, pos, labels):
        """(rotations, fft_fact) pw.x will use (cached), or (None, (1, 1, 1)) if not analyzed."""
        if len(pos) > 400:
            return None, (1, 1, 1)
        key = ("pw", np.asarray(cell).round(8).tobytes(), np.asarray(pos).round(6).tobytes(), tuple(labels))
        if key not in self._sym_cache:
            try:
                rots, trans = symmetry.pw_operations(cell, pos, labels)
                fact = symmetry._fft_fact(trans)
                self._sym_cache[key] = (rots, fact)
            except Exception:
                self._sym_cache[key] = (None, (1, 1, 1))
            if len(self._sym_cache) > 20:
                self._sym_cache.pop(next(iter(self._sym_cache)))
        return self._sym_cache[key]

    def cost_estimate(self):
        values = self.values()
        options = self.structure_page.options()
        cell, pos, periodic = qe.build_cell(self.frame, options)
        kp = self.kpoints_page.kpoints()
        mode, grid = kp.resolve(cell, self.frame.n_atoms, periodic)
        infos = self._pseudo_infos()
        labels = self.atom_labels()
        extra = qe.extra_keys(self.namelists["SYSTEM"].extra_text())
        nosym = qe_help.parse_value(extra.get("nosym", ".false.")) is True
        noinv = qe_help.parse_value(extra.get("noinv", ".false.")) is True
        rotations, fact = self._symmetry_ops(cell, pos, labels) if mode != "gamma" else (None, (1, 1, 1))
        if nosym:
            rotations = np.eye(3, dtype=int)[None]
        spw, n_runs = self._calibration if self._calibration else (None, 0)
        layout = qe_cost.Layout(self.exec_page.ranks.value(), self.exec_page.threads.value(),
                                self.cost_panel.pools.value())
        sk_slab = any(not p for p in periodic) and any(periodic)
        est = qe_cost.estimate(cell, qe_cost.species_for_cost(self.frame.elements, infos), values, mode,
                               grid or (1, 1, 1), kp.shift, rotations, fact, layout, n_atoms=self.frame.n_atoms,
                               seconds_per_work=spw,
                               calibration=f"calibrated on {n_runs} previous runs" if n_runs else "built-in calibration",
                               slab=sk_slab, time_reversal=not noinv)
        missing = [el for el, i in infos.items() if i is None]
        if missing:
            est.notes.append(f"No local pseudopotential for {', '.join(missing)}: typical projectors and "
                             "valences assumed.")
        if nosym:
            est.notes.append("nosym = .true.: the k-points are not reduced by symmetry.")
        return est

    def update_cost(self):
        if self._loading:
            return
        try:
            est = self.cost_estimate()
        except Exception as err:
            self.cost_line.setText(f"Cost estimate not available: {err}")
            return
        self.cost_panel.show_estimate(est, qe_cost.available_memory_mb())
        self.cost_line.setText("Estimate: " + est.summary()
                               + (" — ⚠ " + est.warnings[0] if est.warnings else ""))

    def _pools_changed(self):
        self.update_cost()

    def apply_layout(self):
        est = self.cost_panel.estimate
        if est is None:
            return
        s = est.suggested
        self.exec_page.ranks.setValue(min(s.ranks, self.exec_page.ranks.maximum()))
        self.exec_page.threads.setValue(min(s.threads, self.exec_page.threads.maximum()))
        self.cost_panel.pools.setValue(s.pools)
        self.update_cost()

    # --- diff view of the preview -----------------------------------------------------------------

    def _diff_mode_changed(self, *args):
        mode = self.diff_mode.currentData()
        if mode == "file":
            path, _ = QFileDialog.getOpenFileName(self, "Compare with a pw.x input", self.directory,
                                                  "pw.x input (*.pwi *.in);;All files (*)")
            if not path:
                self.diff_mode.setCurrentIndex(self.diff_mode.findData("defaults"))
            else:
                self.set_diff_reference(path)
        self.update_diff()

    def set_diff_reference(self, path=None, text=None):
        """Compare the preview with a pw.x input file (or text)."""
        if path is not None:
            with open(path, errors="replace") as f:
                text = f.read()
            self._diff_reference_name = os.path.basename(path)
        else:
            self._diff_reference_name = "reference"
        self._diff_reference = text
        index = self.diff_mode.findData("file")
        self.diff_mode.setItemText(index, f"differences from {self._diff_reference_name}")
        self.diff_mode.setCurrentIndex(index)
        self.update_diff()

    def update_diff(self):
        mode = self.diff_mode.currentData()
        text = self.text.toPlainText()
        t = theme.current()
        self.diff_missing.setText("")
        if mode == "none":
            self.highlighter.set_status([])
            self.diff_legend.setText("")
            return
        reference = None
        if mode == "last":
            reference = QSettings("pySNOW", "snow-gui").value(LAST_INPUT_KEY, "") or None
            if not reference:
                self.diff_legend.setText("no input run or saved yet")
                self.highlighter.set_status([])
                return
        elif mode == "file":
            reference = self._diff_reference
            if reference is None:
                self.highlighter.set_status([])
                return
        status, missing = qe_help.line_status(text, reference)
        self.highlighter.set_status(status)
        if reference is None:
            n = sum(s == "changed" for s, _ in status)
            self.diff_legend.setText(f"<span style='color:{t.accent}'><b>bold</b></span>: {n} keys set to other "
                                     f"values than the pw.x defaults; <span style='color:{t.muted}'>grey</span>: "
                                     "equal to the default")
        else:
            n_new = sum(s == "new" for s, _ in status)
            n_mod = sum(s == "modified" for s, _ in status)
            self.diff_legend.setText(f"<span style='background:rgba(56,176,122,0.3)'>new</span>: {n_new} lines, "
                                     f"<span style='background:rgba(224,160,48,0.3)'>changed</span>: {n_mod} keys")
            if missing:
                self.diff_missing.setText("Only in the reference: " + "; ".join(missing[:12])
                                          + (" …" if len(missing) > 12 else ""))
        changed = [(k, note) for k, (s, note) in enumerate(status) if note and s in ("changed", "modified")]
        self.text.setToolTip("<qt>" + "<br>".join(
            f"{html_escape(text.splitlines()[k].strip())} — {html_escape(note)}" for k, note in changed[:25])
            + "</qt>" if changed else "")

    # --- symmetry -------------------------------------------------------------------------------

    def update_symmetry(self, force=False):
        if self._loading:
            return
        box = self.symmetry_box
        options = self.structure_page.options()
        cell, pos, periodic = qe.build_cell(self.frame, options)
        n = len(pos)
        lines, warnings = [], []
        if n > 400 and not force:
            self._sym_key = None
            box.show_result([f"{n} atoms: press Analyze (it may take a while)."], [], "")
            return
        labels = self.atom_labels()
        tol = box.tolerance.value()
        extra = qe.extra_keys(self.namelists["SYSTEM"].extra_text())
        # every edit restarts the timer: analyse again only if the structure or the symmetry settings changed
        key = (np.asarray(cell).tobytes(), np.asarray(pos).tobytes(), tuple(labels), tuple(self.frame.elements),
               tol, tuple(periodic), options.cell_mode, extra.get("nosym"), extra.get("noinv"))
        if key == self._sym_key and not force:
            return
        self._sym_key = None
        try:
            info = symmetry.analyze(cell, pos, labels, tol)
            strict, _trans = symmetry.pw_operations(cell, pos, labels)
        except Exception as err:
            box.show_result([f"Symmetry analysis failed: {err}"], [], "")
            return
        n_pure = max(n // max(info.n_primitive, 1), 1)
        point_ops = info.n_ops // n_pure
        backend = "spglib" if info.backend == "spglib" else "numpy (install spglib for space-group names)"
        lines.append(f"<b>{info.summary()}</b> (tolerance {tol:g} Å, {backend})")
        lines.append(f"pw.x will use {len(strict)} operation{'s' if len(strict) != 1 else ''}"
                     + (" (inversion: yes)" if any(np.array_equal(r, -np.eye(3, dtype=int)) for r in strict)
                        else ""))
        if not any(periodic):
            lines.append("Isolated system: symmetry of the molecule in its box.")
        if len(strict) < point_ops:
            warnings.append(f"Nearly symmetric: {point_ops} operations within {tol:g} Å, but pw.x (accuracy "
                            f"~1e-5 of the cell) finds only {len(strict)}: more k-points and lower-symmetry "
                            "forces. 'Symmetrize' makes the symmetry exact.")
        if n_pure > 1:
            try:
                shift, best = symmetry.best_origin(cell, pos, labels, tol)
            except Exception:
                shift, best = None, 0
            warnings.append(f"Supercell of a {info.n_primitive}-atom primitive cell: pw.x disables fractional "
                            "translations in supercells" + (f"; moving the origin would give {best} operations "
                                                            "(Symmetrize does it)" if best > len(strict) else "")
                            + ". The primitive cell is cheaper.")
        if list(labels) != list(self.frame.elements):
            lines.append("Atoms of the same element with different initial moments/charges are different types: "
                         "antiferromagnetic orders lower the symmetry.")
        if qe_help.parse_value(extra.get("nosym", ".false.")) is True:
            warnings.append("nosym = .true.: pw.x uses no symmetry (full k-point grid, forces not symmetrized).")
        if qe_help.parse_value(extra.get("noinv", ".false.")) is True:
            warnings.append("noinv = .true.: k and -k are not equivalent (twice the k-points without inversion).")
        ibrav_text = ""
        if all(periodic):
            try:
                pcell = symmetry.primitive(cell, pos, labels, tol)[0]
                ibrav, celldm, text = symmetry.qe_ibrav(pcell, tol)
                if ibrav:
                    ibrav_text = (f"Bravais lattice for ibrav: {text}. This dialog writes ibrav = 0 with "
                                  "CELL_PARAMETERS (equivalent); with ibrav pw.x builds the ideal lattice itself "
                                  "(positions in its own vectors).")
            except Exception:
                pass
        box.primitive.setEnabled(all(periodic) and info.n_primitive < n)
        box.standardize.setEnabled(all(periodic))
        box.symmetrize.setEnabled(options.cell_mode == "frame" and any(periodic))
        box.show_result(lines, warnings, ibrav_text)
        self._symmetry_info = info
        self._sym_key = key

    def _frame_with(self, cell, positions, elements=None, keep_properties=True):
        new = self.frame.copy()
        options = self.structure_page.options()
        if options.cell_mode == "frame" and self.frame.box is not None:
            new.positions = np.asarray(positions, float) + np.asarray(self.frame.origin, float)
        else:
            new.positions = np.asarray(positions, float)
            new.origin = np.zeros(3)
        new.box = np.asarray(cell, float)
        if elements is not None:
            new.elements = np.asarray(elements).astype(str)
        if not keep_properties or len(new.positions) != self.frame.n_atoms:
            new.properties = {}
        return new

    def symmetrize_structure(self):
        options = self.structure_page.options()
        cell, pos, periodic = qe.build_cell(self.frame, options)
        labels = self.atom_labels()
        tol = self.symmetry_box.tolerance.value()
        new_cell, new_pos = symmetry.symmetrize(cell, pos, labels, tol)
        before = len(symmetry.pw_operations(cell, pos, labels)[0])
        after = len(symmetry.pw_operations(new_cell, new_pos, labels)[0])
        shift, best = symmetry.best_origin(new_cell, new_pos, labels, 1e-4)
        if best > after:
            new_pos = new_pos + shift
            after = best
        moved = float(np.max(np.linalg.norm(new_pos - pos, axis=1))) if len(pos) else 0.0
        self.set_structure(self._frame_with(new_cell, new_pos),
                           f"Symmetrized within {tol:g} Å: pw.x operations {before} → {after} (largest change "
                           f"{moved:.3f} Å, origin shifts included).")

    def reduce_structure(self, kind):
        options = self.structure_page.options()
        cell, pos, periodic = qe.build_cell(self.frame, options)
        tol = self.symmetry_box.tolerance.value()
        elements = np.asarray(self.frame.elements).astype(str)
        if kind == "primitive":
            new_cell, new_pos, new_el = symmetry.primitive(cell, pos, elements, tol)
        else:
            new_cell, new_pos, new_el = symmetry.standardize(cell, pos, elements, tol)
        frame = self.frame.copy()           # a new cell: positions from its corner, no per-atom properties
        frame.positions = np.asarray(new_pos, float)
        frame.origin = np.zeros(3)
        frame.box = np.asarray(new_cell, float)
        frame.elements = np.asarray(new_el).astype(str)
        frame.properties = {}
        self.set_structure(frame, f"{'Primitive' if kind == 'primitive' else 'Standardized'} cell: "
                                  f"{len(new_el)} atoms (was {len(elements)}).")

    def set_structure(self, frame, note=""):
        """Use another structure in this dialog (the viewport is not changed). The elements must be the same."""
        if set(np.asarray(frame.elements).astype(str)) != set(np.asarray(self.frame.elements).astype(str)):
            raise ValueError("the structure has other elements than the one of the dialog: open it in pySNOW")
        self.frame = frame
        self.structure_page.frame = frame
        mp = self.magnetism_page
        mp.frame = frame
        mp._cache_key = None
        if mp.current_mode() == "pipeline" and ("Initial magmom" not in frame.properties
                                                 or len(frame.properties["Initial magmom"]) != frame.n_atoms):
            mp.mode.setCurrentIndex(max(0, mp.mode.findData("estimate")))
        n_sel = int(np.asarray(frame.properties.get("Selection", np.zeros(0))).astype(bool).sum())
        self.structure_page.fix.setEnabled(n_sel > 0)
        if not n_sel:
            self.structure_page.fix.setChecked(False)
        self.structure_page.fix.setText(f"Fix the selected atoms (if_pos = 0 0 0) — {n_sel} selected")
        replaced = frame is not self._viewport_frame
        text = (note + " " if note else "") + ("This dialog uses its own structure (the viewport is unchanged)."
                                               if replaced else "")
        self.structure_note.setText(text)
        self.structure_note.setVisible(replaced)
        self.restart_page.structure_note.setText(text)
        self.restart_page.revert.setVisible(replaced)
        self._sym_cache.clear()
        self._changed()
        self.update_suggestions()

    def revert_structure(self):
        self.set_structure(self._viewport_frame)

    # --- auto-setup -----------------------------------------------------------------------------

    def update_suggestions(self):
        if self._loading:
            return
        try:
            values = self.values()
            options = self.structure_page.options()
            cell, pos, periodic = qe.build_cell(self.frame, options)
            infos = self._pseudo_infos()
            labels = self.atom_labels()
            by_element = {}
            for el, lb in zip(self.frame.elements, labels):
                by_element.setdefault(str(el), [])
                if lb not in by_element[str(el)]:
                    by_element[str(el)].append(lb)
            from snow.build.magnetism import nominal_valence
            nelec = sum((getattr(infos.get(el), "z_valence", None) or nominal_valence(el))
                        for el in self.frame.elements)
            sk, suggestions = qe_defaults.suggest(self.frame.elements, cell, pos, periodic, values,
                                                  self.kpoints_page.kpoints(), options, infos, by_element,
                                                  self._gap_text, nelec, options.cell_mode)
        except Exception as err:
            self.auto_page.set_result(f"Analysis failed: {err}", [])
            return
        self.auto_page.set_result(f"{sk.describe()[:1].upper() + sk.describe()[1:]}. "
                                  f"{'Metal' if sk.metal else 'Insulator' if sk.metal is False else 'Metal or insulator'}"
                                  f" ({sk.metal_reason}).", suggestions)

    def apply_suggestions(self):
        chosen = self.auto_page.selected()
        if not chosen:
            self.auto_page.message.setText("Nothing selected.")
            return
        self._loading = True
        try:
            for s in chosen:
                for (namelist, key), value in s.changes.items():
                    self.set_key(namelist, key, value)
                if s.kpoints:
                    self.set_kpoints(s.kpoints)
                if s.cards:
                    self.cards_text.setPlainText(qe.replace_card(self.cards_text.toPlainText(), s.cards))
                if s.structure and "vacuum" in s.structure:
                    self.structure_page.vacuum.setValue(float(s.structure["vacuum"]))
                if s.magnetism and "mode" in s.magnetism:
                    mp = self.magnetism_page
                    mp.mode.setCurrentIndex(max(0, mp.mode.findData(s.magnetism["mode"])))
        finally:
            self._loading = False
        self._changed()
        self.auto_page.message.setText("Applied: " + "; ".join(s.title for s in chosen) + ".")
        self.update_suggestions()

    def _choose_gap_output(self):
        path, _ = QFileDialog.getOpenFileName(self, "pw.x output of this system", self.directory,
                                              "pw.x output (*.pwo *.out);;All files (*)")
        if path:
            self.set_gap_output(path)

    def set_gap_output(self, path):
        with open(path, errors="replace") as f:
            self._gap_text = f.read()
        gap = qe_defaults.gap_from_output(self._gap_text)
        self.auto_page.message.setText(f"{os.path.basename(path)}: " + ("no gap found in the output" if gap is None
                                                                        else f"gap {gap:.2f} eV"))
        self.update_suggestions()

    # --- restart & continuation ----------------------------------------------------------------------

    def _fill_recent_runs(self):
        from snow.gui.app.execution_page import default_runs_root
        combo = self.restart_page.run
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        try:
            runs = qe_restart.recent_runs([self.exec_page.directory.text().strip(), default_runs_root(),
                                           self.directory])
        except OSError:
            runs = []
        for path in runs:
            combo.addItem(os.path.basename(path), path)
        combo.setEditText(current)
        combo.blockSignals(False)

    def _browse_run(self):
        path = QFileDialog.getExistingDirectory(self, "Folder of a previous pw.x run", self.directory)
        if path:
            self.restart_page.run.setEditText(path)
            self.inspect_run()

    def _browse_run_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "pw.x input or output of a previous run", self.directory,
                                              "pw.x files (*.pwi *.pwo *.in *.out);;All files (*)")
        if path:
            self.restart_page.run.setEditText(path)
            self.inspect_run()

    def inspect_run(self, path=None):
        page = self.restart_page
        if path is not None:
            page.run.setEditText(path)
        index = page.run.findText(page.run.currentText())
        text = page.run.itemData(index) if index >= 0 and page.run.itemData(index) else page.run.currentText()
        text = os.path.expanduser(text.strip())
        if not text or not os.path.exists(text):
            self._run_info = None
            page.set_info(None)
            return None
        try:
            info = qe_restart.inspect_run(text)
        except Exception as err:
            page.say(f"⚠ Could not read the run: {err}", "danger")
            return None
        self._run_info = info
        page.set_info(info)
        if info.last_labels:
            elements = {qe_restart.element_of(lb) for lb in info.last_labels}
            if elements != set(np.asarray(self.frame.elements).astype(str)):
                page.say(f"⚠ The run has other elements ({', '.join(sorted(elements))}): its geometry cannot be "
                         "used for this structure.", "warning")
                page.geometry_button.setEnabled(False)
                page.continue_button.setEnabled(False)
                return info
        page.say("")
        return info

    def load_run_settings(self, info=None):
        """Namelists, k-points, pseudopotentials and cards of the input of a previous run."""
        info = info or self._run_info
        if info is None or info.input is None:
            return
        pw = info.input
        skip = {"ibrav", "nat", "ntyp", "celldm", "a", "b", "c", "cosab", "cosac", "cosbc", "space_group"}
        self._loading = True
        try:
            for namelist, entries in pw.values.items():
                if namelist not in self.namelists:
                    continue
                for key, value in entries.items():
                    if key in skip or "(" in key or value is None:
                        continue      # per-species keys come from the species and magnetism pages
                    if key == "pseudo_dir":
                        path = os.path.expanduser(str(value))
                        if not os.path.isabs(path):
                            path = os.path.normpath(os.path.join(info.directory, path))
                        value = path if os.path.isdir(path) else value
                    if key == "nspin":
                        value = str(value)
                    self.set_key(namelist, key, value)
            if pw.kpoints.get("mode") == "gamma":
                self.set_kpoints({"mode": "gamma"})
            elif pw.kpoints.get("mode") == "automatic":
                self.set_kpoints({"mode": "automatic", "grid": pw.kpoints["grid"], "shift": pw.kpoints["shift"]})
            pseudo_of = {qe_restart.element_of(label): pseudo for label, _m, pseudo in pw.species}
            for row, combo in enumerate(self.species_page.combos):
                el = self.species_page._element(row)
                if el in pseudo_of:
                    combo.setEditText(pseudo_of[el])
            if pw.cards:
                self.cards_text.setPlainText(pw.cards)
        finally:
            self._loading = False
        self.species_page.refresh_rows()
        self._changed()
        self.restart_page.say(f"Settings of {os.path.basename(info.input_path)} loaded.", "success")

    def geometry_from_run(self, info=None):
        """New input from the last geometry of a previous run (final coordinates, or the last ionic step)."""
        info = info or self._run_info
        if info is None or info.last_positions is None:
            return
        frame = self.frame.copy()
        frame.elements = np.array([qe_restart.element_of(lb) for lb in info.last_labels])
        frame.positions = np.asarray(info.last_positions, float)
        frame.origin = np.zeros(3)
        if info.last_cell is not None:
            frame.box = np.asarray(info.last_cell, float)
            if frame.pbc is None or not any(frame.pbc):
                frame.pbc = (True, True, True)
        frame.properties = {}
        if info.last_fixed is not None and np.any(info.last_fixed):
            frame.properties["Selection"] = np.asarray(info.last_fixed).astype(int)
        try:
            self.structure_page.use_frame.setEnabled(frame.box is not None)
            if frame.box is not None:
                self.structure_page.use_frame.setChecked(True)
            self.set_structure(frame, f"Geometry: {info.last_source} of {os.path.basename(info.output_path or info.input_path)}.")
        except ValueError as err:
            self.restart_page.say(f"⚠ {err}", "danger")
            return
        if info.last_fixed is not None and np.any(info.last_fixed):
            self.structure_page.fix.setChecked(True)
        self.set_key("CONTROL", "restart_mode", "from_scratch")
        self._continue_run = None
        self.restart_page.say(f"New calculation from the {info.last_source} ({len(frame.elements)} atoms).",
                              "success")

    def continue_run(self, info=None):
        """Continue a cleanly stopped run in its own folder with restart_mode = 'restart'."""
        info = info or self._run_info
        if info is None or not info.restartable or info.input is None:
            return
        self.load_run_settings(info)
        pw = info.input
        if pw.positions is not None:
            frame = self.frame.copy()
            frame.elements = np.array([qe_restart.element_of(lb) for lb in pw.labels])
            frame.positions = np.asarray(pw.positions, float)
            frame.origin = np.zeros(3)
            if pw.cell is not None:
                frame.box = np.asarray(pw.cell, float)
            frame.properties = {}
            if pw.fixed is not None and np.any(pw.fixed):
                frame.properties["Selection"] = np.asarray(pw.fixed).astype(int)
            try:
                if frame.box is not None:
                    self.structure_page.use_frame.setChecked(True)
                self.set_structure(frame, f"Structure of {os.path.basename(info.input_path)} (continued run).")
            except ValueError as err:
                self.restart_page.say(f"⚠ {err}", "danger")
                return
        self.set_key("CONTROL", "restart_mode", "restart")
        self.set_key("CONTROL", "prefix", info.prefix)
        self.set_key("CONTROL", "outdir", info.outdir)
        self.exec_page.dir_mode.setCurrentIndex(1)            # this folder
        self.exec_page.directory.setText(info.directory)
        self._continue_run = info
        self._changed()
        self.restart_page.say(f"Ready to continue in {info.directory}: restart_mode = 'restart', prefix "
                              f"'{info.prefix}', outdir '{info.outdir}'. The previous output is kept as "
                              f"{info.prefix}.pwo.N.", "success")

    def _reuse_changed(self):
        page = self.restart_page
        info = self._run_info
        page.reuse_wfc.setEnabled(bool(info and info.has_wavefunctions and page.reuse_density.isChecked()))
        if not page.reuse_density.isChecked():
            page.reuse_wfc.setChecked(False)
        if page.reuse_density.isChecked() and info is not None and info.has_density:
            self._reuse = {"source": info.save_dir, "wfc": page.reuse_wfc.isChecked(), "info": info}
            self.set_key("ELECTRONS", "startingpot", "file")
            self.set_key("ELECTRONS", "startingwfc", "file" if page.reuse_wfc.isChecked() else "atomic+random")
            notes = []
            cell = qe.build_cell(self.frame, self.structure_page.options())[0]
            if info.last_cell is not None and info.input is not None and info.input.cell is not None \
                    and not np.allclose(info.input.cell, cell, atol=1e-3):
                notes.append("the cell differs from the one of that run: the density is read on a different "
                             "lattice")
            if len(info.last_labels or []) not in (0, self.frame.n_atoms):
                notes.append("different number of atoms")
            page.say(f"{os.path.basename(info.save_dir)} will be copied into the outdir of the new run."
                     + (" ⚠ " + "; ".join(notes) + "." if notes else ""), "warning" if notes else "success")
        else:
            if self._reuse is not None:
                self.set_key("ELECTRONS", "startingpot", "atomic")
                self.set_key("ELECTRONS", "startingwfc", "atomic+random")
            self._reuse = None
        self._changed()

    def save(self):
        self._changed()
        if not self.text.toPlainText():
            return
        name = self.values()["CONTROL"]["prefix"] or "pw"
        path, _ = QFileDialog.getSaveFileName(self, "Save pw.x input", os.path.join(self.directory, f"{name}.pwi"),
                                              "pw.x input (*.pwi *.in);;All files (*)")
        if not path:
            return
        with open(path, "w") as f:
            f.write(self.text.toPlainText())
        self._save_state()
        QSettings("pySNOW", "snow-gui").setValue(LAST_INPUT_KEY, self.text.toPlainText())
        self.error.setText(f"Saved to {path}")
        theme.set_status(self.error, "success")

    def checks_allow_run(self):
        """False if the checks found errors and the user does not want to run anyway."""
        if not getattr(self, "_check_errors", None):
            return True
        return QMessageBox.question(self, "Checks", "The checks found problems:\n\n• "
                                    + "\n• ".join(self._check_errors) + "\n\nRun anyway?") == QMessageBox.Yes

    def run_live(self):
        """Write the input (absolute pseudo_dir) in the run directory and ask the main window to start pw.x (with the
        options of the Restart page: continuation in the same folder, reuse of a previous density/wavefunctions,
        relax → scf chain)."""
        from snow.gui.core.qe_output import read_pw_output
        from snow.gui.core.runners import LiveOutput, with_mpi
        self._changed()
        if not self.checks_allow_run():
            return
        try:
            values = self.values()
            values["CONTROL"]["pseudo_dir"] = self.pseudo_dir()
            text = qe.pw_input(self.frame, values, self.species_page.species(), self.structure_page.options(),
                               self.kpoints_page.kpoints(), self.extra(), self.initial())
            exe = self.exec_page.validated()
            prefix = values["CONTROL"]["prefix"] or "pwscf"
            ranks, pools = self.exec_page.ranks.value(), self.cost_panel.pools.value()
            pool_args = ["-nk", str(pools)] if pools > 1 and ranks > 1 else []
            if pool_args and ranks % pools:
                raise ValueError(f"{ranks} MPI processes cannot be split into {pools} pools (-nk)")
            argv, env = with_mpi(exe, [exe.path, "-in", f"{prefix}.pwi"] + pool_args, ranks,
                                 self.exec_page.threads.value())
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        if not self._fetch_missing():
            return
        calc = values["CONTROL"].get("calculation", "scf")
        restart = values["CONTROL"].get("restart_mode") == "restart"
        outdir = values["CONTROL"].get("outdir") or "./"
        if not restart and self.exec_page.dir_mode.currentData() == "fixed":
            target = os.path.expanduser(self.exec_page.directory.text().strip())
            conflict = qe_restart.outdir_conflict(target, outdir, prefix, list(self.frame.elements)) \
                if target and os.path.isdir(target) else ""
            if conflict and self._reuse is None and QMessageBox.question(
                    self, "outdir", f"{conflict}.\n\nRun anyway?") != QMessageBox.Yes:
                return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        if restart and self._continue_run is not None and \
                os.path.abspath(directory) == os.path.abspath(self._continue_run.directory):
            for name in (f"{prefix}.pwo", f"{prefix}.pwi"):        # keep the files of the run being continued
                qe_restart.backup(os.path.join(directory, name))
        if self._reuse is not None:
            dest = os.path.normpath(os.path.join(directory, os.path.expanduser(outdir)))
            source = self._reuse["source"]
            if os.path.abspath(os.path.join(dest, f"{prefix}.save")) != os.path.abspath(source):
                try:
                    qe_restart.copy_save(source, dest, prefix, self._reuse["wfc"])
                except OSError as err:
                    self.error.setText(f"⚠ Could not copy {source}: {err}")
                    theme.set_status(self.error, "danger")
                    return
        chain = self.restart_page.chain.isChecked() and calc in ("relax", "vc-relax")
        self._save_state()
        QSettings("pySNOW", "snow-gui").setValue(LAST_INPUT_KEY, text)
        if chain:
            self.run_request = self._chain_request(directory, values, text, prefix, exe, pool_args, env)
            self.accept()
            return
        with open(os.path.join(directory, f"{prefix}.pwi"), "w") as f:
            f.write(text)
        output = os.path.join(directory, f"{prefix}.pwo")
        run = LiveOutput(output, read_pw_output, "pw.x", "qe-out")
        run.expected_steps = (values["CONTROL"].get("nstep") if calc in qe.RELAX_CALCS or "md" in calc
                              else 1 if calc == "scf" else None)          # progress of the live panel
        self.run_request = {"directory": directory, "argv": argv, "env": env, "code": "pw.x",
                            "run": run,
                            "stop_files": [f"{prefix}.EXIT"], "stdout": f"{prefix}.pwo"}
        self.accept()

    def chain_files(self, values, relax_text, prefix):
        """{file: text} and steps of the relax → scf chain (snow.electronic.workflow carries the structure)."""
        calc = values["CONTROL"]["calculation"]
        scf_values = copy.deepcopy(values)
        scf_values["CONTROL"]["calculation"] = "scf"
        scf_values["CONTROL"]["restart_mode"] = "from_scratch"
        scf_values["CONTROL"]["tprnfor"] = True
        scf_text = qe.pw_input(self.frame, scf_values, self.species_page.species(), self.structure_page.options(),
                               self.kpoints_page.kpoints(), self.extra(), self.initial())
        files = {f"{prefix}.{calc}.pwi": relax_text, f"{prefix}.scf.pwi": scf_text}
        steps = [{"name": calc, "program": "pw.x", "input": f"{prefix}.{calc}.pwi", "output": f"{prefix}.{calc}.pwo"},
                 {"name": "scf", "program": "pw.x", "input": f"{prefix}.scf.pwi", "output": f"{prefix}.scf.pwo"}]
        return files, steps

    def _chain_request(self, directory, values, text, prefix, exe, pool_args, env):
        from snow.electronic import workflow as W
        from snow.electronic.qe_tasks import workflow_progress
        from snow.gui.core.qe_output import read_pw_output
        from snow.gui.core.runners import STOP_FILE, LiveOutput, with_mpi
        files, steps = self.chain_files(values, text, prefix)
        for name, body in files.items():
            with open(os.path.join(directory, name), "w") as f:
                f.write(body)
        pw_argv, env = with_mpi(exe, [exe.path, "-in", "{input}"] + pool_args, self.exec_page.ranks.value(),
                                self.exec_page.threads.value())
        config = {"prefix": prefix, "steps": steps, "stop_file": STOP_FILE, "commands": {"pw.x": pw_argv},
                  "labels": {}, "path": "", "lattice": "", "settings": {"chain": "relax-scf"}}
        with open(os.path.join(directory, "workflow_config.json"), "w") as f:
            json.dump(config, f, indent=1)
        with open(os.path.join(directory, "workflow.py"), "w") as f:
            f.write(W.driver_script())
        for old in ["workflow.json"] + [s["output"] for s in steps]:
            qe_restart.backup(os.path.join(directory, old))      # outputs of an earlier chain in this folder
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(W.__file__))))
        env = dict(env, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        run = LiveOutput(os.path.join(directory, steps[0]["output"]), read_pw_output, "pw.x relax → scf", "qe-out",
                         progress=workflow_progress)
        return {"directory": directory, "argv": [sys.executable, "-u", "workflow.py"], "env": env,
                "code": "pw.x relax → scf", "run": run, "stdout": "workflow.log"}

    def accept(self):
        self._save_state()
        super().accept()

    def closeEvent(self, event):
        self._save_state()
        super().closeEvent(event)
