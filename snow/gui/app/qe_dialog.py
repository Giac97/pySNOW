"""Dialog generating a Quantum ESPRESSO pw.x input file from the configuration shown in the viewport."""

import json
import os
from dataclasses import asdict

import numpy as np

from PySide6.QtCore import QSettings, Qt, QThreadPool
from PySide6.QtGui import QBrush, QColor, QFontDatabase
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.input_widgets import FieldsPage, KPointsPage, StructurePage, Task, default_structure, page_frame
from snow.gui.app.execution_page import ExecutionPage
from snow.gui.app.magnetism_page import MagnetismPage
from snow.gui.core import pseudos, qe

PAGES = ["CONTROL", "SYSTEM", "ELECTRONS", "IONS", "CELL", "ATOMIC_SPECIES", "MAGNETISM", "STRUCTURE", "K_POINTS",
         "RUN", "PREVIEW"]
TITLES = {"CONTROL": "&CONTROL", "SYSTEM": "&SYSTEM", "ELECTRONS": "&ELECTRONS", "IONS": "&IONS", "CELL": "&CELL",
          "ATOMIC_SPECIES": "ATOMIC_SPECIES", "MAGNETISM": "Magnetism & charges",
          "STRUCTURE": "CELL & POSITIONS", "K_POINTS": "K_POINTS", "RUN": "Run in pySNOW",
          "PREVIEW": "Preview & save"}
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
}
SETTINGS_KEY = "qe/state"


def default_pseudo_dir():
    for path in (os.environ.get("ESPRESSO_PSEUDO", ""), os.path.expanduser("~/espresso/pseudo"),
                 os.path.expanduser("~/pseudo")):
        if path and os.path.isdir(path):
            return path
    return "./pseudo"


class NamelistPage(FieldsPage):
    """One pw.x namelist."""

    def __init__(self, name, values, extra, on_change):
        super().__init__(TITLES[name], DESCRIPTIONS[name], qe.NAMELISTS[name], values, on_change, extra=extra,
                         extra_placeholder="e.g.  edir = 3\n      dipfield = .true.")
        self.name = name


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
        t = theme.current()
        warning = "⚠ The pseudopotentials use different functionals"
        if len(functionals) > 1:
            self.message.setText(f"{warning}: {', '.join(sorted(functionals))}. pw.x stops unless input_dft is set.")
            self.message.setStyleSheet(f"color: {t.danger};")
        elif self.message.text().startswith(warning):  # only clear our own warning
            self.message.setText("")

    # --- actions -------------------------------------------------------------------------------

    def _run(self, func, done, busy_text):
        self.message.setText(busy_text)
        self.message.setStyleSheet(f"color: {theme.current().muted};")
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
        self.message.setStyleSheet(f"color: {theme.current().danger};")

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
        self.message.setStyleSheet(f"color: {theme.current().danger};" if missing else "")
        self.refresh_rows()

    def download_missing(self):
        todo = [info for row in range(len(self.combos)) for status, info in [self.row_info(row)]
                if status == "online"]
        if not todo:
            self.message.setText("Nothing to download: choose online files first ('Search online').")
            self.message.setStyleSheet(f"color: {theme.current().muted};")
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
            self.message.setStyleSheet(f"color: {theme.current().success};")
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
        self.message.setStyleSheet(f"color: {theme.current().success};")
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
        self.message.setStyleSheet(f"color: {theme.current().success};")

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
    def __init__(self, frame, directory, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quantum ESPRESSO input (pw.x)")
        self.resize(1120, 700)
        self.frame = frame
        self.directory = directory
        self._loading = True
        state = self._load_state()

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
        self._add_page("STRUCTURE", self.structure_page)

        kp_state = {k: (tuple(v) if isinstance(v, list) else v) for k, v in state.get("kpoints", {}).items()
                    if k in qe.KPoints.__dataclass_fields__}
        kp = qe.KPoints(**kp_state) if kp_state else qe.KPoints(mode="spacing" if periodic else "gamma")
        if not periodic and frame.box is None:
            kp.mode = "gamma"
        self.kpoints_page = KPointsPage(kp, self._changed, TITLES["K_POINTS"], DESCRIPTIONS["K_POINTS"])
        self._add_page("K_POINTS", self.kpoints_page)

        self.exec_page = ExecutionPage(
            "pw.x", state.get("execution", {}), self._changed,
            "Run pw.x from pySNOW: the input is written in the run directory (pseudo_dir is written as an absolute "
            "path), pw.x is started there and the ionic steps, energies, forces and SCF convergence are shown while "
            "the output is written. Stop creates '<prefix>.EXIT': pw.x stops cleanly, saving its restart data.")
        self._add_page("RUN", self.exec_page)
        self.run_request = None

        preview, pl = page_frame(TITLES["PREVIEW"], DESCRIPTIONS["PREVIEW"])
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        pl.addWidget(self.text, 1)
        self._add_page("PREVIEW", preview)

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
                     "magnetism": self.magnetism_page.state(), "execution": self.exec_page.state()}
            QSettings("pySNOW", "snow-gui").setValue(SETTINGS_KEY, json.dumps(state))
        except ValueError:
            pass

    def values(self):
        return {name: page.values() for name, page in self.namelists.items()}

    def extra(self):
        return {name: page.extra_text() for name, page in self.namelists.items()}

    # --- generation ----------------------------------------------------------------------------

    def _changed(self, *args):
        if self._loading:
            return
        t = theme.current()
        try:
            values = self.values()
        except ValueError as err:
            self.error.setText(f"⚠ {err}")
            self.error.setStyleSheet(f"color: {t.danger};")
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
            self.error.setStyleSheet(f"color: {t.danger};")
            return
        self.text.setPlainText(text)
        self.exec_page.set_run_label(self.run_label(), self.directory)
        warnings = self._warnings(values) + self._magnetism_warnings(values, initial)
        self.error.setText(" ".join(warnings))
        self.error.setStyleSheet(f"color: {t.muted};" if not warnings else "color: #e0a030;")

    def _fetch_missing(self):
        """True if all pseudopotentials are in pseudo_dir; otherwise download them and run again when done."""
        t = theme.current()
        missing = self.species_page.missing_elements()
        if not missing:
            self._fetch_tried = False
            return True
        if getattr(self, "_fetch_tried", False):
            self.error.setText(f"⚠ Pseudopotentials missing for {', '.join(missing)}: choose files in "
                               "ATOMIC_SPECIES (or another library)")
            self.error.setStyleSheet(f"color: {t.danger};")
            self._fetch_tried = False
            return False
        self._fetch_tried = True
        self.error.setText(f"Downloading the pseudopotentials of {', '.join(missing)}; the run starts when done…")
        self.error.setStyleSheet(f"color: {t.muted};")
        self.species_page.auto_fetch(lambda ok: self.run_live() if ok else self._fetch_failed())
        return False

    def _fetch_failed(self):
        self._fetch_tried = False
        self.error.setText("⚠ Could not download the pseudopotentials: see ATOMIC_SPECIES")
        self.error.setStyleSheet(f"color: {theme.current().danger};")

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
        self.error.setText(f"Saved to {path}")
        self.error.setStyleSheet(f"color: {theme.current().success};")

    def run_live(self):
        """Write the input (absolute pseudo_dir) in the run directory and ask the main window to start pw.x."""
        from snow.gui.core.qe_output import read_pw_output
        from snow.gui.core.runners import LiveOutput, with_mpi
        self._changed()
        t = theme.current()
        try:
            values = self.values()
            values["CONTROL"]["pseudo_dir"] = self.pseudo_dir()
            text = qe.pw_input(self.frame, values, self.species_page.species(), self.structure_page.options(),
                               self.kpoints_page.kpoints(), self.extra(), self.initial())
            exe = self.exec_page.validated()
            prefix = values["CONTROL"]["prefix"] or "pwscf"
            argv, env = with_mpi(exe, [exe.path, "-in", f"{prefix}.pwi"], self.exec_page.ranks.value(),
                                 self.exec_page.threads.value())
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            self.error.setStyleSheet(f"color: {t.danger};")
            return
        if not self._fetch_missing():
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        with open(os.path.join(directory, f"{prefix}.pwi"), "w") as f:
            f.write(text)
        self._save_state()
        output = os.path.join(directory, f"{prefix}.pwo")
        self.run_request = {"directory": directory, "argv": argv, "env": env, "code": "pw.x",
                            "run": LiveOutput(output, read_pw_output, "pw.x", "qe-out"),
                            "stop_files": [f"{prefix}.EXIT"], "stdout": f"{prefix}.pwo"}
        self.accept()

    def accept(self):
        self._save_state()
        super().accept()

    def closeEvent(self, event):
        self._save_state()
        super().closeEvent(event)
