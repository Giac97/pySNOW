"""Tools for porous materials (MOFs, zeolites, COFs):

* DatabaseDialog    search MOFX-DB (CoRE MOF, hMOF, ...) and the Crystallography Open Database, download and open
* GcmcDialog        adsorption isotherm with the built-in GCMC (rigid framework, single-site adsorbates), run live;
                    RASPA2 input for molecules (CO2, N2, H2O)
* StabilityDialog   relaxation of the framework (atoms and cell) and equation of state with ML potentials
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout)

from snow.gui.app import icons
from snow.gui.app.ase_dialog import AseCalcDialog, _show_results_after, _values
from snow.gui.app.input_widgets import FieldsPage
from snow.gui.core import ase_tasks
from snow.gui.core.gpaw_input import structure_xyz


def _spin(lo, hi, value, decimals=3, step=None, special=None):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    if step:
        w.setSingleStep(step)
    if special:
        w.setSpecialValueText(special)
    w.setValue(value)
    return w


def _item(value, fmt="{:.3f}"):
    text = "–" if value is None else (value if isinstance(value, str) else fmt.format(value))
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    if isinstance(value, (int, float)):
        item.setData(Qt.UserRole, float(value))
        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return item


# ==============================================================================================
# Open databases
# ==============================================================================================

class DatabaseDialog(QDialog):
    """Search MOFX-DB or the COD in a background thread; download the selected entry and open it."""

    COLUMNS = ["Name", "Database", "Formula / space group", "LCD (Å)", "PLD (Å)", "Void fraction", "ASA (m²/g)",
               "Isotherms"]

    def __init__(self, window):
        super().__init__(window)
        from snow.porous import databases
        self.window, self.db = window, databases
        self.setWindowTitle("Import from an open database")
        self.resize(980, 620)
        self._pool = ThreadPoolExecutor(1)
        self._future = None
        self.records, self.page, self.pages = [], 1, 0
        layout = QVBoxLayout(self)
        intro = QLabel("MOFX-DB (mof.tech.northwestern.edu): CoRE MOF, hypothetical MOFs (hMOF), Tobacco, IZA "
                       "zeolites… with reference pore properties and simulated isotherms. Crystallography Open "
                       "Database (crystallography.net): experimental structures. Downloads are kept in "
                       f"{databases.download_dir()} with the database record (.ref.json): its reference values "
                       "appear with the structure and in the isotherm results.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        top = QHBoxLayout()
        self.source = QComboBox()
        self.source.addItems(["MOFX-DB", "COD"])
        top.addWidget(QLabel("Source"))
        top.addWidget(self.source)
        self.text = QLineEdit()
        self.text.setPlaceholderText("Name (e.g. IRMOF-1, HKUST, UiO-66, ABUWOJ); COD: any text")
        self.text.returnPressed.connect(self.search)
        top.addWidget(self.text, 1)
        layout.addLayout(top)
        self.mofx_box = QGroupBox("MOFX-DB filters")
        form = QHBoxLayout(self.mofx_box)
        self.database = QComboBox()
        self.database.addItems(databases.MOFX_DATABASES)
        form.addWidget(QLabel("Database"))
        form.addWidget(self.database)
        self.ranges = {}
        for key, label, hi in (("vf_min", "VF ≥", 1.0), ("lcd_min", "LCD ≥", 100.0), ("lcd_max", "LCD ≤", 100.0),
                               ("pld_min", "PLD ≥", 100.0), ("sa_m2g_min", "ASA ≥", 10000.0)):
            w = _spin(0, hi, 0, 2, 0.1 if hi <= 100 else 100, special="any")
            form.addWidget(QLabel(label))
            form.addWidget(w)
            self.ranges[key] = w
        layout.addWidget(self.mofx_box)
        self.cod_box = QGroupBox("COD filters")
        row = QHBoxLayout(self.cod_box)
        self.elements = QLineEdit()
        self.elements.setPlaceholderText("Required elements, e.g. Zn C O")
        row.addWidget(QLabel("Elements"))
        row.addWidget(self.elements, 1)
        layout.addWidget(self.cod_box)
        buttons = QHBoxLayout()
        self.search_button = QPushButton("Search")
        self.search_button.setIcon(icons.icon("refresh"))
        self.search_button.clicked.connect(self.search)
        buttons.addWidget(self.search_button)
        self.prev_button = QPushButton("◀ Previous page")
        self.next_button = QPushButton("Next page ▶")
        self.prev_button.clicked.connect(lambda: self.search(self.page - 1))
        self.next_button.clicked.connect(lambda: self.search(self.page + 1))
        buttons.addWidget(self.prev_button)
        buttons.addWidget(self.next_button)
        self.status = QLabel()
        self.status.setProperty("muted", True)
        buttons.addWidget(self.status, 1)
        layout.addLayout(buttons)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(lambda *_: self.open_selected())
        layout.addWidget(self.table, 1)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        self.open_button = box.addButton("Download and open", QDialogButtonBox.AcceptRole)
        box.accepted.connect(self.open_selected)
        box.rejected.connect(self.reject)
        layout.addWidget(box)
        self.source.currentTextChanged.connect(self._source_changed)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self._source_changed()

    def _source_changed(self, *args):
        mofx = self.source.currentText() == "MOFX-DB"
        self.mofx_box.setVisible(mofx)
        self.cod_box.setVisible(not mofx)
        self._update_pages()

    def _update_pages(self):
        mofx = self.source.currentText() == "MOFX-DB"
        self.prev_button.setVisible(mofx)
        self.next_button.setVisible(mofx)
        self.prev_button.setEnabled(self.page > 1)
        self.next_button.setEnabled(self.page < self.pages)

    def _busy(self, busy, text=""):
        for w in (self.search_button, self.open_button, self.prev_button, self.next_button):
            w.setEnabled(not busy)
        self.status.setText(text)
        if not busy:
            self._update_pages()

    def _submit(self, fn, done, text):
        if self._future is not None and not self._future.done():
            return
        self._busy(True, text)
        self._future = self._pool.submit(fn)
        self._done = done
        self._timer.start()

    def _poll(self):
        if self._future is None or not self._future.done():
            return
        self._timer.stop()
        future, self._future = self._future, None
        try:
            result = future.result()
        except Exception as err:
            self._busy(False, "")
            QMessageBox.warning(self, "Database", f"{type(err).__name__}: {err}")
            return
        self._busy(False, "")
        self._done(result)

    def search(self, page=1):
        page = max(1, int(page)) if not isinstance(page, bool) else 1
        text = self.text.text().strip()
        if self.source.currentText() == "MOFX-DB":
            ranges = {k: w.value() for k, w in self.ranges.items() if w.value() > 0}
            database = self.database.currentText()
            fn = lambda: self.db.search_mofxdb(text, database, page, **ranges)   # noqa: E731

            def done(result):
                self.page = page
                self.show_records(*result)
        else:
            elements = tuple(self.elements.text().replace(",", " ").split())
            if not text and not elements:
                self.status.setText("Give a text or elements to search the COD")
                return
            fn = lambda: (self.db.search_cod(text, elements), 1)   # noqa: E731

            def done(result):
                self.page = 1
                self.show_records(*result)
        self._submit(fn, done, "Searching…")

    def show_records(self, records, pages):
        self.records, self.pages = records, pages
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(records))
        for r, rec in enumerate(records):
            formula = rec.get("formula") or ""
            if rec.get("spacegroup"):
                formula = f"{formula}  {rec['spacegroup']}".strip()
            iso = sorted({"+".join(a.get("formula", "?") for a in i.get("adsorbates", []))
                          for i in rec.get("isotherms") or []})
            values = [rec.get("name") or "", rec.get("database") or "", formula, rec.get("lcd"), rec.get("pld"),
                      rec.get("void_fraction"), rec.get("surface_area_m2g"), ", ".join(iso)]
            for c, v in enumerate(values):
                item = _item(v, "{:.0f}" if c == 6 else "{:.3f}")
                item.setData(Qt.UserRole + 1, r)
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        n = len(records)
        self.status.setText(f"{n} result(s)" + (f", page {self.page} of {pages}" if pages > 1 else "")
                            if n else "No results")
        self._update_pages()

    def selected_record(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self.records[self.table.item(rows[0].row(), 0).data(Qt.UserRole + 1)]

    def open_selected(self):
        rec = self.selected_record()
        if rec is None:
            self.status.setText("Select a structure first")
            return
        self._submit(lambda: self.db.download(rec), self._opened, f"Downloading {rec['name']}…")

    def _opened(self, path):
        self.window.open_file(path)
        self.status.setText(f"Saved {path}")
        self.accept()

    def done(self, result):
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().done(result)


# ==============================================================================================
# GCMC adsorption isotherm
# ==============================================================================================

_FORMULA = {"CH4 (TraPPE)": "CH4", "Ar": "Ar", "Kr": "Kr", "Xe": "Xe", "H2 (Buch)": "H2"}


def gcmc_script(settings, stop_file="STOP_SNOW"):
    """Script running the built-in GCMC on framework.cif (pySNOW must be importable)."""
    return f'''"""pySNOW GCMC adsorption isotherm (rigid framework, single-site adsorbate, UFF + TraPPE, Lorentz-Berthelot)."""
import os
from snow.porous import gcmc
from snow.porous.cif import read_cif

print("pySNOW run: GCMC {settings.adsorbate} at {settings.temperature:g} K", flush=True)
crystal = read_cif("framework.cif")
settings = gcmc.GCMCSettings(**{asdict(settings)!r})
gcmc.run(crystal.elements, crystal.positions, crystal.cell, settings, trajectory="gcmc.extxyz",
         results="gcmc.json", stop_file={stop_file!r}, log=lambda m: print(m, flush=True))
'''


class GcmcDialog(QDialog):
    """Settings of the built-in GCMC; runs it live in pySNOW (the snapshots are shown, the isotherm appears in the
    data inspector at the end and grows in gcmc.json during the run). RASPA2 input for other molecules."""

    def __init__(self, window, frame, source_path=None):
        super().__init__(window)
        from PySide6.QtCore import QSettings
        from snow.porous import gcmc
        self.window, self.frame, self.source_path, self.gcmc = window, frame, source_path, gcmc
        self.run_request = None
        self.setWindowTitle("GCMC adsorption isotherm")
        try:
            st = json.loads(QSettings("pySNOW", "snow-gui").value("porous/gcmc", "{}"))
        except (TypeError, ValueError):
            st = {}
        d = gcmc.GCMCSettings()
        layout = QVBoxLayout(self)
        intro = QLabel("Runs in a new folder gcmc_<structure>_<gas>_<T>_<date> next to the structure (or in "
                       "~/pySNOW_runs). Grand canonical Monte Carlo with a rigid framework: UFF for the framework, TraPPE / "
                       "single-site models for the gas, Lorentz-Berthelot mixing, 12.8 Å cutoff with a supercell at "
                       "least twice the cutoff, precomputed energy grid, Peng-Robinson fugacity. Results: absolute "
                       "loading (molecules/cell, mol/kg, cm³ STP/g and /cm³) and isosteric heat (fluctuations). "
                       "Molecules with charges or several sites (CO2, N2, H2O) need RASPA2: use 'Write RASPA input'.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)
        self.adsorbate = QComboBox()
        self.adsorbate.addItems(list(gcmc.ADSORBATES))
        self.adsorbate.setCurrentText(st.get("adsorbate", d.adsorbate))
        form.addRow("Adsorbate", self.adsorbate)
        self.temperature = _spin(1, 2000, st.get("temperature", d.temperature), 1, 1)
        form.addRow("Temperature (K)", self.temperature)
        self.pressures = QLineEdit(st.get("pressures", " ".join(f"{p:g}" for p in d.pressures_bar)))
        form.addRow("Pressures (bar)", self.pressures)
        self.cycles = QSpinBox()
        self.cycles.setRange(10, 10 ** 7)
        self.cycles.setValue(st.get("cycles", d.cycles))
        form.addRow("Production cycles per pressure", self.cycles)
        self.equilibration = QSpinBox()
        self.equilibration.setRange(0, 10 ** 7)
        self.equilibration.setValue(st.get("equilibration", d.equilibration))
        form.addRow("Equilibration cycles", self.equilibration)
        self.cutoff = _spin(5, 30, st.get("cutoff", d.cutoff), 2, 0.1)
        form.addRow("Cutoff (Å)", self.cutoff)
        self.spacing = _spin(0.05, 1.0, st.get("grid_spacing", d.grid_spacing), 3, 0.05)
        form.addRow("Energy grid spacing (Å)", self.spacing)
        self.shifted = QCheckBox("Shift the potential to zero at the cutoff")
        self.shifted.setChecked(st.get("shifted", d.shifted))
        self.shifted.setToolTip("Truncated (unchecked) as in the hMOF screening database; shifted gives ~10% lower "
                                "loadings")
        form.addRow(self.shifted)
        self.block = QCheckBox("Block inaccessible pockets")
        self.block.setChecked(st.get("block_pockets", d.block_pockets))
        form.addRow(self.block)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2 ** 31 - 1)
        self.seed.setValue(st.get("seed", d.seed))
        form.addRow("Random seed", self.seed)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setProperty("muted", True)
        layout.addWidget(self.info)
        reps = gcmc.supercell_reps(frame.box, d.cutoff)
        self.info.setText(f"{frame.n_atoms} framework atoms; supercell {' × '.join(map(str, reps))} for the "
                          "cutoff. Rough cost: a few minutes per pressure for 3000 cycles.")
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        raspa = buttons.addButton("Write RASPA input…", QDialogButtonBox.ActionRole)
        raspa.clicked.connect(self.write_raspa)
        run = buttons.addButton("Run in pySNOW", QDialogButtonBox.AcceptRole)
        run.setIcon(icons.icon("play"))
        run.setDefault(True)
        buttons.accepted.connect(self.run_live)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def settings(self):
        pressures = tuple(float(x) for x in self.pressures.text().replace(",", " ").split())
        if not pressures or min(pressures) <= 0:
            raise ValueError("Give positive pressures (bar)")
        return self.gcmc.GCMCSettings(
            adsorbate=self.adsorbate.currentText(), temperature=self.temperature.value(), pressures_bar=pressures,
            cycles=self.cycles.value(), equilibration=self.equilibration.value(), cutoff=self.cutoff.value(),
            grid_spacing=self.spacing.value(), block_pockets=self.block.isChecked(), seed=self.seed.value(),
            shifted=self.shifted.isChecked())

    def _save_state(self, s):
        from PySide6.QtCore import QSettings
        state = asdict(s)
        state["pressures"] = self.pressures.text()
        QSettings("pySNOW", "snow-gui").setValue("porous/gcmc", json.dumps(state))

    def _write_framework(self, directory):
        from snow.gui.core.io import write_frame_cif
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "framework.cif")
        write_frame_cif(path, self.frame)
        return path

    def reference(self, settings):
        from snow.porous.databases import reference, reference_isotherms
        if not self.source_path:
            return []
        return reference_isotherms(reference(self.source_path), _FORMULA.get(settings.adsorbate),
                                   settings.temperature)

    def run_live(self):
        from snow.gui.core.runners import STOP_FILE, LiveOutput
        try:
            s = self.settings()
        except ValueError as err:
            QMessageBox.warning(self, "GCMC", str(err))
            return
        from snow.gui.app.execution_page import new_run_folder, run_parent_for
        name = os.path.splitext(os.path.basename(self.source_path or "framework"))[0]
        directory = new_run_folder(run_parent_for(self.source_path), "gcmc",
                                   f"{name}_{_FORMULA.get(s.adsorbate, 'gas')}_{s.temperature:g}K")
        self._write_framework(directory)
        with open(os.path.join(directory, "gcmc.py"), "w") as f:
            f.write(gcmc_script(s, STOP_FILE))
        refs = self.reference(s)
        ref_path = os.path.join(directory, "reference_isotherms.json")
        if refs:
            with open(ref_path, "w") as f:
                json.dump(refs, f, indent=1)
        elif os.path.exists(ref_path):
            os.remove(ref_path)
        for old in ("gcmc.json", "gcmc.extxyz", "gcmc.log"):
            if os.path.exists(os.path.join(directory, old)):
                os.remove(os.path.join(directory, old))
        self._save_state(s)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(self.gcmc.__file__))))
        env = {"PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", ""), "OMP_NUM_THREADS": "1"}
        trajectory = os.path.join(directory, "gcmc.extxyz")
        run = LiveOutput(trajectory, self.gcmc.read_gcmc, "GCMC", "ase-run", post=_show_results_after("gcmc.json"))
        self.run_request = {"directory": directory, "argv": [sys.executable, "-u", "gcmc.py"], "env": env,
                            "code": "GCMC", "run": run, "stdout": "gcmc.log"}
        self.accept()

    def write_raspa(self):
        try:
            s = self.settings()
        except ValueError as err:
            QMessageBox.warning(self, "RASPA", str(err))
            return
        molecule, ok = _choose(self, "RASPA input", "Molecule (TraPPE / TIP4P definitions of RASPA)",
                               ["CO2", "N2", "CH4", "H2O", "Ar", "Kr", "Xe", "H2"])
        if not ok:
            return
        directory = QFileDialog.getExistingDirectory(self, "Directory of the RASPA input",
                                                     os.path.dirname(self.source_path or os.getcwd()))
        if not directory:
            return
        directory = os.path.join(directory, f"raspa_{molecule}_{s.temperature:g}K")
        cif = self._write_framework(directory)
        has_charges = "Charge" in self.frame.properties and np.any(np.asarray(self.frame.properties["Charge"]) != 0)
        reps = tuple(int(r) for r in self.gcmc.supercell_reps(self.frame.box, s.cutoff))
        self.gcmc.raspa_input(directory, cif, molecule, s.temperature, s.pressures_bar, s.cycles, s.equilibration,
                              s.cutoff, reps, has_charges)
        note = "" if has_charges or molecule not in ("CO2", "N2", "H2O") else (
            "\n\nThe framework has no partial charges: the electrostatic framework-gas interaction is missing "
            "(assign charges, e.g. EQeq/DDEC, and write them in the CIF).")
        QMessageBox.information(self, "RASPA input", f"Written in {directory}\n(run: simulate simulation.input)"
                                + note)


def _choose(parent, title, label, items):
    from PySide6.QtWidgets import QInputDialog
    return QInputDialog.getItem(parent, title, label, items, 0, False)


# ==============================================================================================
# Framework stability
# ==============================================================================================

class StabilityDialog(AseCalcDialog):
    settings_key = "inputs/stability"
    title = "Framework stability (relaxation + equation of state)"
    code_label = "Stability"
    run_description = ("Run from pySNOW: the relaxation of atoms and cell and the strained cells are shown while "
                       "they are computed; at the end the volume change, cell parameters and bulk modulus appear in "
                       "the data inspector (eos.json, relaxed.cif).")

    def build_pages(self):
        self.eos_page = FieldsPage(
            "Stability", "Relaxation of atoms and cell (FrechetCellFilter), then the energy of uniformly strained "
            "cells (atoms relaxed) fitted with the Birch-Murnaghan equation of state. A large volume change or "
            "atoms moving far on relaxation, or a small bulk modulus, signal a framework that may collapse on "
            "activation (solvent removal). For MOFs choose a potential trained on frameworks (e.g. UMA 'odac' "
            "or 'omat', MACE-MP).", ase_tasks.EOS_FIELDS, _values(ase_tasks.EOS_FIELDS, self.state.get("eos")),
            self.changed)
        self.add_page("Stability", self.eos_page)

    def trajectory(self):
        return "stability.extxyz"

    def task_files(self, stop_file=""):
        script = ase_tasks.eos_script(self.built(), self.calculator(), self.eos_page.values(),
                                      self.calc_page.extra_text(), self.fixed(), stop_file, self.trajectory())
        return {"stability.py": script, "structure.xyz": structure_xyz(self.frame, self.structure_page.options())}

    def live_output(self, directory):
        out = super().live_output(directory)
        out.post = _show_results_after("eos.json")
        out.code = "Stability"
        return out

    def warnings(self):
        out = super().warnings()
        if self.frame.box is None or not all(self.frame.pbc):
            out.append("The structure must be periodic in all directions.")
        return out

    def task_state(self):
        return {"eos": self.eos_page.values()}
