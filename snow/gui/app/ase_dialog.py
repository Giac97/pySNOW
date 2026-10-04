"""Dialogs for ASE runs with machine-learning potentials (or any ASE calculator), run live in pySNOW:

* AseRunDialog       protocol of stages (minimize, MD with ramps, basin hopping)
* NebDialog          nudged elastic band between the structure on screen and another frame or file
* VibrationsDialog   vibrational modes (finite differences) or phonons of a crystal
* AdsorptionDialog   adsorption energies of a molecule on the symmetry-distinct sites of the structure
* XtbPropertiesDialog charges, bond orders, orbitals, Fukui indices and UV/Vis spectrum with xTB
* DatasetDialog      training data for machine-learning potentials (MD sampling labelled by the calculator)

The calculator and the Python interpreter are shared by all of them (chosen once).
"""

import json
import os
from dataclasses import asdict
from functools import partial

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QSpinBox)

from snow.gui.app import icons, theme
from snow.gui.app.code_dialogs import _python_problem, _run_button
from snow.gui.app.execution_page import ExecutionPage
from snow.gui.app.input_widgets import FieldsPage, InputDialog, StructurePage, default_structure, page_frame
from snow.gui.app.stages_page import StagesPage
from snow.gui.core import ase_run, ase_tasks, xtb_tasks
from snow.gui.core.frame import Frame
from snow.gui.core.gpaw_input import structure_xyz
from snow.gui.core.qe import build_cell

SHARED_KEY = "inputs/ase_shared"      # calculator, custom code and execution, common to the ML dialogs


def _version_tuple(text):
    try:
        return tuple(int(x) for x in str(text).split("+")[0].split(".")[:3])
    except ValueError:
        return None


def _values(fields, saved):
    values = {f.name: f.default for f in fields}
    values.update({k: v for k, v in (saved or {}).items() if k in values})
    return values


class AseCalcDialog(InputDialog):
    """Calculator, task pages (subclasses), structure, run page and live run of a script."""

    title = "ASE run"
    code_label = "ASE"
    run_description = ("Run the script from pySNOW with a Python interpreter that has the package of the calculator "
                       "(conda/mamba environments are detected automatically): the frames are shown while they are "
                       "written. Stop ends the calculation cleanly.")

    def __init__(self, frame, directory, parent=None):
        super().__init__(self.title, frame, directory, parent)
        self.window = parent
        try:
            self.shared = json.loads(QSettings("pySNOW", "snow-gui").value(SHARED_KEY, "{}"))
        except (TypeError, ValueError):
            self.shared = {}
        if not self.shared and self.settings_key != "inputs/ase":     # first use: take the protocol dialog's choice
            try:
                old = json.loads(QSettings("pySNOW", "snow-gui").value("inputs/ase", "{}"))
                self.shared = {"calculator": old.get("values", {}).get("Calculator", {}),
                               "custom_code": old.get("custom_code", ""), "execution": old.get("execution", {})}
            except (TypeError, ValueError):
                pass
        self.calc_page = FieldsPage(
            "Calculator", "Machine-learning interatomic potential (or other ASE calculator). The script runs with a "
            "Python interpreter that has the package of the calculator: environments are detected on the Run page. "
            "The calculator is shared by all the ML-potential tools.",
            ase_run.CALC_FIELDS, _values(ase_run.CALC_FIELDS, self.shared.get("calculator")), self.changed,
            extra=self.shared.get("custom_code", ""),
            extra_label="Custom calculator (Python lines defining `calc`; used with 'Custom (Python code)')",
            extra_placeholder="from ase.calculators.lj import LennardJones\ncalc = LennardJones(sigma=2.3, epsilon=0.4)")
        self.calc_note = QLabel()
        self.calc_note.setWordWrap(True)
        self.calc_note.setProperty("muted", True)
        self.calc_page.layout().itemAt(0).widget().widget().layout().insertWidget(2, self.calc_note)
        self.add_page("Calculator", self.calc_page)
        self.build_pages()
        self.structure_page = StructurePage(frame, default_structure(frame, self.state), self.changed,
                                            description="Cell and positions written to the structure files read by "
                                                        "the script.", units=("angstrom",),
                                            fix_text="Fix the selected atoms (FixAtoms)")
        self.add_page("Cell & positions", self.structure_page)
        self.exec_page = ExecutionPage("python", self.shared.get("execution", {}), self.changed,
                                       self.run_description, check=self._exe_problem, mpi=False)
        self.add_page("Run in pySNOW", self.exec_page)
        self.calc_page.widgets["calculator"].currentTextChanged.connect(lambda _t: self.exec_page.reselect())
        _run_button(self, "Write the script and the structures in the run directory, run it and follow it live")
        self.add_preview_page()
        self.finish_setup()

    # --- to be defined by the tasks ------------------------------------------------------------

    def build_pages(self):
        pass

    def task_files(self, stop_file="") -> dict:
        raise NotImplementedError

    def trajectory(self) -> str:
        raise NotImplementedError

    def live_output(self, directory):
        from snow.gui.core.runners import LiveOutput
        path = os.path.join(directory, self.trajectory())
        return LiveOutput(path, partial(ase_run.read_ase_run, log_path=ase_run.log_file(path)), self.code_label,
                          "ase-run")

    def task_state(self) -> dict:
        return {}

    def run_task(self):
        return self.code_label.lower().replace(" ", "-")

    # --- common --------------------------------------------------------------------------------

    def _package(self):
        return ase_run.CALCULATORS[self.calc_page.widgets["calculator"].currentText()].package

    def _exe_problem(self, exe):
        problem = _python_problem(exe, self._package())
        needed = self.tblite_needed()
        if problem or not needed:
            return problem
        version = _version_tuple(exe.packages.get("tblite", ""))
        if version is not None and version < needed[0]:
            return (f"tblite {exe.packages['tblite']} is too old for {needed[1]} (≥ {'.'.join(map(str, needed[0]))} "
                    "needed): choose pySNOW's environment (Tools → Install simulation codes and tools → xTB) or "
                    "update tblite in this one")
        return ""

    def tblite_needed(self):
        """(minimum tblite version, reason) for the current xTB settings, or None."""
        calc = self.calc_page.values()
        if calc["calculator"] != "xTB (tblite)":
            return None
        try:
            options = ase_run.xtb_options(calc)
        except ValueError:
            return None
        wanted = [k for k in ("charge", "multiplicity", "solvation") if k in options]
        return ((0, 4), "the " + ", ".join(wanted)) if wanted else None

    def calculator(self):
        return self.calc_page.values()

    def update_pages(self):
        needed = self.tblite_needed()
        if needed != getattr(self, "_tblite_needed", None):      # requirements changed: check the interpreters again
            self._tblite_needed = needed
            if hasattr(self, "exec_page"):
                self.exec_page.reselect()
        self.structure_page.update_info()
        name = self.calc_page.widgets["calculator"].currentText()
        self.calc_note.setText(ase_run.CALCULATORS[name].note)
        self.calc_page.show_relevant()
        custom = name == "Custom (Python code)"
        self.calc_page.extra.setVisible(custom)
        self.calc_page.extra_caption.setVisible(custom)

    def fixed(self):
        if self.structure_page.options().fix_selected and "Selection" in self.frame.properties:
            return np.flatnonzero(np.asarray(self.frame.properties["Selection"]).astype(bool)).tolist()
        return []

    def built(self, frame=None):
        """The frame as written to the structure file (cell and positions of the Cell & positions page)."""
        frame = self.frame if frame is None else frame
        cell, pos, periodic = build_cell(frame, self.structure_page.options())
        return Frame(frame.elements.copy(), pos, box=cell, pbc=tuple(periodic), properties=dict(frame.properties))

    def generate(self):
        return self.task_files()

    def warnings(self):
        out = []
        calc = self.calc_page.values()
        if calc["calculator"] == "EMT (ASE)":
            bad = sorted(set(self.frame.elements.tolist()) - {"Al", "Cu", "Ag", "Au", "Ni", "Pd", "Pt", "H", "C",
                                                             "N", "O"})
            if bad:
                out.append(f"EMT has no parameters for {', '.join(bad)}.")
        if calc["calculator"] == "fairchem UMA" and calc["fairchem_task"] == "omat" and not any(self.frame.pbc):
            out.append("UMA task 'omat' is for periodic materials: use 'omol' for molecules.")
        return out

    def run_live(self):
        from snow.gui.core.runners import STOP_FILE
        t = theme.current()
        try:
            files = self.task_files(STOP_FILE)
            exe = self.exec_page.validated()
            script = next(name for name in files if name.endswith(".py"))
            argv = [exe.path, "-u", script]
            env = {"OMP_NUM_THREADS": str(self.exec_page.threads.value()),
                   "MKL_NUM_THREADS": str(self.exec_page.threads.value()), "TF_CPP_MIN_LOG_LEVEL": "2"}
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            self.error.setStyleSheet(f"color: {t.danger};")
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        self.write_files(directory, files)
        self.save_state()
        trajectory = os.path.join(directory, self.trajectory())
        for path in (trajectory, ase_run.log_file(trajectory)):
            if os.path.exists(path):
                os.remove(path)        # the script starts them again: do not show an older run
        self.run_request = {"directory": directory, "argv": argv, "env": env, "code": self.code_label,
                            "run": self.live_output(directory),
                            "stdout": os.path.basename(ase_run.log_file(trajectory))}
        self.accept()

    def collect_state(self):
        return {"structure": asdict(self.structure_page.options()), **self.task_state()}

    def save_state(self):
        super().save_state()
        shared = {"calculator": self.calc_page.values(), "custom_code": self.calc_page.extra_text(),
                  "execution": self.exec_page.state()}
        try:
            QSettings("pySNOW", "snow-gui").setValue(SHARED_KEY, json.dumps(shared))
        except (TypeError, ValueError):
            pass


def _show_results_after(name):
    """post hook of a run: show the results file `name` of the run directory, if it was written."""
    def post(window, run=None):
        path = os.path.join(window.live_run.directory, name)
        if os.path.exists(path):
            window.show_results(path)
    return post


# ==============================================================================================
# Protocols
# ==============================================================================================

class AseRunDialog(AseCalcDialog):
    settings_key = "inputs/ase"

    def run_task(self):
        """'ml-relax', 'ml-md-anneal'...: the kinds of the protocol stages."""
        try:
            kinds = list(dict.fromkeys(st.kind for st in self.stages_page.stages))
        except Exception:
            kinds = []
        return "ml-" + "-".join(kinds[:3]) if kinds else "ml"
    title = "ML potentials / ASE run"
    run_description = ("Run the script from pySNOW with a Python interpreter that has the package of the "
                       "calculator (conda/mamba environments are detected automatically): the frames are shown while "
                       "they are written. Stop ends the current stage cleanly and skips the next ones (final.xyz is "
                       "still written).")

    def build_pages(self):
        values = ase_run.default_values()
        values["Run"].update({k: v for k, v in self.state.get("values", {}).get("Run", {}).items()
                              if k in values["Run"]})
        self.stages_page = StagesPage(ase_run.stages_from_state(self.state.get("stages", []))
                                      or ase_run.PRESETS["Relax"], self.changed)
        self.add_page("Protocol", self.stages_page)
        self.run_page = FieldsPage("Output", "Files written by the script. The trajectory (extended XYZ with "
                                   "energies, forces, stage, step, temperature and time) is followed live.",
                                   ase_run.RUN_FIELDS, values["Run"], self.changed)
        self.add_page("Output", self.run_page)

    def values(self):
        return {"Calculator": self.calc_page.values(), "Run": self.run_page.values()}

    def trajectory(self):
        return self.run_page.values()["trajectory"]

    def task_files(self, stop_file=""):
        values = self.values()
        structure = self.structure_page.options()
        script = ase_run.script(self.frame, values, self.stages_page.stages, self.calc_page.extra_text(),
                                self.fixed(), stop_file)
        return {values["Run"]["script_file"]: script,
                values["Run"]["structure_file"]: structure_xyz(self.frame, structure)}

    # kept for compatibility with earlier versions of the dialog
    def _files(self, stop_file=""):
        return self.task_files(stop_file)

    def task_state(self):
        return {"values": self.values(), "custom_code": self.calc_page.extra_text(),
                "stages": ase_run.stages_state(self.stages_page.stages), "execution": self.exec_page.state()}


# ==============================================================================================
# NEB
# ==============================================================================================

class NebDialog(AseCalcDialog):
    settings_key = "inputs/neb"
    title = "NEB (minimum energy path)"
    code_label = "NEB"
    run_description = ("Run the NEB from pySNOW: the band (one frame per image) is shown and updated while the "
                       "optimizer runs, with the energy profile along the path in the run panel. Stop ends the "
                       "optimization and keeps the current band.")

    def build_pages(self):
        page, layout = page_frame(
            "End points", "The initial state is the structure on screen. The final state is another frame of the "
            "same trajectory or a structure file, with the same atoms. Atoms in a different order (e.g. structures "
            "from different runs) can be matched element by element.")
        form = QFormLayout()
        layout.addLayout(form)
        self.final_source = QComboBox()
        self.final_source.addItems(["Frame of the current trajectory", "Structure file"])
        form.addRow("Final state", self.final_source)
        n = self.window.pipeline.n_frames if self.window is not None and self.window.pipeline.source else 1
        self.final_frame = QSpinBox()
        self.final_frame.setRange(0, max(n - 1, 0))
        self.final_frame.setValue(min(self.state.get("final_frame", n - 1), n - 1))
        form.addRow("Frame", self.final_frame)
        row = QHBoxLayout()
        self.final_file = QLineEdit(self.state.get("final_file", ""))
        browse = QPushButton()
        browse.setIcon(icons.icon("open"))
        browse.clicked.connect(self._browse)
        row.addWidget(self.final_file, 1)
        row.addWidget(browse)
        form.addRow("File (last frame)", row)
        self.match_atoms = QCheckBox("Match the atoms of the final state to the initial one (same element)")
        self.match_atoms.setChecked(self.state.get("match_atoms", False))
        form.addRow(self.match_atoms)
        self.endpoint_info = QLabel()
        self.endpoint_info.setWordWrap(True)
        self.endpoint_info.setProperty("muted", True)
        layout.addWidget(self.endpoint_info)
        layout.addStretch(1)
        self.final_source.setCurrentIndex(self.state.get("final_source", 0))
        for w in (self.final_source, self.final_frame, self.final_file, self.match_atoms):
            signal = getattr(w, "currentIndexChanged", None) or getattr(w, "valueChanged", None) or \
                getattr(w, "textChanged", None) or w.toggled
            signal.connect(self.changed)
        self.add_page("End points", page)
        self.neb_page = FieldsPage("Path", "Number of images, climbing image (exact saddle point), initial path "
                                   "and convergence. With ML potentials, all images share one calculator.",
                                   ase_tasks.NEB_FIELDS, _values(ase_tasks.NEB_FIELDS, self.state.get("neb")),
                                   self.changed)
        self.add_page("Path", self.neb_page)

    def _browse(self):
        from snow.gui.core.io import FILE_FILTER
        path, _ = QFileDialog.getOpenFileName(self, "Final state", self.directory, FILE_FILTER)
        if path:
            self.final_file.setText(path)
            self.final_source.setCurrentIndex(1)

    def final_state(self):
        if self.final_source.currentIndex() == 0:
            w = self.window
            if w is None or w.pipeline.source is None:
                raise ValueError("No trajectory loaded")
            final, _ = w.pipeline.evaluate(self.final_frame.value(), w.pipeline.snapshot())
        else:
            from snow.gui.core.io import open_source
            path = self.final_file.text().strip()
            if not path:
                raise ValueError("Choose the file of the final state (End points page)")
            source = open_source(path)
            final = source.get_frame(source.n_frames - 1)
        if final.n_atoms != self.frame.n_atoms:
            raise ValueError(f"The final state has {final.n_atoms} atoms, the initial one {self.frame.n_atoms}")
        if self.match_atoms.isChecked():
            from snow.gui.core.compare import match
            m = match(self.frame.positions, final.positions, self.frame.elements, final.elements, align=False,
                      permute=True)
            final = final.copy()
            final.elements, final.positions = final.elements[m.permutation], final.positions[m.permutation]
        elif list(final.elements) != list(self.frame.elements):
            raise ValueError("The atoms of the final state are in a different order: check 'Match the atoms'")
        return final

    def update_pages(self):
        super().update_pages()
        from_file = self.final_source.currentIndex() == 1
        self.final_frame.setEnabled(not from_file)
        self.final_file.setEnabled(from_file)
        try:
            final = self.final_state()
            d = np.linalg.norm(final.positions - self.frame.positions, axis=1)
            self.endpoint_info.setText(f"{self.frame.n_atoms} atoms; displacement between the end points: largest "
                                       f"{d.max():.3f} Å (atom {int(np.argmax(d))}), total {np.sqrt((d ** 2).sum()):.3f} Å")
        except Exception as err:
            self.endpoint_info.setText(f"⚠ {err}")

    def trajectory(self):
        return "neb_band.extxyz"

    def task_files(self, stop_file=""):
        initial = self.built()
        final_raw = self.final_state()
        final = Frame(final_raw.elements, final_raw.positions + (initial.positions[0] - self.frame.positions[0]),
                      box=initial.box, pbc=initial.pbc)        # same cell and shift as the initial state
        neb = self.neb_page.values()
        script = ase_tasks.neb_script(initial, final, self.calculator(), neb, self.calc_page.extra_text(),
                                      self.fixed(), stop_file, self.trajectory())
        opts = self.structure_page.options()
        opts.cell_mode = "frame"
        return {"neb.py": script, "initial.xyz": structure_xyz(initial, opts), "final.xyz": structure_xyz(final, opts)}

    def live_output(self, directory):
        from snow.gui.core.runners import LiveOutput
        path = os.path.join(directory, self.trajectory())
        return LiveOutput(path, partial(ase_tasks.read_neb, log_path=ase_run.log_file(path)), "NEB", "neb-band",
                          replaces_steps=True, post=_show_results_after("neb.json"))

    def task_state(self):
        return {"neb": self.neb_page.values(), "final_source": self.final_source.currentIndex(),
                "final_frame": self.final_frame.value(), "final_file": self.final_file.text(),
                "match_atoms": self.match_atoms.isChecked()}


# ==============================================================================================
# Vibrations and phonons
# ==============================================================================================

class VibrationsDialog(AseCalcDialog):
    settings_key = "inputs/vibrations"
    title = "Vibrations / phonons"
    code_label = "Vibrations"
    run_description = ("Run from pySNOW: the relaxation and every displaced configuration are shown while they are "
                       "computed; at the end the normal modes (or the phonon bands) appear in the data inspector, and "
                       "the modes can be animated in the viewport.")

    def build_pages(self):
        n_sel = int(np.asarray(self.frame.properties.get("Selection", [])).astype(bool).sum())
        self.vib_page = FieldsPage(
            "Vibrations", "Vibrations: finite-difference Hessian with central differences (6 calculations per atom), "
            "normal modes and frequencies (imaginary modes are negative), zero-point energy. With 'Only the selected "
            f"atoms' the other atoms are frozen ({n_sel} selected now): typical for adsorbates. Phonons: band "
            "structure along the standard path of the cell and density of states, from a supercell.",
            ase_tasks.VIB_FIELDS, _values(ase_tasks.VIB_FIELDS, self.state.get("vib")), self.changed)
        self.add_page("Vibrations", self.vib_page)

    def update_pages(self):
        super().update_pages()
        self.vib_page.show_relevant()

    def trajectory(self):
        return "vib.extxyz"

    def task_files(self, stop_file=""):
        vib = self.vib_page.values()
        selected = np.flatnonzero(np.asarray(self.frame.properties.get("Selection", np.zeros(self.frame.n_atoms)))
                                  .astype(bool)).tolist()
        fixed = [] if vib["only_selected"] else self.fixed()
        script = ase_tasks.vib_script(self.built(), self.calculator(), vib, self.calc_page.extra_text(), fixed,
                                      selected, stop_file, self.trajectory())
        return {"vib.py": script, "structure.xyz": structure_xyz(self.frame, self.structure_page.options())}

    def live_output(self, directory):
        out = super().live_output(directory)
        name = "phonons.json" if self.vib_page.values()["mode"] == "phonons" else "vib.json"
        out.post = _show_results_after(name)
        out.code = "Vibrations"
        return out

    def task_state(self):
        return {"vib": self.vib_page.values()}


# ==============================================================================================
# Adsorption energies
# ==============================================================================================

SITE_KINDS = ["atop", "bridge", "three-hollow", "four-hollow"]


class AdsorptionDialog(AseCalcDialog):
    settings_key = "inputs/adsorption"
    title = "Adsorption energies"
    code_label = "Adsorption"
    run_description = ("Run from pySNOW: the substrate, the isolated molecule and every configuration are relaxed "
                       "one after the other and shown live; the table of adsorption energies appears in the data "
                       "inspector at the end (and is updated after every configuration in adsorption.json).")

    def build_pages(self):
        from snow.catalysis import molecules
        st = self.state.get("sites", {})
        page, layout = page_frame(
            "Adsorbate & sites", "One molecule per configuration, on the symmetry-distinct sites of the structure "
            "on screen (sites with the same environment of neighbours are computed once). The structure must be the "
            "clean substrate (slab or cluster). Fix the bottom layers of slabs by selecting them and checking 'Fix "
            "the selected atoms' (Cell & positions page).")
        form = QFormLayout()
        layout.addLayout(form)
        self.molecule = QComboBox()
        self.molecule.addItems(list(molecules.available_molecules()))
        self.molecule.setCurrentText(st.get("molecule", "O"))
        form.addRow("Molecule", self.molecule)
        kinds = QHBoxLayout()
        self.kind_boxes = {}
        for kind in SITE_KINDS:
            box = QCheckBox(kind)
            box.setChecked(kind in st.get("kinds", ["atop", "bridge", "three-hollow"]))
            box.toggled.connect(self._sites_changed)
            kinds.addWidget(box)
            self.kind_boxes[kind] = box
        form.addRow("Sites", kinds)
        nn = self._nn_distance()
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0.5, 20)
        self.cutoff.setDecimals(3)
        self.cutoff.setValue(st.get("cutoff", round(1.2 * nn, 3)) if st.get("n_atoms") == self.frame.n_atoms
                             else round(1.2 * nn, 3))
        form.addRow("Neighbour cutoff (Å)", self.cutoff)
        self.surface_cn = QSpinBox()
        self.surface_cn.setRange(1, 30)
        self.surface_cn.setValue(st.get("surface_cn", 12))
        form.addRow("Surface atoms: CN <", self.surface_cn)
        self.facing = QComboBox()
        self.facing.addItems(["all", "+z", "-z", "+x", "-x", "+y", "-y"])
        periodic_slab = self.frame.box is not None and any(self.frame.pbc)
        self.facing.setCurrentText(st.get("facing", "+z" if periodic_slab else "all"))
        self.facing.setToolTip("+z: only the top surface of a slab")
        form.addRow("Only sites facing", self.facing)
        self.pbc = QCheckBox("Periodic boundaries")
        self.pbc.setChecked(periodic_slab)
        self.pbc.setEnabled(self.frame.box is not None)
        form.addRow(self.pbc)
        self.bond = QDoubleSpinBox()
        self.bond.setRange(0, 5)
        self.bond.setDecimals(3)
        self.bond.setSingleStep(0.05)
        self.bond.setValue(st.get("bond", 0.0))
        form.addRow("Bond to site atoms (Å, 0 = typical)", self.bond)
        self.max_sites = QSpinBox()
        self.max_sites.setRange(1, 500)
        self.max_sites.setValue(st.get("max_sites", 20))
        form.addRow("Max configurations", self.max_sites)
        find = QPushButton("Find sites")
        find.setIcon(icons.icon("refresh"))
        find.clicked.connect(self.find_sites)
        form.addRow(find)
        self.sites_info = QLabel()
        self.sites_info.setWordWrap(True)
        self.sites_info.setProperty("muted", True)
        layout.addWidget(self.sites_info)
        layout.addStretch(1)
        for w in (self.cutoff, self.bond):
            w.valueChanged.connect(self._sites_changed)
        for w in (self.surface_cn, self.max_sites):
            w.valueChanged.connect(self._sites_changed)
        self.facing.currentTextChanged.connect(self._sites_changed)
        self.molecule.currentTextChanged.connect(self._sites_changed)
        self.pbc.toggled.connect(self._sites_changed)
        self.add_page("Adsorbate & sites", page)
        self.ads_page = FieldsPage("Relaxations", "Relaxation settings and the reference energy of the molecule.",
                                   ase_tasks.ADS_FIELDS, _values(ase_tasks.ADS_FIELDS, self.state.get("ads")),
                                   self.changed)
        self.add_page("Relaxations", self.ads_page)
        self._sites = None

    def _nn_distance(self):
        from scipy.spatial import cKDTree
        if self.frame.n_atoms < 2:
            return 2.5
        return float(np.median(cKDTree(self.frame.positions).query(self.frame.positions, k=2)[0][:, 1]))

    def _sites_changed(self, *args):
        self._sites = None
        self.sites_info.setText("Press 'Find sites' (or run) to search the sites.")
        self.changed()

    def find_sites(self):
        t = theme.current()
        try:
            substrate = self.built()
            kinds = [k for k, b in self.kind_boxes.items() if b.isChecked()]
            if not kinds:
                raise ValueError("Choose at least one kind of site")
            if "Adsorbate" in self.frame.properties and np.any(np.asarray(self.frame.properties["Adsorbate"])):
                raise ValueError("The structure already has adsorbates: use the clean substrate")
            sites = ase_tasks.unique_sites(substrate, kinds, self.cutoff.value(), self.surface_cn.value(),
                                           self.facing.currentText(), self.pbc.isChecked(),
                                           max_sites=self.max_sites.value())
            configs = ase_tasks.build_configurations(substrate, self.molecule.currentText(), sites, self.bond.value())
            self._sites = [(s, c) for s, c in zip(sites, configs) if c is not None]
            counts = {k: sum(s.type == k for s, _ in self._sites) for k in kinds}
            skipped = len(sites) - len(self._sites)
            self.sites_info.setText(f"{len(self._sites)} distinct configuration(s): " +
                                    ", ".join(f"{v} {k}" for k, v in counts.items()) +
                                    (f" ({skipped} site(s) skipped: the molecule overlaps other atoms)" if skipped
                                     else ""))
            self.sites_info.setStyleSheet(f"color: {t.muted};")
        except Exception as err:
            self._sites = []
            self.sites_info.setText(f"⚠ {err}")
            self.sites_info.setStyleSheet(f"color: {t.danger};")
        return self._sites

    def trajectory(self):
        return "adsorption.extxyz"

    def task_files(self, stop_file=""):
        sites = self._sites if self._sites is not None else self.find_sites()
        if not sites:
            raise ValueError("No adsorption configurations (Adsorbate & sites page)")
        substrate = self.built()
        script = ase_tasks.adsorption_script(
            self.calculator(), self.ads_page.values(), substrate.n_atoms,
            [{"type": s.type, "atoms": s.atoms} for s, _ in sites], self.calc_page.extra_text(), self.fixed(),
            stop_file, self.trajectory())
        opts = self.structure_page.options()
        opts.cell_mode = "frame"
        return {"adsorption.py": script, "substrate.xyz": structure_xyz(substrate, opts),
                "molecule.xyz": ase_tasks.molecule_xyz(self.molecule.currentText()),
                "configs.extxyz": ase_tasks.configs_extxyz(substrate, [c for _, c in sites])}

    def generate(self):
        if self._sites is None:
            return {"(sites)": "Press 'Find sites' on the 'Adsorbate & sites' page to generate the configurations."}
        return self.task_files()

    def live_output(self, directory):
        out = super().live_output(directory)
        out.post = _show_results_after("adsorption.json")
        out.code = "Adsorption"
        return out

    def task_state(self):
        return {"ads": self.ads_page.values(),
                "sites": {"molecule": self.molecule.currentText(),
                          "kinds": [k for k, b in self.kind_boxes.items() if b.isChecked()],
                          "cutoff": self.cutoff.value(), "surface_cn": self.surface_cn.value(),
                          "facing": self.facing.currentText(), "bond": self.bond.value(),
                          "max_sites": self.max_sites.value(), "n_atoms": self.frame.n_atoms}}


# ==============================================================================================
# xTB electronic properties
# ==============================================================================================

class XtbPropertiesDialog(AseCalcDialog):
    settings_key = "inputs/xtb_properties"
    title = "xTB electronic properties"
    code_label = "xTB properties"
    run_description = ("Run from pySNOW with a Python interpreter that has tblite (≥ 0.4 for bond orders, solvation, "
                       "charged and open-shell systems): at the end the charges, Fukui indices, bond orders, orbitals "
                       "and the UV/Vis spectrum appear in the data inspector, and the atoms can be colored by them.")

    def build_pages(self):
        box = self.calc_page.widgets["calculator"]
        box.setCurrentText("xTB (tblite)")
        box.setEnabled(False)                      # the properties come from the xTB wave function
        box.setToolTip("The electronic properties need xTB (tblite)")
        stda = xtb_tasks.stda_executables()
        self.props_page = FieldsPage(
            "Properties", "Single point with xTB (charge, spin and solvent on the Calculator page): Mulliken charges, "
            "Wiberg bond orders, dipole, orbital energies and HOMO-LUMO gap. Fukui indices: charges of the cation and "
            "of the anion at the same geometry; f⁺ marks the sites attacked by nucleophiles, f⁻ by electrophiles, "
            "f⁰ by radicals (reactive sites of clusters and adsorbates). UV/Vis: sTDA-xTB "
            + ("(installed)." if stda else "(not installed: Tools → Install simulation codes and tools → "
                                           "sTDA-xTB)."),
            xtb_tasks.PROPS_FIELDS, _values(xtb_tasks.PROPS_FIELDS, self.state.get("props")), self.changed)
        if not stda:
            self.props_page.widgets["uvvis"].setChecked(False)
            self.props_page.widgets["uvvis"].setEnabled(False)
        self.add_page("Properties", self.props_page)

    def tblite_needed(self):
        needed = super().tblite_needed()
        if needed is None and hasattr(self, "props_page") and self.props_page.values()["fukui"]:
            return (0, 4), "Fukui indices (charged and open-shell ions)"
        return needed

    def update_pages(self):
        super().update_pages()
        self.props_page.show_relevant()

    def trajectory(self):
        return "props.extxyz"

    def task_files(self, stop_file=""):
        script = xtb_tasks.props_script(self.built(), self.calculator(), self.props_page.values(),
                                        self.calc_page.extra_text(), self.fixed(), stop_file, self.trajectory())
        return {"props.py": script, "structure.xyz": structure_xyz(self.frame, self.structure_page.options())}

    def live_output(self, directory):
        out = super().live_output(directory)
        out.post = _show_results_after("props.json")
        out.code = "xTB properties"
        return out

    def task_state(self):
        return {"props": self.props_page.values()}


# ==============================================================================================
# Training data for machine-learning potentials
# ==============================================================================================

class DatasetDialog(AseCalcDialog):
    settings_key = "inputs/ml_dataset"
    title = "ML training data"
    code_label = "Dataset"
    run_description = ("Run from pySNOW: the MD trajectories are shown while they are sampled; at the end the "
                       "dataset summary (configurations, energies, forces) and the command to fine-tune MACE on it "
                       "appear in the data inspector.")

    def build_pages(self):
        if not self.state:                          # first use: xTB is the usual reference for small systems
            self.calc_page.widgets["calculator"].setCurrentText("xTB (tblite)")
        self.ds_page = FieldsPage(
            "Sampling", "Configurations for training or fine-tuning a machine-learning potential: Langevin MD at "
            "every temperature from the (relaxed) structure, a configuration kept every few steps, plus rattled "
            "copies of the relaxed structure; each configuration is labelled with the energy and forces of the "
            "calculator (REF_energy, REF_forces, REF_stress for crystals) and the set is split at random into "
            "train.extxyz and valid.extxyz. Higher temperatures explore more, but keep them below melting or "
            "decomposition unless that is what the potential must learn.",
            xtb_tasks.DATASET_FIELDS, _values(xtb_tasks.DATASET_FIELDS, self.state.get("dataset")), self.changed)
        self.add_page("Sampling", self.ds_page)

    def update_pages(self):
        super().update_pages()
        self.ds_page.show_relevant()

    def trajectory(self):
        return "dataset_md.extxyz"

    def task_files(self, stop_file=""):
        script = xtb_tasks.dataset_script(self.built(), self.calculator(), self.ds_page.values(),
                                          self.calc_page.extra_text(), self.fixed(), stop_file, self.trajectory())
        return {"dataset.py": script, "structure.xyz": structure_xyz(self.frame, self.structure_page.options())}

    def live_output(self, directory):
        out = super().live_output(directory)
        out.post = _show_results_after("dataset.json")
        out.code = "Dataset"
        return out

    def task_state(self):
        return {"dataset": self.ds_page.values()}


__all__ = ["AseRunDialog", "NebDialog", "VibrationsDialog", "AdsorptionDialog", "XtbPropertiesDialog",
           "DatasetDialog"]
