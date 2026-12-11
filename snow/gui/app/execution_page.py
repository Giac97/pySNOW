"""'Run in pySNOW' page of the input generators: executable, parallelization and run directory."""

import os
import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.input_widgets import page_frame
from snow.gui.core.runners import in_own_env

_FOUND = {}   # (code, path) -> probed executable, once per session

TITLES = {"lammps": "LAMMPS executable", "pw.x": "pw.x executable", "siesta": "SIESTA executable",
          "python": "Python interpreter"}


def _finder(code, require=()):
    if code == "lammps":
        from snow.gui.core.lammps_run import find_executables
        return lambda extra: find_executables(extra)
    from snow.gui.core.runners import find_executables
    return lambda extra: find_executables(code, extra, require)


def _prober(code):
    if code == "lammps":
        from snow.gui.core.lammps_run import probe
        return probe
    from snow.gui.core.runners import probe
    return lambda path: probe(code, path)


_CODE_PREFIX = {"pw.x": "qe", "lammps": "lammps", "siesta": "siesta", "python": ""}   # python: the task names it


def default_runs_root():
    return os.environ.get("SNOW_RUNS_DIR") or os.path.join(os.path.expanduser("~"), "pySNOW_runs")


def run_parent_for(source_path):
    """Default parent of run folders for a structure file: its folder, unless it is a temporary/cache location
    (built or downloaded structures) or not writable: then ~/pySNOW_runs."""
    if not source_path:
        return default_runs_root()
    folder = os.path.dirname(os.path.abspath(source_path))
    hidden = any(part.startswith(".") for part in folder.split(os.sep) if part)
    temporary = folder.startswith(("/tmp", "/var/tmp")) or "/.cache/" in folder + "/"
    if hidden or temporary or not os.access(folder, os.W_OK):
        return default_runs_root()
    return folder


def _safe(text):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(text)).strip("_")[:60]


def new_run_folder(parent, code, label="", create=True):
    """A new folder <parent>/<code>_<label>_<YYYYmmdd-HHMMSS> (suffix _2, _3... if it exists)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = "_".join(p for p in (_CODE_PREFIX.get(code, _safe(code.replace(".", ""))), _safe(label), stamp) if p)
    name = name if "_" in name else f"run_{name}"
    path = os.path.join(os.path.expanduser(parent), name)
    k = 1
    while os.path.exists(path):
        k += 1
        path = os.path.join(os.path.expanduser(parent), f"{name}_{k}")
    if create:
        os.makedirs(path)
    return path


class ExecutionPage(QWidget):
    """Choice of the executable (detected in PATH and conda/mamba environments), MPI processes, OpenMP threads and
    run directory.

    check(executable) returns a problem with the chosen executable ('' if none), e.g. a missing pair style or
    Python package.
    """

    def __init__(self, code, state, on_change, description, check=None, require=(), mpi=True, worker_factory=None):
        super().__init__()
        self.code = code
        self.on_change = on_change
        self.check = check or (lambda exe: "")
        self.require = tuple(require)
        page, layout = page_frame("Run in pySNOW", description)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)
        form = QFormLayout()
        layout.addLayout(form)
        row = QHBoxLayout()
        self.executable = QComboBox()
        self.executable.setEditable(True)
        self.executable.setMinimumWidth(380)
        self.executable.setEditText(state.get("executable", ""))
        self.executable.lineEdit().setPlaceholderText("detected automatically")
        self.executable.currentTextChanged.connect(lambda _t: self._executable_changed())
        self.executable.activated.connect(self._activated)
        self.executable.lineEdit().textEdited.connect(lambda _t: setattr(self, "_explicit", True))
        self._explicit = False     # chosen by the user in this session (otherwise pySNOW's own installation wins)
        row.addWidget(self.executable, 1)
        browse = QPushButton()
        browse.setIcon(icons.icon("open"))
        browse.clicked.connect(self._browse)
        self.detect = QPushButton("Detect")
        self.detect.setIcon(icons.icon("refresh"))
        self.detect.setToolTip("Look for the program in PATH and in the conda/mamba environments")
        self.detect.clicked.connect(lambda: self.find(force=True))
        self.install = QPushButton("Install…")
        self.install.setIcon(icons.icon("load"))
        self.install.setToolTip("Install this program with pySNOW (in its own environment, no admin rights)")
        self.install.clicked.connect(self._install)
        row.addWidget(browse)
        row.addWidget(self.detect)
        row.addWidget(self.install)
        form.addRow(TITLES.get(code, "Executable"), row)
        self.info = QLabel()
        self.info.setWordWrap(True)
        form.addRow("", self.info)
        cpus = os.cpu_count() or 1
        self.ranks = QSpinBox()
        self.ranks.setRange(1, cpus)
        self.ranks.setValue(min(state.get("ranks", 1), cpus))
        self.ranks.setToolTip("mpirun -np N (MPI builds only)")
        self.threads = QSpinBox()
        self.threads.setRange(1, cpus)
        self.threads.setValue(min(state.get("threads", 1), cpus))
        self.threads.setToolTip("OMP_NUM_THREADS")
        if mpi:
            form.addRow("MPI processes", self.ranks)
        else:
            self.ranks.setVisible(False)
        form.addRow("Threads per process", self.threads)
        # run folder: a new folder for every run (default) or a given folder
        self.dir_mode = QComboBox()
        self.dir_mode.addItem("New folder for every run", "new")
        self.dir_mode.addItem("This folder", "fixed")
        mode = state.get("dir_mode", "new")
        self.dir_mode.setCurrentIndex(0 if mode != "fixed" else 1)
        form.addRow("Run folder", self.dir_mode)
        self.directory = QLineEdit(state.get("parent", "") if mode != "fixed" else state.get("directory", ""))
        drow = QHBoxLayout()
        drow.addWidget(self.directory, 1)
        dbrowse = QPushButton()
        dbrowse.setIcon(icons.icon("open"))
        dbrowse.clicked.connect(self._browse_directory)
        drow.addWidget(dbrowse)
        self.dir_label = QLabel("In")
        form.addRow(self.dir_label, drow)
        self.dir_preview = QLabel()
        self.dir_preview.setWordWrap(True)
        self.dir_preview.setProperty("muted", True)
        self.dir_preview.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("", self.dir_preview)
        self.run_label = ""            # set by the dialogs: e.g. 'Au4_scf' (formula and calculation)
        self.base_directory = ""
        self.dir_mode.currentIndexChanged.connect(self._dir_mode_changed)
        self.directory.textChanged.connect(lambda _t: self.update_preview())
        self._dir_mode_changed()
        self.extra_layout = layout          # pages may add notes below
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addStretch(1)
        layout.addWidget(self.message)
        from snow.gui.app.code_dialogs import _Worker
        self.worker = _Worker(self, self.message, [self.detect])
        for w in (self.ranks, self.threads):
            w.valueChanged.connect(lambda _v: on_change())
        self.find()

    # --- executables ---------------------------------------------------------------------------

    def _activated(self, i):
        self._explicit = True
        self.executable.setEditText(self.executable.itemData(i) or self.executable.itemText(i))

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, TITLES.get(self.code, "Executable"),
                                              os.path.dirname(self.executable.currentText()))
        if path:
            self._explicit = True
            self.executable.setEditText(path)

    def _install(self):
        from snow.gui.app.components_dialog import components_for, open_installer
        if open_installer(self.window(), components_for(self.code, self.require)):
            self.find(force=True)

    def _browse_directory(self):
        title = "Parent folder of the runs" if self.dir_mode.currentData() == "new" else "Run folder"
        path = QFileDialog.getExistingDirectory(self, title, self.directory.text() or self.base_directory
                                                or os.path.expanduser("~"))
        if path:
            self.directory.setText(path)

    def find(self, force=False):
        known = [exe for (code, _), exe in _FOUND.items() if code == self.code]
        if known and not force:
            self._found(known)
            return
        current = self.executable.currentText().strip()
        finder = _finder(self.code, self.require)
        self.worker.run(lambda: finder([current] if current else []), self._found,
                        f"Looking for {TITLES.get(self.code, 'executables').lower()}s…")

    def _found(self, executables):
        for exe in executables:
            _FOUND[(self.code, exe.path)] = exe
        current = self.executable.currentText().strip()
        self.executable.blockSignals(True)
        self.executable.clear()
        t = theme.current()
        usable = [e for e in executables if e.ok and not self.check(e)]
        for exe in executables:
            good = exe.ok and not self.check(exe)
            self.executable.addItem(icons.icon("check" if good else "warning", color=t.success if good else t.danger),
                                    exe.label(), exe.path)
        known = _FOUND.get((self.code, current))
        own = [e for e in usable if in_own_env(e.path)]
        if not current or (known is not None and (not known.ok or self.check(known)) and usable):
            current = usable[0].path if usable else (executables[0].path if executables else "")
        elif own and not self._explicit and not in_own_env(current):
            current = own[0].path      # a remembered choice gives way to the programs installed from Tools
        self.executable.setEditText(current)
        self.executable.blockSignals(False)
        self.worker.say(f"{len(usable)} usable executable(s) found." if usable else
                        f"No usable {TITLES.get(self.code, 'executable').lower()} found: choose it, or install it "
                        "with 'Install…'.", "muted" if usable else "danger")
        self.install.setProperty("accent", not usable)
        self.install.style().unpolish(self.install)
        self.install.style().polish(self.install)
        self._executable_changed()

    def selected(self):
        path = os.path.expanduser(self.executable.currentText().strip())
        if not path:
            return None
        if (self.code, path) not in _FOUND:
            _FOUND[(self.code, path)] = _prober(self.code)(path)
        return _FOUND[(self.code, path)]

    def _executable_changed(self):
        path = os.path.expanduser(self.executable.currentText().strip())
        exe = _FOUND.get((self.code, path))
        t = theme.current()
        if exe is None:
            self.info.setText("Not checked yet: it is checked when the run starts." if path else "")
            theme.set_status(self.info, "muted")
        elif not exe.ok:
            self.info.setText(f"⚠ Not working: {exe.error}")
            theme.set_status(self.info, "danger")
        else:
            problem = self.check(exe)
            self.info.setText(exe.label().split("  ", 1)[-1].strip("()") +
                              (f"<br><span style='color:{t.danger}'>⚠ {problem}</span>" if problem else ""))
            theme.set_status(self.info, "muted")
        self.ranks.setEnabled(exe is None or (exe.ok and exe.mpi))
        self.on_change()

    def refresh_check(self):
        self._executable_changed()

    def reselect(self):
        """Check again after a change of the requirements, switching to a usable executable if needed."""
        known = [exe for (code, _), exe in _FOUND.items() if code == self.code]
        if known:
            self._found(known)
        else:
            self.refresh_check()

    # --- run -----------------------------------------------------------------------------------

    def validated(self):
        """The chosen executable, or ValueError with the reason it cannot be used."""
        exe = self.selected()
        if exe is None:
            raise ValueError(f"Choose the {TITLES.get(self.code, 'executable').lower()} (Run in pySNOW page)")
        if not exe.ok:
            raise ValueError(f"{exe.path} does not work: {exe.error}")
        problem = self.check(exe)
        if problem:
            raise ValueError(problem)
        return exe

    def _dir_mode_changed(self, *args):
        new = self.dir_mode.currentData() == "new"
        self.dir_label.setText("In" if new else "Folder")
        self.directory.setPlaceholderText("next to the structure file (or ~/pySNOW_runs)" if new
                                          else "folder of the run (files with the same names are overwritten)")
        self.update_preview()

    def set_run_label(self, label, base_directory=None):
        """Name parts of new run folders (e.g. formula and calculation) and their default parent folder."""
        self.run_label = label
        if base_directory is not None:
            self.base_directory = base_directory
        self.update_preview()

    def next_directory(self, base_directory=None):
        """The folder the next run would use (not created)."""
        text = os.path.expanduser(self.directory.text().strip())
        if self.dir_mode.currentData() == "fixed" and text:
            return text
        parent = text or base_directory or self.base_directory or default_runs_root()
        return new_run_folder(parent, self.code, self.run_label, create=False)

    def update_preview(self):
        if not hasattr(self, "dir_preview"):
            return
        path = self.next_directory()
        self.dir_preview.setText(f"Next run: {path}")

    def run_directory(self, parent, base_directory, label=None):
        """The run directory (created): a new unique folder, or the given one (None if the user cancels because it
        is not empty)."""
        if label is not None:
            self.run_label = label
        text = os.path.expanduser(self.directory.text().strip())
        if self.dir_mode.currentData() == "fixed" and text:
            directory = text
            if os.path.isdir(directory) and os.listdir(directory):
                if QMessageBox.question(parent, "Run folder not empty",
                                        f"{directory} is not empty: files with the same names are overwritten. "
                                        "Continue?") != QMessageBox.Yes:
                    return None
            os.makedirs(directory, exist_ok=True)
            return directory
        directory = new_run_folder(text or base_directory or self.base_directory or default_runs_root(), self.code,
                                   self.run_label, create=True)
        self.update_preview()
        return directory

    def state(self):
        mode = self.dir_mode.currentData()
        text = self.directory.text().strip()
        return {"executable": self.executable.currentText().strip(), "ranks": self.ranks.value(),
                "threads": self.threads.value(), "dir_mode": mode,
                "parent": text if mode == "new" else "", "directory": text if mode == "fixed" else ""}
