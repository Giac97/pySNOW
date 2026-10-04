"""Install / remove the simulation codes, tools and ML potentials managed by pySNOW (snow.gui.core.components)."""

import threading

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from snow.gui.app import icons, theme
from snow.gui.core import components as C

# components offered when a Run page finds no usable program
FOR_CODE = {"pw.x": ["qe"], "lammps": ["lammps"], "siesta": ["siesta"]}
FOR_PACKAGE = {"gpaw": "gpaw", "mace": "mace", "tensorpotential": "grace", "tblite": "xtb", "larch": "larch"}


def components_for(code, require=()):
    keys = list(FOR_CODE.get(code, []))
    keys += [FOR_PACKAGE[r] for r in require if r in FOR_PACKAGE]
    return keys


class _Signals(QObject):
    line = Signal(str)
    done = Signal(bool)


class ComponentsDialog(QDialog):
    COLUMNS = ["", "Component", "Status", "Size", "Licence", "Description"]

    def __init__(self, parent=None, preselect=()):
        super().__init__(parent)
        self.setWindowTitle("Simulation codes and tools managed by pySNOW")
        self.resize(1050, 680)
        self.changed = False
        self._cancel = threading.Event()
        self._thread = None
        self.signals = _Signals()
        self.signals.line.connect(self._log)
        self.signals.done.connect(self._finished)
        layout = QVBoxLayout(self)
        intro = QLabel("pySNOW installs the codes it drives in its own environment (conda-forge, with micromamba; "
                       "PyPI for ML potentials), so that no administrator rights or manual setup are needed. They are "
                       "found automatically by the Run pages, together with any other installation. Proprietary "
                       "codes (VASP) and gated model weights are not installed.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        self.where = QLabel()
        self.where.setWordWrap(True)
        self.where.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.where)
        split = QSplitter(Qt.Vertical)
        layout.addWidget(split, 1)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        self.table.setWordWrap(True)
        split.addWidget(self.table)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.log.setMaximumBlockCount(5000)
        self.log.setPlaceholderText("Output of the installer")
        split.addWidget(self.log)
        split.setSizes([400, 200])
        self.mpi = QCheckBox("MPI builds (OpenMPI) of LAMMPS and SIESTA (QE and GPAW from conda-forge always use MPI)")
        layout.addWidget(self.mpi)
        row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(160)
        row.addWidget(self.progress)
        self.status = QLabel()
        self.status.setProperty("muted", True)
        row.addWidget(self.status, 1)
        self.install_button = QPushButton(icons.icon("load", color="#ffffff"), "Install selected")
        self.install_button.setProperty("accent", True)
        self.install_button.clicked.connect(self.install)
        self.remove_button = QPushButton(icons.icon("trash"), "Remove selected")
        self.remove_button.clicked.connect(self.remove)
        self.cancel_button = QPushButton(icons.icon("stop"), "Cancel")
        self.cancel_button.clicked.connect(self._cancel.set)
        self.cancel_button.setEnabled(False)
        folder = QPushButton(icons.icon("open"), "Open folder")
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(C.data_root())))
        wipe = QPushButton("Remove everything…")
        wipe.clicked.connect(self.remove_all)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        self.busy_widgets = [self.install_button, self.remove_button, wipe, close]
        for b in (self.install_button, self.remove_button, self.cancel_button, folder, wipe, close):
            row.addWidget(b)
        layout.addLayout(row)
        self._fill(set(preselect) if isinstance(preselect, (list, tuple, set, frozenset)) else set())

    # --- table ---------------------------------------------------------------------------------

    def _fill(self, preselect=()):
        t = theme.current()
        comps = list(C.COMPONENTS.values())
        self.table.setRowCount(len(comps))
        self.boxes = {}
        for r, comp in enumerate(comps):
            box = QCheckBox()
            box.setChecked(comp.key in preselect)
            ok_platform = C.supported(comp)
            box.setEnabled(ok_platform)
            self.boxes[comp.key] = box
            self.table.setCellWidget(r, 0, box)
            installed = C.is_installed(comp)
            status = "✓ installed" if installed else ("not available on this system" if not ok_platform
                                                     else "not installed")
            values = [comp.title, status, comp.size, comp.licence, comp.description]
            for c, v in enumerate(values, 1):
                item = QTableWidgetItem(v)
                item.setFlags(Qt.ItemIsEnabled)
                if c == 2:
                    item.setForeground(Qt.GlobalColor.green if installed else Qt.GlobalColor.gray)
                if c == 5:
                    item.setToolTip(v)
                self.table.setItem(r, c, item)
        self.table.resizeRowsToContents()
        manager = C.find_micromamba()
        size = C.disk_usage() / 1e9 if C.env_exists() else 0.0
        self.where.setText(f"Environment: <b>{C.env_prefix()}</b>" +
                           (f" ({size:.1f} GB)" if C.env_exists() else " (created at the first installation)") +
                           f"<br>Package manager: {manager or 'micromamba (downloaded at the first installation)'}"
                           f"<span style='color:{t.muted}'> — the first environment needs ≈ 0.5 GB "
                           "(Python and libraries) besides the components.</span>")

    def selected(self):
        return [k for k, b in self.boxes.items() if b.isChecked() and b.isEnabled()]

    # --- actions -------------------------------------------------------------------------------

    def _log(self, text):
        self.log.appendPlainText(text)

    def _start(self, work, text):
        self._cancel.clear()
        for w in self.busy_widgets:
            w.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setVisible(True)
        self.status.setText(text)

        def run():
            try:
                ok = work()
            except Exception as err:          # network, disk...
                self.signals.line.emit(f"Error: {type(err).__name__}: {err}")
                ok = False
            self.signals.done.emit(bool(ok))
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def _manager(self, keys=()):
        if keys and all(C.COMPONENTS[k].downloads for k in keys):
            return None                          # plain downloads: no package manager needed
        return C.find_micromamba() or C.download_micromamba(log=self.signals.line.emit)

    def install(self):
        keys = self.selected()
        if not keys:
            self.status.setText("Select the components to install")
            return
        mpi = self.mpi.isChecked()

        def work():
            manager = self._manager(keys)
            return C.run_steps(C.install_commands(keys, manager, mpi=mpi), self.signals.line.emit,
                               self._cancel.is_set)
        self._start(work, "Installing " + ", ".join(C.COMPONENTS[k].title for k in keys) + "…")

    def remove(self):
        keys = [k for k in self.selected() if C.is_installed(C.COMPONENTS[k])]
        if not keys:
            self.status.setText("Select installed components to remove")
            return

        def work():
            return C.run_steps(C.remove_commands(keys, self._manager(keys)), self.signals.line.emit,
                               self._cancel.is_set)
        self._start(work, "Removing…")

    def remove_all(self):
        if not C.env_exists():
            self.status.setText("Nothing installed")
            return
        if QMessageBox.question(self, "Remove everything", f"Delete {C.env_prefix()} and all the components "
                                "installed by pySNOW?") != QMessageBox.Yes:
            return
        self._start(lambda: (C.remove_environment(), True)[1], "Removing the environment…")

    def _finished(self, ok):
        for w in self.busy_widgets:
            w.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress.setVisible(False)
        self.changed = True
        C.activate()
        from snow.gui.app import execution_page
        execution_page._FOUND.clear()          # detect the programs again
        self.status.setText("Done." if ok else "Failed or cancelled: see the output above.")
        self._fill(set(self.selected()) if not ok else set())

    def closeEvent(self, event):
        if self._thread is not None and self._thread.is_alive():
            if QMessageBox.question(self, "Installation running", "Cancel the installation and close?") \
                    != QMessageBox.Yes:
                event.ignore()
                return
            self._cancel.set()
        super().closeEvent(event)


def open_installer(parent=None, preselect=()):
    dialog = ComponentsDialog(parent, preselect)
    dialog.exec()
    return dialog.changed
