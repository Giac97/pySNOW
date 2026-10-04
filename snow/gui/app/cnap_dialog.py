"""CNA pattern library: the environments found in the current frame (built-in, named by the user, unidentified) and
the user's named patterns, stored in a local file and recognized whenever they appear again."""

import os
from collections import Counter

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme


def _item(text, align_right=False):
    item = QTableWidgetItem(str(text))
    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    if align_right:
        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return item


def _table(columns):
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().setVisible(False)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table


class NameDialog(QDialog):
    def __init__(self, pattern, parent=None, name="", description=""):
        super().__init__(parent)
        self.setWindowTitle("Name a CNA pattern")
        form = QFormLayout(self)
        self.pattern = QLineEdit(pattern)
        self.pattern.setToolTip("Pairs and signatures of the environment, e.g. 6[4,2,1] 6[4,2,2]")
        form.addRow("Environment", self.pattern)
        self.name = QLineEdit(name)
        self.name.setPlaceholderText("e.g. adatom on (111) fcc hollow")
        form.addRow("Name", self.name)
        self.description = QLineEdit(description)
        form.addRow("Description", self.description)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)


def name_environment(parent, pattern, library=None):
    """Ask a name for `pattern` and store it; returns the new ID or None."""
    from snow.descriptors.cnap_library import CNAPLibrary
    library = library or CNAPLibrary()
    dialog = NameDialog(pattern, parent)
    while dialog.exec():
        try:
            return library.add(dialog.pattern.text(), dialog.name.text(), dialog.description.text())
        except ValueError as err:
            QMessageBox.warning(parent, "Name a CNA pattern", str(err))
    return None


class CNAPLibraryDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        from snow.descriptors.cnap_library import CNAPLibrary
        self.window = window
        self.library = CNAPLibrary()
        self.setWindowTitle("CNA pattern library")
        self.resize(900, 560)
        layout = QVBoxLayout(self)
        info = QLabel("Environments are written as pairs × signature, e.g. 12[4,2,1]: 12 neighbours sharing 4 common "
                      "neighbours with 2 bonds among them, forming a chain of length 1 (fcc bulk). Name the "
                      "environments that are not recognized: they get an ID from 101 on and are identified in every "
                      "structure analysed with the CNA modifier ('Use my CNAP library').")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        # --- environments of the current frame
        page = QWidget()
        pl = QVBoxLayout(page)
        self.frame_info = QLabel()
        self.frame_info.setWordWrap(True)
        pl.addWidget(self.frame_info)
        self.env_table = _table(["ID", "Name", "Environment", "Atoms"])
        self.env_table.itemSelectionChanged.connect(self._pick_environment)
        self.env_table.cellDoubleClicked.connect(lambda r, _c: self.name_selected())
        pl.addWidget(self.env_table, 1)
        row = QHBoxLayout()
        self.add_cna = QPushButton("Add the CNA modifier")
        self.add_cna.setIcon(icons.icon("plus"))
        self.add_cna.clicked.connect(self._add_cna)
        self.name_button = QPushButton("Name this environment…")
        self.name_button.setIcon(icons.icon("check"))
        self.name_button.clicked.connect(self.name_selected)
        row.addWidget(self.add_cna)
        row.addStretch(1)
        row.addWidget(self.name_button)
        pl.addLayout(row)
        self.tabs.addTab(page, "In this frame")

        # --- library
        page = QWidget()
        pl = QVBoxLayout(page)
        self.path_label = QLabel()
        self.path_label.setProperty("muted", True)
        self.path_label.setWordWrap(True)
        pl.addWidget(self.path_label)
        self.lib_table = _table(["ID", "Name", "Environment", "Description", "Created"])
        self.lib_table.cellDoubleClicked.connect(lambda r, _c: self.rename_selected())
        pl.addWidget(self.lib_table, 1)
        row = QHBoxLayout()
        for text, icon, slot in (("Add by hand…", "plus", self.add_by_hand), ("Rename…", "file", self.rename_selected),
                                 ("Delete", "trash", self.delete_selected), ("Import / merge…", "open", self.merge),
                                 ("Export…", "save", self.export)):
            b = QPushButton(text)
            b.setIcon(icons.icon(icon))
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        pl.addLayout(row)
        self.tabs.addTab(page, "My patterns")

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh()

    # --- data --------------------------------------------------------------------------------

    def _names(self):
        from snow.gui.core.modifiers import CNA_PATTERNS
        names = dict(CNA_PATTERNS)
        names.update(self.library.names())
        return names

    def refresh(self):
        self.library.load()
        names = self._names()
        frame = self.window.output
        have = frame is not None and "CNA environment" in frame.properties and "CNA pattern" in frame.properties
        self.add_cna.setVisible(not have)
        self._rows = []
        if have:
            ids = np.asarray(frame.properties["CNA pattern"]).astype(int)
            envs = np.asarray(frame.properties["CNA environment"]).astype(str)
            counts = Counter(zip(ids.tolist(), envs.tolist()))
            self._rows = sorted(counts.items(), key=lambda kv: (kv[0][0] != 0, -kv[1]))
            unknown = sum(c for (i, _), c in self._rows if i == 0)
            self.frame_info.setText(f"{len(self._rows)} environment(s) in frame {self.window.current_frame_index}; "
                                    f"{unknown} atom(s) in unidentified environments (highlighted). Select a row to "
                                    "pick its atoms in the viewport; double click to name it.")
        else:
            self.frame_info.setText("Add a 'Common neighbour analysis' modifier to the pipeline to see the "
                                    "environments of the atoms.")
        t = theme.current()
        self.env_table.setRowCount(len(self._rows))
        for r, ((pid, env), count) in enumerate(self._rows):
            cells = [_item(pid, True), _item(names.get(pid, "?") if pid else "unidentified"), _item(env),
                     _item(count, True)]
            for c, item in enumerate(cells):
                if pid == 0:
                    item.setForeground(QBrush(QColor(t.danger)))
                self.env_table.setItem(r, c, item)
        self.path_label.setText(f"Library file: {self.library.path}" +
                                ("" if os.path.exists(self.library.path) else " (created when a pattern is named)"))
        entries = sorted(self.library.entries.items())
        self.lib_table.setRowCount(len(entries))
        for r, (pid, e) in enumerate(entries):
            for c, value in enumerate((pid, e["name"], e["pattern"], e.get("description", ""), e.get("created", ""))):
                self.lib_table.setItem(r, c, _item(value, c == 0))
        self._entries = entries

    def _changed(self):
        """The library changed: re-evaluate the pipeline so that the new names are used."""
        self.window.pipeline.clear_cache()
        self.window._evaluate_now()
        w = self.window
        start = w.output
        # wait for the new evaluation (the evaluator runs in a thread)
        from PySide6.QtWidgets import QApplication
        import time
        t0 = time.time()
        while w.output is start and time.time() - t0 < 10:
            QApplication.processEvents()
            time.sleep(0.02)
        self.refresh()

    # --- frame tab -----------------------------------------------------------------------------

    def _selected(self, table):
        rows = table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _pick_environment(self):
        r = self._selected(self.env_table)
        frame = self.window.output
        if r < 0 or frame is None:
            return
        (pid, env), _ = self._rows[r]
        envs = np.asarray(frame.properties["CNA environment"]).astype(str)
        ids = np.asarray(frame.properties["CNA pattern"]).astype(int)
        self.window.viewport.set_picks(np.flatnonzero((envs == env) & (ids == pid)).tolist())

    def name_selected(self):
        r = self._selected(self.env_table)
        if r < 0:
            QMessageBox.information(self, "Name a CNA pattern", "Select an unidentified environment first.")
            return
        (pid, env), _ = self._rows[r]
        if pid != 0:
            QMessageBox.information(self, "Name a CNA pattern", f"This environment is already identified "
                                                                 f"(ID {pid}).")
            return
        if name_environment(self, env, self.library) is not None:
            self._changed()

    def _add_cna(self):
        from snow.gui.core import modifiers as M
        w = self.window
        mod = M.CommonNeighbourAnalysis()
        w._apply_suggestions(mod)
        w.pipeline.modifiers.append(mod)
        w.panel.statuses = []
        w.panel.refresh(select=len(w.pipeline.modifiers) - 1)
        self._changed()

    # --- library tab ---------------------------------------------------------------------------

    def add_by_hand(self):
        if name_environment(self, "", self.library) is not None:
            self._changed()

    def rename_selected(self):
        r = self._selected(self.lib_table)
        if r < 0:
            return
        pid, e = self._entries[r]
        dialog = NameDialog(e["pattern"], self, e["name"], e.get("description", ""))
        dialog.pattern.setReadOnly(True)
        if dialog.exec() and dialog.name.text().strip():
            self.library.rename(pid, dialog.name.text(), dialog.description.text())
            self._changed()

    def delete_selected(self):
        r = self._selected(self.lib_table)
        if r < 0:
            return
        pid, e = self._entries[r]
        if QMessageBox.question(self, "Delete pattern", f"Delete '{e['name']}' ({e['pattern']}, ID {pid}) from "
                                                        "your library?") == QMessageBox.Yes:
            self.library.remove(pid)
            self._changed()

    def merge(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import CNA patterns", os.path.expanduser("~"), "JSON (*.json)")
        if path:
            added = self.library.merge(path)
            QMessageBox.information(self, "Import CNA patterns", f"{added} new pattern(s) added.")
            self._changed()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export CNA patterns",
                                              os.path.join(os.path.expanduser("~"), "cnap_patterns.json"),
                                              "JSON (*.json)")
        if path:
            from snow.descriptors.cnap_library import CNAPLibrary
            copy = CNAPLibrary(path)
            copy.entries = dict(self.library.entries)
            copy.save()
