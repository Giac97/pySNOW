"""Project panel (structures, runs with their status, results, sessions of a folder) and history panel (the tree
of pipeline states, with branches)."""

import os
import time

from PySide6.QtCore import QFileSystemWatcher, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton, QSizePolicy,
                               QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.core import project as P

GROUPS = [("run", "Runs"), ("structure", "Structures"), ("results", "Results"), ("session", "Sessions"),
          ("pipeline", "Pipelines")]
STATUS_COLORS = {"finished": "#3fbf7f", "failed": "#ef6a5a", "stopped": "#e0a020", "running?": "#5b8def",
                 "incomplete": "#8792a6"}


class ProjectPanel(QWidget):
    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window = window
        self.root = ""
        self.items = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)
        row = QHBoxLayout()
        self.root_label = QLabel()
        self.root_label.setProperty("muted", True)
        self.root_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # long paths must not widen
        self.root_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.root_label, 1)
        for name, tip, slot in (("open", "Choose the project folder", self.choose_root),
                                ("file", "Use the folder of the runs of the current structure", self.use_current),
                                ("refresh", "Refresh", self.refresh)):
            b = QToolButton()
            b.setIcon(icons.icon(name))
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(slot)
            row.addWidget(b)
        layout.addLayout(row)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search… (tag:x  status:failed  code:qe)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._fill)
        layout.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setMinimumWidth(120)
        self.tree.setHeaderLabels(["Name", "Status", "Code", "Modified", "Info", "Tags"])
        self.tree.setRootIsDecorated(True)
        self.tree.setAlternatingRowColors(False)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.itemDoubleClicked.connect(lambda item, _c: self.open_item(item.data(0, Qt.UserRole)))
        header = self.tree.header()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        layout.addWidget(self.tree, 1)
        self.summary = QLabel()
        self.summary.setProperty("muted", True)
        layout.addWidget(self.summary)
        self.watcher = QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(lambda _p: self._timer.start())
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(800)
        self._timer.timeout.connect(self.refresh)
        self._poll = QTimer(self)                # statuses of running jobs
        self._poll.setInterval(10000)
        self._poll.timeout.connect(self.refresh)
        root = window.settings_store.value("project/root", "") or ""
        self.set_root(root if root and os.path.isdir(root) else window._run_parent())

    # --- folder --------------------------------------------------------------------------------

    def set_root(self, root):
        self.root = os.path.abspath(os.path.expanduser(root))
        if os.path.isdir(self.root):
            self.window.settings_store.setValue("project/root", self.root)
        self._root_text = self.root.replace(os.path.expanduser("~"), "~", 1)
        self._elide_root()
        self.root_label.setToolTip(self.root)
        self.refresh()

    def _elide_root(self):
        width = max(60, self.root_label.width())
        self.root_label.setText(self.root_label.fontMetrics().elidedText(getattr(self, "_root_text", ""),
                                                                         Qt.ElideMiddle, width))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide_root()

    def sizeHint(self):
        return QSize(360, 420)

    def choose_root(self):
        path = QFileDialog.getExistingDirectory(self, "Project folder", self.root)
        if path:
            self.set_root(path)

    def use_current(self):
        self.set_root(self.window._run_parent())

    def refresh(self):
        if not self.root:
            return
        if not os.path.isdir(self.root):
            self.items = []
            self.tree.clear()
            self.summary.setText("The folder does not exist yet: it is created by the first run.")
            return
        self.items = P.scan(self.root)
        dirs = [self.root] + sorted({os.path.dirname(i.path) for i in self.items})[:200]
        old = self.watcher.directories()
        if old:
            self.watcher.removePaths(old)
        self.watcher.addPaths([d for d in dirs if os.path.isdir(d)])
        running = any(i.status == "running?" for i in self.items)
        if running and not self._poll.isActive():
            self._poll.start()
        elif not running:
            self._poll.stop()
        self._fill()

    def _fill(self, *args):
        text = self.search.text()
        expanded = {self.tree.topLevelItem(k).text(0).split(" (")[0]: self.tree.topLevelItem(k).isExpanded()
                    for k in range(self.tree.topLevelItemCount())}
        self.tree.clear()
        shown = [i for i in self.items if P.matches(i, text)] if text.strip() else self.items
        bold = QFont()
        bold.setBold(True)
        for kind, title in GROUPS:
            members = sorted((i for i in shown if i.kind == kind), key=lambda i: -i.modified)
            if not members:
                continue
            group = QTreeWidgetItem([f"{title} ({len(members)})"])
            group.setFont(0, bold)
            group.setFlags(Qt.ItemIsEnabled)
            self.tree.addTopLevelItem(group)
            for it in members:
                rel = os.path.relpath(it.path, self.root)
                row = QTreeWidgetItem([rel, it.status, it.code, time.strftime("%Y-%m-%d %H:%M",
                                                                              time.localtime(it.modified)),
                                       it.info, ", ".join(it.tags)])
                row.setData(0, Qt.UserRole, it)
                row.setToolTip(0, it.path + (f"\n\n{it.note}" if it.note else ""))
                if it.status in STATUS_COLORS:
                    row.setForeground(1, QBrush(QColor(STATUS_COLORS[it.status])))
                if it.note:
                    row.setIcon(0, icons.icon("file"))
                group.addChild(row)
            group.setExpanded(expanded.get(title, True))
        for c in range(5):
            self.tree.resizeColumnToContents(c)
            self.tree.setColumnWidth(c, min(self.tree.columnWidth(c), 320))
        runs = [i for i in self.items if i.kind == "run"]
        counts = {s: sum(1 for r in runs if r.status == s) for s in STATUS_COLORS}
        self.summary.setText(f"{len(runs)} run(s): " + ", ".join(f"{n} {s}" for s, n in counts.items() if n)
                             if runs else "No runs yet: runs started from pySNOW appear here.")

    # --- actions -------------------------------------------------------------------------------

    def selected(self):
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else None

    def open_item(self, it, results_first=True):
        if it is None:
            return
        w = self.window
        if it.kind == "run":
            if results_first and it.results:
                w.show_results(it.results)
            if it.main and os.path.isfile(it.main):
                w.open_file(it.main)
            return
        w.open_paths([it.path])

    def _menu(self, pos):
        it = self.selected()
        if it is None:
            return
        menu = QMenu(self)
        menu.addAction(icons.icon("open"), "Open", lambda: self.open_item(it))
        if it.kind == "run" and it.results:
            menu.addAction(icons.icon("chart"), "Show the results", lambda: self.window.show_results(it.results))
        if it.kind == "run" and it.main:
            menu.addAction("Open the output / trajectory", lambda: self.window.open_file(it.main))
        folder = it.path if os.path.isdir(it.path) else os.path.dirname(it.path)
        menu.addAction("Open the folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(folder)))
        menu.addAction(icons.icon("copy"), "Copy the path", lambda: QApplication.clipboard().setText(it.path))
        menu.addSeparator()
        menu.addAction("Tags…", lambda: self.edit_tags(it))
        menu.addAction("Note…", lambda: self.edit_note(it))
        menu.addSeparator()
        menu.addAction(icons.icon("trash"), "Move to the trash", lambda: self.trash(it))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def edit_tags(self, it):
        text, ok = QInputDialog.getText(self, "Tags", f"Tags of {it.name} (comma separated):",
                                        text=", ".join(it.tags))
        if ok:
            P.save_note(self.root, it.path, tags=text.split(","))
            self.refresh()

    def edit_note(self, it):
        text, ok = QInputDialog.getMultiLineText(self, "Note", f"Note on {it.name}:", it.note)
        if ok:
            P.save_note(self.root, it.path, note=text.strip())
            self.refresh()

    def trash(self, it):
        from PySide6.QtCore import QFile
        if QMessageBox.question(self, "Move to the trash", f"Move {it.path} to the trash?") != QMessageBox.Yes:
            return
        ok = QFile.moveToTrash(it.path)
        ok = ok[0] if isinstance(ok, tuple) else ok
        if not ok:
            QMessageBox.warning(self, "Move to the trash", "The system trash is not available here.")
        self.refresh()


class HistoryPanel(QWidget):
    """The undo history as a tree: the current branch, with older branches indented below their fork."""

    def sizeHint(self):
        return QSize(360, 420)

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window = window
        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        info = QLabel("Every change of the pipeline (and every edit of atoms). Double click a state to go back to "
                      "it; changes made after going back start a new branch, the old one stays here.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(self._go)
        layout.addWidget(self.list, 1)
        row = QHBoxLayout()
        for text, icon, slot in (("Undo", "undo", window.undo), ("Redo", "redo", window.redo)):
            b = QPushButton(icons.icon(icon), text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        layout.addLayout(row)
        self.refresh()

    def refresh(self):
        h = self.window.history
        t = theme.current()
        self.list.clear()
        for node, depth, label, when, current, on_path in h.tree():
            prefix = "    " * depth + ("└ " if depth else "")
            item = QListWidgetItem(f"{prefix}{'● ' if current else ''}{label or 'Change'}   "
                                   f"{time.strftime('%H:%M:%S', time.localtime(when))}")
            item.setData(Qt.UserRole, node)
            if current:
                font = QFont()
                font.setBold(True)
                item.setFont(font)
            elif not on_path:
                item.setForeground(QBrush(QColor(t.muted)))
            self.list.addItem(item)
        for k in range(self.list.count()):
            if self.list.item(k).data(Qt.UserRole) == h.cur:
                self.list.setCurrentRow(k)

    def _go(self, item):
        self.window.history_goto(item.data(Qt.UserRole))
