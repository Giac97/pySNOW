"""Start page shown when nothing is loaded: quick actions, recent files and sessions, example structures and
pipeline templates. Files can be dropped anywhere on it."""

import os
import time

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from snow.gui.app import icons


def _ago(seconds):
    if seconds < 3600:
        return f"{max(1, int(seconds // 60))} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    days = int(seconds // 86400)
    return "yesterday" if days == 1 else f"{days} days ago"


def _au_icosahedron():
    from snow.build.icosahedra import Shell, mackay_path
    from snow.gui.core.builders import icosahedron_frame
    return icosahedron_frame([Shell(h, k, "Au", 2.88) for h, k in mackay_path(4)])


def _ase(kind, name, values):
    from snow.gui.core.builders import build
    return build(kind, name, values)


def _alloy_octahedron():
    frame = _ase("cluster", "Octahedron (truncated)", {"symbol": "Pt", "length": 7, "cutoff": 2, "a": 0.0})
    rng = np.random.default_rng(1)
    el = frame.elements.copy()
    el[rng.random(len(el)) < 0.5] = "Ni"
    frame.elements = el
    return frame


EXAMPLES = [
    ("Au₁₄₇ Mackay icosahedron", "Four-shell icosahedral nanoparticle (pySNOW builder)", "ico_Au147",
     _au_icosahedron, None),
    ("PtNi truncated octahedron", "Random 50:50 alloy nanoparticle, 201 atoms (ASE)", "PtNi_octahedron",
     _alloy_octahedron, "Alloy chemical ordering (LAE)"),
    ("Pt(111) slab", "4×4×4 slab with vacuum, periodic in x and y (ASE)", "Pt111",
     lambda: _ase("surface", "fcc111", {"symbol": "Pt", "size": "4 4 4", "vacuum": 8.0, "a": 0.0,
                                        "orthogonal": True}), "Surface sites and GCN"),
    ("Cu decahedron", "Marks decahedron (ASE)", "Cu_decahedron",
     lambda: _ase("cluster", "Decahedron (Marks)", {"symbol": "Cu", "p": 4, "q": 2, "r": 1, "a": 0.0}),
     "Structure identification (CN + CNA)"),
    ("HKUST-1 (MOF)", "Cu₃(BTC)₂ from the Crystallography Open Database (download, COD 2300380)", None, None,
     None),
]


class _Card(QFrame):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setProperty("card", True)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(14, 12, 14, 12)
        heading = QLabel(title)
        heading.setProperty("heading", True)
        self.layout_.addWidget(heading)


class WelcomePage(QScrollArea):
    """Signals carry what to do; the main window performs it."""

    openFile = Signal(str, str)          # path, kind ('file' or 'session')
    action = Signal(str)                 # 'open', 'session', 'database', 'build', 'palette', 'back'
    example = Signal(int)                # index in EXAMPLES
    template = Signal(str)

    def __init__(self, templates=(), parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        inner = QWidget()
        self.setWidget(inner)
        outer = QVBoxLayout(inner)
        outer.setContentsMargins(40, 30, 40, 30)
        head = QHBoxLayout()
        logo = QLabel()
        path = os.path.join(os.path.dirname(__file__), "logo.png")
        if os.path.exists(path):
            logo.setPixmap(QPixmap(path).scaledToHeight(64, Qt.SmoothTransformation))
        head.addWidget(logo)
        titles = QVBoxLayout()
        title = QLabel("pySNOW")
        title.setStyleSheet("font-size: 22pt; font-weight: 700;")
        titles.addWidget(title)
        sub = QLabel("Analysis of nanoparticles, surfaces and frameworks. Drop a file anywhere in this window, or "
                     "start from below.  F1 / Ctrl+Shift+K: command palette.")
        sub.setProperty("muted", True)
        sub.setWordWrap(True)
        titles.addWidget(sub)
        head.addLayout(titles, 1)
        outer.addLayout(head)

        actions = QHBoxLayout()
        for text, icon, key, tip in (("Open file…", "open", "open", "Ctrl+O"),
                                     ("Open session…", "load", "session", "Ctrl+Shift+O"),
                                     ("Import from database…", "file", "database", "MOFX-DB, COD (Ctrl+Shift+D)"),
                                     ("Build structure…", "cube", "build", "Icosahedra, clusters, slabs, crystals, "
                                                                          "molecules"),
                                     ("Install codes…", "load", "install", "QE, LAMMPS, GPAW, SIESTA, xtb, MACE, "
                                                                           "POV-Ray, Tachyon, ffmpeg in pySNOW's "
                                                                           "environment"),
                                     ("Command palette", "terminal", "palette", "F1")):
            b = QPushButton(icons.icon(icon), text)
            b.setToolTip(tip)
            b.setMinimumHeight(34)
            b.clicked.connect(lambda _=False, k=key: self.action.emit(k))
            actions.addWidget(b)
        self.back = QPushButton(icons.icon("prev"), "Back to the structure")
        self.back.clicked.connect(lambda: self.action.emit("back"))
        actions.addWidget(self.back)
        actions.addStretch(1)
        outer.addLayout(actions)

        grid = QGridLayout()
        grid.setSpacing(14)
        outer.addLayout(grid, 1)
        recent = _Card("Recent")
        self.recent_list = QListWidget()
        self.recent_list.setMinimumHeight(260)
        self.recent_list.itemActivated.connect(self._open_recent)
        self.recent_list.itemDoubleClicked.connect(self._open_recent)
        recent.layout_.addWidget(self.recent_list, 1)
        self.recent_empty = QLabel("Files and sessions you open appear here.")
        self.recent_empty.setProperty("muted", True)
        recent.layout_.addWidget(self.recent_empty)
        grid.addWidget(recent, 0, 0, 2, 1)

        examples = _Card("Example structures")
        for k, (name, desc, *_rest) in enumerate(EXAMPLES):
            b = QPushButton(name)
            b.setToolTip(desc)
            b.setStyleSheet("text-align: left; padding: 6px 10px;")
            b.clicked.connect(lambda _=False, k=k: self.example.emit(k))
            examples.layout_.addWidget(b)
            note = QLabel(desc)
            note.setProperty("muted", True)
            note.setWordWrap(True)
            examples.layout_.addWidget(note)
        examples.layout_.addStretch(1)
        grid.addWidget(examples, 0, 1)

        tmpl = _Card("Pipeline templates")
        hint = QLabel("Applied to the structure you open next (or to the loaded one).")
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        tmpl.layout_.addWidget(hint)
        for name in templates:
            b = QPushButton(name)
            b.setStyleSheet("text-align: left; padding: 6px 10px;")
            b.clicked.connect(lambda _=False, n=name: self.template.emit(n))
            tmpl.layout_.addWidget(b)
        tmpl.layout_.addStretch(1)
        grid.addWidget(tmpl, 1, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)

    def set_back_visible(self, visible):
        self.back.setVisible(visible)

    def set_recent(self, items):
        self.recent_list.clear()
        now = time.time()
        for it in items:
            path = it["path"]
            exists = os.path.exists(path)
            kind = "Session" if it["kind"] == "session" else "File"
            when = _ago(now - os.path.getmtime(path)) if exists else "missing"
            folder = os.path.dirname(path).replace(os.path.expanduser("~"), "~", 1)
            if len(folder) > 60:
                folder = folder[:22] + "…" + folder[-37:]
            entry = QListWidgetItem(icons.icon("load" if it["kind"] == "session" else "file"),
                                    f"{os.path.basename(path)}\n{kind} · {folder} · modified {when}")
            entry.setToolTip(path)
            entry.setData(Qt.UserRole, it)
            if not exists:
                entry.setFlags(Qt.NoItemFlags)
            self.recent_list.addItem(entry)
        self.recent_empty.setVisible(not items)

    def _open_recent(self, item):
        it = item.data(Qt.UserRole)
        if it:
            self.openFile.emit(it["path"], it["kind"])
