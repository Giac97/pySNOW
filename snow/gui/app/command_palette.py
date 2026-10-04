"""Command palette (Ctrl+Shift+K / F1): search every menu action, the modifiers and the recent files by name."""

import os

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout

from snow.gui.app import icons, theme


def _clean(text):
    return text.replace("&", "").replace("…", "").strip()


def menu_commands(menubar):
    """[(path 'File › Export current frame', QAction)] of every enabled leaf action of the menu bar."""
    out = []

    def walk(menu, path):
        for action in menu.actions():
            if action.isSeparator():
                continue
            sub = action.menu()
            if sub is not None:
                walk(sub, path + [_clean(action.text())])
            elif action.isEnabled() and _clean(action.text()):
                out.append((" › ".join(path + [_clean(action.text())]), action))
    for action in menubar.actions():
        if action.menu() is not None:
            walk(action.menu(), [_clean(action.text())])
    return out


def score(query_words, text):
    """Lower is better; None if a word is missing. Prefix of the last path part > whole words > substrings."""
    low = text.lower()
    if not all(w in low for w in query_words):
        return None
    last = low.split(" › ")[-1]
    if last.startswith(query_words[0]):
        return 0
    if all(w in last for w in query_words):
        return 1
    words = set(low.replace("›", " ").split())
    return 2 if all(w in words for w in query_words) else 3


class CommandPalette(QDialog):
    """Popup with a search field; Enter runs the highlighted command."""

    def __init__(self, window):
        super().__init__(window, Qt.Popup | Qt.FramelessWindowHint)
        self.window = window
        self.setMinimumWidth(620)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.field = QLineEdit()
        self.field.setPlaceholderText("Type a command, a modifier or a recent file…")
        self.field.textChanged.connect(self._update)
        self.field.returnPressed.connect(self.run_current)
        self.field.installEventFilter(self)
        layout.addWidget(self.field)
        self.list = QListWidget()
        self.list.setFocusPolicy(Qt.NoFocus)
        self.list.setMinimumHeight(360)
        self.list.itemActivated.connect(self._run)
        self.list.itemClicked.connect(self._run)
        layout.addWidget(self.list)
        hint = QLabel("↑↓ choose · Enter run · Esc close · prefixes: '>' commands, '+' modifiers, '@' recent files")
        hint.setProperty("muted", True)
        layout.addWidget(hint)
        self.commands = self._collect()
        self._update("")

    def _collect(self):
        from snow.gui.core.pipeline import REGISTRY
        t = theme.current()
        items = []
        for path, action in menu_commands(self.window.menuBar()):
            items.append({"kind": ">", "text": path, "detail": action.shortcut().toString(),
                          "tip": action.statusTip() or action.toolTip(), "run": action.trigger,
                          "icon": action.icon()})
        for name, cls in REGISTRY.items():
            items.append({"kind": "+", "text": f"Add modifier › {cls.label}", "detail": cls.category,
                          "tip": cls.description, "search": f"{cls.category} {cls.description[:200]}",
                          "run": lambda n=name: self.window.add_modifier_by_name(n),
                          "icon": icons.badge(theme.CATEGORY_COLORS.get(cls.category, theme.CATEGORY_COLORS["Other"]))})
        recent = getattr(self.window, "_recent", lambda: [])()
        for item in recent:
            if not os.path.exists(item["path"]):
                continue
            kind = "session" if item["kind"] == "session" else "file"
            run = (lambda p=item["path"]: self.window.open_session(p)) if kind == "session" else \
                (lambda p=item["path"], f=item.get("format", "auto"): self.window.open_file(p, f))
            items.append({"kind": "@", "text": f"Open recent › {os.path.basename(item['path'])}",
                          "detail": os.path.dirname(item["path"]), "tip": item["path"], "run": run,
                          "icon": icons.icon("open", t.muted)})
        return items

    def matches(self, text):
        text = text.strip()
        kind = None
        if text[:1] in (">", "+", "@"):
            kind, text = text[0], text[1:].strip()
        words = text.lower().split()
        found = []
        for k, c in enumerate(self.commands):
            if kind and c["kind"] != kind:
                continue
            if not words:
                found.append((0 if c["kind"] == "@" else 1, k, c))
                continue
            s = score(words, c["text"] + " " + c.get("search", ""))
            if s is not None:
                found.append((s + (0.5 if c["kind"] == "+" else 0), k, c))
        return [c for _, _, c in sorted(found, key=lambda x: (x[0], x[1]))]

    def _update(self, text):
        self.list.clear()
        for c in self.matches(text)[:200]:
            label = c["text"] + (f"    {c['detail']}" if c.get("detail") else "")
            item = QListWidgetItem(c["icon"], label) if c.get("icon") is not None else QListWidgetItem(label)
            item.setToolTip(c.get("tip") or "")
            item.setData(Qt.UserRole, c)
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)

    def eventFilter(self, obj, event):
        if obj is self.field and event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Down, Qt.Key_Up,
                                                                                      Qt.Key_PageDown, Qt.Key_PageUp):
            step = {Qt.Key_Down: 1, Qt.Key_Up: -1, Qt.Key_PageDown: 10, Qt.Key_PageUp: -10}[event.key()]
            row = max(0, min(self.list.currentRow() + step, self.list.count() - 1))
            self.list.setCurrentRow(row)
            return True
        return super().eventFilter(obj, event)

    def run_current(self):
        item = self.list.currentItem()
        if item is not None:
            self._run(item)

    def _run(self, item):
        command = item.data(Qt.UserRole)
        self.accept()
        command["run"]()

    def popup(self):
        """Show centred in the upper part of the main window."""
        geo = self.window.geometry()
        self.adjustSize()
        self.move(geo.x() + (geo.width() - self.width()) // 2, geo.y() + 80)
        self.field.setFocus()
        self.exec()


def show_palette(window):
    CommandPalette(window).popup()
