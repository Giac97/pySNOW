"""Pipeline editor: data source + ordered list of modifiers, with their parameter forms."""

from PySide6.QtCore import QEvent, QRect, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QScrollArea, QSplitter, QStyle, QStyledItemDelegate, QToolButton,
                               QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.param_editor import ParamEditor
from snow.gui.core.pipeline import REGISTRY

CATEGORY_ORDER = ["Structure", "Distributions", "Global", "Catalysis", "Porous", "Electronic", "Trajectory",
                  "Selection", "Coloring", "Modification", "Other"]


def search_modifiers(text):
    """Registry names of the modifiers matching every word of `text` (in label, category, class name or
    description), best matches first: label prefix, then words in the label, then elsewhere."""
    words = text.lower().split()
    if not words:
        return []
    scored = []
    for name, cls in REGISTRY.items():
        label = cls.label.lower()
        haystack = " ".join((label, cls.category.lower(), name.lower(), cls.description.lower()))
        if not all(w in haystack for w in words):
            continue
        score = 0 if label.startswith(words[0]) else 1 if all(w in label for w in words) else \
            2 if any(w in label for w in words) else 3
        scored.append((score, label, name))
    return [name for _, _, name in sorted(scored)]


class ModifierSearch(QWidget):
    """Search field with a list of matching modifiers below it: Up/Down to choose, Enter (or click) to add,
    Esc to clear."""

    chosen = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.field = QLineEdit()
        self.field.setPlaceholderText("Search modifiers…  (Ctrl+K)")
        self.field.setClearButtonEnabled(True)
        self.field.textChanged.connect(self._update)
        self.field.returnPressed.connect(self._choose_current)
        self.field.installEventFilter(self)
        layout.addWidget(self.field)              # moved into the panel's search row by PipelinePanel
        self.results = QListWidget()
        self.results.setMaximumHeight(220)
        self.results.setFocusPolicy(Qt.NoFocus)
        self.results.itemClicked.connect(lambda item: self._choose(item))
        self.results.hide()
        layout.addWidget(self.results)

    def _update(self, text):
        self.results.clear()
        names = search_modifiers(text)
        for name in names[:40]:
            cls = REGISTRY[name]
            item = QListWidgetItem(icons.badge(theme.CATEGORY_COLORS.get(cls.category,
                                                                         theme.CATEGORY_COLORS["Other"])),
                                   f"{cls.label}   ·  {cls.category}")
            item.setData(Qt.UserRole, name)
            item.setToolTip(cls.description)
            self.results.addItem(item)
        if text.strip() and not names:
            item = QListWidgetItem("No modifier matches")
            item.setFlags(Qt.NoItemFlags)
            self.results.addItem(item)
        self.results.setVisible(bool(text.strip()))
        self.setVisible(bool(text.strip()))
        if names:
            self.results.setCurrentRow(0)

    def eventFilter(self, obj, event):
        if obj is self.field and event.type() == QEvent.KeyPress:
            key = event.key()
            if key in (Qt.Key_Down, Qt.Key_Up) and self.results.count():
                row = self.results.currentRow() + (1 if key == Qt.Key_Down else -1)
                self.results.setCurrentRow(max(0, min(row, self.results.count() - 1)))
                return True
            if key == Qt.Key_Escape:
                self.field.clear()
                return True
        return super().eventFilter(obj, event)

    def _choose_current(self):
        item = self.results.currentItem()
        if item is not None:
            self._choose(item)

    def _choose(self, item):
        name = item.data(Qt.UserRole)
        if name:
            self.field.clear()
            self.chosen.emit(name)

    def focus(self):
        self.field.setFocus()
        self.field.selectAll()


BADGE_ROLE = Qt.UserRole + 1        # (text, color) drawn right-aligned on a pipeline row
PROGRESS_ROLE = Qt.UserRole + 2     # fraction (0-1) of a running modifier, or None


def format_seconds(seconds):
    if seconds < 1e-3:
        return "<1 ms"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.1f} s"
    return f"{int(seconds // 60)} min {seconds % 60:.0f} s"


class StepDelegate(QStyledItemDelegate):
    """Pipeline rows: the standard item, a right-aligned badge (time, warnings, running) and a thin progress bar."""

    def paint(self, painter, option, index):
        badge = index.data(BADGE_ROLE)
        if badge and option.state & QStyle.State_Selected:
            painter.fillRect(option.rect.adjusted(1, 1, -1, -1), option.palette.highlight())
        if badge:
            option = type(option)(option)
            option.rect = option.rect.adjusted(0, 0, -(option.fontMetrics.horizontalAdvance(badge[0]) + 14), 0)
        super().paint(painter, option, index)
        full = option.rect if not badge else option.rect.adjusted(0, 0, option.fontMetrics.horizontalAdvance(
            badge[0]) + 14, 0)
        if badge:
            painter.save()
            color = QColor(badge[1])
            if option.state & QStyle.State_Selected:
                color = color.lighter(130)
            painter.setPen(color)
            r = QRect(full.right() - option.fontMetrics.horizontalAdvance(badge[0]) - 8, full.top(),
                      option.fontMetrics.horizontalAdvance(badge[0]) + 4, full.height())
            painter.drawText(r, Qt.AlignRight | Qt.AlignVCenter, badge[0])
            painter.restore()
        fraction = index.data(PROGRESS_ROLE)
        if fraction is not None:
            painter.save()
            t = theme.current()
            bar = QRect(full.left() + 4, full.bottom() - 2, int((full.width() - 8) * max(0.03, min(fraction, 1))), 2)
            painter.fillRect(bar, QColor(t.accent))
            painter.restore()


class PipelinePanel(QWidget):
    pipelineChanged = Signal()       # structure or parameters changed: re-evaluate
    currentChanged = Signal(int)     # index of the selected modifier, -1 for the data source
    modifierAdded = Signal(object)   # a new modifier was created (to adjust default parameters)

    def __init__(self, pipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self.statuses = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # search field and the "+" menu of all modifiers by category, in one row
        self.search = ModifierSearch()
        self.search.chosen.connect(self.add_by_name)
        self.add_button = QToolButton()
        self.add_button.setIcon(icons.icon("plus"))
        self.add_button.setProperty("icon_name", "plus")
        self.add_button.setToolTip("Add a modifier (by category)")
        self.add_button.setPopupMode(QToolButton.InstantPopup)
        self._fill_add_menu()
        search_row = QHBoxLayout()
        search_row.setSpacing(3)
        search_row.addWidget(self.search.field, 1)
        search_row.addWidget(self.add_button)
        layout.addLayout(search_row)
        layout.addWidget(self.search)            # the list of matches, shown while typing
        self.search.setVisible(False)

        splitter = QSplitter(Qt.Vertical)
        layout.addWidget(splitter, 1)

        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.model().rowsMoved.connect(self._on_rows_moved)
        self.list.currentRowChanged.connect(self._on_current_row)
        self.list.itemChanged.connect(self._on_item_changed)
        self.list.setMinimumHeight(150)
        self.list.setItemDelegate(StepDelegate(self.list))
        self.list.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.list.setToolTip("Modifiers are applied from top to bottom. Double click (or F2) to rename a step; check "
                             "box to enable/disable; drag to reorder")
        top_layout.addWidget(self.list, 1)

        buttons = QHBoxLayout()
        self._buttons = []
        for name, tip, slot in (("up", "Move up", lambda: self.move(-1)), ("down", "Move down", lambda: self.move(1)),
                                ("copy", "Duplicate", self.duplicate), ("trash", "Delete", self.delete_current)):
            b = QToolButton()
            b.setIcon(icons.icon(name))
            b.setIconSize(QSize(16, 16))
            b.setProperty("icon_name", name)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            buttons.addWidget(b)
            self._buttons.append(b)
        buttons.addStretch(1)
        top_layout.addLayout(buttons)
        splitter.addWidget(top)

        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bottom_layout.addWidget(self.status_label)
        self.editor = ParamEditor()
        self.editor.changed.connect(self._on_param_changed)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self.editor)
        bottom_layout.addWidget(scroll, 1)
        splitter.addWidget(bottom)
        splitter.setSizes([300, 400])
        splitter.setChildrenCollapsible(False)

        self.source_info = ""
        self.refresh()

    # --- list management -----------------------------------------------------------------------

    def _fill_add_menu(self):
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)
        by_cat = {}
        for name, cls in REGISTRY.items():
            by_cat.setdefault(cls.category, []).append((cls.label, name))
        for cat in sorted(by_cat, key=lambda c: CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else 99):
            sub = menu.addMenu(icons.badge(theme.CATEGORY_COLORS.get(cat, theme.CATEGORY_COLORS["Other"])), cat)
            for label, name in sorted(by_cat[cat]):
                a = sub.addAction(label)
                a.setToolTip(REGISTRY[name].description)
                a.triggered.connect(lambda _=False, n=name: self.add_by_name(n))
            sub.setToolTipsVisible(True)
        self.add_button.setMenu(menu)

    def refresh(self, select=None):
        """Rebuild the list from the pipeline. `select` is a modifier index (-1 = source)."""
        current = self.list.currentRow() - 1 if select is None else select
        self.list.blockSignals(True)
        self.list.clear()
        src = self.pipeline.source
        item = QListWidgetItem(icons.icon("file"), src.path.split("/")[-1] if src else "No data loaded")
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        item.setToolTip(src.path if src else "")
        self.list.addItem(item)
        for i, mod in enumerate(self.pipeline.modifiers):
            item = QListWidgetItem(mod.title)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled |
                          Qt.ItemIsEditable)
            item.setCheckState(Qt.Checked if mod.enabled else Qt.Unchecked)
            item.setData(Qt.UserRole, i)
            self._decorate(item, i)
            self.list.addItem(item)
        self.list.blockSignals(False)
        row = max(-1, min(current, len(self.pipeline.modifiers) - 1)) + 1
        self.list.setCurrentRow(row)
        self._on_current_row(row)

    def _decorate(self, item, i):
        t = theme.current()
        mod = self.pipeline.modifiers[i]
        status = self.statuses[i] if i < len(self.statuses) else None
        item.setIcon(icons.badge(theme.CATEGORY_COLORS.get(mod.category, theme.CATEGORY_COLORS["Other"])))
        item.setData(PROGRESS_ROLE, None)
        badge = None
        title = mod.title if mod.title == mod.label else f"{mod.title} ({mod.label})"
        if not mod.enabled:
            item.setForeground(QBrush(QColor(t.muted)))
            item.setToolTip(f"{title}: disabled")
            badge = ("off", t.muted)
        elif status is None:
            item.setForeground(QBrush())
            item.setToolTip(title)
        elif status.ok:
            item.setForeground(QBrush())
            seconds = format_seconds(status.seconds)
            tip = f"{title}\n{mod.category} — {status.message}\nComputed in {seconds}" + \
                (" (cached result)" if status.cached else "")
            if status.warnings:
                tip += "\n\nWarnings:\n" + "\n".join("• " + w for w in status.warnings)
                badge = (f"⚠ {len(status.warnings)}  {seconds}", "#e0a020")
            else:
                badge = (seconds, "#e0a020" if status.seconds > 1 else t.muted)
            item.setToolTip(tip)
        else:
            item.setIcon(icons.icon("warning", color=t.danger))
            item.setForeground(QBrush(QColor(t.danger)))
            item.setToolTip(f"{title}\n{status.message}")
            badge = ("error", t.danger)
        item.setData(BADGE_ROLE, badge)

    def refresh_style(self):
        """Re-apply icons and colors after a theme change."""
        for b in self._buttons:
            b.setIcon(icons.icon(b.property("icon_name")))
        self.add_button.setIcon(icons.icon("plus"))
        self._fill_add_menu()
        self.refresh()

    def set_statuses(self, statuses):
        self.statuses = list(statuses)
        self.list.blockSignals(True)
        for i in range(len(self.pipeline.modifiers)):
            item = self.list.item(i + 1)
            if item is not None:
                self._decorate(item, i)
        self.list.blockSignals(False)
        self._update_status_label()

    def set_running(self, i, fraction=0.0):
        """Mark modifier i as being computed (called from the evaluator while it runs)."""
        item = self.list.item(i + 1)
        if item is None:
            return
        self.list.blockSignals(True)
        item.setData(BADGE_ROLE, ("running…" if fraction <= 0 else f"{100 * fraction:.0f} %",
                                  theme.current().accent))
        item.setData(PROGRESS_ROLE, fraction)
        self.list.blockSignals(False)
        if self.current_index() == i:
            self.status_label.setText("Computing…" if fraction <= 0 else f"Computing… {100 * fraction:.0f} %")
            self.status_label.setStyleSheet(f"color: {theme.current().accent};")

    def set_source_info(self, text):
        self.source_info = text
        if self.current_index() == -1:
            self._update_status_label()

    def current_index(self):
        return self.list.currentRow() - 1

    def add_modifier(self, mod, index=None):
        index = len(self.pipeline.modifiers) if index is None else index
        self.pipeline.modifiers.insert(index, mod)
        self.statuses = []
        self.refresh(select=index)
        self.pipelineChanged.emit()

    def move(self, delta):
        i = self.current_index()
        j = i + delta
        mods = self.pipeline.modifiers
        if i < 0 or not 0 <= j < len(mods):
            return
        mods[i], mods[j] = mods[j], mods[i]
        self.statuses = []
        self.refresh(select=j)
        self.pipelineChanged.emit()

    def duplicate(self):
        i = self.current_index()
        if i >= 0:
            self.add_modifier(self.pipeline.modifiers[i].clone(), i + 1)

    def delete_current(self):
        i = self.current_index()
        if i < 0:
            return
        del self.pipeline.modifiers[i]
        self.statuses = []
        self.refresh(select=min(i, len(self.pipeline.modifiers) - 1))
        self.pipelineChanged.emit()

    # --- slots ---------------------------------------------------------------------------------

    def add_by_name(self, name):
        """Add a new modifier of type `name` after the selected one (or at the end)."""
        mod = REGISTRY[name]()
        self.modifierAdded.emit(mod)
        i = self.current_index()
        self.add_modifier(mod, i + 1 if i >= 0 else len(self.pipeline.modifiers))

    def _on_rows_moved(self, *args):
        # drag & drop reordering: rebuild the modifier order from the list items
        order = [self.list.item(r).data(Qt.UserRole) for r in range(self.list.count())]
        order = [i for i in order if i is not None]
        if sorted(order) == list(range(len(self.pipeline.modifiers))):
            self.pipeline.modifiers[:] = [self.pipeline.modifiers[i] for i in order]
        self.statuses = []
        self.refresh()
        self.pipelineChanged.emit()

    def _on_item_changed(self, item):
        row = self.list.row(item)
        if row <= 0:
            return
        mod = self.pipeline.modifiers[row - 1]
        title = item.text().strip()
        if title != mod.title:
            mod.title = title or mod.label
            if not title:
                self.list.blockSignals(True)
                item.setText(mod.title)
                self.list.blockSignals(False)
            self._decorate(item, row - 1)
            self.pipelineChanged.emit()
        enabled = item.checkState() == Qt.Checked
        if enabled != mod.enabled:
            mod.enabled = enabled
            self.pipelineChanged.emit()

    def _on_current_row(self, row):
        i = row - 1
        mod = self.pipeline.modifiers[i] if 0 <= i < len(self.pipeline.modifiers) else None
        self.editor.set_modifier(mod)
        self._update_status_label()
        self.currentChanged.emit(i)

    def _on_param_changed(self):
        self._update_status_label()
        self.pipelineChanged.emit()

    def _update_status_label(self):
        i = self.current_index()
        if i < 0:
            self.status_label.setText(self.source_info)
            self.status_label.setStyleSheet("")
            return
        status = self.statuses[i] if i < len(self.statuses) else None
        t = theme.current()
        if status is None:
            self.status_label.setText("")
        elif not status.ok:
            message = status.message if len(status.message) <= 160 else status.message[:160] + "…"
            self.status_label.setText(f"⚠ {message}")
            self.status_label.setToolTip(status.message)
            self.status_label.setStyleSheet(f"color: {t.danger};")
        else:
            text = f"✓ {status.message} — {format_seconds(status.seconds)}" + (" (cached)" if status.cached else "")
            if status.warnings:
                text += "\n" + "\n".join("⚠ " + w for w in status.warnings[:4])
                if len(status.warnings) > 4:
                    text += f"\n… {len(status.warnings) - 4} more"
            self.status_label.setText(text)
            self.status_label.setToolTip("\n".join(status.warnings))
            self.status_label.setStyleSheet(f"color: {'#e0a020' if status.warnings else t.success};")
