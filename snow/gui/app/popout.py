"""A tab of the data inspector (table, plots, results) shown in its own window, which can go full screen; closing
the window puts the tab back where it was."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from snow.gui.app import icons


class PopOutWindow(QWidget):
    closed = Signal(object)          # the window, when it is closed (to return its content)

    def __init__(self, content, title, parent=None):
        super().__init__(parent, Qt.Window)
        self.content, self.title = content, title
        self.setWindowTitle(f"pySNOW — {title}")
        self.resize(1200, 800)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)
        bar = QHBoxLayout()
        heading = QLabel(title)
        heading.setProperty("heading", True)
        bar.addWidget(heading)
        bar.addStretch(1)
        self.full = QPushButton(icons.icon("maximize"), "Full screen (F11)")
        self.full.setCheckable(True)
        self.full.toggled.connect(self.set_full_screen)
        back = QPushButton(icons.icon("restore"), "Back to the inspector")
        back.clicked.connect(self.close)
        bar.addWidget(self.full)
        bar.addWidget(back)
        layout.addLayout(bar)
        layout.addWidget(content, 1)
        content.show()
        QShortcut(QKeySequence("F11"), self, activated=self.full.toggle)
        QShortcut(QKeySequence("Escape"), self, activated=lambda: self.full.setChecked(False)
                  if self.isFullScreen() else self.close())

    def set_full_screen(self, on):
        if on:
            self.showFullScreen()
        else:
            self.showNormal()

    def take(self):
        """Remove the content from the window (to put it back in the inspector)."""
        self.layout().removeWidget(self.content)
        content, self.content = self.content, None
        return content

    def closeEvent(self, event):
        self.closed.emit(self)
        super().closeEvent(event)
