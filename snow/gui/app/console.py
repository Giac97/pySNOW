"""Embedded Python console with the data of the GUI as variables.

Uses qtconsole (IPython) when it is installed, otherwise a light console with history (Up/Down), multi-line
blocks and Tab completion.
"""

import code
import contextlib
import io
import rlcompleter

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QTextCursor
from PySide6.QtWidgets import QLineEdit, QPlainTextEdit, QVBoxLayout, QWidget

BANNER = ("pySNOW console. Variables: frame (current frame with its properties), pipeline, source, window, "
          "np, snow, M (modifiers), Frame.\n"
          "Functions: evaluate(i) → frame i through the pipeline, goto(i) shows frame i, show(frame) displays a "
          "Frame, picks() → picked atoms, add(modifier) appends a modifier to the pipeline.\n")


class _Input(QLineEdit):
    def __init__(self, console):
        super().__init__()
        self.console = console

    def event(self, event):
        # Tab completes instead of moving the focus
        if event.type() == event.Type.KeyPress and event.key() == Qt.Key_Tab:
            self.console.complete()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Up:
            self.console.history_step(-1)
        elif event.key() == Qt.Key_Down:
            self.console.history_step(1)
        else:
            super().keyPressEvent(event)


class PythonConsole(QWidget):
    """namespace_factory() returns the variables refreshed before every command (e.g. the current frame)."""

    def __init__(self, namespace_factory, parent=None):
        super().__init__(parent)
        self.factory = namespace_factory
        self.namespace = {"__name__": "__console__"}
        self.namespace.update(namespace_factory())
        self.interpreter = code.InteractiveConsole(self.namespace)
        self.history, self._history_pos = [], 0
        self._buffer_more = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(font)
        self.output.setMaximumBlockCount(5000)
        self.input = _Input(self)
        self.input.setFont(font)
        self.input.setPlaceholderText(">>> Python (Tab: complete, Up/Down: history)")
        self.input.returnPressed.connect(self.run_line)
        layout.addWidget(self.output, 1)
        layout.addWidget(self.input)
        self.write(BANNER)

    def write(self, text):
        self.output.moveCursor(QTextCursor.End)
        self.output.insertPlainText(text)
        self.output.moveCursor(QTextCursor.End)

    def refresh_namespace(self):
        self.namespace.update(self.factory())

    def run_line(self):
        line = self.input.text()
        self.input.clear()
        self.run(line)

    def run(self, line):
        """Execute a line (continuation lines of a block are collected until an empty line)."""
        if line.strip():
            self.history.append(line)
        self._history_pos = len(self.history)
        self.write(("... " if self._buffer_more else ">>> ") + line + "\n")
        if not self._buffer_more:
            self.refresh_namespace()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self._buffer_more = self.interpreter.push(line)
        self.write(out.getvalue())
        self.input.setPlaceholderText("... (empty line to run the block)" if self._buffer_more else
                                      ">>> Python (Tab: complete, Up/Down: history)")
        return out.getvalue()

    def history_step(self, delta):
        if not self.history:
            return
        self._history_pos = max(0, min(len(self.history), self._history_pos + delta))
        self.input.setText(self.history[self._history_pos] if self._history_pos < len(self.history) else "")

    def complete(self):
        text = self.input.text()
        start = max(text.rfind(c) for c in " ([{,=+-*/") + 1
        word = text[start:]
        self.refresh_namespace()
        completer = rlcompleter.Completer(self.namespace)
        options = []
        while len(options) < 200:
            option = completer.complete(word, len(options))
            if option is None:
                break
            options.append(option)
        if not options:
            return
        if len(options) == 1:
            self.input.setText(text[:start] + options[0])
            return
        prefix = options[0]
        for o in options[1:]:
            while not o.startswith(prefix):
                prefix = prefix[:-1]
        if len(prefix) > len(word):
            self.input.setText(text[:start] + prefix)
        else:
            self.write("  ".join(options) + "\n")


def make_console(namespace_factory, parent=None):
    """IPython (qtconsole) console if available, else PythonConsole."""
    try:
        from qtconsole.inprocess import QtInProcessKernelManager
        from qtconsole.rich_jupyter_widget import RichJupyterWidget
    except Exception:
        return PythonConsole(namespace_factory, parent)
    manager = QtInProcessKernelManager()
    manager.start_kernel(show_banner=False)
    manager.kernel.gui = "qt"
    manager.kernel.shell.push(namespace_factory())
    client = manager.client()
    client.start_channels()
    widget = RichJupyterWidget(parent)
    widget.banner = BANNER
    widget.kernel_manager, widget.kernel_client = manager, client
    widget.refresh_namespace = lambda: manager.kernel.shell.push(namespace_factory())
    return widget
