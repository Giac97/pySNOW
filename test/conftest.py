"""pytest configuration.

When the GUI tests have created a QApplication, the process exits right after pytest has written its report:
destroying the remaining Qt/VTK objects at interpreter shutdown can abort ("shared QObject was deleted
directly"), turning a passing run into a failing exit code."""

import os
import sys

_STATUS = {}


def pytest_sessionfinish(session, exitstatus):
    _STATUS["code"] = int(exitstatus)


def pytest_unconfigure(config):
    qt = sys.modules.get("PySide6.QtWidgets")
    if qt is None or qt.QApplication.instance() is None or "code" not in _STATUS:
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_STATUS["code"])
