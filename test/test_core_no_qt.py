"""snow/gui/core must not import Qt or the Qt layer (snow/gui/app), not even inside functions: batch workers, saved
pipelines and exported notebooks import it without a display."""

import ast
import os

CORE = os.path.join(os.path.dirname(__file__), os.pardir, "snow", "gui", "core")
FORBIDDEN = ("PySide6", "PyQt5", "PyQt6", "pyvistaqt", "snow.gui.app", "matplotlib.backends.backend_qt")

# known violations still to be moved to snow/gui/app (or their helpers to core): remove entries as they are fixed
ALLOWED = {
    ("blender_export.py", "snow.gui.app.viewport"),        # NON_METALS
    ("movie_bundle.py", "snow.gui.app.movie_dialog"),      # draw_overlay
    ("pipeline_report.py", "snow.gui.app.viewport"),       # snapshot_pngs renders with the Viewport
}


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.lineno, node.module


def test_core_does_not_import_qt():
    bad = []
    for name in sorted(os.listdir(CORE)):
        if not name.endswith(".py"):
            continue
        with open(os.path.join(CORE, name)) as f:
            tree = ast.parse(f.read(), name)
        for line, module in _imports(tree):
            if module.startswith(FORBIDDEN) and (name, module) not in ALLOWED:
                bad.append(f"snow/gui/core/{name}:{line} imports {module}")
    assert not bad, "\n".join(bad)


def test_allowed_violations_still_exist():
    """Entries of ALLOWED that were fixed must be removed, so that they cannot come back unnoticed."""
    found = set()
    for name, _ in ALLOWED:
        with open(os.path.join(CORE, name)) as f:
            found |= {(name, m) for _, m in _imports(ast.parse(f.read(), name))}
    assert ALLOWED <= found, f"fixed, remove from ALLOWED: {sorted(ALLOWED - found)}"
