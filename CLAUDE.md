# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

pySNOW (`snow` package) is a numpy/scipy library for structural analysis of atomistic simulations (nanoclusters, surfaces, porous materials), plus an optional OVITO-like Qt GUI (`snow-gui`) that also generates inputs for and drives simulation codes (Quantum ESPRESSO, LAMMPS, SIESTA, GPAW, xtb, ML potentials via ASE).

**Read `docs/developer_manual.md` before non-trivial GUI work.** It has step-by-step recipes for adding a modifier, a file format, a builder, a code input generator, an ASE/ML task, a results panel and a menu action, along with a list of pitfalls that have caused real bugs. It may trail the code a little, so `grep` for the names it quotes.

## Commands

On this machine the default `python` has no PySide6, so GUI tests silently skip there. Use the pySNOW env, which has
the GUI stack, the package (editable), pytest and pyflakes:

```bash
PY=~/.local/share/pySNOW/env/bin/python
QT_QPA_PLATFORM=offscreen $PY -m pytest -q test            # full suite incl. GUI tests (~2 min)
QT_QPA_PLATFORM=offscreen $PY -m pytest -q test/test_builders.py::test_ase_builders   # single test
$PY -m pyflakes snow test                                  # lint (line length 120)
pip install -e ".[gui,tests]"                              # elsewhere: library + GUI extras
snow-gui structure.xyz                                     # or: python -m snow.gui [--pipeline p.json]
python -m snow.gui.core.components list|install qe mace    # codes installed in ~/.local/share/pySNOW/env (micromamba)
```

CI (`.github/workflows/python-app.yml`) runs `flake8 --select=E9,F63,F7,F82` (syntax errors and undefined names fail the build) and then `pytest`. The version comes from git tags via setuptools-scm.

## Architecture: three layers

1. **Library**: `snow/descriptors`, `build`, `catalysis`, `porous`, `electronic`, `regc`, `io`, `misc`. This is where the science lives: plain functions on numpy arrays, with no Qt, usable from scripts and notebooks (`tutorial/`). `snow/regc` is a replica-exchange grand-canonical MC engine (see `snow/regc/REGC_algorithm.md`).
2. **`snow/gui/core`**: turns the library into GUI concepts. **It must never import Qt**, because batch processing workers, saved pipelines and exported notebooks import it without a display.
   - `io.py`: `Source` classes, `detect_format`, `open_source`. `frame.py`: `Frame` (elements, positions, box, pbc, plus `properties`, `attributes`, `tables`, `sites`, `meshes`, `volumes`).
   - `pipeline.py`: `Param`, `Modifier`, `@register`/`REGISTRY`, `Pipeline` (per-step cached evaluation). `modifiers.py` holds every GUI modifier. Registering one makes it show up in the "+" menu, search, command palette, sessions, batch runs and script/notebook export.
   - Code inputs (`qe.py`, `lammps_input.py`, `gpaw_input.py`, `siesta.py`, `ase_tasks.py`), declarative forms (`fields.py`), executable discovery and live output following (`runners.py`), and installable codes (`components.py`).
3. **`snow/gui/app`**: the only Qt layer. `main_window.py` (`MainWindow`, `_build_menus`) is the glue. `viewport.py` handles pyvista/VTK rendering. `input_widgets.InputDialog` is the base class of the code-input dialogs. `results_panel.py` dispatches on the `"pysnow_results"` key of results JSON files.

Data flow: `open_source(path)` → `Pipeline(source, modifiers).evaluate(i)` runs each `Modifier.apply(frame, ctx)` in a worker thread (`workers.Evaluator`) → `Viewport.show_frame` and the data inspector.

Multi-step workflows (e.g. `snow/electronic/workflow.py`, `convergence.py`, the QE task modules) run as a *driver script*. The dialog writes a JSON config and a small Python script, which runs with `sys.executable -u` and `PYTHONPATH` set to the package root. The driver writes a results JSON after every step.

## Rules and pitfalls

- **Frames are shared by the pipeline cache.** `Frame.copy()` is shallow, so call `out = frame.copy()` and *replace* arrays; never mutate them in place.
- Structure-changing modifiers set `modifies_structure = True`. A modifier that raises marks its step red, and the rest of the pipeline still runs. Use `ctx.warn` for non-fatal issues.
- New modifier category: add it to `CATEGORY_ORDER` (`pipeline_panel.py`) and `CATEGORY_COLORS` (`theme.py`). New or renamed dock: bump `LAYOUT_VERSION` in `main_window.py`. New session state: update both `history.session_dict` and `MainWindow.open_session`.
- Dialog subclasses: base `__init__` methods call overridable methods (`_changed`, `run_label`, `changed`). Guard them with a `_ready` flag. Use specific attribute names, since `MovieDialog.path` was once clobbered this way.
- Background workers must tolerate their dialog being deleted (catch `RuntimeError` when emitting, as `input_widgets.Task` does).
- Only `theme.apply` should call `setStyleSheet`/`setStyle`/`setPalette` on the app. Never hide VTK widgets; stack over them instead. Keep the `if __name__ == "__main__"` guard in `snow/gui/__main__.py` (spawned worker processes import it).

## Testing conventions

- `test/conftest.py` calls `os._exit` after the report to avoid Qt/VTK teardown aborts. GUI tests use the `window` fixture and `pump(app, condition, seconds)` from `test_gui_app.py`, and point `XDG_CONFIG_HOME`/`SNOW_RUNS_DIR` at temporary dirs.
- **Never let a test open a modal dialog** (`QMessageBox`, `menu.exec()`): it hangs forever offscreen. Test a `build_*` method instead.
- `test_gui_core.py::test_every_modifier_runs` runs every registered modifier, and `test_gui_app.py::test_every_input_dialog_opens` opens every input dialog. New modifiers and dialogs must pass these (or be given an explicit branch). Tests needing real codes (pw.x, …) skip when the code is missing.

## Conventions

- NumPy-style docstrings that state units. Comments explain *why*. Line length 120.
- Record user-visible changes in `CHANGELOG.md` (dated sections) and GUI features in `README.md`.
- PRs target the `develop` branch (`CONTRIBUTING.md`). Public docs are a separate MkDocs site (nanomlms.github.io/pySNOW_Docs). The JOSS paper is in `paper/`.
