# pySNOW developer manual

How pySNOW is organized and what to touch to change the interface or add a feature. Each recipe lists the files, the
functions or registries to extend, the tests to add, and the pitfalls that have already bitten us.

> Line numbers drift; search for the function or registry names quoted here (`grep -n "def _build_menus"`).

---

## 1. Architecture in one picture

```
             library (no GUI)                    GUI core (no Qt)                         GUI app (Qt)
 ┌────────────────────────────────┐   ┌─────────────────────────────────┐   ┌──────────────────────────────────┐
 │ snow/descriptors  (analysis)    │   │ snow/gui/core/io.py   Sources    │   │ main_window.py   menus, docks,     │
 │ snow/build        (builders)    │──▶│ snow/gui/core/pipeline.py        │──▶│                  live runs, glue   │
 │ snow/catalysis, porous,         │   │   Pipeline, Modifier, Param      │   │ viewport.py      3D (pyvista/VTK)  │
 │   electronic, io, misc          │   │ snow/gui/core/modifiers.py       │   │ pipeline_panel   modifier list     │
 │                                 │   │   (wrappers of the library)      │   │ data_inspector   tables/plots      │
 │ pure numpy/scipy (+ optional    │   │ snow/gui/core/frame.py  Frame    │   │ *_dialog.py      input generators, │
 │ ASE for some builders/codes)    │   │ input generators (qe.py, ...)    │   │                  tools, results    │
 └────────────────────────────────┘   └─────────────────────────────────┘   └──────────────────────────────────┘
```

Rules that keep the code base healthy:

1. **The science lives in the library** (`snow/...` outside `snow/gui`): plain functions on numpy arrays, testable
   without Qt and reusable from scripts.
2. **`snow/gui/core` never imports Qt.** It turns the library into GUI concepts (frames, modifiers, input files, run
   scripts). Saved pipelines, batch processing and exported notebooks run on it without a display.
3. **`snow/gui/app` is the only Qt layer**: widgets, dialogs, threads, the viewport.

Data flow when the user opens a file:

`io.open_source(path)` → a `Source` → `Pipeline(source, modifiers)` → `Pipeline.evaluate(i)` applies every
`Modifier.apply(frame, ctx)` in turn (results cached per step) → the output `Frame` goes to `Viewport.show_frame`, the
`DataInspector` (particles, attributes, tables, sites, time series) and the pipeline status badges. The evaluation
runs in a worker thread (`workers.Evaluator`).

---

## 2. Where things live

| Folder / file | Contents |
|---|---|
| `snow/descriptors/` | Analyses: coordination, CNA, Steinhardt, strain, distributions, SAXS/XRD (`scattering.py`), vibrational DOS, microscopy, melting, chemical ordering, diffusion, surface meshes, time series statistics, ML environments (`environments.py`) |
| `snow/build/` | Structure builders: `icosahedra.py`, `modify.py` (replicate, alloys, interstitials), `molecule.py`, `magnetism.py` |
| `snow/catalysis/` | Adsorbate placement and molecule library |
| `snow/porous/` | CIF reader, pores, building blocks, GCMC, databases |
| `snow/electronic/` | Volumetric data, DOS, bands, QE DOS/bands workflow, convergence scans |
| `snow/gui/core/frame.py` | `Frame`, `DataTable`, `SiteSet`, `Mesh` |
| `snow/gui/core/io.py` | File formats (`Source` classes), `detect_format`, `open_source`, `FILE_FILTER`, writers |
| `snow/gui/core/pipeline.py` | `Param`, `Modifier`, `register`/`REGISTRY`, `Context`, `StepStatus`, `Pipeline` |
| `snow/gui/core/modifiers.py` | Every modifier shown in the GUI (one class each) |
| `snow/gui/core/builders.py` | Builder registry `KINDS` (forms) and `build()` (ASE builders) |
| `snow/gui/core/fields.py` | `Field`: declarative form fields used by input generators and builders |
| `snow/gui/core/qe.py`, `siesta.py`, `lammps_input.py`, `gpaw_input.py`, `ase_run.py`, `ase_tasks.py` | Input files and run scripts of the simulation codes |
| `snow/gui/core/runners.py` | Executable discovery, MPI, `LiveOutput` (follow an output while it is written) |
| `snow/gui/core/components.py` | Codes installed by pySNOW (micromamba environment) |
| `snow/gui/core/project.py`, `history.py`, `camera_path.py`, `notebook.py`, `batch.py`, `movie.py`, `povray.py`, `tachyon.py`, `renderers.py`, `occlusion.py` | Project folders, undo tree and sessions, movies, notebook export, batch processing, rendering (POV-Ray / Tachyon export, per-atom ambient occlusion) |
| `snow/gui/app/main_window.py` | `MainWindow`: menus (`_build_menus`), toolbar, docks, opening files, live runs, results, layout, start page |
| `snow/gui/app/viewport.py` | `Viewport` (rendering, picking, rotation center, context requests), `RenderSettings` |
| `snow/gui/app/pipeline_panel.py` | Modifier list, search, "+" menu, status badges, `CATEGORY_ORDER` |
| `snow/gui/app/param_editor.py` | Builds the form of a modifier from its `Param`s |
| `snow/gui/app/data_inspector.py` | Particles / attributes / data tables / sites / time series tabs |
| `snow/gui/app/input_widgets.py` | `InputDialog` (base of the generators), `FieldsPage`, `StructurePage`, `KPointsPage`, `Task` |
| `snow/gui/app/execution_page.py` | "Run in pySNOW" page: executable, MPI, run folders |
| `snow/gui/app/build_dialogs.py` | `IcosahedronDialog`, `ASEBuildDialog` (generic builder dialog), `save_built` |
| `snow/gui/app/results_panel.py` | Panels of results files (`results_panel(window, path)` dispatches on `pysnow_results`) |
| `snow/gui/app/theme.py`, `icons.py` | Colors, style sheet, category colors; SVG line icons |
| `snow/gui/app/welcome.py`, `command_palette.py`, `project_panel.py`, `popout.py` | Start page, F1 palette, Project/History docks, pop-out windows |
| `test/` | pytest suite; GUI tests run offscreen (`test/conftest.py`) |

---

## 3. Data model

### `Frame` (`snow/gui/core/frame.py`)
One configuration plus everything computed on it.

| Field | Meaning | Who writes it |
|---|---|---|
| `elements`, `positions` | (N,) symbols, (N, 3) Å | sources, modifiers that change atoms (`modifies_structure = True`) |
| `box`, `origin`, `pbc` | cell vectors as rows, origin, periodic flags | sources, Replicate... |
| `properties` | `{name: (N,) or (N, k) array}` per atom; shown in the Particles table, usable in expressions, color coding | most modifiers (`"CN"`, `"Selection"`, `"Color"` = (N, 3) RGB 0-1) |
| `attributes` | `{name: number or str}` global values; Attributes tab, time series, batch tables, movie overlays | modifiers, sources (e.g. extended XYZ comment values) |
| `tables` | `{name: DataTable}` x + columns, plotted in Data tables (`plot_kind` line/bar/scatter) | distribution-like modifiers |
| `sites` | `{name: SiteSet}` points that are not atoms (adsorption sites) | site modifiers |
| `meshes` | `{name: Mesh}` triangles drawn with the atoms (`smooth=True` for isosurfaces) | polyhedra, surfaces, channels, isosurfaces |
| `volumes` | `{name: Volume}` 3D grids (densities, potentials) | volumetric sources and arithmetic |
| `color_legend` | colormap legend of `Color` | color coding |

`Frame.copy()` is shallow: **replace arrays, never mutate them in place** (frames are cached by the pipeline).
`Frame.subset(mask)` keeps atoms and slices per-atom properties.

---

## 4. Recipes

### 4.1 Add an analysis (a modifier)

1. **Library function** in `snow/descriptors/<topic>.py`: arrays in, arrays out, no Qt, docstring with units.
2. **Modifier** in `snow/gui/core/modifiers.py`:

```python
@register
class MyAnalysis(Modifier):
    label = "My analysis"                    # name in the GUI, search and command palette
    category = "Structure"                   # group in the "+" menu (see CATEGORY_ORDER / CATEGORY_COLORS)
    description = "What it computes, units, references."      # tooltip and editor text
    params = [
        Param("cutoff", "Cutoff (Å)", "float", 3.0, 0.1, 20.0, 0.05, 3, suggest="cutoff"),
        Param("element", "Element", "element", "", allow_empty=True),
        Param("mode", "Mode", "choice", "fast", choices=["fast", "accurate"]),
    ]
    script_imports = ["from snow.descriptors.my_topic import my_function"]

    def apply(self, frame, ctx):
        values = my_function(frame.elements, frame.positions, self["cutoff"])
        ctx.progress(0.5)                    # optional: progress bar on the step, also checks for Cancel
        out = frame.copy()                   # never modify the input frame
        out.properties["My value"] = values
        out.attributes["Mean my value"] = float(values.mean())
        if values.max() > 10:
            ctx.warn("Unusually large values")   # warning badge on the step (not an error)
        return out

    def script(self):                        # lines of the exported standalone script (variables: elements,
        return ["props['My value'] = my_function(elements, coords, %r)" % self["cutoff"]]   # coords, props, attrs, tables, box)
```

* **`Param` kinds**: `float int bool choice str expression property element color file volume`. `property`,
  `element` and `volume` get their choices from the input frame. `suggest="cutoff"` or `"nn_distance"` presets the
  value from the loaded structure.
* Raising an exception marks the step red with its message; the rest of the pipeline still runs.
* Structure-changing modifiers set `modifies_structure = True` (they are disabled automatically when a simulation
  is started from their output).
* Heavy reusable intermediate results can go in `_TRAJ_CACHE` (see `PoreAnalysisModifier`).
* **New category?** Add it to `CATEGORY_ORDER` (`pipeline_panel.py`) and `CATEGORY_COLORS` (`theme.py`).
* **Tests**: `test/test_gui_core.py::test_every_modifier_runs` runs every registered modifier on a small alloy
  cluster. If yours needs a cell or special data, add an expected-failure branch there (see the "Porous" and
  "Electronic" cases) and test it properly in a dedicated file.

Nothing else is needed: the modifier appears in the "+" menu, the search field (Ctrl+K), the command palette (F1),
pipelines/sessions (saved by class name and parameter values), batch processing and exported scripts/notebooks.

### 4.2 Add a file format

In `snow/gui/core/io.py`:

1. A `Source` subclass with `fmt`, `n_frames` and `_read_frame(i) -> Frame` (and `script_lines()` for exported
   scripts). See `CIFSource` or `VolumeSource` for single-frame formats, `XYZSource` for lazy multi-frame reading.
2. Recognize it in `detect_format(path)` (extension, name or a peek at the first lines) and map the format name in
   `open_source`.
3. Add the pattern to `FILE_FILTER`. If folders may contain it, also add it to `batch.STRUCTURE_PATTERNS` and
   `project.STRUCTURE_EXT`.
4. Results files (DOS, bands...) that open a *panel* instead of a structure are routed at the top of
   `MainWindow.open_file` (see `is_dos_file`/`is_bands_file`).

Test: write a small file in `tmp_path`, `open_source(...)`, check atoms, cell and attributes.

### 4.3 Add a structure builder (worked plan: graphene)

*Summary of how a graphene builder would be added; section 8 is the complete, tested tutorial. It is **not**
implemented in pySNOW.*

Builders follow the same three layers:

| Step | File | What to add |
|---|---|---|
| 1. Geometry | `snow/build/graphene.py` (new) | `graphene(a=2.46, nx=4, ny=4, vacuum=10.0, kind="sheet", width=..., edge="zigzag", hydrogenate=False, layers=1, stacking="AB", interlayer=3.35) -> (elements, positions, cell, pbc)` with numpy only. Optionally nanoribbons and nanotubes (chirality n, m). |
| 2. Form + dispatch | `snow/gui/core/builders.py` | A dict of forms, e.g. `GRAPHENE = {"Graphene sheet": [Field("a", "float", 2.46, label="Lattice constant (Å)"), Field("size", "str", "4 4", label="Repetition a b"), Field("layers", "int", 1, minimum=1, maximum=10), Field("stacking", "choice", "AB", choices=["AA", "AB"]), Field("vacuum", "float", 10.0)], "Graphene nanoribbon": [...], "Carbon nanotube": [...]}`. Register it in `KINDS` (`KINDS["graphene"] = GRAPHENE`), then add a branch in `build(kind, name, values)` returning a `Frame` (use `pbc=(True, True, False)` for a sheet). If the builder does not need ASE, skip `_require_ase` for that kind. |
| 3. Dialog | `snow/gui/app/build_dialogs.py` | `ASEBuildDialog` is generic: it builds a form per entry of `KINDS[kind]` and a live preview. Only its `TITLES` dict needs the new kind (a `"graphene"` title entry is already present in the working tree). |
| 4. Menu | `MainWindow._build_menus` (`self.build_menu` block) | `("Graphene, ribbons, nanotubes…", lambda: self.ase_build_dialog("graphene"))`. The toolbar Build button and the command palette use this menu automatically. |
| 5. Optional | `snow/gui/app/welcome.py` `EXAMPLES` | A start-page example (`make` function returning a `Frame`). |
| 6. Tests | `test/test_builders.py` | Atom count (`2·nx·ny·layers`), C–C distance a/√3 = 1.42 Å, cell, vacuum, a GUI test that opens the dialog for every entry of the new kind and generates it. |

The built structure is saved by `save_built` and opened like any file (`MainWindow._open_built`), so undo,
sessions and the project panel work without changes.

For a builder needing a custom interface (like the icosahedron shells table), write a dialog emitting
`built = Signal(object, str)` (frame, name) and connect it as in `MainWindow.icosahedron_dialog`.

### 4.4 Add an input generator for a simulation code (and run it live)

1. **Input text** (no Qt) in `snow/gui/core/<code>.py`: a function `(frame, values, ...) -> str`. Declare the
   options as lists of `Field` (`fields.py`): `code_default` drops keys equal to the code's default and `when`
   shows a key only when relevant.
2. **Dialog**: subclass `InputDialog` (`input_widgets.py`):
   * pages with `add_page(title, widget)`: `FieldsPage` for `Field` lists, `StructurePage`, `KPointsPage`, and an
     `ExecutionPage(code, state, on_change, description, check=..., require=...)`;
   * `generate() -> {file name: text}`, `extra_files() -> {name: source path}` (copied files), `warnings()`,
     `collect_state()`/`settings_key` (remembered settings);
   * `run_task()` returns a short name used in run folder names (`<code>_<formula>_<task>_<date>`);
   * `run_live()` writes the files with `self.exec_page.run_directory(self, self.directory, self.run_label())` and
     sets `self.run_request = {"directory", "argv", "env", "code", "run", "stdout", "stdin", "stop_files"}`; the main
     window starts it (`MainWindow.start_live_run`) and follows it;
   * missing downloads (pseudopotentials, potentials) are fetched before running with
     `if not self.fetch_missing(page, missing, "pseudopotentials"): return` (the page implements
     `auto_fetch(done)`).
3. **Live following**: `runners.LiveOutput(path, reader, code, fmt, replaces_steps=False, post=None)`. `reader(path)`
   returns a `RunOutput` with steps (see `qe_output.read_pw_output`); `post(window)` runs at the end (e.g.
   `ase_dialog._show_results_after("results.json")`).
4. **Menu**: add an entry to the right group of `groups` in `MainWindow._build_menus` (Quantum mechanics /
   Classical & ML potentials / Workflows).
5. **Executable**: teach `runners.NAMES`/`probe` the program name and its version check. To make it installable,
   add a `Component` to `components.COMPONENTS` and map it in `components_dialog.FOR_CODE`.
6. **Project panel**: make `project.run_info` recognize its run folders (files, finished/failed markers).
7. **Tests**: input generation in `test/test_code_inputs.py`; the dialog is opened by
   `test_gui_app.py::test_every_input_dialog_opens` (add your class there).

Workflows (several steps, e.g. `snow/electronic/workflow.py`, `convergence.py`) use a *driver script*: the dialog
writes a JSON config and a 3-line Python script, the run is `sys.executable -u driver.py` with `PYTHONPATH` set to
the package root, and the driver writes a results JSON after every step.

### 4.5 Add an ML-potential / ASE task

`snow/gui/core/ase_tasks.py` has `*_FIELDS` and `*_script(frame, calc_values, task_values, custom_code, fixed,
stop_file, trajectory, structure_file)` functions built on `ase_run.script_header` (recording frames, clean stop).
Subclass `AseCalcDialog` (`ase_dialog.py`): calculator, structure and run pages come for free; implement
`build_pages`, `trajectory`, `task_files`, `live_output` (with a `post` showing the results file) and `task_state`.
The ML potential choice (`ase_run.CALCULATORS`) is shared by all tasks.

### 4.6 Add a results panel

Scripts write a JSON with `"pysnow_results": "<kind>"`. Add a panel class in `results_panel.py` (subclass
`ResultsTable` for a table + plot) and a branch in `results_panel(window, path)`. The file then opens from
File → Open, drag & drop, the project panel and run `post` hooks.

### 4.7 Add a menu action, toolbar button or shortcut

* Menus: `MainWindow._build_menus` with `self._action(menu, text, slot, shortcut, tip)`. Every menu action is in the
  command palette automatically.
* Toolbar: same function, `self._tool_action(toolbar, icon_name, text, slot, tip)`.
* Viewport right-click menu: `MainWindow.build_viewport_menu(index, point)`.
* Shortcuts already used: Ctrl+K (modifier search), F1/Ctrl+Shift+K (palette), Ctrl+Shift+P (console), F11 /
  Ctrl+F11 / Shift+F11 / Ctrl+Shift+F11 (full screen, maximize inspector/viewport, pop out), Ctrl+Shift+R
  (turntable), Ctrl+Shift+B (batch), Ctrl+Shift+D (databases), Ctrl+Shift+H (start page), Ctrl+Alt+=/-/0 (font).
  Check with `grep -n '"Ctrl' snow/gui/app/*.py` before adding one.

---

## 5. Changing the interface

| What | Where |
|---|---|
| Colors (dark/light) | `theme.py`: `Theme` tokens in `PRESETS`; `legible(t)` (text roles raised to 4.5:1 contrast), `accent_fill`/`accent_fg`; `style_sheet(t)` (Qt style sheet); `style_axes` (matplotlib) |
| Status text (errors, warnings…) | `theme.set_status(label, "danger" \| "warning" \| "success" \| "muted" \| "accent")`; `""` resets |
| Category colors of modifiers | `theme.CATEGORY_COLORS` |
| Icons | `icons._PATHS`: 24×24 SVG path strings (`"fill:..."` for filled shapes); use `icons.icon(name)` |
| Docks (left/bottom panels) | `MainWindow.__init__` (`self.docks` dict). **Bump `LAYOUT_VERSION`** when docks are added or renamed, or saved layouts restore them wrongly |
| Start page | `welcome.py` (`WelcomePage`, `EXAMPLES`) |
| Pipeline panel | `pipeline_panel.py` (`ModifierSearch`, `StepDelegate` badges, "+" menu) |
| Parameter forms | `param_editor.py` (one widget per `Param.kind`) |
| Data inspector tabs | `data_inspector.py`; extra tabs are added with `MainWindow._show_panel(title, widget)` |
| Display settings | `viewport.RenderSettings` (field) + `DisplaySettingsPanel` in `main_window.py` (widget in `__init__`, read in `_apply`, restored in `load_settings`); settings are saved in sessions automatically (`asdict`) |
| Rendering of atoms/bonds/meshes | `Viewport.show_frame` and its `_add_*` methods |
| Remembered settings | `QSettings("pySNOW", "snow-gui")`, keys such as `inputs/<dialog>`, `layout/...`, `movie/...`, `project/root` |
| Sessions | `history.session_dict` / `MainWindow.save_session` / `open_session` (add new keys to both) |

---

## 6. Testing and conventions

* Run everything: `QT_QPA_PLATFORM=offscreen pytest -q test` (GUI tests are skipped without PySide6/pyvistaqt).
  `test/conftest.py` exits the process right after the report to avoid Qt/VTK teardown crashes.
* GUI tests use the `window` fixture (`test_gui_app.py`), `pump(app, condition, seconds)` to process events, and set
  `XDG_CONFIG_HOME` / `SNOW_RUNS_DIR` to temporary folders so that the user's settings and home are not touched.
* **Never let a test open a modal dialog** (`QMessageBox`, `exec()` of a menu): it blocks forever offscreen. Build
  menus with a `build_*` method and test that, or disconnect the signal that would open them.
* Real-code tests (pw.x...) are skipped when the program is not available.
* Lint with `pyflakes`; line length 120; comments say *why*, docstrings say what and the units.
* Record user-visible changes in `CHANGELOG.md` and features in `README.md`.

---

## 7. Pitfalls we hit (read before debugging)

1. **Overrides called from a base `__init__`.** `QEInputDialog.__init__` calls `_changed()` and `run_label()`;
   subclasses must guard methods that use their own widgets (`if not getattr(self, "_ready", False): return
   super()...`). Same for `InputDialog.changed()`.
2. **Attribute name clashes in dialogs.** `MovieDialog.path` is the output field; a camera path stored in
   `self.path` overwrote it. Use specific names.
3. **Background tasks outliving their dialog.** Emitting a signal of a deleted object raises `RuntimeError`;
   `input_widgets.Task` ignores it. Do the same in new workers.
4. **Global restyling.** `app.setStyleSheet`/`setStyle`/`setPalette` re-polish every widget of the application;
   `theme.apply` does it only when the theme changes. Do not call them elsewhere. To color a message by meaning,
   use `theme.set_status(widget, kind)`, not `widget.setStyleSheet(f"color: {t.danger}")`: an inline color stays
   on the old theme after a theme change. Use `t.warning`, not a hex amber, which can be unreadable on light themes.
5. **Hidden VTK widgets** never create their render window. The start page is stacked *over* the viewer instead of
   hiding it.
6. **Worker processes** (`ProcessPoolExecutor`, spawn) import the main module: keep the
   `if __name__ == "__main__"` guard in `snow/gui/__main__.py`.
7. **Long labels** (paths) set the minimum width of docks: use `QSizePolicy.Ignored` and elide the text.
8. **Keep `snow/gui/core` Qt-free**: batch processing workers and exported notebooks import it without a display.
9. **Frames are shared by the cache**: copy before changing, replace arrays instead of editing them in place.

---

## 8. Tutorial: a graphene builder, step by step

This tutorial adds a builder for **graphene sheets (single and few-layer), nanoribbons and carbon nanotubes**, from
the geometry to the menu, the start page and the tests. It follows recipe 4.3; nothing here is part of pySNOW yet.
The code below was run on a scratch copy of the package before being written here: the geometry was checked against
ASE's builders, the dialog was driven offscreen, and the full test suite passed with the builder integrated.

What the user will get: **File → Build structure → Graphene, nanoribbons, nanotubes…** (also on the toolbar Build
button and in the command palette), a dialog with three structure types and live preview, and a start-page example.

### 8.1 The plan

| # | File | Change |
|---|---|---|
| 1 | `snow/build/graphene.py` (new) | Geometry with numpy only |
| 2 | `snow/gui/core/builders.py` | Forms (`GRAPHENE`), registry entry (`KINDS["graphene"]`), dispatch (`_graphene`) |
| 3 | `snow/gui/app/build_dialogs.py` | Title of the dialog (`ASEBuildDialog.TITLES["graphene"]`) |
| 4 | `snow/gui/app/main_window.py` | One entry in the Build menu |
| 5 | `snow/gui/app/welcome.py` | Optional start-page example |
| 6 | `test/test_graphene.py` (new), `test/test_builders.py` | Geometry and GUI tests; adapt the generic builder test |
| 7 | `CHANGELOG.md`, `README.md` | Document it |

### 8.2 Geometry (`snow/build/graphene.py`)

Background used by the code:

* **Rectangular cell.** Graphene is a hexagonal lattice (a = 2.46 Å, C–C bond d = a/√3 = 1.42 Å). A rectangular
  4-atom cell a × 3d with the zigzag direction along x makes every structure here easy to build and cut: atoms at
  (0, 0), (a/2, d/2), (a/2, 3d/2), (0, 2d).
* **Stacking.** AB (Bernal) shifts every other layer by one bond along y; ABC (rhombohedral) shifts by 0, d, 2d;
  AA puts layers on top of each other; layers are 3.35 Å apart.
* **Ribbons.** Repeating the rectangular cell and leaving one direction non-periodic gives zigzag edges (finite
  in y) or armchair edges (finite in x). Edge carbons (fewer than 3 C neighbours) get a hydrogen at 1.09 Å, opposite
  to their bonds.
* **Nanotubes.** The chiral vector C = n·a1 + m·a2 is the circumference (radius |C|/2π); the translation vector
  T = ((2m+n)·a1 − (2n+m)·a2)/d_R, with d_R = gcd(2m+n, 2n+m), is the period along the axis. Lattice points inside
  the C × T rectangle are rolled onto the cylinder; the cell holds 4(n² + nm + m²)/d_R atoms.
* **Neighbours in short cells.** A 1-cell armchair tube is only 2.46 Å long: two periodic images of the same atom
  can both be bonded to an atom. `_neighbours` therefore lists the images explicitly instead of using the minimum
  image convention (a first version that did not undercounted the coordination and misplaced hydrogens).

```python
"""Graphene structures: sheets (single and multilayer, AA/AB/ABC stacking), nanoribbons (zigzag or armchair edges,
optionally hydrogen terminated) and single-wall nanotubes (n, m).

All functions return (elements, positions (Å), cell (3x3, rows), pbc): non-periodic directions get `vacuum` Å on each
side, and the atoms are centred in them.
"""

from math import gcd

import numpy as np

A_GRAPHENE = 2.46        # lattice constant (Å): C-C bond a/√3 = 1.42 Å
INTERLAYER = 3.35        # graphite interlayer distance (Å)
CH_BOND = 1.09           # C-H bond of passivated edges (Å)


def _rectangular_cell(a):
    """Rectangular 4-atom cell of graphene, zigzag direction along x: (a, 3d) with d = a/√3 the C-C bond."""
    d = a / np.sqrt(3)
    basis = np.array([[0.0, 0.0], [a / 2, d / 2], [a / 2, 3 * d / 2], [0.0, 2 * d]])
    return basis, np.array([a, 3 * d])


def _stack(xy, layers, stacking, interlayer, d):
    """Copies of a layer along z, shifted by one C-C bond along y between B (and C) layers."""
    shifts = {"AA": [0, 0, 0], "AB": [0, 1, 0], "ABC": [0, 1, 2]}[stacking]
    out = []
    for k in range(layers):
        layer = xy.copy()
        layer[:, 1] += shifts[k % 3] * d
        out.append(np.column_stack([layer, np.full(len(layer), k * interlayer)]))
    return np.vstack(out)


def _vacuum(positions, cell, pbc, vacuum):
    """Size the non-periodic directions to the atoms plus `vacuum` on each side and centre the atoms there."""
    pos = positions.copy()
    cell = cell.copy()
    for axis in range(3):
        if not pbc[axis]:
            lo, hi = pos[:, axis].min(), pos[:, axis].max()
            cell[axis] = 0.0
            cell[axis, axis] = hi - lo + 2 * vacuum
            pos[:, axis] += vacuum - lo
    return pos, cell


def sheet(nx=4, ny=2, a=A_GRAPHENE, layers=1, stacking="AB", interlayer=INTERLAYER, vacuum=10.0):
    """Periodic graphene (or few-layer graphite) in a rectangular cell of nx × ny 4-atom cells."""
    if stacking not in ("AA", "AB", "ABC"):
        raise ValueError("stacking must be AA, AB or ABC")
    basis, (lx, ly) = _rectangular_cell(a)
    xy = np.array([b + [i * lx, j * ly] for i in range(nx) for j in range(ny) for b in basis])
    positions = _stack(xy, layers, stacking, interlayer, a / np.sqrt(3))
    cell = np.diag([nx * lx, ny * ly, 1.0])
    pbc = (True, True, False)
    positions, cell = _vacuum(positions, cell, pbc, vacuum)
    return ["C"] * len(positions), positions, cell, pbc


def _neighbours(positions, cell, pbc, cutoff):
    """For every atom, the vectors to the atoms (and their periodic images) closer than cutoff. Images are listed
    explicitly: in short cells (e.g. a 2.46 Å tube) two images of the same atom can both be neighbours."""
    shifts = [np.array([i, j, k]) for i in ((-1, 0, 1) if pbc[0] else (0,)) for j in ((-1, 0, 1) if pbc[1] else (0,))
              for k in ((-1, 0, 1) if pbc[2] else (0,))]
    images = np.vstack([positions + s @ cell for s in shifts])
    out = []
    for p in positions:
        diff = images - p
        dist = np.linalg.norm(diff, axis=1)
        out.append(diff[(dist > 1e-6) & (dist < cutoff)])
    return out


def passivate(elements, positions, cell, pbc, bond=CH_BOND, cutoff=1.7):
    """Add a hydrogen to every carbon with fewer than 3 carbon neighbours, opposite to its bonds."""
    elements, positions = list(elements), np.asarray(positions, float)
    hydrogens = []
    for i, vectors in enumerate(_neighbours(positions, cell, pbc, cutoff)):
        if elements[i] == "C" and 0 < len(vectors) < 3:
            direction = -vectors.sum(axis=0)
            direction /= np.linalg.norm(direction)
            hydrogens.append(positions[i] + bond * direction)
    if hydrogens:
        elements += ["H"] * len(hydrogens)
        positions = np.vstack([positions, hydrogens])
    return elements, positions


def nanoribbon(width=4, length=3, edge="zigzag", a=A_GRAPHENE, hydrogenate=True, vacuum=10.0):
    """Graphene nanoribbon periodic along its axis.

    zigzag: periodic along x, `width` zigzag chains pairs (4-atom cells) across y, `length` cells along x.
    armchair: periodic along y, `width` cells across x, `length` cells along y."""
    basis, (lx, ly) = _rectangular_cell(a)
    if edge == "zigzag":
        nx, ny, pbc = length, width, (True, False, False)
    elif edge == "armchair":
        nx, ny, pbc = width, length, (False, True, False)
    else:
        raise ValueError("edge must be zigzag or armchair")
    xy = np.array([b + [i * lx, j * ly] for i in range(nx) for j in range(ny) for b in basis])
    positions = np.column_stack([xy, np.zeros(len(xy))])
    cell = np.diag([nx * lx, ny * ly, 1.0])
    elements = ["C"] * len(positions)
    if hydrogenate:
        elements, positions = passivate(elements, positions, cell, pbc)
    positions, cell = _vacuum(positions, cell, pbc, vacuum)
    return elements, positions, cell, pbc


def nanotube(n=6, m=0, length=1, a=A_GRAPHENE, vacuum=10.0):
    """Single-wall carbon nanotube (n, m) along z, `length` translational unit cells long (periodic along z)."""
    if n < 1 or m < 0 or m > n:
        raise ValueError("chiral indices must satisfy n >= 1 and 0 <= m <= n")
    a1 = a * np.array([1.0, 0.0])
    a2 = a * np.array([0.5, np.sqrt(3) / 2])
    ch = n * a1 + m * a2                                   # chiral vector: circumference
    d_r = gcd(2 * m + n, 2 * n + m)
    t = ((2 * m + n) // d_r) * a1 - ((2 * n + m) // d_r) * a2   # translation vector: tube axis
    radius = np.linalg.norm(ch) / (2 * np.pi)
    basis = [np.zeros(2), (a1 + a2) / 3]                    # the two atoms of the hexagonal cell
    to_frac = np.linalg.inv(np.column_stack([ch, t]))
    span = int(np.ceil((np.linalg.norm(ch) + np.linalg.norm(t)) / a)) + 2
    atoms = []
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            for b in basis:
                u, v = to_frac @ (i * a1 + j * a2 + b)
                if -1e-9 <= u < 1 - 1e-9 and -1e-9 <= v < 1 - 1e-9:
                    atoms.append((u, v))
    atoms = np.array(atoms)
    theta = 2 * np.pi * atoms[:, 0]
    z = atoms[:, 1] * np.linalg.norm(t)
    cell_atoms = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])
    tz = np.linalg.norm(t)
    positions = np.vstack([cell_atoms + [0, 0, k * tz] for k in range(length)])
    cell = np.diag([1.0, 1.0, length * tz])
    pbc = (False, False, True)
    positions, cell = _vacuum(positions, cell, pbc, vacuum)
    return ["C"] * len(positions), positions, cell, pbc


def atoms_per_nanotube_cell(n, m):
    """Number of atoms of the translational cell of an (n, m) tube: 4 (n² + nm + m²) / gcd(2m + n, 2n + m)."""
    return 4 * (n * n + n * m + m * m) // gcd(2 * m + n, 2 * n + m)
```

Quick check from a Python shell:

```python
from snow.build import graphene
el, pos, cell, pbc = graphene.nanotube(8, 3)
print(len(el), graphene.atoms_per_nanotube_cell(8, 3))     # 388 388
```

### 8.3 Forms and dispatch (`snow/gui/core/builders.py`)

Each entry of a `KINDS` table is one structure type: its list of `Field`s becomes a form in the dialog (`label`,
`minimum`/`maximum`, `choices` and `tooltip` are used by `FieldsPage`). Add the forms next to the other tables:

```python
GRAPHENE = {
    "Graphene sheet": [
        Field("size", "str", "4 2", label="Rectangular cells a b (4 atoms each)"),
        Field("layers", "int", 1, label="Layers", minimum=1, maximum=20),
        Field("stacking", "choice", "AB", choices=["AB", "AA", "ABC"], label="Stacking"),
        Field("a", "float", 2.46, label="Lattice constant (Å)", minimum=1.0, maximum=5.0),
        Field("interlayer", "float", 3.35, label="Interlayer distance (Å)", minimum=1.0, maximum=20.0),
        Field("vacuum", "float", 10.0, label="Vacuum above and below (Å)", minimum=0.0, maximum=100.0)],
    "Graphene nanoribbon": [
        Field("edge", "choice", "zigzag", choices=["zigzag", "armchair"], label="Edge"),
        Field("width", "int", 4, label="Width (cells across the ribbon)", minimum=1, maximum=100),
        Field("length", "int", 3, label="Length (periodic cells along the ribbon)", minimum=1, maximum=200),
        Field("hydrogenate", "bool", True, label="Hydrogen-terminated edges"),
        Field("a", "float", 2.46, label="Lattice constant (Å)", minimum=1.0, maximum=5.0),
        Field("vacuum", "float", 10.0, label="Vacuum (Å)", minimum=0.0, maximum=100.0)],
    "Carbon nanotube": [
        Field("n", "int", 6, label="Chiral index n", minimum=1, maximum=60),
        Field("m", "int", 0, label="Chiral index m (0 = zigzag, n = armchair)", minimum=0, maximum=60),
        Field("length", "int", 3, label="Length (translational cells)", minimum=1, maximum=200),
        Field("a", "float", 2.46, label="Lattice constant (Å)", minimum=1.0, maximum=5.0),
        Field("vacuum", "float", 10.0, label="Vacuum around the tube (Å)", minimum=0.0, maximum=100.0)],
}
```

register the new kind:

```python
KINDS = {"cluster": CLUSTERS, "surface": SURFACES, "bulk": BULK, "molecule": MOLECULES, "graphene": GRAPHENE}
```

and dispatch it before the ASE check at the top of `build()` (this builder needs only numpy):

```python
def _graphene(name, v) -> Frame:
    """Graphene structures with snow.build.graphene (numpy only, no ASE)."""
    from snow.build import graphene
    if name == "Graphene sheet":
        nx, ny = (_numbers(v["size"], int) + [1, 1])[:2]
        if nx < 1 or ny < 1:
            raise ValueError("Give two positive numbers of cells, e.g. '4 2'")
        el, pos, cell, pbc = graphene.sheet(nx, ny, v["a"], v["layers"], v["stacking"], v["interlayer"],
                                            v["vacuum"])
    elif name == "Graphene nanoribbon":
        el, pos, cell, pbc = graphene.nanoribbon(v["width"], v["length"], v["edge"], v["a"], v["hydrogenate"],
                                                 v["vacuum"])
    elif name == "Carbon nanotube":
        if v["m"] > v["n"]:
            raise ValueError("m must not be larger than n")
        el, pos, cell, pbc = graphene.nanotube(v["n"], v["m"], v["length"], v["a"], v["vacuum"])
    else:
        raise KeyError(name)
    frame = Frame(elements=np.array(el), positions=pos, box=cell, pbc=pbc)
    frame.attributes["Structure"] = name
    return frame


def build(kind: str, name: str, values: dict) -> Frame:
    """Build a structure with one of the builders of KINDS[kind][name] (ASE, or snow.build for graphene)."""
    if kind == "graphene":
        return _graphene(name, values)
    _require_ase(kind)
    ...
```

Errors raised here (like the m > n check) are shown in red in the dialog instead of crashing it.

### 8.4 Dialog title (`snow/gui/app/build_dialogs.py`)

`ASEBuildDialog` is generic: it creates one form per entry of `builders.KINDS[kind]`, rebuilds the preview at every
change and opens the result. It only needs a title for the new key:

```python
TITLES = {..., "graphene": "Build graphene, nanoribbons and nanotubes"}
```

(The working tree already has a `"graphene"` entry, "Build a graphene sheet"; keep the key, adjust the text.)

### 8.5 Menu entry (`snow/gui/app/main_window.py`)

In `_build_menus`, the loop that fills `self.build_menu` gets one more tuple:

```python
                           ("Molecule (SMILES / PubChem)…", lambda: self.ase_build_dialog("molecule")),
                           ("Graphene, nanoribbons, nanotubes…", lambda: self.ase_build_dialog("graphene"))):
```

The toolbar Build button shows the same menu and the command palette (F1) lists it automatically.

### 8.6 Start-page example (optional, `snow/gui/app/welcome.py`)

`EXAMPLES` entries are (title, description, file name, function returning a `Frame`, pipeline template or None):

```python
    ("Graphene nanoribbon", "Hydrogen-terminated zigzag ribbon, periodic along x (pySNOW builder)", "zigzag_GNR",
     lambda: _ase("graphene", "Graphene nanoribbon", {"edge": "zigzag", "width": 4, "length": 4,
                                                       "hydrogenate": True, "a": 2.46, "vacuum": 10.0}), None),
```

(`_ase` in that file simply calls `builders.build`, so it works for this numpy builder too.)

### 8.7 Tests

New file `test/test_graphene.py`: exact bond lengths and coordination, stacking shifts, edge hydrogens, nanotube
radius and atom counts (also for 1-cell tubes), a comparison with ASE, the registry and the dialog:

```python
"""Graphene builder: sheets, ribbons and nanotubes (geometry), the builder registry and the dialog."""

import numpy as np
import pytest

from snow.build import graphene as G


def _carbon_neighbours(el, pos, cell, pbc):
    neigh = G._neighbours(np.asarray(pos), np.asarray(cell), pbc, 1.6)
    return [[v for v in neigh[i] if np.linalg.norm(v) > 1.2] for i, e in enumerate(el) if e == "C"]


def test_sheet_geometry():
    el, pos, cell, pbc = G.sheet(4, 2)
    assert len(el) == 32 and pbc == (True, True, False)
    neigh = _carbon_neighbours(el, pos, cell, pbc)
    assert all(len(n) == 3 for n in neigh)                                 # every atom 3-coordinated
    bonds = np.concatenate([np.linalg.norm(n, axis=1) for n in neigh])
    assert np.allclose(bonds, 2.46 / np.sqrt(3), atol=1e-9)               # C-C = a/√3 = 1.42 Å
    assert abs(cell[2, 2] - 20.0) < 1e-9 and np.allclose(pos[:, 2], 10.0)  # vacuum, centred


@pytest.mark.parametrize("stacking, shift", [("AA", 0.0), ("AB", 1.0), ("ABC", 1.0)])
def test_multilayer_stacking(stacking, shift):
    el, pos, cell, pbc = G.sheet(2, 1, layers=3, stacking=stacking)
    z = np.unique(np.round(pos[:, 2], 6))
    assert len(el) == 24 and np.allclose(np.diff(z), 3.35)
    first, second = pos[pos[:, 2] == z[0]], pos[pos[:, 2] == z[1]]
    assert abs((second[0, 1] - first[0, 1]) - shift * 2.46 / np.sqrt(3)) < 1e-9


@pytest.mark.parametrize("edge, n_h", [("zigzag", 6), ("armchair", 12)])
def test_nanoribbon_edges(edge, n_h):
    el, pos, cell, pbc = G.nanoribbon(4, 3, edge)
    assert el.count("C") == 48 and el.count("H") == n_h
    neigh = _carbon_neighbours(el, pos, cell, pbc)
    assert sorted({len(n) for n in neigh}) == [2, 3]                      # edge atoms carry the hydrogens
    carbons = pos[np.array(el) == "C"]
    for h in pos[np.array(el) == "H"]:
        assert abs(np.min(np.linalg.norm(carbons - h, axis=1)) - G.CH_BOND) < 1e-9
    el2, *_ = G.nanoribbon(4, 3, edge, hydrogenate=False)
    assert "H" not in el2


@pytest.mark.parametrize("n, m", [(6, 0), (5, 5), (6, 4), (3, 3)])
def test_nanotube(n, m):
    el, pos, cell, pbc = G.nanotube(n, m, length=1)
    assert len(el) == G.atoms_per_nanotube_cell(n, m) and pbc == (False, False, True)
    centre = np.array([cell[0, 0], cell[1, 1]]) / 2
    radius = np.linalg.norm(pos[:, :2] - centre, axis=1)
    a = 2.46
    assert np.allclose(radius, a * np.sqrt(n * n + n * m + m * m) / (2 * np.pi), atol=1e-9)
    assert all(len(nb) == 3 for nb in _carbon_neighbours(el, pos, cell, pbc))   # also in 1-cell tubes
    with pytest.raises(ValueError):
        G.nanotube(3, 4)


def test_against_ase():
    ase_build = pytest.importorskip("ase.build")
    for n, m in ((8, 3), (10, 10)):
        ours = G.nanotube(n, m)
        ref = ase_build.nanotube(n, m, length=1, bond=2.46 / np.sqrt(3))
        assert len(ours[0]) == len(ref) and abs(ours[2][2, 2] - ref.cell[2, 2]) < 1e-6


def test_registry_and_dialog(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from snow.gui.app.build_dialogs import ASEBuildDialog
    from snow.gui.core import builders
    for name, fields in builders.KINDS["graphene"].items():
        frame = builders.build("graphene", name, {f.name: f.default for f in fields})
        assert frame.n_atoms > 0 and frame.box is not None
    with pytest.raises(ValueError):
        builders.build("graphene", "Carbon nanotube", {"n": 3, "m": 5, "length": 1, "a": 2.46, "vacuum": 5.0})
    dialog = ASEBuildDialog("graphene")
    for name in builders.KINDS["graphene"]:
        dialog.choice.setCurrentText(name)
        app.processEvents()
        assert "atoms" in dialog.summary.text(), name
    dialog.close()
```

The generic test `test/test_builders.py::test_ase_builders` runs every builder of `KINDS` with its default values.
It assumes metals (nearest neighbours farther than 1.5 Å) and fully periodic crystals for kinds other than clusters
and surfaces, so it fails for graphene until it is adapted:

```python
    nn = cKDTree(frame.positions).query(frame.positions, k=2)[0][:, 1]
    assert frame.n_atoms > 1 and nn.min() > (1.0 if kind == "graphene" else 1.5)   # C-H 1.09, C-C 1.42 Å
    if kind == "graphene":
        assert any(frame.pbc) and not all(frame.pbc)          # sheets xy, ribbons one axis, tubes z
    elif kind == "cluster":
```

The tests opening dialogs (`test_gui_app.py`) need no change.

### 8.8 Check it by hand

```
QT_QPA_PLATFORM=offscreen pytest -q test/test_graphene.py test/test_builders.py    # 12 + builder tests
snow-gui                                                                           # File → Build structure
```

In the dialog: the summary line shows the number of atoms, formula, cell and periodic directions; with m > n it
reports "m must not be larger than n". Reference numbers: 4 × 2 sheet = 32 atoms (cell 9.84 × 8.52 Å); zigzag
ribbon 4 × 3 = 48 C + 6 H; armchair ribbon 4 × 3 = 48 C + 12 H; (6, 0) tube 24 atoms per cell, radius 2.35 Å;
(8, 3) tube 388 atoms per cell, length 41.96 Å (the same as `ase.build.nanotube`).

Finally add a line to `CHANGELOG.md` and to the **Build** item of the GUI section of `README.md`.

### 8.9 Going further

* **Defects**: Stone–Wales rotation, vacancies or N/B substitution (a `Modifier` with `modifies_structure = True`
  that edits a frame, so it also applies to loaded files).
* **Other 2D materials**: h-BN (two elements in the basis), MoS₂ (three-atom basis): generalize `_rectangular_cell`
  with a basis argument.
* **Twisted bilayers**: commensurate supercells for a twist angle.
* **Multi-wall tubes**: concentric `nanotube` calls with radii differing by about 3.4 Å.
