"""Offscreen tests of the GUI application (skipped without PySide6 / pyvistaqt)."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))   # do not touch the user's settings
    from snow.gui.app.main_window import MainWindow
    w = MainWindow()
    w.resize(900, 700)
    w.show()
    yield w
    w.close()


def pump(app, condition=lambda: True, seconds=20):
    t = time.time()
    while True:
        for _ in range(5):
            app.processEvents()
            time.sleep(0.01)
        if condition() or time.time() - t > seconds:
            return condition()


def cluster_file(tmp_path):
    pos = np.array([[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5], [2.5, 2.5, 0]], float)
    path = tmp_path / "c.xyz"
    path.write_text("5\n\n" + "".join(f"{e} {p[0]} {p[1]} {p[2]}\n" for e, p in zip("Cu Cu Au Cu Au".split(), pos)))
    return str(path)


def test_theme_text_is_legible(app):
    """Every text role of every preset reaches WCAG AA (4.5:1) on the backgrounds it is drawn on, and so does the
    text on the accent fill, also for a custom theme with poorly chosen colors."""
    from dataclasses import replace
    from snow.gui.app import theme
    poor = replace(theme.LIGHT, name="poor", muted="#c0c0c0", danger="#ff9090", success="#90e090", warning="#ffe080",
                   accent="#8ab4ff", accent_text="#ffffff")
    for t in [*theme.PRESETS.values(), poor]:
        t = theme.legible(t)
        for role in ("text", "muted", "danger", "warning", "success"):
            for bg in (t.window, t.surface, t.raised):
                assert theme.contrast(getattr(t, role), bg) >= 4.5, (t.name, role, bg)
        assert theme.contrast(t.accent_text, t.accent_fill) >= 4.5, t.name
        assert min(theme.contrast(t.accent_fg, bg) for bg in (t.window, t.surface)) >= 4.5, t.name


def test_status_follows_theme(app):
    """A status label takes its color from the application style sheet, so it changes with the theme."""
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QLabel
    from snow.gui.app import theme
    label = QLabel("x")
    try:
        for name in ("dark", "light"):
            t = theme.apply(app, name)
            theme.set_status(label, "danger")
            label.ensurePolished()
            assert label.palette().color(QPalette.WindowText).name() == t.danger
            theme.set_status(label)
            assert label.property("status") is None
    finally:
        theme.apply(app, "dark")


def test_console(app):
    from snow.gui.app.console import PythonConsole
    ns = {"value": 21}
    c = PythonConsole(lambda: dict(ns))
    assert c.run("value * 2").strip() == "42"
    c.run("def f(x):")
    c.run("    return x + 1")
    c.run("")
    assert c.run("f(value)").strip() == "22"
    assert "ZeroDivisionError" in c.run("1 / 0")
    c.input.setText("valu")
    c.complete()
    assert c.input.text() == "value"
    c.history_step(-1)
    assert c.input.text() == "1 / 0"


def test_edit_undo_redo_and_session(app, window, tmp_path):
    w = window
    w.open_file(cluster_file(tmp_path))
    assert pump(app, lambda: w.output is not None and w.output.n_atoms == 5)
    w.viewport.set_picks([0, 1])
    assert w.pick_label.text().startswith("d(Cu0–Cu1) = 2.5")
    w.delete_picked()
    assert pump(app, lambda: w.output.n_atoms == 3)
    w.add_edit({"op": "element", "indices": [0], "element": "Pt"})
    assert pump(app, lambda: w.output.elements[0] == "Pt")
    assert len(w.pipeline.modifiers) == 1 and len(w.pipeline.modifiers[0]["operations"]) == 2
    w.undo()
    assert pump(app, lambda: w.output.elements[0] == "Au" and w.output.n_atoms == 3)   # Cu Cu Au Cu Au - 0, 1
    w.undo()
    assert pump(app, lambda: w.output.n_atoms == 5) and w.pipeline.modifiers == []
    w.redo()
    assert pump(app, lambda: w.output.n_atoms == 3)

    path = str(tmp_path / "s.snow")
    w.save_session(path)
    from snow.gui.app.main_window import MainWindow
    w2 = MainWindow()
    w2.show()
    try:
        assert w2.open_session(path)
        assert pump(app, lambda: w2.output is not None and w2.output.n_atoms == 3)
        assert [type(m).__name__ for m in w2.pipeline.modifiers] == ["EditAtoms"]
        assert np.allclose(w2._camera_state()["position"], w._camera_state()["position"])
    finally:
        w2.close()


def test_drag_moves_picked_atoms(app, window, tmp_path):
    w = window
    w.open_file(cluster_file(tmp_path))
    assert pump(app, lambda: w.output is not None)
    w.toggle_move_mode(True)
    w.viewport.set_picks([2])
    before = w.output.positions[2].copy()
    renderer = w.viewport.plotter.renderer
    renderer.SetWorldPoint(*before, 1.0)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    interactor = w.viewport.plotter.iren.interactor
    interactor.SetEventInformation(int(x), int(y), 0, 0)
    interactor.InvokeEvent("LeftButtonPressEvent")
    interactor.SetEventInformation(int(x) + 30, int(y), 0, 0)
    interactor.InvokeEvent("MouseMoveEvent")
    interactor.InvokeEvent("LeftButtonReleaseEvent")
    assert pump(app, lambda: not np.allclose(w.output.positions[2], before))
    op = w.pipeline.modifiers[-1]["operations"][-1]
    assert op["op"] == "move" and op["indices"] == [2]
    assert np.allclose(w.output.positions[2] - before, op["vector"], atol=1e-5)


@pytest.mark.parametrize("parallel", [True, False])
def test_viewport_scale_bar_matches_projection(app, window, tmp_path, parallel):
    w = window
    w.open_file(cluster_file(tmp_path))
    assert pump(app, lambda: w.output is not None)
    w.display.parallel.setChecked(parallel)
    w.display.scale_bar.setChecked(True)
    pump(app)
    vp = w.viewport
    vp.plotter.render()
    length, px = vp.scale_bar
    cam = vp.plotter.camera
    focal = np.array(cam.focal_point)
    right = np.cross(np.array(cam.direction), np.array(cam.up))
    right /= np.linalg.norm(right)
    renderer = vp.plotter.renderer
    ends = []
    for p in (focal, focal + length * right):
        renderer.SetWorldPoint(*p, 1.0)
        renderer.WorldToDisplay()
        ends.append(np.array(renderer.GetDisplayPoint()[:2]))
    assert np.linalg.norm(ends[1] - ends[0]) == pytest.approx(px, rel=0.02)
    w.display.scale_bar.setChecked(False)
    pump(app)
    vp.plotter.render()
    assert vp.scale_bar is None


def test_modifier_search(window):
    from snow.gui.app.pipeline_panel import search_modifiers
    assert search_modifiers("xrd") == ["PowderXRD"]
    assert search_modifiers("coord")[0] == "CoordinationNumber"
    assert search_modifiers("no such thing") == []
    search = window.panel.search
    search.field.setText("pore anal")
    assert search.results.isVisible() and search.results.count() >= 1
    search._choose_current()
    assert [type(m).__name__ for m in window.pipeline.modifiers][-1] == "PoreAnalysisModifier"
    assert search.field.text() == "" and not search.results.isVisible()


def test_command_palette(window):
    from snow.gui.app.command_palette import CommandPalette, score
    assert score(["exp", "cif"], "File › Export current frame (CIF, P1)") is not None
    assert score(["zzz"], "File › Open") is None
    p = CommandPalette(window)
    assert any(c["text"].startswith("File ›") for c in p.commands)
    assert p.matches("+xrd")[0]["text"] == "Add modifier › Powder diffraction (XRD, Debye)"
    assert all(c["kind"] == ">" for c in p.matches(">theme"))
    p.field.setText("+steinhardt")
    p.run_current()
    assert type(window.pipeline.modifiers[-1]).__name__ == "Steinhardt"


def test_start_page_and_drop_classification(window, tmp_path, app):
    assert window.stack.currentIndex() == 0                     # start page without data
    path = cluster_file(tmp_path)
    (tmp_path / "res.json").write_text('{"pysnow_results": "neb"}')
    (tmp_path / "pipe.json").write_text('{"snow_gui_pipeline": 1, "modifiers": []}')
    assert [window.classify_drop(str(p)) for p in (tmp_path, tmp_path / "res.json", tmp_path / "pipe.json",
                                                   path)] == ["folder", "results", "pipeline", "structure"]
    window.load_template("Shape descriptors")                     # no data yet: applied to the next structure
    assert window._pending_template == "Shape descriptors" and not window.pipeline.modifiers
    assert window.open_paths([path])
    assert window.stack.currentIndex() == 1
    assert [m.title for m in window.pipeline.modifiers] == ["Shape descriptors"]
    window.show_start_page()
    assert window.welcome.recent_list.count() >= 1 and window.welcome.back.isVisible()


def test_layout_compact_and_font(window, app):
    assert set(window.docks) == {"Pipeline", "Display", "Project", "History", "Data inspector", "Python console"}
    assert not window.docks["Python console"].isVisible()
    window.show_console()
    assert window.docks["Python console"].isVisible() and window.console is not None
    window.set_compact(True)
    from PySide6.QtCore import Qt
    assert window.toolbar.toolButtonStyle() == Qt.ToolButtonIconOnly
    window.set_compact(False)
    size = app.font().pointSizeF()
    window.change_font_size(1)
    assert app.font().pointSizeF() == size + 1
    window.change_font_size(0)
    assert app.font().pointSizeF() == size
    window.docks["Data inspector"].setFloating(True)
    window.reset_layout()
    assert not window.docks["Data inspector"].isFloating() and not window.docks["Python console"].isVisible()


def test_pipeline_status_badges(window, tmp_path, app):
    import warnings as _w
    from snow.gui.app.pipeline_panel import BADGE_ROLE
    from snow.gui.core.pipeline import Modifier, register

    @register
    class _WarnStep(Modifier):
        label = "Warn step"
        category = "Other"
        params = []

        def apply(self, frame, ctx):
            ctx.progress(0.5)
            ctx.warn("custom warning")
            _w.warn("numerical issue", RuntimeWarning)
            return frame

    window.open_file(cluster_file(tmp_path))
    started = []
    window.evaluator.stepStarted.connect(lambda i, f: started.append((i, f)))
    window.add_modifier_by_name("_WarnStep")
    assert pump(app, lambda: window.panel.statuses and window.panel.statuses[-1].warnings)
    st = window.panel.statuses[-1]
    assert st.warnings == ["custom warning", "RuntimeWarning: numerical issue"]
    assert (0, 0.5) in started
    badge = window.panel.list.item(1).data(BADGE_ROLE)
    assert badge[0].startswith("⚠ 2")
    window.panel.list.item(1).setText("Renamed step")
    assert window.pipeline.modifiers[0].title == "Renamed step"


def test_time_series_tab(window, tmp_path, app):
    lines = []
    for i in range(30):
        lines.append(f"2\nTime={i * 0.5} Temperature={300 + i}\nAu 0 0 0\nAu {2.5 + 0.01 * i} 0 0\n")
    path = tmp_path / "t.xyz"
    path.write_text("".join(lines))
    window.open_file(str(path))
    ins = window.inspector
    ins.ts_every.setValue(2)
    window.compute_time_series()
    assert pump(app, lambda: ins.ts_list.count() > 0 and ins.ts_button.isEnabled())
    names = [ins.ts_list.item(i).text() for i in range(ins.ts_list.count())]
    assert "Temperature" in names and "Time" in [ins.ts_x.itemText(i) for i in range(ins.ts_x.count())]
    for i in range(ins.ts_list.count()):
        ins.ts_list.item(i).setSelected(ins.ts_list.item(i).text() == "Temperature")
    ins.ts_x.setCurrentText("Time")
    assert ins.ts_stats.item(0, 0).text() == "Temperature"
    assert float(ins.ts_stats.item(0, 1).text()) == pytest.approx(314, abs=1)    # frames 0, 2, ..., 28
    for mode in ("histogram", "autocorrelation", "block averaging", "cumulative average", "vs x"):
        ins.ts_mode.setCurrentText(mode)

    class Click:
        inaxes = ins.ts_plot.figure.axes[0]
        xdata = 5.0
    ins._ts_clicked(Click())
    assert pump(app, lambda: window.current_frame_index == 10)


def test_electronic_panels(window, tmp_path):
    from snow.electronic import dos as D
    e = np.linspace(-10, 5, 151)
    np.savetxt(tmp_path / "x.pdos_tot", np.column_stack([e, np.exp(-(e + 2) ** 2), np.exp(-(e + 2) ** 2)]),
               header="E (eV)  dos(E)    pdos(E)")
    np.savetxt(tmp_path / "x.pdos_atm#1(Pt)_wfc#2(d)", np.column_stack([e, np.exp(-(e + 2) ** 2)] * 1),
               header="E (eV)   ldos(E)   pdos(E)")
    assert window.open_file(str(tmp_path / "x.pdos_tot"))
    panel = window._results_tabs["DOS"]
    assert "Pt d" in panel.curves() and "centre" in panel.moments.text()
    assert isinstance(panel.dos, D.DOS)
    lines = ["     Program PWSCF", "     lattice parameter (alat)  =  10.0  a.u.", "     number of electrons = 2.00",
             "     End of band structure calculation"]
    for k, (kz, ev) in enumerate(((0.0, "-1.0 2.0"), (0.1, "-0.9 2.1"), (0.2, "-0.8 1.9"))):
        lines += ["", f"          k = 0.0000 0.0000 {kz:.4f} (  100 PWs)   bands (ev):", "", f"    {ev}"]
    (tmp_path / "b.out").write_text("\n".join(lines) + "\n     Writing output data file\n")
    assert window.show_bands(str(tmp_path / "b.out"))
    bands = window._results_tabs["Bands"]
    assert "gap 2.700 eV" in bands.info.text() and bands.reference.currentText() == "E − VBM"


def test_batch_dialog(window, tmp_path, app):
    for k in range(3):
        (tmp_path / f"m{k}.xyz").write_text(f"2\nenergy={-k}\nAu 0 0 0\nAu {2.4 + 0.1 * k} 0 0\n")
    window.open_file(str(tmp_path / "m0.xyz"))
    window.add_modifier_by_name("CoordinationNumber")
    window.batch_dialog([str(tmp_path)])
    dlg = window._batch
    assert dlg.files.count() == 3
    dlg.workers.setValue(1)
    dlg.run()
    assert pump(app, lambda: dlg.run_button.isEnabled() and len(dlg.rows) == 3, 60)
    cols = [dlg.table.horizontalHeaderItem(c).text() for c in range(dlg.table.columnCount())]
    assert "energy" in cols and "Mean CN" in cols
    dlg.close()


def test_full_screen_popout_and_input_groups(window, tmp_path, app):
    window.open_file(cluster_file(tmp_path))
    window.add_modifier_by_name("CoordinationNumber")
    pump(app, lambda: window.output is not None and "Coordination histogram" in window.output.tables)
    ins = window.inspector
    assert window.toggle_maximize_inspector()
    assert not window.centralWidget().isVisible() and not window.docks["Pipeline"].isVisible()
    assert window.toggle_maximize_inspector() is False
    assert window.centralWidget().isVisible() and window.docks["Pipeline"].isVisible()
    window.toggle_maximize_viewport()
    assert not window.docks["Data inspector"].isVisible()
    window.toggle_maximize_viewport()
    n, title = ins.count(), ins.tabText(2)
    win = window.pop_out_tab(2)
    assert ins.count() == n - 1 and win.content is not None
    win.full.setChecked(True)
    win.full.setChecked(False)
    win.close()
    assert ins.count() == n and ins.tabText(2) == title
    window.show_results.__self__._show_panel("Extra", __import__("PySide6.QtWidgets", fromlist=["QLabel"]).QLabel("x"))
    k = ins.count() - 1
    window._close_inspector_tab(0)                 # a standard tab is not closed
    assert ins.count() == k + 1
    window._close_inspector_tab(k)
    assert ins.count() == k and "Extra" not in window._results_tabs
    groups = [a.text() for a in window.inputs_menu.actions()]
    assert groups == ["Quantum mechanics (DFT)", "Classical & ML potentials", "Workflows"]
    workflows = [a.text() for a in window.input_groups["Workflows"].actions()]
    assert any("DOS + bands" in t for t in workflows) and any("GCMC" in t for t in workflows)
    menu = window.panel.add_button.menu()
    assert "Porous" in [a.text() for a in menu.actions()]


def test_rotation_center_and_context_menu(window, tmp_path, app):
    from snow.gui.core.frame import Frame
    from snow.gui.core.geometry import rotation_center
    f = Frame(np.array(["Au", "Pt", "Pt"]), np.array([[0, 0, 0], [10, 0, 0], [10, 3, 0]], float),
              box=np.eye(3) * 20, properties={"Selection": np.array([0, 1, 1])})
    assert np.allclose(rotation_center(f, "geometric"), [20 / 3, 1, 0])
    assert np.allclose(rotation_center(f, "selection"), [10, 1.5, 0])
    assert np.allclose(rotation_center(f, "cell"), [10, 10, 10])
    assert rotation_center(f, "atom", atom=7) is None and rotation_center(f, "free") is None
    assert np.allclose(rotation_center(f, "picked", picks=[0, 1]), [5, 0, 0])
    path = tmp_path / "move.xyz"
    path.write_text("".join(f"3\n\nAu {2.0 * i} 0 0\nPt 10 0 0\nPt 10 3 0\n" for i in range(4)))
    window.open_file(str(path))
    assert pump(app, lambda: window.output is not None)
    vp = window.viewport
    vp.contextRequested.disconnect()            # the real menu would block the test
    got = []
    vp.contextRequested.connect(lambda i, p: got.append((i, p)))
    ren = vp.plotter.renderer
    ren.SetWorldPoint(10, 3, 0, 1)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    vp.request_context(x, y)
    assert got[-1][0] == 2
    menu = window.build_viewport_menu(*got[-1])
    next(a for a in menu.actions() if a.text().startswith("Rotate around this atom")).trigger()
    assert pump(app, lambda: np.allclose(vp.plotter.camera.focal_point, [10, 3, 0], atol=1e-6))
    window.display.set_rotation_center("atom", atom=0)
    for i in range(4):                             # followed during playback
        window.anim.slider.setValue(i)
        assert pump(app, lambda: np.allclose(vp.plotter.camera.focal_point, [2.0 * i, 0, 0], atol=1e-6))
    window.display.set_rotation_center("origin", marker=True)
    assert pump(app, lambda: np.allclose(vp.plotter.camera.focal_point, 0, atol=1e-6))
    assert "center_marker" in vp._actors and vp.settings.center_marker
    vp.request_context(3, 3)
    assert got[-1][0] == -1
    assert [a.text() for a in window.build_viewport_menu(*got[-1]).actions()][0] == "Rotate around this point"


def test_run_folders(window, tmp_path, monkeypatch, app):
    from snow.gui.app.execution_page import ExecutionPage, new_run_folder, run_parent_for
    monkeypatch.setenv("SNOW_RUNS_DIR", str(tmp_path / "runs_root"))
    assert run_parent_for(None) == str(tmp_path / "runs_root")
    assert run_parent_for("/tmp/x/structure.xyz") == str(tmp_path / "runs_root")              # temporary
    assert run_parent_for(os.path.expanduser("~/.cache/snow/built/a.xyz")) == str(tmp_path / "runs_root")
    proj = tmp_path / "project"
    proj.mkdir()
    if not str(proj).startswith("/tmp"):
        assert run_parent_for(str(proj / "a.xyz")) == str(proj)
    a = new_run_folder(str(tmp_path), "pw.x", "Au4_scf")
    b = new_run_folder(str(tmp_path), "pw.x", "Au4_scf")
    assert os.path.basename(a).startswith("qe_Au4_scf_") and a != b and os.path.isdir(b)
    assert os.path.basename(new_run_folder(str(tmp_path), "python", "neb_Cu13")).startswith("neb_Cu13_")
    page = ExecutionPage("pw.x", {"dir_mode": "new", "parent": str(tmp_path)}, lambda: None, "x")
    page.set_run_label("Cu_scf")
    assert "qe_Cu_scf_" in page.dir_preview.text()
    d1 = page.run_directory(window, str(tmp_path))
    d2 = page.run_directory(window, str(tmp_path))
    assert d1 != d2 and os.path.dirname(d1) == str(tmp_path)          # a new folder for every run
    page.dir_mode.setCurrentIndex(1)
    page.directory.setText(str(tmp_path / "fixed"))
    assert page.run_directory(window, str(tmp_path)) == str(tmp_path / "fixed")
    assert page.state()["dir_mode"] == "fixed" and page.state()["directory"] == str(tmp_path / "fixed")


def test_fetch_missing_then_run(window, tmp_path):
    from snow.gui.app.input_widgets import InputDialog, frame_formula
    assert frame_formula(["Au", "Au", "Pt"]) == "Au2Pt"

    class Page:
        def __init__(self, ok):
            self.ok, self.calls = ok, 0

        def auto_fetch(self, done):
            self.calls += 1
            done(self.ok)

    class Dialog(InputDialog):
        def __init__(self, page):
            super().__init__("t", window.output if window.output is not None else
                             __import__("snow.gui.core.frame", fromlist=["Frame"]).Frame(np.array(["Cu"]),
                                                                                         np.zeros((1, 3))),
                             str(tmp_path))
            self.page, self.runs = page, 0
            self.missing = ["Cu"]

        def run_live(self):
            if not self.fetch_missing(self.page, self.missing, "pseudopotentials"):
                return
            self.runs += 1

    page = Page(True)
    d = Dialog(page)
    d.page.auto_fetch = lambda done: (setattr(d, "missing", []), done(True))     # the download fills the gap
    d.run_live()
    assert d.runs == 1                                          # downloaded, then the run started
    bad = Dialog(Page(False))
    bad.run_live()
    assert bad.runs == 0 and "Could not download" in bad.error.text()


def test_every_input_dialog_opens(window, tmp_path, app):
    """Every generator of the Inputs menu (and the related dialogs) can be created on a periodic structure."""
    from snow.gui.app.ase_dialog import (AdsorptionDialog, AseRunDialog, DatasetDialog, NebDialog, VibrationsDialog,
                                        XtbPropertiesDialog)
    from snow.gui.app.code_dialogs import GpawDialog, LammpsDialog, SiestaDialog
    from snow.gui.app.convergence_dialog import ConvergenceDialog
    from snow.gui.app.porous_dialogs import GcmcDialog, StabilityDialog
    from snow.gui.app.qe_dialog import QEInputDialog
    from snow.gui.app.workflow_dialog import ElectronicWorkflowDialog
    path = tmp_path / "cu.xyz"
    path.write_text('4\nLattice="3.61 0 0 0 3.61 0 0 0 3.61" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
                    "Cu 0 0 0\nCu 1.805 1.805 0\nCu 1.805 0 1.805\nCu 0 1.805 1.805\n")
    assert window.open_file(str(path))
    assert pump(app, lambda: window.output is not None)
    errors = []
    import sys as _sys
    hook = _sys.excepthook
    _sys.excepthook = lambda *exc: errors.append(exc[1])        # errors raised inside Qt slots
    try:
        for cls in (QEInputDialog, ElectronicWorkflowDialog, ConvergenceDialog, SiestaDialog, LammpsDialog,
                    GpawDialog, AseRunDialog, NebDialog, VibrationsDialog, AdsorptionDialog, StabilityDialog,
                    XtbPropertiesDialog, DatasetDialog):
            dialog = cls(window.output, window._run_parent(), window)
            pump(app, seconds=0.2)
            assert "next run" in dialog.exec_page.dir_preview.text().lower(), cls.__name__
            dialog.close()
        GcmcDialog(window, window.output, str(path)).close()
        pump(app, seconds=0.5)
    finally:
        _sys.excepthook = hook
    assert not errors, errors


def test_movie_povray_parallel_frames(app, window, tmp_path):
    from snow.gui.core.povray import povray_executable
    if povray_executable() is None:
        pytest.skip("POV-Ray is not installed")
    from snow.gui.app.movie_dialog import MovieDialog
    w = window
    w.open_file(cluster_file(tmp_path))
    pump(app, lambda: w.output is not None)
    d = MovieDialog(w)
    d.renderer.setCurrentText("POV-Ray")
    d.width_px.setValue(120)
    d.height_px.setValue(90)
    d.pov_quality.setCurrentText("Draft")
    d.pov_parallel.setValue(2)
    assert d._rf.isRowVisible(d.pov_quality) and d._rf.isRowVisible(d.parallel_widget)
    out = tmp_path / "frames"
    t = time.time()
    written = d.render([d.specs()[0]] * 5, str(out), "")
    assert written == str(out), time.time() - t
    files = sorted(f for f in os.listdir(out) if f.endswith(".png"))     # (+ snow_movie.json, for resuming)
    assert files == [f"frame_{k:05d}.png" for k in range(5)]
    assert all(os.path.getsize(out / f) > 0 for f in files)
    d.reject()


def test_render_dialog_tachyon(app, window, tmp_path):
    from snow.gui.app.povray_dialog import PovRayDialog
    from snow.gui.core.tachyon import TachyonOptions, tachyon_executable
    w = window
    w.open_file(cluster_file(tmp_path))
    pump(app, lambda: w.output is not None)
    d = PovRayDialog(w.viewport, str(tmp_path), w)
    d.renderer.setCurrentText("Tachyon")
    form = d._form
    if hasattr(form, "isRowVisible"):
        assert form.isRowVisible(d.outline) and not form.isRowVisible(d.radiosity)
    d.outline.setValue(40)
    options = d.options()
    assert isinstance(options, TachyonOptions) and options.outline == pytest.approx(0.4)
    d.width.setValue(160)
    d.path.setText(str(tmp_path / "t.png"))
    if tachyon_executable() is None:
        assert not d.render_button.isEnabled() and "not found" in d.status.text()
    else:
        d.render()
        assert pump(app, lambda: d.process is None, 60)
        assert os.path.getsize(tmp_path / "t.png") > 0 and "saved" in d.status.text()
        assert not os.path.exists(tmp_path / "t.dat")             # the scene file is not kept by default
    d.renderer.setCurrentText("POV-Ray")
    assert type(d.options()).__name__ == "PovOptions"
    d.reject()
    from PySide6.QtCore import QSettings
    assert QSettings("pySNOW", "snow-gui").value("render/renderer") == "POV-Ray"


def test_movie_tachyon(app, window, tmp_path):
    from snow.gui.core.tachyon import tachyon_executable
    if tachyon_executable() is None:
        pytest.skip("Tachyon is not installed")
    from snow.gui.app.movie_dialog import MovieDialog
    w = window
    w.open_file(cluster_file(tmp_path))
    pump(app, lambda: w.output is not None)
    d = MovieDialog(w)
    d.renderer.setCurrentText("Tachyon")
    assert d._rf.isRowVisible(d.pov_quality) and not d._rf.isRowVisible(d.scale)
    d.width_px.setValue(120)
    d.height_px.setValue(90)
    d.pov_quality.setCurrentText("Draft")
    out = tmp_path / "frames"
    assert d.render([d.specs()[0]] * 3, str(out), "") == str(out)
    assert sorted(f for f in os.listdir(out) if f.endswith(".png")) == [f"frame_{k:05d}.png" for k in range(3)]
    d.reject()


def test_enhanced_viewport(app, window, tmp_path, capfd):
    from dataclasses import replace
    w = window
    w.open_file(cluster_file(tmp_path))
    pump(app, lambda: w.output is not None)
    vp = w.viewport
    frame = vp.frame
    plain = vp.atom_colors(frame)
    d = w.display
    d.occlusion.setChecked(True)
    shaded = vp.atom_colors(frame)
    assert np.all(shaded <= plain + 1e-12) and np.any(shaded < plain)
    assert np.allclose(vp.pov_scene()[0].colors, np.clip(plain, 0, 1))     # ray tracers do their own lighting
    d.outlines.setChecked(True)
    d.antialiasing.setCurrentIndex(d.antialiasing.findData("ssaa"))
    assert vp._effects["outlines"] and vp._effects["antialiasing"] == "ssaa"
    reference = vp.plotter.screenshot(None, return_img=True)
    w.apply_preset("Enhanced (occlusion, shadows)")
    assert vp.settings.render_mode == "pbr" and vp._effects["shadows"] and not vp._effects["outlines"]
    pump(app, seconds=0.2)
    w.apply_preset("Working (dark, all overlays)")
    assert not vp.settings.occlusion and vp._effects["antialiasing"] == "fxaa" and not vp._effects["shadows"]
    pump(app, seconds=0.2)
    image = vp.plotter.screenshot(None, return_img=True)
    assert image.std() > 1 and reference.shape == image.shape
    # switching the effects on and off must not break the OpenGL state of the widget
    vp.set_settings(replace(vp.settings, antialiasing="ssaa"))
    vp.set_settings(replace(vp.settings, antialiasing="fxaa"))
    vp.plotter.render()
    assert "handleless buffer" not in capfd.readouterr().err


def test_installer_from_menu(app, window, monkeypatch):
    """The menu action passes its 'checked' flag (False) to the slot: it must not be taken as a preselection."""
    from snow.gui.app import components_dialog
    opened = []
    monkeypatch.setattr(components_dialog.ComponentsDialog, "exec", lambda self: opened.append(self) or 0)
    action = next(a for a in window.findChildren(__import__("PySide6.QtGui", fromlist=["QAction"]).QAction)
                  if a.text().startswith("Install simulation codes"))
    action.trigger()
    assert len(opened) == 1
    window.components_dialog(["tachyon"])
    assert len(opened) == 2


def test_xtb_results_panels(app, window, tmp_path):
    import json
    from snow.gui.app.ase_dialog import XtbPropertiesDialog
    w = window
    w.open_file(cluster_file(tmp_path))
    pump(app, lambda: w.output is not None)
    d = XtbPropertiesDialog(w.output, str(tmp_path), w)
    assert not d.calc_page.widgets["calculator"].isEnabled()
    d.calc_page.widgets["xtb_charge"].setValue(-1)
    assert "charge=-1" in d.task_files()["props.py"]
    d.reject()
    n = w.output.n_atoms
    props = {"pysnow_results": "xtb_properties", "method": "GFN2-xTB", "charge": 0, "uhf": 0, "solvation": None,
             "elements": w.output.elements.tolist(), "positions": w.output.positions.tolist(), "cell": None,
             "pbc": [False] * 3, "energy_eV": -100.0, "charges": np.linspace(-0.2, 0.2, n).tolist(),
             "dipole_eA": [0.1, 0, 0], "dipole_debye": 0.48, "homo_eV": -9.0, "lumo_eV": -6.0, "gap_eV": 3.0,
             "orbital_energies_eV": [-12, -10, -9, -6, -4], "orbital_occupations": [2, 2, 2, 0, 0],
             "bonds": [[0, 1, 0.9]], "valence": [1.0] * n, "fukui_plus": [0.2] * n, "fukui_minus": [0.1] * n,
             "fukui_zero": [0.15] * n, "ip_eV": 9.0, "ea_eV": 1.0, "chemical_potential_eV": -5.0,
             "hardness_eV": 8.0, "electrophilicity_eV": 1.5625,
             "uvvis": {"energies_eV": [3.0, 4.5], "wavelengths_nm": [413.3, 275.5], "f_osc": [0.1, 0.4],
                       "rotatory_strengths": [-120.0, 80.0]}}
    path = tmp_path / "props.json"
    path.write_text(json.dumps(props))
    assert w.show_results(str(path))
    panel = w._results_tabs["xTB properties"]
    assert panel.tabs.count() == 4 and panel.atoms_table.rowCount() == n
    spectra = panel.spectra
    spectra.axis.setCurrentText("Energy (eV)")
    assert spectra.has_ecd and spectra.kind.count() == 3
    n_both = len(spectra.fig.axes)                     # UV/Vis + ECD (with their twin axes)
    spectra.kind.setCurrentText("ECD")
    spectra.mirror.setChecked(True)
    assert 0 < len(spectra.fig.axes) < n_both
    panel.show_property("Fukui f+")
    assert pump(app, lambda: w.output is not None and "Fukui f+" in w.output.properties)
    pump(app, lambda: w.output.color_legend is not None)
    assert w.output.color_legend["property"] == "Fukui f+"
    panel.show_property("Charge (xTB)")                          # the same Color coding modifier is retargeted
    pump(app, lambda: w.output.color_legend is not None and w.output.color_legend["property"] == "Charge (xTB)")
    assert sum(type(m).__name__ == "ColorCoding" for m in w.pipeline.modifiers) == 1
    dataset = {"pysnow_results": "dataset", "n_train": 9, "n_valid": 1, "kinds": {"md": 8, "relaxed": 2},
               "temperatures": [300.0], "energy_per_atom_eV": [-3.0] * 10, "temperature_of_config": [300.0] * 10,
               "force_norms_hist": [1, 2, 3], "force_norms_edges": [0, 1, 2, 3], "max_force": 2.5,
               "calculator": "xTB (tblite)", "elements": ["Au", "Cu"], "train_file": "train.extxyz",
               "valid_file": "valid.extxyz"}
    (tmp_path / "dataset.json").write_text(json.dumps(dataset))
    assert w.show_results(str(tmp_path / "dataset.json"))
    assert "--valid_file=" in w._results_tabs["ML dataset"].command.toPlainText()


def test_vibrations_panel_ir_and_thermo(app, window, tmp_path):
    import json
    water = {"pysnow_results": "vibrations", "indices": [0, 1, 2], "elements": ["O", "H", "H"],
             "positions": [[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]], "cell": None,
             "pbc": [False] * 3, "energy_eV": -137.9, "zpe_eV": 0.55,
             "frequencies_cm": [0, 0, 0, 1, 1, 1, 1538.7, 3643.4, 3651.8],
             "energies_eV": [0, 0, 0, 1.2e-4, 1.2e-4, 1.2e-4, 0.19077, 0.45173, 0.45277],
             "ir_intensities_km_mol": [0, 0, 0, 0, 0, 0, 133.2, 6.8, 16.5], "masses": [15.999, 1.008, 1.008],
             "raman_activities_A4_amu": [0, 0, 0, 0, 0, 0, 1.2, 60.0, 25.0],
             "depolarization_ratios": [0, 0, 0, 0, 0, 0, 0.6, 0.1, 0.75],
             "modes": np.zeros((9, 3, 3)).tolist()}
    (tmp_path / "vib.json").write_text(json.dumps(water))
    assert window.show_results(str(tmp_path / "vib.json"))
    panel = window._results_tabs["Vibrations"]
    assert panel.table.columnCount() == 7 and panel.geometry.currentText() == "nonlinear"
    assert [panel.kind.itemText(i) for i in range(panel.kind.count())] == ["IR", "Raman"]
    panel.kind.setCurrentText("Raman")
    assert "Raman" in panel.fig.axes[0].get_title()
    panel.symmetry.setValue(2)
    panel.cutoff.setValue(0.0)
    g = panel.thermo()["free_energy"]
    ase = pytest.importorskip("ase")
    from ase.thermochemistry import IdealGasThermo
    reference = IdealGasThermo(vib_energies=water["energies_eV"][6:], potentialenergy=-137.9,
                               atoms=ase.Atoms(water["elements"], water["positions"]), geometry="nonlinear",
                               symmetrynumber=2, spin=0).get_gibbs_energy(298.15, 1e5, verbose=False)
    assert g == pytest.approx(reference, abs=1e-5) and "G − E" in panel.thermo_label.text()
    panel.temperature.setValue(600.0)
    assert panel.thermo()["free_energy"] < g


def test_xtb_options_need_recent_tblite(app, window, tmp_path):
    from snow.gui.app import execution_page
    from snow.gui.app.ase_dialog import AseRunDialog, XtbPropertiesDialog
    from snow.gui.core.runners import Executable
    w = window
    w.open_file(cluster_file(tmp_path))
    pump(app, lambda: w.output is not None)
    old = Executable("python", "/envs/phys/bin/python", packages={"ase": "3.25", "tblite": "0.3.0"})
    new = Executable("python", "/pysnow/env/bin/python", packages={"ase": "3.29", "tblite": "0.7.0"})
    d = AseRunDialog(w.output, str(tmp_path), w)
    d.calc_page.widgets["calculator"].setCurrentText("xTB (tblite)")
    assert d._exe_problem(old) == "" and d._exe_problem(new) == ""        # defaults: any tblite
    d.calc_page.widgets["xtb_solvation"].setCurrentText("ALPB")
    assert "too old for the solvation" in d._exe_problem(old) and d._exe_problem(new) == ""
    # the Run page leaves the old interpreter for a usable one when the requirement appears
    d.calc_page.widgets["xtb_solvation"].setCurrentText("none")
    d.exec_page._found([old, new])
    d.exec_page.executable.setEditText(old.path)
    for exe in (old, new):
        execution_page._FOUND[("python", exe.path)] = exe
    d.calc_page.widgets["xtb_charge"].setValue(1)
    pump(app, seconds=0.2)
    chosen = execution_page._FOUND[("python", d.exec_page.executable.currentText())]
    assert chosen.path != old.path and d._exe_problem(chosen) == ""
    d.reject()
    p = XtbPropertiesDialog(w.output, str(tmp_path), w)
    assert "Fukui" in p._exe_problem(old)                                  # Fukui needs charged/open-shell ions
    p.props_page.widgets["fukui"].setChecked(False)
    assert p._exe_problem(old) == ""
    p.reject()
    for exe in (old, new):
        execution_page._FOUND.pop(("python", exe.path), None)


def test_spectroscopy_dialogs_panels_and_report(app, window, tmp_path, monkeypatch):
    import json
    from snow.gui.app.report_dialog import ReportDialog
    from snow.gui.app.spectro_dialogs import ExafsDialog, XpsDialog
    w = window
    w.open_file(cluster_file(tmp_path))
    pump(app, lambda: w.output is not None)
    d = ExafsDialog(w.output, str(tmp_path), w)
    d.page.widgets["per_snapshot"].setValue(2)
    files = d.task_files()
    assert "exafs.py" in files and len([n for n in files if n.endswith("feff.inp")]) == 2
    out = tmp_path / "written"
    out.mkdir()
    d.write_files(str(out), files)
    assert (out / "sites" / "s00000" / "feff.inp").exists()
    d.reject()
    x = XpsDialog(w.output, str(tmp_path), w)
    assert x.page.widgets["element"].currentText() in ("Cu", "Au") or x.page.widgets["element"].count() >= 1
    x.reject()
    k = np.arange(0, 14, 0.05)
    exafs = {"pysnow_results": "exafs", "element": "Cu", "edge": "K", "program": "feff8l", "rpath": 5.5,
             "scf": False, "n_sites": 4, "n_frames": 2, "sites": [[0, 1]] * 4, "k": k.tolist(),
             "chi": (np.sin(5 * k) * np.exp(-0.02 * k ** 2) / (k + 1)).tolist(), "chi_std": (0.01 * np.ones_like(k)).tolist()}
    run = tmp_path / "exafs_run"
    run.mkdir()
    (run / "exafs.json").write_text(json.dumps(exafs))
    assert w.show_results(str(run / "exafs.json"))
    panel = w._results_tabs["EXAFS"]
    measured = tmp_path / "cu.chik"
    measured.write_text("# k chi\n" + "".join(f"{a:.3f} {b:.5f}\n" for a, b in zip(k, 0.9 * np.sin(5 * k) / (k + 1))))
    panel.load_experiment(str(measured))
    panel.kweight.setValue(3)
    assert panel.experiment is not None and len(panel.fig.axes) == 2
    xps = {"pysnow_results": "xps", "element": "C", "level": "1s", "xc": "PBE", "hole": "full (charge +1)",
           "elements": ["C", "C", "O"], "positions": [[0, 0, 0], [1.5, 0, 0], [2.9, 0, 0]], "cell": None,
           "pbc": [False] * 3, "ground_energy_eV": -40.0,
           "sites": [{"atom": 0, "equivalent": [0], "delta_scf_eV": 9.4, "shift_eV": 0.0},
                     {"atom": 1, "equivalent": [1], "delta_scf_eV": 10.9, "shift_eV": 1.5}]}
    (run / "xps.json").write_text(json.dumps(xps))
    assert w.show_results(str(run / "xps.json"))
    xp = w._results_tabs["XPS"]
    xp.show_shifts()
    assert pump(app, lambda: w.output is not None and "XPS shift" in w.output.properties)
    assert np.isnan(w.output.properties["XPS shift"][2]) and w.output.properties["XPS shift"][1] == 1.5
    # methods & citations of the run folder, from the panel
    report = ReportDialog(str(run), xp, w)
    text = report.methods.toPlainText()
    assert "ΔSCF" in text and "FEFF8" in text and "@article{feff8" in report.bib.toPlainText()
    report.export_html(str(tmp_path / "report.html"))
    report.export_pdf(str(tmp_path / "report.pdf"))
    assert "data:image/png" in (tmp_path / "report.html").read_text()
    assert (tmp_path / "report.pdf").read_bytes()[:5] == b"%PDF-"
    report.reject()
    buttons = [b.text() for b in xp.findChildren(__import__("PySide6.QtWidgets", fromlist=["QPushButton"]).QPushButton)]
    assert "Methods & citations…" in buttons
