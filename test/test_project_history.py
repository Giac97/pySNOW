"""Project folders (runs and their status, tags, search), branching undo history and notebook export."""

import json
import os

import numpy as np
import pytest

from snow.gui.core import history as H
from snow.gui.core import project as P


def _run(folder, files):
    os.makedirs(folder, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(folder, name), "w") as f:
            f.write(text)


def test_project_scan_status_and_notes(tmp_path):
    _run(tmp_path / "qe_ok", {"a.pwi": "x", "a.pwo": "!    total energy = -10.0 Ry\n JOB DONE.\n"})
    _run(tmp_path / "qe_bad", {"a.pwi": "x", "a.pwo": "%%%%%%%%%%\n Error in routine\n", "CRASH": "x"})
    _run(tmp_path / "lmp", {"in.lammps": "x", "log.lammps": "Total wall time: 0:00:01\n"})
    _run(tmp_path / "ml", {"run.py": "x", "run.extxyz": "1\n\nH 0 0 0\n", "run.log": "Stopped on request\n"})
    _run(tmp_path / "sub" / "deeper", {"s.xyz": "1\n\nH 0 0 0\n"})
    (tmp_path / "res.json").write_text(json.dumps({"pysnow_results": "neb"}))
    (tmp_path / "pipe.json").write_text(json.dumps({"snow_gui_pipeline": 1, "modifiers": []}))
    items = {os.path.relpath(i.path, tmp_path): i for i in P.scan(str(tmp_path))}
    assert items["qe_ok"].status == "finished" and items["qe_ok"].code == "Quantum ESPRESSO"
    assert abs(float(items["qe_ok"].info.split()[2]) + 136.0569) < 1e-3
    assert items["qe_bad"].status == "failed" and items["lmp"].status == "finished"
    assert items["ml"].status == "stopped" and items["ml"].code == "ML / ASE"
    assert items[os.path.join("sub", "deeper", "s.xyz")].kind == "structure"
    assert items["res.json"].kind == "results" and items["pipe.json"].kind == "pipeline"
    P.save_note(str(tmp_path), str(tmp_path / "lmp"), tags=["eam", " test "], note="first")
    lmp = next(i for i in P.scan(str(tmp_path)) if i.name == "lmp")
    assert lmp.tags == ["eam", "test"] and lmp.note == "first"
    assert P.matches(lmp, "tag:eam status:finished code:lmp") and not P.matches(lmp, "code:qe")
    assert P.matches(items["qe_ok"], "code:qe finished")
    P.save_note(str(tmp_path), str(tmp_path / "lmp"), tags=[], note="")
    assert P.load_notes(str(tmp_path)) == {}


def test_history_tree_branches_and_limit():
    h = H.History("a")
    h.push("b", "B")
    h.push("c", "C")
    h.undo()
    h.push("d", "D")
    assert h.states == ["a", "b", "d"] and h.can_undo() and not h.can_redo()
    labels = [t[2] for t in h.tree()]
    assert labels == ["Start", "B", "D", "C"]                 # the old branch is kept, after the current one
    c = next(n for n, _d, label, _t, _c, _o in h.tree() if label == "C")
    assert h.goto(c) == "c" and h.states == ["a", "b", "c"] and h.undo() == "b" and h.redo() == "c"
    small = H.History(0, limit=3)
    for k in range(1, 6):
        small.push(k)
    assert small.states == [3, 4, 5] and len(small.nodes) == 3


def test_describe_change():
    a = json.dumps([{"type": "CN", "title": "Coordination", "enabled": True, "params": {"cutoff": 3.0}}])
    b = json.dumps([{"type": "CN", "title": "Coordination", "enabled": True, "params": {"cutoff": 3.2}}])
    assert H.describe_change(a, b) == "Coordination: cutoff 3.0 → 3.2"
    c = json.dumps(json.loads(b) + [{"type": "CNA", "title": "CNA", "enabled": True, "params": {}}])
    assert H.describe_change(b, c) == "Added CNA" and H.describe_change(c, b) == "Removed CNA"
    d = json.dumps([{**json.loads(b)[0], "enabled": False}])
    assert H.describe_change(b, d) == "Disabled Coordination"


def test_notebook_export_runs(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from snow.gui.core import Pipeline, modifiers as M
    from snow.gui.core.io import open_source
    from snow.gui.core.notebook import write_notebook
    path = tmp_path / "t.xyz"
    path.write_text("".join(f"3\nTime={i}\nAu 0 0 0\nAu 2.9 0 0\nAu 0 2.9 {0.1 * i}\n" for i in range(3)))
    p = Pipeline(open_source(str(path)), [M.CoordinationNumber(cutoff=3.2), M.PDDF()])
    write_notebook(str(tmp_path / "nb.ipynb"), p, 1)
    nb = json.load(open(tmp_path / "nb.ipynb"))
    assert nb["nbformat"] == 4 and any("Coordination number" in "".join(c["source"]) for c in nb["cells"])
    ns = {"display": lambda *a: None}
    show = plt.show
    plt.show = lambda *a, **k: plt.close("all")
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                exec("".join(cell["source"]), ns)
    finally:
        plt.show = show
    assert ns["frame"].attributes["Frame"] == 1 and len(ns["rows"]) == 3


def test_project_and_history_docks(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SNOW_RUNS_DIR", str(tmp_path / "runs"))
    from snow.gui.app.main_window import MainWindow
    w = MainWindow()
    try:
        assert {"Project", "History"} <= set(w.docks)
        assert not (tmp_path / "runs").exists()                # nothing created at start
        _run(tmp_path / "proj" / "qe_x", {"a.pwi": "x", "a.pwo": "JOB DONE\n"})
        w.project_panel.set_root(str(tmp_path / "proj"))
        assert w.project_panel.tree.topLevelItem(0).text(0) == "Runs (1)"
        w.history.push(H.pipeline_state([]) + " ", "X")
        w._update_undo_actions()
        assert w.history_panel.list.count() == 2
        app.processEvents()
    finally:
        w.close()
