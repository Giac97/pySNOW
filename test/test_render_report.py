"""Blender scene export and session report (offscreen; Blender itself is run only if installed)."""

import os
import shutil

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_blender_scene(app, tmp_path):
    from snow.gui.app.viewport import Viewport
    from snow.gui.core import blender_export as B
    from snow.gui.core.frame import Frame
    pos = np.array([[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5]], float)
    frames = [Frame(["Cu", "Cu", "Au", "O"], pos + 0.1 * k, box=np.eye(3) * 6) for k in range(2)]
    vp = Viewport(offscreen_size=(200, 150))
    vp.settings.show_bonds = True
    vp.show_frame(frames[0], reset_camera=True)
    options = B.BlenderOptions(width=64, height=48, samples=2, gpu=False)
    script = B.write_blender_scene(str(tmp_path), B.scene_records(vp, frames), B.viewport_camera(vp, 64 / 48), options)
    compile(open(script).read(), script, "exec")
    assert B.animation_mode(B.scene_records(vp, frames)) == "shape keys"
    B.export_mesh_scene(vp, str(tmp_path / "scene.glb"))
    assert os.path.getsize(tmp_path / "scene.glb") > 1000
    state = {}
    assert B.parse_progress("SNOW-PROGRESS 1/2", state) == 0.5
    vp.close()
    blender = B.find_blender()
    if blender and shutil.which(blender):
        code, out = B.run_blender(blender, script)
        assert code == 0, out[-2000:]
        assert os.path.isfile(tmp_path / "render_0000.png")


def test_report_writers(tmp_path):
    from snow.gui.core import pipeline_report as R
    from snow.gui.core.frame import DataTable
    table = DataTable("g(r)", np.linspace(0, 5, 100), {"g": np.sin(np.linspace(0, 5, 100))}, "r", "g")
    headers, rows, note = R.table_rows(table, 10)
    blocks = [("h2", "Section"), ("p", "Text " * 50), ("kv", [("a", "1")]), ("table", headers, rows, "t" + note),
              ("figure", R.table_png(table), "plot"), ("figure", R.property_png("CN", np.array([1, 2, 2, 3])), "h"),
              ("refs", ["pysnow", "steinhardt"])]
    R.write_report_html(str(tmp_path / "r.html"), "T", blocks)
    R.write_report_pdf(str(tmp_path / "r.pdf"), "T", blocks)
    assert "Steinhardt" in open(tmp_path / "r.html").read()
    assert os.path.getsize(tmp_path / "r.pdf") > 1000
