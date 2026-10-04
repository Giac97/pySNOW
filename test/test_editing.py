import json

import numpy as np
import pytest

from snow.gui.core import Frame, Pipeline
from snow.gui.core import geometry, history, movie
from snow.gui.core import modifiers as M


def test_measurements():
    assert geometry.distance([0, 0, 0], [3, 4, 0]) == pytest.approx(5)
    assert geometry.angle([1, 0, 0], [0, 0, 0], [0, 1, 0]) == pytest.approx(90)
    # minimum image across a periodic boundary
    cell = np.diag([10.0, 10.0, 10.0])
    assert geometry.distance([0.5, 0, 0], [9.5, 0, 0], cell, (True, True, True)) == pytest.approx(1.0)
    assert geometry.distance([0.5, 0, 0], [9.5, 0, 0], cell, (False, True, True)) == pytest.approx(9.0)
    # dihedral: trans = 180, cis = 0, gauche = ±60 with the IUPAC sign
    p = [[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, -1, 0]]
    assert abs(geometry.dihedral(*p)) == pytest.approx(180)
    assert geometry.dihedral([1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]) == pytest.approx(0)
    c, s = np.cos(np.radians(60)), np.sin(np.radians(60))
    assert geometry.dihedral([1, 1, 0], [1, 0, 0], [0, 0, 0], [0, c, s]) == pytest.approx(60)
    frame = Frame(np.array(["O", "H", "H"]), np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]))
    label, value, unit = geometry.measure(frame, [1, 0, 2])
    assert label == "∠(H1–O0–H2)" and unit == "°" and value == pytest.approx(104.5, abs=0.2)
    assert geometry.measure(frame, [0]) is None


def test_overlay_template():
    attrs = {"Time (ps)": 1.23456, "Temperature (K)": 301.7, "Energy (eV)": -10.5}
    text = movie.format_overlay("Frame {Frame}  t = {Time (ps):.2f} ps  T = {Temperature (K):.0f} K  {Missing:.3f}",
                                attrs, 7)
    assert text == "Frame 7  t = 1.23 ps  T = 302 K  –"
    assert movie.format_overlay("E = {Energy (eV)}", attrs) == "E = -10.5"
    assert movie.frame_numbers(2, 10, 4) == [2, 6, 10]


def test_ffmpeg_command():
    cmd = movie.ffmpeg_command("ffmpeg", "f_%05d.png", "out.mp4", 12)
    assert "libx264" in cmd and "yuv420p" in cmd and cmd[-1] == "out.mp4" and "12" in cmd
    assert "libvpx-vp9" in movie.ffmpeg_command("ffmpeg", "f_%05d.png", "out.webm", 10)
    assert any("palettegen" in c for c in movie.ffmpeg_command("ffmpeg", "f_%05d.png", "out.gif", 10))


def test_gif_assembly(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image
    for k in range(3):
        Image.new("RGB", (32, 24), (80 * k, 0, 0)).save(tmp_path / f"frame_{k:05d}.png")
    out = movie.assemble(str(tmp_path), str(tmp_path / "m.gif"), 5)
    with Image.open(out) as im:
        assert im.n_frames == 3


def frame():
    pos = np.array([[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5]], float)
    return Frame(np.array(["Cu", "Cu", "Au", "Cu"]), pos, properties={"CN": np.array([3, 1, 1, 1])})


def test_edit_atoms_operations():
    ops = [{"op": "move", "indices": [1], "vector": [0.5, 0, 0]},
           {"op": "delete", "indices": [0]},
           {"op": "element", "indices": [0], "element": "Pt"},
           {"op": "add", "element": "H", "position": [1, 1, 1]},
           {"op": "select", "indices": [3, 1]}]
    out = M.EditAtoms(operations=ops).apply(frame(), None)
    assert out.n_atoms == 4 and out.elements.tolist() == ["Pt", "Au", "Cu", "H"]
    assert np.allclose(out.positions[0], [3.0, 0, 0]) and np.allclose(out.positions[3], [1, 1, 1])
    assert out.properties["Selection"].tolist() == [0, 1, 0, 1]
    assert out.properties["CN"].tolist() == [1, 1, 1, 0]           # integer properties padded with 0
    with pytest.raises(ValueError, match="refers to atom 9"):
        M.EditAtoms(operations=[{"op": "delete", "indices": [9]}]).apply(frame(), None)
    assert M.describe_edit(ops[0]) == "Move atom 1 by (0.500, 0.000, 0.000) Å"


def test_edit_atoms_script_matches_apply():
    ops = [{"op": "move", "indices": [1, 2], "vector": [0.1, 0.2, 0.3]}, {"op": "delete", "indices": [0]},
           {"op": "element", "indices": [0], "element": "Pt"}, {"op": "add", "element": "O", "position": [5, 5, 5]}]
    mod = M.EditAtoms(operations=ops)
    f = frame()
    ns = {"np": np, "elements": f.elements.copy(), "coords": f.positions.copy(), "props": {}}
    exec("\n".join(mod.script()), ns)
    out = mod.apply(f, None)
    assert ns["elements"].tolist() == out.elements.tolist()
    assert np.allclose(ns["coords"], out.positions)


def test_edit_atoms_roundtrip_in_pipeline(tmp_path):
    p = Pipeline(modifiers=[M.EditAtoms(operations=[{"op": "delete", "indices": [2]}])])
    path = tmp_path / "p.json"
    p.save(str(path))
    loaded = Pipeline.load(str(path), load_source=False)
    assert loaded.modifiers[0]["operations"] == [{"op": "delete", "indices": [2]}]
    # a new modifier does not share the default list of another one
    a, b = M.EditAtoms(), M.EditAtoms()
    a.values["operations"] = a["operations"] + [{"op": "delete", "indices": [0]}]
    assert b["operations"] == []


def test_history():
    h = history.History("a")
    assert not h.can_undo() and not h.push("a")
    h.push("b")
    h.push("c")
    assert h.undo() == "b" and h.undo() == "a" and h.undo() == "a"
    assert h.redo() == "b"
    h.push("d")                      # drops the redo branch
    assert not h.can_redo() and h.states == ["a", "b", "d"]
    small = history.History(0, limit=3)
    for k in range(1, 6):
        small.push(k)
    assert small.states == [3, 4, 5] and small.undo() == 4


def test_pipeline_state_roundtrip():
    mods = [M.CoordinationNumber(cutoff=3.1), M.EditAtoms(operations=[{"op": "delete", "indices": [1]}])]
    state = history.pipeline_state(mods)
    restored = history.modifiers_from_state(state)
    assert [type(m).__name__ for m in restored] == ["CoordinationNumber", "EditAtoms"]
    assert restored[0]["cutoff"] == 3.1 and json.loads(state)[1]["params"]["operations"][0]["indices"] == [1]


def test_session_file(tmp_path):
    data = history.session_dict(None, [M.CoordinationNumber()], 3, {"position": [0, 0, 1]}, {"radius_scale": 0.8},
                                picks=[1, 2], theme="dark")
    path = tmp_path / "s.snow"
    history.save_session(str(path), data)
    back = history.load_session(str(path))
    assert back["frame"] == 3 and back["picks"] == [1, 2] and back["pipeline"][0]["type"] == "CoordinationNumber"
    back["version"] = 99
    history.save_session(str(path), back)
    with pytest.raises(ValueError, match="newer"):
        history.load_session(str(path))


def test_scale_bar_lengths(tmp_path):
    from snow.gui.core import scalebar
    assert [scalebar.nice_length(x) for x in (0.7, 1, 1.9, 3.3, 7.9, 12, 49, 0)] == [0.5, 1, 1, 2, 5, 10, 20, 0]
    assert scalebar.label(5) == "5 Å" and scalebar.label(20) == "2 nm" and scalebar.label(0.5) == "0.5 Å"
    # orthographic: the view is 2 * parallel_scale high; perspective: 2 d tan(angle / 2) at the focal plane
    assert scalebar.pixels_per_angstrom(800, True, 20, 30, [0, 0, 50], [0, 0, 0]) == pytest.approx(20)
    d = 40 / (2 * np.tan(np.radians(15)))
    assert scalebar.pixels_per_angstrom(800, False, 1, 30, [0, 0, d], [0, 0, 0]) == pytest.approx(20)
    length, px = scalebar.bar_for(1000, 20)            # 18 % of 1000 px = 9 Å -> 5 Å = 100 px
    assert (length, px) == (5, 100)
    pytest.importorskip("PIL")
    from PIL import Image
    path = tmp_path / "im.png"
    Image.new("RGB", (400, 300), (0, 0, 0)).save(path)
    scalebar.draw_scale_bar(str(path), 20)
    pixels = np.asarray(Image.open(path))
    assert pixels.shape == (300, 400, 3) and pixels[200:, 250:].max() == 255 and pixels[:100, :100].max() == 0


def test_scale_bar_styles():
    from snow.gui.core.scalebar import ScaleBarStyle, bar_for, label, label_positions, shapes
    assert bar_for(1000, 20, length=7.5) == (7.5, 150)              # fixed length
    assert label(20, "Å") == "20 Å" and label(15) == "15 Å" and label(20, "nm") == "2 nm"
    lines, rects, xs, width, top = shapes(100, ScaleBarStyle(style="line", divisions=4))
    assert len(lines) == 1 + 5 and rects == [] and xs == [0, 25, 50, 75, 100]
    _, rects, _, _, _ = shapes(100, ScaleBarStyle(style="rectangle", divisions=4))
    assert [r[0] for r in rects] == [0, 50]                           # alternately filled segments
    _, rects, _, _, _ = shapes(90, ScaleBarStyle(style="filled", divisions=3))
    assert len(rects) == 3 and sum(r[2] for r in rects) < 90          # gaps between the segments
    style = ScaleBarStyle(divisions=4, division_labels=True)
    assert label_positions([0, 25, 50, 75, 100], 20, style) == [(0, "0"), (25, "0.5"), (50, "1"), (75, "1.5"),
                                                               (100, "2 nm")]
    thinned = label_positions([0, 5, 10, 15, 20], 2, style, font_px=15)    # too close: keep the ends
    assert thinned[0] == (0, "0") and thinned[-1] == (20, "2 Å") and len(thinned) < 5


def test_scale_bar_never_cropped(tmp_path):
    from snow.gui.core.scalebar import ScaleBarStyle, draw_scale_bar, place
    for position in ("lower right", "lower left", "upper left", "upper right"):
        style = ScaleBarStyle(length=500, divisions=4, division_labels=True, position=position)
        length, px, geo, labels, x0, y0, fitted = place(640, 300, 10.0, style, font_px=15)
        assert not fitted and length < 500 and length * 10.0 == pytest.approx(px)
        left = min(x - 0.3 * 15 * len(t) for x, t in labels)
        right = max(x + 0.3 * 15 * len(t) for x, t in labels)
        assert x0 + left >= 0 and x0 + max(px, right) <= 640 and y0 >= 0 and y0 + geo[4] < 300
    assert place(640, 300, 10.0, ScaleBarStyle(length=20))[6]           # fits: kept
    pytest.importorskip("PIL")
    from PIL import Image
    path = tmp_path / "im.png"
    Image.new("RGB", (300, 120), (0, 0, 0)).save(path)
    draw_scale_bar(str(path), 50.0, "white", style=ScaleBarStyle(length=100, divisions=5, division_labels=True,
                                                                position="upper left"))
    pixels = np.asarray(Image.open(path))
    lit = np.argwhere(pixels.sum(axis=2) > 600)
    assert lit[:, 1].min() > 0 and lit[:, 1].max() < 299 and lit[:, 0].min() > 0
