"""Tachyon export, the renderer registry and the per-atom ambient occlusion."""

import os

import numpy as np
import pytest

from snow.gui.core import renderers
from snow.gui.core.occlusion import ambient_occlusion, brightness, occlusion_directions
from snow.gui.core.povray import PovCamera, PovOptions, PovScene
from snow.gui.core.tachyon import TachyonOptions, scene_text, tachyon_executable


def scene():
    pos = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0]], float)
    colors = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0]], float)
    return PovScene(pos, np.array([1.0, 0.8, 0.8]), colors, np.array([True, False, False]),
                    bonds=np.array([[0, 1]]), cell=np.eye(3) * 6)


def test_tachyon_scene_text():
    camera = PovCamera(np.array([0, 0, 20.]), np.zeros(3), np.array([0, 1, 0.]), 30)
    text = scene_text(scene(), camera, TachyonOptions(width=400, height=200, outline=0.5, background_top=(0, 0, 1)))
    assert text.startswith("# pySNOW") and text.rstrip().endswith("End_Scene")
    assert text.count("\nSphere Center") == 3 + 8                   # atoms and cell corners
    assert text.count("\nFCylinder") == 2 + 12                      # two half bonds and the cell edges
    half_h = np.tan(np.radians(15))
    assert f"Frustum {2 * half_h:.6f} {-2 * half_h:.6f}" in text   # left/right swapped: not mirrored, aspect 2
    assert "Ambient_Occlusion" in text and "Outline 0.5" in text and "Sky_Sphere" in text
    assert text.count("TexDef") == 4                # one texture per distinct appearance: 3 colors and the cell
    ortho = scene_text(scene(), PovCamera(np.array([0, 0, 20.]), np.zeros(3), np.array([0, 1, 0.]), 30, True, 5),
                       TachyonOptions(width=400, height=200, ambient_occlusion=False, depth_cueing=0.5))
    assert "Projection Orthographic" in ortho and "Frustum 10.000000 -10.000000 -5.000000 5.000000" in ortho
    assert "Ambient_Occlusion" not in ortho and "Fog Linear" in ortho


def test_renderer_registry():
    assert renderers.RENDERERS == ("POV-Ray", "Tachyon")
    pov = renderers.make_options("POV-Ray", width=10, outline=0.5)        # Tachyon-only keywords are dropped
    assert type(pov) is PovOptions and pov.width == 10
    tachyon = renderers.make_options("Tachyon", width=10, outline=0.5, quality="Draft")
    assert isinstance(tachyon, TachyonOptions) and tachyon.outline == 0.5
    args = renderers.module("Tachyon").render_arguments("s.dat", "s.png", TachyonOptions(threads=3))
    assert args[:5] == ["s.dat", "-format", "PNG", "-o", "s.png"] and "-numthreads" in args


@pytest.mark.skipif(tachyon_executable() is None, reason="Tachyon is not installed")
@pytest.mark.parametrize("parallel", [False, True])
def test_tachyon_render_is_not_mirrored(tmp_path, parallel):
    pytest.importorskip("matplotlib")
    import matplotlib.image as mpimg
    from snow.gui.core.tachyon import render_png
    camera = PovCamera(np.array([0, 0, 25.]), np.zeros(3), np.array([0, 1, 0.]), 30, parallel, 6)
    render_png(str(tmp_path / "t.png"), scene(), camera,
               TachyonOptions(width=160, height=120, quality="Draft", background=(0, 0, 0)))
    img = mpimg.imread(tmp_path / "t.png")[..., :3]
    red = np.argwhere((img[..., 0] > 0.5) & (img[..., 1] < 0.2) & (img[..., 2] < 0.2))
    green = np.argwhere((img[..., 1] > 0.5) & (img[..., 0] < 0.2) & (img[..., 2] < 0.2))
    # same projection as the viewport: +x right, +y up, at the expected pixels
    expected_x = 110 if parallel else 107
    expected_y = 30 if parallel else 33
    assert abs(red[:, 1].mean() - expected_x) < 5 and abs(green[:, 0].mean() - expected_y) < 5


@pytest.mark.skipif(tachyon_executable() is None, reason="Tachyon is not installed")
def test_tachyon_failure_is_reported(tmp_path, monkeypatch):
    from snow.gui.core import tachyon
    from snow.gui.core.povray import finish_render
    monkeypatch.setattr(tachyon, "write_scene", lambda path, *args: open(path, "w").write("Begin_Scene\nnonsense\n"))
    job = tachyon.start_render(str(tmp_path / "t.png"), scene(), PovCamera(np.array([0, 0, 25.]), np.zeros(3),
                                                                             np.array([0, 1, 0.]), 30),
                               TachyonOptions())
    with pytest.raises(RuntimeError, match="Tachyon failed"):
        finish_render(job)
    assert not os.path.exists(job.directory) and not os.path.exists(tmp_path / "t.png")


def fcc_cluster(radius=12.0, a=4.08):
    g = np.mgrid[-5:6, -5:6, -5:6].reshape(3, -1).T
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    pts = (g[:, None, :] + basis[None]).reshape(-1, 3) * a
    return pts[np.linalg.norm(pts, axis=1) < radius]


def test_ambient_occlusion():
    pos = fcc_cluster()
    adatom = pos[np.argmax(pos[:, 2])] + [0, 0, 2.6]
    pos = np.vstack([pos, adatom])
    radii = np.full(len(pos), 1.39)
    exposure = ambient_occlusion(pos, radii, directions=48)
    center = np.argmin(np.linalg.norm(pos, axis=1))
    assert exposure[center] == 0                                   # buried
    assert exposure[-1] == pytest.approx(1.0, abs=0.05)            # the adatom sees most of the sky
    surface = np.linalg.norm(pos[:-1], axis=1) > 9
    assert 0.2 < np.median(exposure[:-1][surface]) < 0.9
    # chunked stamping gives the same result
    assert np.allclose(ambient_occlusion(pos, radii, directions=16, chunk=37),
                       ambient_occlusion(pos, radii, directions=16))
    assert np.allclose(brightness(np.array([0.0, 1.0]), 0.7), [0.3, 1.0])
    assert occlusion_directions(1000) > occlusion_directions(10 ** 6)
    assert len(ambient_occlusion(np.zeros((0, 3)), [])) == 0
