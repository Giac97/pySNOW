import os
import subprocess

import numpy as np
import pytest

from snow.gui.core.povray import (PovCamera, PovOptions, PovScene, parse_progress, povray_executable,
                                  render_arguments, scene_text, srgb_to_linear, write_scene)


def scene():
    pos = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0]], float)
    colors = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0]], float)
    return PovScene(pos, np.array([1.0, 0.8, 0.8]), colors, np.array([True, False, False]),
                    bonds=np.array([[0, 1]]), cell=np.eye(3) * 6)


def test_scene_text():
    camera = PovCamera(np.array([0, 0, 20.]), np.zeros(3), np.array([0, 1, 0.]), 30)
    text = scene_text(scene(), camera, PovOptions(width=400, height=200))
    assert text.count("\nA(") == 3 and text.count("\nB(") == 2      # atoms and two half bonds
    assert "right <-2.00000,0,0>" in text                           # right-handed orientation, aspect 2
    assert "F_METAL" in text and "cylinder" in text
    ortho = scene_text(scene(), PovCamera(np.array([0, 0, 20.]), np.zeros(3), np.array([0, 1, 0.]), 30, True, 5),
                       PovOptions(width=400, height=200))
    assert "orthographic" in ortho and "up <0,10.00000,0>" in ortho


def test_colors_are_linearized():
    assert np.allclose(srgb_to_linear([0, 1]), [0, 1])
    assert srgb_to_linear(0.5) == pytest.approx(0.214, abs=1e-3)


def test_render_arguments_and_progress():
    args = render_arguments("/a/b/s.pov", "/a/b/s.png", PovOptions(width=10, height=20, transparent=True))
    assert "+Is.pov" in args and "+Os.png" in args and "+W10" in args and "+UA" in args
    assert parse_progress("Rendered 10 of 40 pixels (25%)\rRendered 30 of 40 pixels") == pytest.approx(0.75)
    assert parse_progress("Parsing...") is None


@pytest.mark.skipif(povray_executable() is None, reason="POV-Ray is not installed")
def test_povray_render_is_not_mirrored(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib.image as mpimg
    from snow.gui.core.povray import add_legend
    # camera on +z looking down with y up: +x must appear on the right of the image
    camera = PovCamera(np.array([0, 0, 25.]), np.zeros(3), np.array([0, 1, 0.]), 30)
    options = PovOptions(width=160, height=120, quality="Draft", shadows=False, background=(0, 0, 0))
    write_scene(tmp_path / "s.pov", scene(), camera, options)
    out = subprocess.run([povray_executable()] + render_arguments("s.pov", "s.png", options), cwd=tmp_path,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-1000:]
    img = mpimg.imread(tmp_path / "s.png")[..., :3]
    red = np.argwhere((img[..., 0] > 0.5) & (img[..., 1] < 0.2) & (img[..., 2] < 0.2))
    green = np.argwhere((img[..., 1] > 0.5) & (img[..., 0] < 0.2) & (img[..., 2] < 0.2))
    assert red[:, 1].mean() > 80          # red sphere (+x) on the right
    assert green[:, 0].mean() < 60       # green sphere (+y) at the top
    add_legend(str(tmp_path / "s.png"), {"property": "CN", "colormap": "viridis", "vmin": 0, "vmax": 12})
    assert mpimg.imread(tmp_path / "s.png").shape[:2] == (120, 160)
    assert os.path.getsize(tmp_path / "s.png") > 0


def _project(camera, point, width, height):
    """Pixel coordinates (x right, y down) of a point seen by a perspective camera."""
    pos, focal = np.asarray(camera.position, float), np.asarray(camera.focal_point, float)
    d = (focal - pos) / np.linalg.norm(focal - pos)
    up = np.asarray(camera.view_up, float)
    up = up - up @ d * d
    up /= np.linalg.norm(up)
    right = np.cross(d, up)
    rel = np.asarray(point, float) - pos
    t = np.tan(np.radians(camera.view_angle) / 2)
    y_ndc = (rel @ up) / (rel @ d) / t
    x_ndc = (rel @ right) / (rel @ d) / (t * width / height)
    return (x_ndc + 1) / 2 * width, (1 - y_ndc) / 2 * height


@pytest.mark.parametrize("render_aspect", [0.5, 1.0, 16 / 9, 3.0])
def test_fit_camera_renders_the_frame(render_aspect):
    from snow.gui.core.povray import fit_camera, render_frame
    vw, vh = 800, 600
    camera = PovCamera(np.array([10.0, -20, 8]), np.zeros(3), np.array([0, 0, 1.0]), 30)
    fitted = fit_camera(camera, vw, vh, render_aspect)
    rw, rh = 1000, 1000 / render_aspect
    x0, y0, fw, fh = render_frame(vw, vh, render_aspect)
    for point in ([1.0, 2, 0.5], [-2, 1, 3], [0.3, -0.4, -1]):
        vx, vy = _project(camera, point, vw, vh)
        rx, ry = _project(fitted, point, rw, rh)
        # the same point, seen in the viewport frame and in the render, at the same relative position
        assert (vx - x0) / fw == pytest.approx(rx / rw, abs=1e-9)
        assert (vy - y0) / fh == pytest.approx(ry / rh, abs=1e-9)


def test_parallel_frames_and_threads():
    from snow.gui.core.povray import parallel_frames
    assert parallel_frames(0, cores=16) == (2, 8)
    assert parallel_frames(0, cores=2) == (1, 2)
    assert parallel_frames(4, cores=16) == (4, 4)
    assert parallel_frames(64, cores=8) == (8, 1)
    assert "+WT3" in render_arguments("s.pov", "s.png", PovOptions(threads=3))
    assert not any(a.startswith("+WT") for a in render_arguments("s.pov", "s.png", PovOptions()))


@pytest.mark.skipif(povray_executable() is None, reason="POV-Ray is not installed")
def test_concurrent_render_jobs(tmp_path):
    import time
    from snow.gui.core.povray import cancel_render, finish_render, start_render
    camera = PovCamera(np.array([0, 0, 25.]), np.zeros(3), np.array([0, 1, 0.]), 30)
    options = PovOptions(width=80, height=60, quality="Draft", threads=1)
    jobs = [start_render(str(tmp_path / f"f{k}.png"), scene(), camera, options) for k in range(3)]
    for job in jobs:
        finish_render(job)
    assert all(os.path.getsize(tmp_path / f"f{k}.png") > 0 for k in range(3))
    assert not any(os.path.exists(job.directory) for job in jobs)        # temporary folders removed
    slow = start_render(str(tmp_path / "big.png"), scene(), camera, PovOptions(width=3000, height=3000,
                                                                                 quality="Best"))
    time.sleep(0.2)
    cancel_render(slow)
    assert slow.done() and not os.path.exists(slow.directory) and not os.path.exists(tmp_path / "big.png")
